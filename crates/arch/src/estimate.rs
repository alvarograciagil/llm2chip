use crate::floorplan::{build_floorplan, Floorplan};
use crate::optim::catalog;
use crate::params::{ChipParams, CircuitGoal, DieMode, KvBackend, LinkKind, WeightBackend};
use crate::tech::{node, TechNode};
use netlist::format::{switching_per_mac, WeightCoding};
use netlist::multiplier::MultiplierKind;
use netlist::{cell_design, shared_unit_design, CellConfig, Simulator, MAX_MULTIPLES_BITS};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use model_ir::{Block, ModelGraph, StageKind, WeightTensor};
use serde::Serialize;

/// Tokens accepted at each draft depth, measured by MTPLX on Qwen3.8-27B.
const MTP_ACCEPTANCE: [f64; 3] = [0.938, 0.855, 0.743];
const HBM4_STACK_BYTES_PER_S: f64 = 2e12;
const HBM4_PJ_PER_BIT: f64 = 3.5;
const STACKED_DRAM_PJ_PER_BIT: f64 = 0.37;
const DDR_PJ_PER_BIT: f64 = 15.0;
const MAX_AUTO_DIES: u32 = 512;
const ROUTING_OVERHEAD: f64 = 1.2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Derived,
    Calibrated,
    Assumed,
}

#[derive(Clone, Debug, Serialize)]
pub struct Metric {
    pub id: &'static str,
    pub section: &'static str,
    pub label: &'static str,
    pub value: f64,
    pub unit: &'static str,
    pub confidence: Confidence,
    pub why: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    Memory,
    Compute,
    Interconnect,
    Vector,
    State,
    System,
}

#[derive(Clone, Debug, Serialize)]
pub struct BlockArea {
    pub id: &'static str,
    pub label: &'static str,
    pub per_die_mm2: f64,
    pub what: &'static str,
    pub category: Category,
    /// Parameters that change this block's size, as `ChipParams` field names.
    pub driven_by: &'static [&'static str],
    pub why: String,
    /// Fraction of a token's cycles during which the block is busy.
    pub activity: f64,
    pub energy_mj: f64,
    pub bytes_token: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Error,
    Warning,
}

#[derive(Clone, Debug, Serialize)]
pub struct Violation {
    pub severity: Severity,
    pub message: String,
    pub fix: String,
    /// The parameter to reveal when the user asks how to fix this.
    pub field: Option<&'static str>,
    /// A value of that parameter that clears this, when there is one to offer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub model: String,
    pub dies: u32,
    pub die_area_mm2: f64,
    pub total_area_mm2: f64,
    pub blocks: Vec<BlockArea>,
    pub metrics: Vec<Metric>,
    pub violations: Vec<Violation>,
    pub floorplan: Floorplan,
    /// What the generator chose for these parameters, per weight width.
    pub decisions: Vec<CircuitDecision>,
    pub macs_per_die: u64,
    #[serde(skip)]
    pub resolved: ChipParams,
}

impl Report {
    pub fn metric(&self, id: &str) -> Option<f64> {
        self.metrics.iter().find(|m| m.id == id).map(|m| m.value)
    }
}

/// AND, OR, XOR, NOT and MUX delays as a fraction of one full adder's carry path.
/// One weighted gate toggle measured in the cell, in full-adder energy units, calibrated
/// so that an 8 × 16 multiplier matches the published energy of a full-adder array.
const SWITCHING_TO_FULL_ADDERS: f64 = 0.226;

const GATE_DELAYS: [f64; 5] = [0.25, 0.25, 0.5, 0.12, 0.4];

fn coding_name(coding: WeightCoding) -> &'static str {
    match coding {
        WeightCoding::Fixed => "fixed point",
        WeightCoding::Affine => "affine format",
        WeightCoding::Float => "floating point",
        WeightCoding::Posit => "posit",
        WeightCoding::Log => "logarithmic format",
        WeightCoding::Codebook => "codebook",
    }
}

struct Storage {
    /// Weight bits held by the chip for the chosen budget.
    chip_bits: f64,
    /// Bits for the loaded model only, used for the capacity check and load time.
    model_bits: f64,
    external_bits: f64,
    /// Average stored bits per matrix weight actually read.
    bits_per_read_weight: f64,
    widest_weight_bits: u32,
}

fn tensor_included(t: &WeightTensor, p: &ChipParams) -> bool {
    match t.block {
        Block::Vision => p.include_vision,
        Block::Mtp => p.mtp_enabled,
        _ => true,
    }
}

fn is_small_float(t: &WeightTensor) -> bool {
    t.block == Block::Norm
        || t.block == Block::Vision
        || t.rows == 1
        || t.name.ends_with("conv1d")
}

fn storage(model: &ModelGraph, p: &ChipParams, budget_params: f64) -> Storage {
    let mut model_bits = 0.0;
    let mut external_bits = 0.0;
    let mut read_bits = 0.0;
    let mut read_weights = 0.0;
    let mut has_wide = false;
    // Small float tensors never lose precision below what the weights themselves keep.
    let small_bits = 16.0f64.max(if p.weight_coding.shifts() || p.weight_coding == WeightCoding::Fixed { p.weight_bits as f64 } else { 0.0 });

    for t in model.tensors.iter().filter(|t| tensor_included(t, p)) {
        let params = t.params() as f64;
        if is_small_float(t) {
            model_bits += params * small_bits;
            continue;
        }
        let per_weight = if p.mixes_widths() && t.wide {
            has_wide = true;
            8.0 + p.group_overhead_bits(p.group_size * 2)
        } else {
            p.weight_bits as f64 + p.group_overhead_bits(p.group_size)
        };
        let mut factor = 1.0;
        if p.has("weight_compression") {
            factor *= 0.75;
        }
        if p.has("weight_pruning") {
            factor *= 0.85;
        }
        if p.has("low_rank") {
            factor *= 0.6;
        }
        if t.block == Block::Head && p.has("trimmed_head") {
            factor *= 0.3;
        }
        let bits = params * per_weight * factor;
        if t.block == Block::Embedding && p.has("external_embedding") {
            external_bits += bits;
            continue;
        }
        model_bits += bits;
        if t.block != Block::Embedding {
            read_bits += bits;
            read_weights += params;
        }
    }

    let included = model.params_where(|t| tensor_included(t, p)) as f64;
    let scale = budget_params / included.max(1.0);
    Storage {
        chip_bits: model_bits * scale,
        model_bits,
        external_bits,
        bits_per_read_weight: read_bits / read_weights.max(1.0),
        widest_weight_bits: if has_wide { p.weight_bits.max(8) } else { p.weight_bits },
    }
}

#[derive(Default)]
struct StageTotals {
    weights: f64,
    matvec_stages: f64,
    vector_ops: f64,
    vector_stages: f64,
    mtp_weights: f64,
    mtp_matvec_stages: f64,
    mtp_vector_ops: f64,
    mtp_vector_stages: f64,
}

fn stage_totals(model: &ModelGraph, p: &ChipParams) -> StageTotals {
    let attention_factor = if p.has("sparse_attention") { 0.25 } else { 1.0 };
    let context = p.context_tokens as f64;
    let mut t = StageTotals::default();
    for stage in &model.stages {
        let mtp = stage.block == Block::Mtp;
        match stage.kind {
            StageKind::Matvec { weights } => {
                if mtp {
                    t.mtp_weights += weights as f64;
                    t.mtp_matvec_stages += 1.0;
                } else {
                    t.weights += weights as f64;
                    t.matvec_stages += 1.0;
                }
            }
            StageKind::Vector { ops, ops_per_ctx } => {
                let total = ops as f64 + ops_per_ctx as f64 * context * attention_factor;
                if mtp {
                    t.mtp_vector_ops += total;
                    t.mtp_vector_stages += 1.0;
                } else {
                    t.vector_ops += total;
                    t.vector_stages += 1.0;
                }
            }
            StageKind::EmbeddingRead { .. } => {}
        }
    }
    t
}

/// The cell whose gates set the clock: the real one, with its memory as shallow as can be
/// while it keeps the same error correction on its read path. The path does not grow with
/// the depth past that, so cells of any size share one timing.
pub fn timed_cell(p: &ChipParams, weight_bits: u32, cell_bits: f64) -> CellConfig {
    let addr_bits = (cell_bits / weight_bits.max(1) as f64).max(2.0).log2().ceil() as u32;
    let real = CellConfig { weight_bits, ..p.cell_config(addr_bits) };
    let shallow = if real.has_ecc() { real.ecc_lanes().ilog2() + 1 } else { 1 };
    CellConfig { addr_bits: shallow, ..real }
}

/// Logic area of one cell, from the gates its generated netlist actually contains.
fn netlist_cell_um2(tech: &TechNode, p: &ChipParams, widest: u32, addr_bits: u32) -> f64 {
    cell_logic_um2(tech, CellConfig { weight_bits: widest, ..p.cell_config(addr_bits) })
}

/// Gate counts of a cell, and of the unit it shares with the die.
type CellGates = Rc<(BTreeMap<String, u64>, BTreeMap<String, u64>)>;

thread_local! {
    /// Gate counts and critical paths of generated cells: building their netlists is the
    /// slow part of an estimate, and the same cells come back on every change of a slider.
    static CELL_GATES: RefCell<HashMap<String, CellGates>> = RefCell::new(HashMap::new());
    static CELL_PATHS: RefCell<HashMap<String, Option<f64>>> = RefCell::new(HashMap::new());
    static CELL_SWITCHING: RefCell<HashMap<String, f64>> = RefCell::new(HashMap::new());
}

/// Energy of one multiplication in a cell of `config`, picojoules: its gates' switching,
/// simulated with random data, as the estimator counts it for a model's tokens.
pub fn mac_energy_pj(tech: &TechNode, config: CellConfig) -> f64 {
    cell_switching(config, zero_fraction(config.weight_bits)) * SWITCHING_TO_FULL_ADDERS * tech.e_fa_pj
}

/// Gates that toggle per multiplication, simulated on the cell with random data.
fn cell_switching(config: CellConfig, zeros: f64) -> f64 {
    let key = format!("{config:?}{zeros}");
    if let Some(found) = CELL_SWITCHING.with(|c| c.borrow().get(&key).copied()) {
        return found;
    }
    let switching = switching_per_mac(config, zeros);
    CELL_SWITCHING.with(|c| c.borrow_mut().insert(key, switching));
    switching
}

/// The gates of a cell and of the unit it shares with the die, if any.
fn cell_gates(config: CellConfig) -> CellGates {
    let key = format!("{config:?}");
    if let Some(found) = CELL_GATES.with(|c| c.borrow().get(&key).cloned()) {
        return found;
    }
    let gates = Rc::new((cell_design(config).flat_counts(), shared_unit_design(config).map(|unit| unit.flat_counts()).unwrap_or_default()));
    CELL_GATES.with(|c| c.borrow_mut().insert(key, gates.clone()));
    gates
}

/// The critical path of a cell in full-adder delays, or None if its netlist does not simulate.
fn cell_path(config: CellConfig) -> Option<f64> {
    let key = format!("{config:?}");
    if let Some(found) = CELL_PATHS.with(|c| c.borrow().get(&key).copied()) {
        return found;
    }
    let path = Simulator::new(&cell_design(config)).ok().map(|sim| sim.critical_path(GATE_DELAYS));
    CELL_PATHS.with(|c| c.borrow_mut().insert(key, path));
    path
}

/// The logic of a cell, without its weight memory, after synthesis.
fn cell_logic_um2(tech: &TechNode, config: CellConfig) -> f64 {
    // Yosys and ABC shrink each generated multiplier by a measured factor (tests/golden/synthesis.md).
    let optimized = match config.multiplier {
        MultiplierKind::Array => 0.65,
        MultiplierKind::Wallace => 0.78,
        MultiplierKind::Booth => 0.75,
        MultiplierKind::Multiples => MULTIPLES_SYNTHESIS,
    };
    let area_of = |counts: &BTreeMap<String, u64>| -> f64 {
        counts
            .iter()
            .map(|(gate, count)| {
                *count as f64
                    * match gate.as_str() {
                        "and" => tech.and_um2,
                        "or" => tech.or_um2,
                        "xor" => tech.xor_um2,
                        "not" => tech.not_um2,
                        "mux" => tech.mux_um2,
                        "dff" => tech.ff_um2,
                        _ => 0.0,
                    }
            })
            .sum()
    };
    // Floats keep more after synthesis than the integer multipliers that factor came from:
    // their 8-bit cell measured 0.79 of the others' ratio on all three open processes
    // (tests/golden/asic.json).
    let format = if config.coding == WeightCoding::Float { FLOAT_SYNTHESIS } else { 1.0 };
    // The unit of shared multiples is paid once per die, not once per cell.
    let gates = cell_gates(config);
    optimized * format * (area_of(&gates.0) - area_of(&gates.1))
}

/// How much more of a float cell survives synthesis than of an integer one.
const FLOAT_SYNTHESIS: f64 = 1.26;

/// How much of a cell's synthesis shrinks when it uses precomputed multiples.
const MULTIPLES_SYNTHESIS: f64 = 0.75;

/// Share of stored codes that are zero, measured on real 4 and 8-bit checkpoints.
fn zero_fraction(weight_bits: u32) -> f64 {
    if weight_bits <= 4 { 0.106 } else { 0.016 }
}

struct Multiplier {
    area_um2: f64,
    energy_pj: f64,
    delay_factor: f64,
    cycle_factor: f64,
}

/// What the estimator expects OpenROAD to measure on a cell laid out on its own, as the
/// layout flow builds it: its logic, its few words of weights in flip-flops (each bit a
/// flip-flop with a hold multiplexer, read through a tree of multiplexers), and the clock its
/// critical path allows, without the process cap.
pub fn laid_out_cell(tech: &TechNode, config: CellConfig) -> (f64, f64) {
    let design = cell_design(config);
    let bits = design.memory_bits() as f64;
    let words = (1u64 << config.addr_bits) as f64;
    let memory = bits * (tech.ff_um2 + tech.mux_um2) + bits / words * (words - 1.0) * tech.mux_um2;
    let path = Simulator::new(&design).map_or(0.0, |sim| sim.critical_path(GATE_DELAYS));
    (cell_logic_um2(tech, config) + memory, 1.0 / (path * tech.fa_delay_ns + tech.ff_overhead_ns))
}

/// The fastest clock the weights' SRAM macros allow, when the process's are known to be
/// slower than its logic.
fn sram_clock_ghz(tech: &TechNode, p: &ChipParams) -> f64 {
    match tech.sram_min_period_ns {
        Some(period) if p.weight_backend == WeightBackend::Sram => 1.0 / period,
        _ => f64::INFINITY,
    }
}

/// The name of a compute cell, as a measured layout refers to it: everything that shapes its
/// gates except the depth of its weight memory, which the layout replaces by a few words.
pub fn cell_key(config: &CellConfig) -> String {
    let name = |v: serde_json::Value| v.as_str().unwrap_or("").to_string();
    let c = config;
    let memory = if c.fixed_weights { "-rom" } else if c.has_ecc() { "-ecc" } else { "" };
    format!(
        "{}{}-{}x{}-acc{}-{}-{}+{}{memory}{}",
        name(serde_json::json!(c.coding)),
        c.exponent_bits,
        c.weight_bits,
        c.activation_bits,
        c.accumulator_bits.max(c.required_accumulator()),
        name(serde_json::json!(c.multiplier)),
        c.mac_stages,
        c.adder_stages,
        if c.skip_zeros { "-ceros" } else { "" },
    )
}

/// The measured layout of this very cell on this process, if the design carries one: the
/// key is `node:cell_key`, so a change of circuit or process drops back to the estimate.
fn measured(p: &ChipParams, config: &CellConfig) -> Option<(f64, f64)> {
    (p.measured_cell_um2 > 0.0 && p.measured_cell == format!("{}:{}", p.node, cell_key(config))).then_some((p.measured_cell_um2, p.measured_cell_fmax_ghz))
}

fn weight_multiplier(tech: &TechNode, p: &ChipParams, widest: u32, cell_bits: f64) -> Multiplier {
    let switching = cell_switching(CellConfig { weight_bits: widest, ..p.cell_config(5) }, zero_fraction(widest));
    let addr_bits = (cell_bits / widest as f64).max(2.0).log2().ceil() as u32;
    // A cell laid out with OpenROAD counts what it measured instead.
    let cell_logic = measured(p, &CellConfig { weight_bits: widest, ..p.cell_config(addr_bits) }).map_or_else(|| netlist_cell_um2(tech, p, widest, addr_bits), |(area, _)| area);
    let accumulator_bits = p.effective_accumulator() as f64;
    let accumulator = accumulator_bits * (tech.fa_um2 + tech.ff_um2);
    let mut area = (cell_logic - accumulator).max(0.0);
    let mut energy = switching * SWITCHING_TO_FULL_ADDERS * tech.e_fa_pj;
    let mut delay_factor = 1.0;
    let mut cycle_factor = 1.0;
    if p.has("distributed_arithmetic") {
        area *= 0.15;
        energy *= 0.5;
        delay_factor = 0.3;
        cycle_factor = 4.0;
    }
    if p.has("analog_cim") {
        area *= 0.3;
        energy *= 0.2;
    }
    if p.has("csd_weights") && p.weight_backend == WeightBackend::Rom {
        area *= 0.23;
        energy *= 0.5;
        delay_factor *= 0.7;
    }
    let decoder = if p.has("weight_compression") { 8.0 } else { 0.0 };
    Multiplier {
        area_um2: area + accumulator + decoder,
        energy_pj: energy,
        delay_factor,
        cycle_factor,
    }
}

/// How much more state a die reserves than this model needs: for depth and for width.
fn envelope_scale(model: &ModelGraph, p: &ChipParams) -> (f64, f64) {
    if p.die_mode == DieMode::Custom {
        return (1.0, 1.0);
    }
    ((p.max_layers as f64 / model.num_layers.max(1) as f64).max(1.0), (p.max_hidden_size as f64 / model.hidden_size.max(1) as f64).max(1.0))
}

fn vocabulary_room(model: &ModelGraph, p: &ChipParams) -> f64 {
    if p.die_mode == DieMode::Custom { model.vocab_size as f64 } else { (p.max_vocabulary as f64).max(model.vocab_size as f64) }
}

fn check_envelope(model: &ModelGraph, p: &ChipParams, out: &mut Vec<Violation>) {
    if p.weight_backend == WeightBackend::Rom {
        out.push(Violation {
            severity: Severity::Error,
            message: "With ROM each die has different weights burnt in, so they cannot all be the same.".into(),
            fix: "Use SRAM or build each die to measure.".into(),
            field: Some("die_mode"), value: Some(serde_json::json!("custom")),
        });
    }
    for (too_big, what, field, model_value) in [
        (model.num_layers > p.max_layers, "layers", "max_layers", model.num_layers as u64),
        (model.hidden_size > p.max_hidden_size as u64, "hidden size", "max_hidden_size", model.hidden_size),
        (model.vocab_size > p.max_vocabulary as u64, "vocabulary", "max_vocabulary", model.vocab_size),
    ] {
        if too_big {
            out.push(Violation {
                severity: Severity::Error,
                message: format!("The model exceeds this design's limit of {what}."),
                fix: "Raise that limit.".into(),
                field: Some(field), value: Some(serde_json::json!(model_value)),
            });
        }
    }
}

/// The largest measured, Llama 3.2's; a test keeps real tables under it. Qwen uses half.
/// The largest multi-die package in volume, about five and a half reticles.
const PACKAGE_MAX_MM2: f64 = 4700.0;
const UCIE_ENDPOINT_MM2: f64 = 2.0;
const SERDES_ENDPOINT_MM2: f64 = 6.0;
const UCIE_HOP_NS: f64 = 10.0;
/// What one endpoint of each kind carries, in bits per nanosecond: a UCIe module of 64
/// lanes at 32 GT/s, and eight SerDes lanes of 112 Gb/s.
const UCIE_ENDPOINT_GBPS: f64 = 2048.0;
const SERDES_ENDPOINT_GBPS: f64 = 896.0;
const SERDES_HOP_NS: f64 = 150.0;
/// A link over I/O pins: 16 data pins each way at 50 MHz, about what the general-purpose
/// pads of an open shuttle's harness give, and a hop through two pads, the board and a
/// synchroniser.
const PIN_LINK_BITS_PER_NS: f64 = 16.0 * 0.05;
const PIN_HOP_NS: f64 = 60.0;

/// How a ring of dies is cut into packages, and what each hop travels over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkPlan {
    pub packages: u32,
    pub ucie_hops: u32,
    pub serdes_hops: u32,
    pub pin_hops: u32,
}

impl LinkPlan {
    pub fn delay_ns(&self) -> f64 {
        self.ucie_hops as f64 * UCIE_HOP_NS + self.serdes_hops as f64 * SERDES_HOP_NS + self.pin_hops as f64 * PIN_HOP_NS
    }
}

/// The link the dies really use: an open shuttle hands each die back in its own package,
/// with only its I/O pins to reach the others.
pub fn effective_link(p: &ChipParams, tech: &TechNode) -> LinkKind {
    if p.link == LinkKind::Auto && tech.open_pdk && tech.fabricable { LinkKind::Pins } else { p.link }
}

/// Fills each package before opening the next; a ring needs one board hop per package.
pub fn link_plan(link: LinkKind, dies: u32, die_area_mm2: f64) -> LinkPlan {
    let per_package = ((PACKAGE_MAX_MM2 / die_area_mm2.max(1.0)).floor() as u32).max(1);
    let packages = dies.div_ceil(per_package).max(1);
    match link {
        LinkKind::Serdes => LinkPlan { packages: dies, ucie_hops: 0, serdes_hops: dies, pin_hops: 0 },
        LinkKind::Pins => LinkPlan { packages: dies, ucie_hops: 0, serdes_hops: 0, pin_hops: dies },
        LinkKind::Ucie => LinkPlan { packages: 1, ucie_hops: dies, serdes_hops: 0, pin_hops: 0 },
        LinkKind::Auto if packages == 1 => LinkPlan { packages, ucie_hops: dies, serdes_hops: 0, pin_hops: 0 },
        LinkKind::Auto => LinkPlan { packages, ucie_hops: dies - packages, serdes_hops: packages, pin_hops: 0 },
    }
}

/// Measured on the generated cell, for words of 64 weight bits.
const ECC_GATES_PER_CELL: f64 = 430.0;
pub const TOKENIZER_BITS_PER_TOKEN: f64 = 500.0;
/// Cycles the load controller takes to write each element of zeros when clearing the cache.
pub const CLEAR_CYCLES_PER_ELEMENT: f64 = 3.0;

/// Tokens the chip's description has room for after its own words: 1,008 words, less the
/// fixed table, sixteen routine parameters of seven words and the stop tokens.
pub const SYSTEM_PROMPT_ROOM: u32 = 850;

/// Tokens a system prompt takes, estimated as the browser has no tokenizer: four characters
/// a token, and a few for the template's framing.
pub fn system_prompt_tokens(text: &str) -> u32 {
    let text = text.trim();
    if text.is_empty() { 0 } else { (text.len() as u32).div_ceil(4) + 6 }
}

/// The CPU's program memory: 48 KB, in banks of 32 and 16 KB, for the firmware's 35.9 KB
/// and room to grow (`netlist::soc::PROGRAM_WORDS`).
pub const FIRMWARE_PROGRAM_BYTES: u32 = 48 << 10;

/// Cycles sampling adds to each generated token. Logits are filtered as `lm_head`
/// produces them, so only a unit too narrow to keep up delays the die.
fn sampling_cycles(p: &ChipParams, model: &ModelGraph) -> f64 {
    let vocabulary = model.vocab_size as f64;
    let head = vocabulary * model.hidden_size as f64 / p.macs_per_die as f64;
    let stream = vocabulary / p.sampler_lanes.max(1) as f64;
    let entries = p.sampler_entries.max(1) as f64;
    // A random stream improves on the k-th best about k·ln(n/k) times.
    let insertions = entries * (1.0 + (vocabulary / entries).max(1.0).ln());
    let selection = 2.0 + 3.0 * entries;
    (stream - head).max(0.0) + insertions + selection
}

struct AreaInputs<'a> {
    tech: &'a TechNode,
    p: &'a ChipParams,
    model: &'a ModelGraph,
    store: &'a Storage,
    mult: &'a Multiplier,
    kv_bits: f64,
    state_bits: f64,
    rollback_bits: f64,
    /// Bits sent to every cell for each activation.
    broadcast_bits: f64,
}

fn sram_margin(p: &ChipParams) -> f64 {
    let ecc = if p.has("refresh_without_ecc") { 1.0 } else { 1.125 };
    let spare = if p.has("compiler_repair") { 1.01 } else { 1.03 };
    ecc * spare
}

fn blocks_for(i: &AreaInputs<'_>, dies: u32) -> Vec<BlockArea> {
    let AreaInputs { tech, p, model, store, mult, .. } = *i;
    let d = dies as f64;
    let n = p.macs_per_die as f64;
    let um2 = 1e-6;
    let mut b = Vec::new();
    let mut push = |id, label, per_die_mm2: f64, what| {
        if per_die_mm2 > 0.0 {
            b.push(BlockArea {
                id,
                label,
                per_die_mm2,
                what,
                category: category_of(id),
                driven_by: driven_by(id),
                why: String::new(),
                activity: 0.0,
                energy_mj: 0.0,
                bytes_token: 0.0,
            });
        }
    };

    let cell_kbit = store.chip_bits / (d * n) / 1e3;
    let weights_mm2 = match p.weight_backend {
        WeightBackend::Sram => {
            let mut density = tech.sram_density(cell_kbit);
            if p.has("gain_cell_edram") {
                density *= 2.0;
            }
            let mut area = store.chip_bits * sram_margin(p) / 1e6 / density / d;
            if p.has("stacked_sram_3d") {
                area *= 0.5;
            }
            area
        }
        WeightBackend::Rom => store.chip_bits / 1e6 / tech.rom_mbit_mm2 / d,
        WeightBackend::StackedDram | WeightBackend::Hbm4 | WeightBackend::ExternalDdr => {
            n * 4.0 * 8.0 / 1e6 / tech.sram_density(32.0)
        }
    };
    push("cell_weights", "Cells: weight memory", weights_mm2,
        "Each cell keeps a piece of every matrix next to its multiplier, so weights never travel.");
    if p.weight_backend == WeightBackend::Sram && !p.has("refresh_without_ecc") {
        push("cell_ecc", "Cells: ECC correction", n * ECC_GATES_PER_CELL * 0.5 * tech.fa_um2 * um2 * ROUTING_OVERHEAD,
            "Checks each word of weights and corrects the weight being read.");
    }
    push("cell_macs", "Cells: multipliers", n * mult.area_um2 * um2 * ROUTING_OVERHEAD,
        "Multiply weight by activation and accumulate each row's sum.");

    if p.cell_table_bits() > 0.0 {
        let table_mm2 = if p.weight_backend == WeightBackend::Rom {
            n * p.cell_table_bits() / 1e6 / tech.rom_mbit_mm2
        } else {
            n * p.cell_table_bits() * sram_margin(p) / 1e6 / tech.sram_density((p.cell_table_bits() / 1e3).max(1.0))
        };
        push("weight_tables", "Weight tables", table_mm2,
            "Each cell keeps the real values its codes point to.");
    }

    if p.uses_groups() {
        let width = p.effective_accumulator() as f64;
        // A power-of-two scale is a barrel shifter, not a multiplier.
        // Applied over several cycles, each cycle takes only a part of the scale's bits.
        let steps = p.factor_steps.clamp(1, p.scale_bits.max(1)) as f64;
        let unit = if p.scale_is_multiplied() { (p.scale_bits as f64 / steps).ceil() * width * tech.fa_um2 + width * tech.ff_um2 * (steps > 1.0) as u8 as f64 } else { width * width.log2().ceil() * tech.mux_um2 };
        push("scale_units", "Scale and bias per group", n * unit * um2 * ROUTING_OVERHEAD,
            "Apply the scale and bias shared by the weights of each group.");
    }

    push("activation_noc", "Activation network",
        n * i.broadcast_bits * tech.ff_um2 * p.noc_stages.max(1) as f64 * 4.0 * um2,
        "Sends each input vector to every cell and gathers the partial sums.");

    let lane = (p.vector_bits * p.vector_bits) as f64 * tech.fa_um2
        + 2.0 * p.vector_bits as f64 * (tech.fa_um2 + tech.ff_um2);
    push("vector_units", "Vector units",
        p.vector_lanes_per_die as f64 * lane * um2 * ROUTING_OVERHEAD,
        "Multiply activation by activation or state: attention Q·K, delta rule and gates.");

    let table_bits = (1u64 << p.function_table_bits.clamp(4, 20)) as f64 * p.activation_bits as f64;
    push("function_units", "Function units",
        p.function_units_per_die as f64 * (table_bits / 1e6 / tech.sram_density(64.0) + 5000.0 * um2),
        "Tables for SiLU, sigmoid, softplus, exp, inverse square root and softmax.");

    let widest_vector = model
        .tensors
        .iter()
        .filter(|t| t.block != Block::Vision)
        .map(|t| t.rows.max(t.cols))
        .filter(|&len| len < model.vocab_size)
        .max()
        .unwrap_or(0);
    let buffer_bits = (model.hidden_size * 8 + widest_vector * 2) as f64 * p.activation_bits as f64;
    push("activation_buffers", "Activation buffers",
        buffer_bits / 1e6 / tech.sram_density(256.0),
        "Hold the intermediate vectors between stages.");

    if p.kv_backend == KvBackend::Sram {
        push("kv_sram", "Attention KV cache",
            i.kv_bits * sram_margin(p) / 1e6 / tech.sram_density(1024.0) / d,
            "Keys and values of every token in the context. Grows with the context.");
    }
    if p.kv_backend != KvBackend::ExternalDdr {
        push("delta_state", "DeltaNet state",
            i.state_bits * sram_margin(p) / 1e6 / tech.sram_density(1024.0) / d,
            "Recurrent matrices of the linear layers. Does not grow with the context.");
    }
    if p.mtp_enabled {
        push("mtp_rollback", "MTP: state copy",
            i.rollback_bits * sram_margin(p) / 1e6 / tech.sram_density(1024.0) / d,
            "Lets the state be undone when a speculated token is rejected.");
    }

    let logit_bits = p.activation_bits as f64;
    let index_bits = (model.vocab_size.max(2) as f64).log2().ceil();
    let sampler_um2 = p.sampler_entries.max(1) as f64 * ((logit_bits + index_bits) * (tech.ff_um2 + tech.mux_um2) + logit_bits * tech.fa_um2)
        + p.sampler_lanes as f64 * logit_bits * tech.fa_um2
        + 24.0 * 16.0 * tech.fa_um2;
    // Every chip is the same one repeated, so each carries the parts only the first uses:
    // the sampler, the tokenizer's tables, the CPU and its memory.
    push("sampler", "Sampling unit", sampler_um2 * um2 * ROUTING_OVERHEAD,
        "Keeps the best logits and picks the next token, with top-k and temperature.");
    // Merge table, token offsets and the text of each token, read only by the CPU.
    let tokenizer_bits = vocabulary_room(model, p) * TOKENIZER_BITS_PER_TOKEN;
    let tokenizer_density = if p.weight_backend == WeightBackend::Rom { tech.rom_mbit_mm2 } else { tech.sram_density(1024.0) };
    push("tokenizer_tables", "Tokenizer tables", tokenizer_bits / 1e6 / tokenizer_density,
        "Vocabulary and merges the firmware uses to turn text into tokens and back.");
    // The CPU's memories as the SoC builds them, not in the tech file's CPU figure: the
    // program memory, and a data memory of a power of two words holding the firmware's
    // data, stack and the chip's description (the words below `TOKENIZER_WORD`), then the
    // tokenizer's tables, then the input text and the tokenizer's working memory, which grow
    // with the context. The tables are their own block; the rest of the data memory, its
    // rounding up included, is counted here.
    let (text_bytes, arena_words) = tokenizer_rt::memory_for_context(p.context_tokens);
    let table_words = (tokenizer_bits / 32.0).ceil();
    let data_words = netlist::soc::TOKENIZER_WORD as f64 + table_words + (text_bytes as f64 / 4.0).ceil() + arena_words as f64;
    let data_words_built = data_words.log2().ceil().exp2();
    let cpu_memory_bits = 8.0 * FIRMWARE_PROGRAM_BYTES as f64 + 32.0 * (data_words_built - table_words);
    push("cpu_memory", "CPU memory", cpu_memory_bits / 1e6 / tech.sram_density(1024.0),
        "The firmware's program and data memory: its stack and the chip's description, and the input text the tokenizer works on.");
    if p.host_uart || p.host_qspi || p.host_i2c {
        // Measured on the generated control system (`link_cost` example): a serial port
        // adds 242 gates and 49 flip-flops, a quad SPI target 227 and 42, an I2C target 275
        // and 36. The I2C lines' spike filter ignores spikes under 50 ns, as fast mode
        // asks: a counter up to ⌈50 ns × clock⌉ + 1 per line, about 4.5 gates a bit and 4
        // more, and its bits and one more in flip-flops (26 and 6 at 3 cycles, 62 and 14
        // at 51).
        let (u, q, i) = (p.host_uart as u8 as f64, p.host_qspi as u8 as f64, p.host_i2c as u8 as f64);
        let filter_bits = ((50.0 * p.freq_ghz).ceil().max(1.0) + 1.0).log2().ceil();
        let (filter_gates, filter_flops) = (2.0 * (4.5 * filter_bits + 4.0), 2.0 * (filter_bits + 1.0));
        let (gates, flops) = (242.0 * u + 227.0 * q + (275.0 + filter_gates) * i, 49.0 * u + 42.0 * q + (36.0 + filter_flops) * i);
        push("host_links", "Host port links", (gates * tech.and_um2 + flops * tech.ff_um2) * um2 * ROUTING_OVERHEAD,
            "The serial port, quad SPI and I2C targets beside the host port's byte port: each carries the same messages, and the chip answers on the one the last message came from.");
    }
    push("control", "Sequencer and microprogram", 0.8,
        "Runs the microprogram that drives each stage.");
    // Interchangeable dies all carry the CPU, even though only the first one leads.
    push("system", "Control and load CPU", tech.cpu_mm2 + tech.io_mm2,
        if p.weight_backend == WeightBackend::Rom {
            "Tokenizer, sampling and loading of the microprogram. The weights come already burnt in."
        } else {
            "Tokenizer, sampling and loading of the weights from the image."
        });
    if dies > 1 {
        // Sized for the worst each die can be, since its own area depends on this.
        // The pads of pin links are already in the die's I/O ring.
        let plan = link_plan(effective_link(p, tech), dies, p.die_max_mm2.min(tech.die_max_mm2));
        // A wider link takes as many endpoints as its bits per nanosecond need.
        let rate = p.link_words.max(1) as f64 * p.activation_bits as f64 * p.freq_ghz;
        let endpoints = |capacity: f64| (rate / capacity).ceil().max(1.0);
        let endpoint = (plan.ucie_hops as f64 * UCIE_ENDPOINT_MM2 * endpoints(UCIE_ENDPOINT_GBPS) + plan.serdes_hops as f64 * SERDES_ENDPOINT_MM2 * endpoints(SERDES_ENDPOINT_GBPS)) / d;
        push("links", "Die-to-die links", endpoint, "Pass an activation vector between consecutive layers.");
    }
    if p.has("state_checkpoints") || p.has("external_embedding") {
        push("dram_ctrl", "DRAM controller", 4.0 / d, "Access to the external DRAM.");
    }
    let hbm = p.weight_backend == WeightBackend::Hbm4 || p.kv_backend == KvBackend::Hbm4;
    if hbm {
        push("hbm_phy", "HBM4 PHY", 12.0 * p.hbm_stacks as f64 / d, "Interface to the HBM4 memory stacks.");
    }
    push("fixed", "Clock, power and test", tech.fixed_die_mm2, "Infrastructure every die needs.");
    b
}

fn category_of(id: &str) -> Category {
    match id {
        "cell_weights" | "weight_tables" => Category::Memory,
        "cell_macs" | "cell_ecc" | "scale_units" => Category::Compute,
        "activation_noc" | "links" => Category::Interconnect,
        "vector_units" | "function_units" => Category::Vector,
        "activation_buffers" | "kv_sram" | "delta_state" | "mtp_rollback" => Category::State,
        _ => Category::System,
    }
}

fn driven_by(id: &str) -> &'static [&'static str] {
    match id {
        "cell_weights" => &["max_params_g", "weight_coding", "weight_bits", "group_size", "weight_backend"],
        "weight_tables" => &["weight_coding", "weight_bits"],
        "cpu_memory" => &["context_tokens"],
        "cell_ecc" => &["macs_per_die"],
        "cell_macs" => &["macs_per_die", "multiplier_kind", "weight_coding", "weight_bits", "weight_exponent_bits", "activation_bits", "mac_stages"],
        "scale_units" => &["group_size", "scale_bits", "factor_steps"],
        "activation_noc" => &["macs_per_die", "activation_bits", "noc_stages"],
        "vector_units" => &["vector_lanes_per_die", "vector_bits"],
        "function_units" => &["function_units_per_die", "function_table_bits"],
        "sampler" => &["sampler_lanes", "sampler_entries"],
        "activation_buffers" => &["activation_bits"],
        "kv_sram" => &["context_tokens", "kv_bits", "kv_backend"],
        "delta_state" => &["delta_state_bits"],
        "mtp_rollback" => &["mtp_enabled", "mtp_depth", "delta_state_bits"],
        "links" => &["link", "link_words", "dies", "chip_split", "tensor_group"],
        "hbm_phy" => &["hbm_stacks"],
        _ => &[],
    }
}

fn total(blocks: &[BlockArea]) -> f64 {
    blocks.iter().map(|b| b.per_die_mm2).sum()
}

fn check_optimizations(p: &ChipParams, out: &mut Vec<Violation>) {
    let aviso = |message: &str, fix: &str| Violation {
        severity: Severity::Warning,
        message: message.into(),
        fix: fix.into(),
        field: None,
        value: None,
    };
    let error = |message: &str, fix: &str| Violation {
        severity: Severity::Error,
        message: message.into(),
        fix: fix.into(),
        field: None,
        value: None,
    };
    for id in &p.optimizations {
        if !catalog().iter().any(|o| o.id == id) {
            out.push(aviso(&format!("Unknown optimization: {id}"), "Remove it from the design."));
        }
    }
    let sram_only = ["gain_cell_edram", "stacked_sram_3d", "low_voltage_sram", "analog_cim", "refresh_without_ecc"];
    if p.weight_backend != WeightBackend::Sram {
        for id in sram_only.iter().filter(|id| p.has(id)) {
            out.push(error(
                &format!("“{id}” only makes sense with weights in SRAM."),
                "Change the weight memory to SRAM or turn the optimization off.",
            ));
        }
    }
    for (a, b) in [
        ("multiplier_free", "distributed_arithmetic"),
        ("multiplier_free", "analog_cim"),
        ("distributed_arithmetic", "analog_cim"),
        ("gain_cell_edram", "analog_cim"),
    ] {
        if p.has(a) && p.has(b) {
            out.push(error(&format!("“{a}” and “{b}” are incompatible."), "Choose one of the two."));
        }
    }
    if p.has("multiplier_free") && (p.weight_bits > 4 || p.mixes_widths() || p.weight_coding.shifts()) {
        out.push(aviso(
            "“multiplier_free” only delivers what it promises with weights of 4 bits or fewer.",
            "Lower the weight bits and turn off the 8-bit mix.",
        ));
    }
    if p.effective_accumulator() > p.accumulator_bits {
        out.push(Violation {
            severity: Severity::Warning,
            message: format!("This weight format needs a {}-bit accumulator; that width is used instead of {}.", p.effective_accumulator(), p.accumulator_bits),
            fix: "Raise the accumulator bits or use a narrower format.".into(),
            field: Some("accumulator_bits"), value: Some(serde_json::json!(p.effective_accumulator())),
        });
    }
    if p.has("csd_weights") && p.weight_backend != WeightBackend::Rom {
        out.push(aviso(
            "CSD weights only save area when burnt into ROM: with loadable memory the cell needs a general multiplier.",
            "Choose ROM as the weight memory.",
        ));
    }
}

/// One internal decision the generator took for these parameters, and what it measured.
#[derive(Clone, Debug, Serialize)]
pub struct CircuitDecision {
    /// The cell itself, as the gate generator builds it, and its name for a measured layout.
    pub cell: CellConfig,
    pub cell_key: String,
    pub weight_bits: u32,
    /// Share of the multiplications done with weights of this width.
    pub share: f64,
    pub multiplier: MultiplierKind,
    pub mac_stages: u32,
    pub adder_stages: u32,
    pub skip_zeros: bool,
    pub area_um2: f64,
    pub energy_pj: f64,
    pub fmax_ghz: f64,
}

#[derive(Clone, Copy)]
struct Candidate {
    multiplier: MultiplierKind,
    mac_stages: u32,
    adder_stages: u32,
    skip_zeros: bool,
    area_um2: f64,
    energy_pj: f64,
    fmax_ghz: f64,
}

thread_local! {
    /// Measured candidates: generating them costs real netlists, so each set is kept.
    static CANDIDATES: RefCell<HashMap<String, Rc<Vec<Candidate>>>> = RefCell::new(HashMap::new());
}

fn with_choice(p: &ChipParams, multiplier: MultiplierKind, mac_stages: u32, adder_stages: u32, skip_zeros: bool) -> ChipParams {
    let mut q = p.clone();
    q.multiplier_kind = multiplier;
    q.mac_stages = mac_stages;
    q.adder_stages = adder_stages;
    if skip_zeros {
        q.optimizations.insert("zero_skipping".into());
    } else {
        q.optimizations.remove("zero_skipping");
    }
    q
}

/// Wire millimetres of broadcast per cell, in the die's activation tree.
const BROADCAST_MM: f64 = 0.5;

/// Every way of building this cell that the generator can offer, each one measured.
fn candidates_for(tech: &TechNode, p: &ChipParams, weight_bits: u32, cell_bits: f64) -> Rc<Vec<Candidate>> {
    let addr_bits = (cell_bits / weight_bits as f64).max(2.0).log2().ceil() as u32;
    let key = format!("{}|{weight_bits}|{}|{}|{:?}|{}|{}|{:?}|{:?}|{addr_bits}|{}|{}|{}|{}", p.node, p.activation_bits, p.accumulator_bits, p.weight_coding, p.weight_exponent_bits, p.noc_stages, p.weight_backend, p.optimizations, p.scale_bits, p.measured_cell, p.measured_cell_um2, p.measured_cell_fmax_ghz);
    if let Some(found) = CANDIDATES.with(|c| c.borrow().get(&key).cloned()) {
        return found;
    }
    let forced_multiples = p.has("multiplier_free");
    let forced_skip = p.has("zero_skipping");
    let mut list = Vec::new();
    for multiplier in [MultiplierKind::Array, MultiplierKind::Wallace, MultiplierKind::Booth, MultiplierKind::Multiples] {
        let is_multiples = multiplier == MultiplierKind::Multiples;
        if forced_multiples != is_multiples && (forced_multiples || p.weight_coding == WeightCoding::Codebook) {
            continue;
        }
        for mac_stages in 1..=if is_multiples { 1 } else { 3 } {
            for adder_stages in 1..=2 {
                for skip_zeros in [false, true] {
                    if (skip_zeros && is_multiples) || (forced_skip && !skip_zeros) {
                        continue;
                    }
                    let q = with_choice(p, multiplier, mac_stages, adder_stages, skip_zeros);
                    let cell = timed_cell(&q, weight_bits, cell_bits);
                    if is_multiples && cell.significand_bits() > MAX_MULTIPLES_BITS {
                        continue;
                    }
                    let mult = weight_multiplier(tech, &q, weight_bits, cell_bits);
                    let Some(path) = cell_path(cell) else { continue };
                    let logic_ns = path * tech.fa_delay_ns * mult.delay_factor;
                    // A wider broadcast costs registers on the way to the cell and energy on its wires.
                    let bits = cell.broadcast_bits() as f64;
                    list.push(Candidate {
                        multiplier,
                        mac_stages,
                        adder_stages,
                        skip_zeros,
                        area_um2: mult.area_um2 + bits * tech.ff_um2 * p.noc_stages.max(1) as f64 * 4.0,
                        energy_pj: mult.energy_pj + bits * tech.e_wire_pj_bit_mm * BROADCAST_MM,
                        fmax_ghz: match measured(&q, &cell) {
                            Some((_, ghz)) if ghz > 0.0 => ghz,
                            _ => tech.fmax_ghz.min(1.0 / (logic_ns + tech.ff_overhead_ns)),
                        }
                        .min(sram_clock_ghz(tech, &q)),
                    });
                }
            }
        }
    }
    let list = Rc::new(list);
    CANDIDATES.with(|c| c.borrow_mut().insert(key, list.clone()));
    list
}

/// The best candidate that reaches the clock, or the fastest if none does.
fn pick(list: &[Candidate], frequency: f64, goal: CircuitGoal) -> Option<Candidate> {
    let score = |c: &Candidate| match goal {
        CircuitGoal::Balanced => c.area_um2 * c.energy_pj,
        CircuitGoal::Area => c.area_um2,
        CircuitGoal::Energy => c.energy_pj,
    };
    let latency = |c: &Candidate| c.mac_stages + c.adder_stages;
    list.iter()
        .filter(|c| c.fmax_ghz >= frequency)
        .min_by(|a, b| score(a).total_cmp(&score(b)).then(latency(a).cmp(&latency(b))))
        .or_else(|| list.iter().max_by(|a, b| a.fmax_ghz.total_cmp(&b.fmax_ghz)))
        .copied()
}

/// Share of the matrix weights that are stored at the wider width.
fn wide_share(model: &ModelGraph, p: &ChipParams) -> f64 {
    let matrices = |wide_only: bool| model.params_where(|t| tensor_included(t, p) && !is_small_float(t) && t.block != Block::Embedding && (!wide_only || t.wide)) as f64;
    matrices(true) / matrices(false).max(1.0)
}

struct Resolved {
    params: ChipParams,
    decisions: Vec<CircuitDecision>,
    /// The narrower cell's parameters, its width and the share of work it does.
    narrow: Option<(ChipParams, u32, f64)>,
}

/// Chooses the circuit for these parameters, separately for each weight width.
fn resolve_circuit(tech: &TechNode, model: &ModelGraph, p: &ChipParams, widest: u32, cell_bits: f64) -> Resolved {
    if !p.auto_circuit {
        return Resolved { params: p.clone(), decisions: Vec::new(), narrow: None };
    }
    let target = p.freq_ghz.min(tech.fmax_ghz);
    let mut decisions = Vec::new();
    let mut choose = |weight_bits: u32, share: f64| {
        let choice = pick(&candidates_for(tech, p, weight_bits, cell_bits), target, p.circuit_goal)?;
        let cell = timed_cell(&with_choice(p, choice.multiplier, choice.mac_stages, choice.adder_stages, choice.skip_zeros), weight_bits, cell_bits);
        decisions.push(CircuitDecision { cell, cell_key: cell_key(&cell), weight_bits, share, multiplier: choice.multiplier, mac_stages: choice.mac_stages, adder_stages: choice.adder_stages, skip_zeros: choice.skip_zeros, area_um2: choice.area_um2, energy_pj: choice.energy_pj, fmax_ghz: choice.fmax_ghz });
        Some(with_choice(p, choice.multiplier, choice.mac_stages, choice.adder_stages, choice.skip_zeros))
    };
    // Dies that must be interchangeable all need the widest cell.
    let mixed = p.mixes_widths() && widest > p.weight_bits && p.die_mode == DieMode::Custom;
    let wide = if mixed { wide_share(model, p) } else { 1.0 };
    let Some(params) = choose(widest, wide) else {
        return Resolved { params: p.clone(), decisions: Vec::new(), narrow: None };
    };
    let narrow = if mixed { choose(p.weight_bits, 1.0 - wide).map(|q| (q, p.weight_bits, 1.0 - wide)) } else { None };
    Resolved { params, decisions, narrow }
}

/// Estimates area, speed and energy. A speed target decides the multipliers per die. On
/// an FPGA board, the board sets the clock and the external memory, and the report says
/// how much of the board the design takes.
pub fn estimate(model: &ModelGraph, p: &ChipParams) -> Result<Report, String> {
    let Some(board) = crate::fpga::target(p) else { return estimate_on_silicon(model, p) };
    let on_board = crate::fpga::on_board(p, board);
    let mut report = estimate_on_silicon(model, &on_board)?;
    crate::fpga::check(&mut report, &on_board, board);
    Ok(report)
}

fn estimate_on_silicon(model: &ModelGraph, p: &ChipParams) -> Result<Report, String> {
    if p.target_tok_s <= 0.0 {
        return estimate_design(model, p);
    }
    let mut q = p.clone();
    let mut report = estimate_design(model, &q)?;
    for _ in 0..8 {
        let rate = report.metric("tok_s_base").unwrap_or(p.target_tok_s).max(1e-9);
        let ratio = p.target_tok_s / rate;
        if (ratio - 1.0).abs() < 0.01 {
            break;
        }
        let mut next = q.clone();
        next.macs_per_die = ((q.macs_per_die as f64 * ratio).ceil() as u64).clamp(1, MAX_MACS_PER_DIE);
        let tried = estimate_design(model, &next)?;
        // More multipliers that give little more speed (links, vectors or memory set it)
        // are mostly silicon: they must buy at least a third of what they cost.
        let growth = next.macs_per_die as f64 / q.macs_per_die.max(1) as f64;
        let gain = tried.metric("tok_s_base").unwrap_or(0.0) / rate;
        if growth > 1.0 && gain - 1.0 < (growth - 1.0) / 3.0 {
            break;
        }
        (q, report) = (next, tried);
    }
    if report.metric("tok_s_base").unwrap_or(0.0) < p.target_tok_s * 0.97 {
        report.violations.push(Violation {
            severity: Severity::Warning,
            message: "The target speed cannot be reached with more multipliers alone.".into(),
            fix: "Raise the vector lanes, the clock or the memory bandwidth.".into(),
            field: Some("target_tok_s"), value: Some(serde_json::json!((report.metric("tok_s_base").unwrap_or(0.0) / 100.0).floor() * 100.0)),
        });
    }
    Ok(report)
}

/// The parameters the circuit is really generated from.
pub fn resolved_params(model: &ModelGraph, p: &ChipParams) -> Result<ChipParams, String> {
    estimate(model, p).map(|report| report.resolved)
}

/// The largest number of multipliers a die can be asked to hold.
const MAX_MACS_PER_DIE: u64 = 64_000_000;

fn estimate_design(model: &ModelGraph, p: &ChipParams) -> Result<Report, String> {
    let tech = node(&p.node).ok_or_else(|| format!("unknown technology node: {}", p.node))?;
    let mut violations = Vec::new();
    check_optimizations(p, &mut violations);

    let included = model.params_where(|t| tensor_included(t, p)) as f64;
    let budget = (p.max_params_g * 1e9).max(1.0);
    let store = storage(model, p, budget);
    let totals = stage_totals(model, p);
    let cell_bits_estimate = store.chip_bits / p.macs_per_die.max(1) as f64 / (p.dies.max(10) as f64);
    let resolved = resolve_circuit(tech, model, p, store.widest_weight_bits, cell_bits_estimate);
    let p = &resolved.params;
    let mut mult = weight_multiplier(tech, p, store.widest_weight_bits, cell_bits_estimate);
    let widest_cell = CellConfig { weight_bits: store.widest_weight_bits, ..p.cell_config(1) };
    let mut broadcast_bits = widest_cell.broadcast_bits() as f64;
    if let Some((narrow, bits, share)) = &resolved.narrow {
        // Dies and regions holding only narrow tensors get narrower cells.
        let small = weight_multiplier(tech, narrow, *bits, cell_bits_estimate);
        mult.area_um2 = mult.area_um2 * (1.0 - share) + small.area_um2 * share;
        mult.energy_pj = mult.energy_pj * (1.0 - share) + small.energy_pj * share;
        let narrow_cell = CellConfig { weight_bits: *bits, ..narrow.cell_config(1) };
        broadcast_bits = broadcast_bits * (1.0 - share) + narrow_cell.broadcast_bits() as f64 * share;
    }
    let context = p.context_tokens as f64;

    if included > budget {
        violations.push(Violation {
            severity: Severity::Error,
            message: format!(
                "The model does not fit: it has {:.2} G parameters and the chip takes {:.2} G.",
                included / 1e9,
                budget / 1e9
            ),
            fix: "Raise the maximum parameters.".into(),
            field: Some("max_params_g"), value: Some(serde_json::json!((included / 1e9 * 100.0).ceil() / 100.0)),
        });
    }
    let system = system_prompt_tokens(&p.system_prompt);
    if system > SYSTEM_PROMPT_ROOM {
        violations.push(Violation {
            severity: Severity::Error,
            message: format!("The system prompt takes about {system} tokens and the chip's description holds about {SYSTEM_PROMPT_ROOM}."),
            fix: "Shorten the system prompt.".into(),
            field: Some("system_prompt"), value: None,
        });
    } else if system as u64 >= p.context_tokens {
        violations.push(Violation {
            severity: Severity::Error,
            message: format!("The system prompt takes about {system} tokens and the context holds {}: no room is left for the question.", p.context_tokens),
            fix: "Raise the context or shorten the system prompt.".into(),
            field: Some("context_tokens"), value: None,
        });
    }
    if model.max_context > 0 && p.context_tokens > model.max_context {
        violations.push(Violation {
            severity: Severity::Warning,
            message: format!("The model declares {} tokens of native context; beyond that it may lose quality.", model.max_context),
            fix: "Reduce the context if quality drops.".into(),
            field: Some("context_tokens"), value: Some(serde_json::json!(model.max_context)),
        });
    }
    // Speech goes over the host port as words: a word a sample of the question, and two a
    // sample of the answer's sound, mantissa and exponent.
    let speech = if p.speech_out { 2.0 * 24_000.0 * 4.0 } else if p.speech_in { 16_000.0 * 4.0 } else { 0.0 };
    // The slow links: a serial port's byte takes ten bits, an I2C byte nine clocks.
    let uart_rate = if p.host_uart { p.uart_baud as f64 / 10.0 } else { 0.0 };
    let i2c_rate = if p.host_i2c { p.i2c_khz as f64 * 1e3 / 9.0 } else { 0.0 };
    if (p.host_uart || p.host_i2c) && !p.host_qspi && speech > uart_rate.max(i2c_rate) {
        let on_uart = uart_rate >= i2c_rate;
        violations.push(Violation {
            severity: Severity::Warning,
            message: if on_uart {
                format!("Speech needs {:.0} KB/s over the host port, and the serial port carries {:.0}: through it the chip would wait for the link.", speech / 1e3, uart_rate / 1e3)
            } else {
                format!("Speech needs {:.0} KB/s over the host port, and the I2C link carries {:.0}: through it the chip would wait for the link.", speech / 1e3, i2c_rate / 1e3)
            },
            fix: if on_uart { "Raise the serial port's rate, add the quad SPI link or use the byte port." } else { "Add the quad SPI link or a fast serial port, or use the byte port: I2C reaches 1 MHz at most." }.into(),
            field: Some(if on_uart { "uart_baud" } else { "host_qspi" }),
            value: Some(if on_uart { serde_json::json!((speech * 10.0).ceil() as u64) } else { serde_json::json!(true) }),
        });
    }
    if p.mtp_enabled && model.params_in(Block::Mtp) == 0 {
        violations.push(Violation {
            severity: Severity::Warning,
            message: "This model has no MTP head.".into(),
            fix: "Turn MTP off.".into(),
            field: Some("mtp_enabled"), value: Some(serde_json::json!(false)),
        });
    }

    let kv_compression = if p.has("kv_compression") { 0.5 } else { 1.0 };
    // A die meant for any model reserves state for the largest one it accepts.
    let (layer_room, width_room) = envelope_scale(model, p);
    let kv_bits = model.state.kv_values_per_token as f64 * layer_room * width_room * context * p.kv_bits as f64 * kv_compression;
    let state_bits = model.state.delta_values as f64 * layer_room * width_room * width_room * p.delta_state_bits as f64
        + model.state.conv_values as f64 * layer_room * width_room * p.activation_bits as f64;
    let depth = if p.mtp_enabled { p.mtp_depth.min(3) } else { 0 };
    let rollback_bits = state_bits * depth as f64;
    let inputs = AreaInputs {
        tech,
        p,
        model,
        store: &store,
        mult: &mult,
        kv_bits,
        state_bits,
        rollback_bits,
        broadcast_bits,
    };

    if p.weight_backend == WeightBackend::ExternalDdr && store.chip_bits / 8e9 > p.ddr_capacity_gb {
        violations.push(Violation {
            severity: Severity::Error,
            message: format!(
                "The weights take {:.1} GB and the external memory has {:.0} GB.",
                store.chip_bits / 8e9,
                p.ddr_capacity_gb
            ),
            fix: "Enlarge the external memory or reduce the weight bits.".into(),
            field: Some("ddr_capacity_gb"), value: Some(serde_json::json!((store.chip_bits / 8e9).ceil())),
        });
    }

    // On an FPGA board the board itself is the limit, which `fpga::check` applies.
    let die_limit = if crate::fpga::target(p).is_some() { f64::MAX } else { p.die_max_mm2.min(tech.die_max_mm2) };
    let mut dies = if p.dies > 0 { p.dies } else { 1 };
    let mut blocks = blocks_for(&inputs, dies);
    if p.dies == 0 {
        // What every die repeats (the CPU, its memories, the tokenizer's tables) does not
        // shrink with more dies: if the most dies allowed do not fit, none do.
        let fits_at_all = total(&blocks) <= die_limit || total(&blocks_for(&inputs, MAX_AUTO_DIES)) <= die_limit;
        while fits_at_all && total(&blocks) > die_limit && dies < MAX_AUTO_DIES {
            dies += 1;
            blocks = blocks_for(&inputs, dies);
        }
    }
    let die_area = total(&blocks);
    if die_area > die_limit {
        // Searched and nothing fits: more dies are no fix, a larger die or a node with
        // denser memory is.
        let repeated = p.dies == 0 && dies < MAX_AUTO_DIES;
        violations.push(if repeated {
            Violation {
                severity: Severity::Error,
                message: format!("Each die takes {die_area:.0} mm² and the limit is {die_limit:.0} mm²: what every die repeats does not fit, however many there are."),
                fix: "Choose a node with a larger die or denser memory, or reduce the context.".into(),
                field: None, value: None,
            }
        } else {
            Violation {
                severity: Severity::Error,
                message: format!("Each die takes {die_area:.0} mm² and the limit is {die_limit:.0} mm²."),
                fix: "Add dies, reduce multipliers or context, or turn on memory optimizations.".into(),
                field: Some("dies"), value: Some(serde_json::json!(0)),
            }
        });
    }
    let d = dies as f64;
    let n = p.macs_per_die as f64;
    let total_area = die_area * d;

    // Timing: each token visits every stage in order, so stage times add up.
    let cell = timed_cell(p, store.widest_weight_bits, cell_bits_estimate);
    // Static timing on the generated gates, already cut by its pipeline stages.
    let path = cell_path(cell).ok_or("the cell's circuit cannot be simulated")?;
    let logic_ns = path * tech.fa_delay_ns * mult.delay_factor;
    let fmax = match measured(p, &cell) {
        Some((_, ghz)) if ghz > 0.0 => ghz,
        _ => tech.fmax_ghz.min(1.0 / (logic_ns + tech.ff_overhead_ns)),
    }
    .min(sram_clock_ghz(tech, p));
    let freq = p.freq_ghz.min(fmax);
    if p.freq_ghz > fmax {
        violations.push(Violation {
            severity: Severity::Warning,
            message: format!("With {} multiplier stages the maximum is {fmax:.2} GHz; it is simulated at that clock.", p.mac_stages),
            fix: "Add stages or lower the clock.".into(),
            field: Some("freq_ghz"), value: Some(serde_json::json!((fmax * 100.0).floor() / 100.0)),
        });
    }
    let tree_levels = n.log2().ceil().max(1.0);
    let matvec_latency = (p.mac_stages + p.adder_stages) as f64 + 2.0 * tree_levels * p.noc_stages.max(1) as f64;
    let group_overhead = if p.uses_groups() { 1.0 + 1.0 / p.group_size as f64 } else { 1.0 };
    let weight_cycles = totals.weights / n * group_overhead * mult.cycle_factor;
    let lanes = p.vector_lanes_per_die.max(1) as f64;
    let vector_latency = 6.0;
    let vector_cycles = totals.vector_ops / lanes;
    let latency_cycles = totals.matvec_stages * matvec_latency + totals.vector_stages * vector_latency;
    let link = effective_link(p, tech);
    let plan = link_plan(link, dies, die_area);
    if p.link == LinkKind::Ucie && dies > 1 && total_area > PACKAGE_MAX_MM2 {
        violations.push(Violation {
            severity: Severity::Warning,
            message: format!("{total_area:.0} mm² of silicon do not fit in a {PACKAGE_MAX_MM2:.0} mm² package."),
            fix: "Choose the automatic link, which spreads the dies over several packages joined by SerDes.".into(),
            field: Some("link"), value: Some(serde_json::json!("auto")),
        });
    }
    // Chips that share each layer, and stages in a chain: by layers each chip is a stage
    // of its own, by tensor all of them are one group.
    let group = p.tensor_chips(dies);
    let stages = dies.div_ceil(group).max(1);
    let g = group as f64;
    // A group splits every matrix and every head among its chips: each does its share
    // of the products and of the attention and delta rule.
    let (weight_cycles, vector_cycles) = (weight_cycles / g, vector_cycles / g);
    // Its chips add their partial results twice a layer, round a ring: 2·(g − 1) steps,
    // each moving a g-th of the hidden vector and paying a hop.
    let pins = link == LinkKind::Pins;
    let hop_cycles = if pins { PIN_HOP_NS } else { UCIE_HOP_NS } * freq;
    // Cycles to move this many activations: `link_words` a cycle, or what the pins carry.
    let moving = |activations: f64| if pins { activations * p.activation_bits as f64 / PIN_LINK_BITS_PER_NS * freq } else { activations / p.link_words.max(1) as f64 };
    let share = moving(model.hidden_size as f64 / g);
    let tensor_cycles = if group > 1 { model.num_layers as f64 * 2.0 * 2.0 * (g - 1.0) * (hop_cycles + share) } else { 0.0 };
    // Each stage passes on the hidden vector, `link_words` activations a cycle, after the
    // hops' own delay.
    let transfer = moving(model.hidden_size as f64);
    let chain_share = if dies > 1 { (stages - 1) as f64 / (dies - 1) as f64 } else { 0.0 };
    let link_cycles = if stages > 1 { plan.delay_ns() * freq * chain_share + (stages - 1) as f64 * transfer } else { 0.0 } + tensor_cycles;
    let total_cycles = weight_cycles + vector_cycles + latency_cycles + link_cycles;
    if group > 1 && plan.packages > 1 && group > dies.div_ceil(plan.packages) {
        violations.push(Violation {
            severity: Severity::Warning,
            message: format!("The groups of {group} chips that share each layer do not fit in a package: their sums would cross the board, much slower."),
            fix: "Use smaller groups (mixed split) or smaller dies so each group fits in a package.".into(),
            field: Some("tensor_group"), value: Some(serde_json::json!(dies.div_ceil(plan.packages).max(1))),
        });
    }
    let compute_time = total_cycles / (freq * 1e9);

    let read_bytes = totals.weights * store.bits_per_read_weight / 8.0;
    let kv_factor = if p.has("sparse_attention") { 0.25 } else { 1.0 };
    let kv_read_bytes = kv_bits / 8.0 * kv_factor;
    let weight_bandwidth = match p.weight_backend {
        WeightBackend::Hbm4 => Some(p.hbm_stacks as f64 * HBM4_STACK_BYTES_PER_S),
        WeightBackend::StackedDram => Some(p.stacked_dram_tbps * 1e12),
        WeightBackend::ExternalDdr => Some(p.ddr_gbps * 1e9),
        _ => None,
    };
    let weight_time = weight_bandwidth.map_or(0.0, |b| read_bytes / b);
    let kv_time = match p.kv_backend {
        KvBackend::Hbm4 => kv_read_bytes / (p.hbm_stacks as f64 * HBM4_STACK_BYTES_PER_S),
        KvBackend::ExternalDdr => (kv_read_bytes + 2.0 * state_bits / 8.0) / (p.ddr_gbps * 1e9),
        KvBackend::Sram => 0.0,
    };
    // Weights and state share the same external channel when both live there.
    let shared_memory = p.weight_backend == WeightBackend::ExternalDdr && p.kv_backend == KvBackend::ExternalDdr;
    let memory_time = if shared_memory { weight_time + kv_time } else { weight_time.max(kv_time) };
    if p.die_mode == DieMode::Identical {
        check_envelope(model, p, &mut violations);
    }
    let sampling = sampling_cycles(p, model);
    let token_time = (compute_time + sampling / (freq * 1e9)).max(memory_time);
    let stream_rate = 1.0 / token_time;
    // Reading a prompt, every stage of the chain works on a token of its own at once.
    let prefill_rate = (stages as f64 / compute_time).min(1.0 / memory_time.max(1e-12));

    // Speculative rounds fill the idle dies: drafts are checked in one pipelined pass.
    let (effective_rate, tokens_per_round) = if depth > 0 {
        let head_cycles = totals.mtp_weights / n * group_overhead * mult.cycle_factor
            + totals.mtp_vector_ops / lanes
            + totals.mtp_matvec_stages * matvec_latency
            + totals.mtp_vector_stages * vector_latency;
        let head_time = head_cycles / (freq * 1e9);
        let accepted: f64 = MTP_ACCEPTANCE.iter().take(depth as usize).sum();
        let tokens = 1.0 + accepted;
        let round = token_time + depth as f64 * (head_time + token_time / d);
        (tokens / round, tokens)
    } else {
        (stream_rate, 1.0)
    };

    // Energy per token.
    let e_mac = totals.weights * mult.energy_pj;
    let read_bits = read_bytes * 8.0;
    let e_read = read_bits
        * match p.weight_backend {
            WeightBackend::Sram => {
                let low_voltage = if p.has("low_voltage_sram") { 0.7 } else { 1.0 };
                tech.e_sram_fj_bit * low_voltage / 1e3
            }
            WeightBackend::Rom => tech.e_sram_fj_bit * 0.3 / 1e3,
            WeightBackend::Hbm4 => HBM4_PJ_PER_BIT,
            WeightBackend::StackedDram => STACKED_DRAM_PJ_PER_BIT,
            WeightBackend::ExternalDdr => DDR_PJ_PER_BIT,
        };
    let e_vector = totals.vector_ops * ((p.vector_bits * p.vector_bits + 2 * p.vector_bits) as f64) * tech.e_fa_pj;
    let kv_bit_energy = match p.kv_backend {
        KvBackend::Hbm4 => HBM4_PJ_PER_BIT,
        KvBackend::ExternalDdr => DDR_PJ_PER_BIT,
        KvBackend::Sram => tech.e_sram_fj_bit / 1e3,
    };
    let e_kv = kv_read_bytes * 8.0 * kv_bit_energy;
    let e_delta = 2.0 * state_bits * tech.e_sram_fj_bit / 1e3;
    let e_state = e_kv + e_delta;
    let hop_mm = die_area.sqrt() * 0.02;
    let e_noc = totals.weights * broadcast_bits * tech.e_wire_pj_bit_mm * hop_mm;
    let e_scale = if p.uses_groups() {
        let width = p.effective_accumulator() as f64;
        let bits = if p.scale_is_multiplied() { p.scale_bits as f64 * width } else { width * width.log2().ceil() * 0.5 };
        totals.weights / p.group_size as f64 * bits * tech.e_fa_pj
    } else {
        0.0
    };
    let energy_token_mj = (e_mac + e_read + e_vector + e_state + e_noc + e_scale) * 1e-9;

    let sram_on_chip_bits = match p.weight_backend {
        WeightBackend::Sram => store.chip_bits * sram_margin(p),
        _ => 0.0,
    } + if p.kv_backend == KvBackend::Sram { kv_bits } else { 0.0 }
        + if p.kv_backend == KvBackend::ExternalDdr { 0.0 } else { state_bits + rollback_bits };
    let sram_leak_scale = if p.has("low_voltage_sram") { 0.5 } else { 1.0 };
    let leak_sram = sram_on_chip_bits * tech.sram_leak_pw_bit * 1e-12 * sram_leak_scale;
    let logic_area = (die_area - blocks.iter().filter(|b| b.id == "cell_weights").map(|b| b.per_die_mm2).sum::<f64>()) * d;
    let gated = if p.has("idle_die_power_off") { (1.0 + 0.1 * (d - 1.0)) / d } else { 1.0 };
    let leak_logic = logic_area * tech.logic_leak_w_mm2 * gated;
    let leakage_w = leak_sram + leak_logic;
    let dynamic_w = energy_token_mj * 1e-3 * stream_rate;
    let power_w = dynamic_w + leakage_w;

    // Weights in ROM are part of the silicon; only what lives elsewhere still has to arrive.
    let image_bytes = if p.weight_backend == WeightBackend::Rom { store.external_bits / 8.0 } else { (store.model_bits + store.external_bits) / 8.0 };
    let load_seconds = image_bytes / p.load_interface.bytes_per_second();

    let cell_bytes = store.chip_bits / (d * n) / 8.0;
    let weight_share = weight_cycles / total_cycles;
    let vector_share = vector_cycles / total_cycles;
    let noc_bytes = totals.matvec_stages * n * (totals.weights / totals.matvec_stages.max(1.0) / n).sqrt().max(1.0)
        * p.activation_bits as f64 / 8.0;
    let link_bytes = model.hidden_size as f64 * p.activation_bits as f64 / 8.0 * d;
    let density = tech.sram_density(store.chip_bits / (d * n) / 1e3);
    for b in &mut blocks {
        let (activity, energy_pj, bytes, why) = match b.id {
            "cell_weights" => (weight_share, e_read, read_bytes,
                format!("{:.1} KB per cell with {} cells per die, at about {density:.0} Mbit/mm².", cell_bytes / 1e3, p.macs_per_die)),
            "cell_macs" => (weight_share, e_mac, 0.0,
                format!("{} multipliers of {} × {} bits for {}-bit weights in {}, {:.0} µm² each.", p.macs_per_die, cell.significand_bits(), p.activation_bits, store.widest_weight_bits, coding_name(p.weight_coding), mult.area_um2)),
            "weight_tables" => (weight_share, 0.0, 0.0,
                format!("{:.1} Kbit of table per cell.", p.cell_table_bits() / 1e3)),
            "scale_units" => (weight_share, e_scale, 0.0,
                format!("One unit per cell, used once every {} weights.", p.group_size)),
            "activation_noc" => (weight_share, e_noc, noc_bytes,
                format!("Tree of {tree_levels:.0} levels over {} cells.", p.macs_per_die)),
            "vector_units" => (vector_share, e_vector, 0.0,
                format!("{} lanes of {} bits.", p.vector_lanes_per_die, p.vector_bits)),
            "function_units" => (vector_share, 0.0, 0.0,
                format!("{} units with 64 Kbit tables.", p.function_units_per_die)),
            "activation_buffers" => (1.0, 0.0, 0.0, "Eight vectors of the hidden size and two of the intermediate width.".into()),
            "kv_sram" => (vector_share, e_kv, kv_read_bytes,
                format!("{:.2} GB for {} tokens, spread over {dies} dies.", kv_bits / 8e9, p.context_tokens)),
            "delta_state" => (vector_share, e_delta, 2.0 * state_bits / 8.0,
                format!("{:.0} MB at {} bits, spread over {dies} dies.", state_bits / 8e6, p.delta_state_bits)),
            "mtp_rollback" => (0.0, 0.0, 0.0, format!("{depth} copies of the recurrent state.")),
            "control" => (1.0, 0.0, 0.0, "Estimated fixed area per die.".into()),
            "tokenizer_tables" => (0.0, 0.0, 0.0, format!("{:.0} Mbit for a vocabulary of {} tokens.", model.vocab_size as f64 * TOKENIZER_BITS_PER_TOKEN / 1e6, model.vocab_size)),
            "cpu_memory" => (0.0, 0.0, 0.0, format!("For prompts of up to {} tokens.", p.context_tokens)),
            "sampler" => (0.0, 0.0, 0.0, format!("{} filter lanes and {} candidates.", p.sampler_lanes, p.sampler_entries)),
            "links" => (link_cycles / total_cycles, 0.0, link_bytes, if pins { format!("{} links over I/O pins, one per package.", plan.pin_hops) } else { format!("{} UCIe and {} SerDes links, in {} packages.", plan.ucie_hops, plan.serdes_hops, plan.packages) }),
            _ => (0.0, 0.0, 0.0, "Estimated fixed area.".into()),
        };
        b.activity = activity.clamp(0.0, 1.0);
        b.energy_mj = energy_pj * 1e-9;
        b.bytes_token = bytes;
        b.why = why;
    }
    // Listening, speaking and drawing, on dies of their own.
    let voice = crate::voice::counted(p.speech_in, p.speech_out, p.voice_plan.as_ref());
    let drawing = crate::drawing::counted(p.draw_images);
    let area_of = |dies: &[crate::side::CountedDie]| dies.iter().map(|v| v.mm2() * v.die.count as f64).sum::<f64>();
    let dies_of = |dies: &[crate::side::CountedDie]| dies.iter().map(|v| v.die.count).sum::<u32>();
    let leak_of = |dies: &[crate::side::CountedDie]| dies.iter().map(crate::side::leakage_w).sum::<f64>();
    let (voice_area, voice_dies, voice_leak) = (area_of(&voice), dies_of(&voice), leak_of(&voice));
    let (draw_area, draw_dies, draw_leak) = (area_of(&drawing), dies_of(&drawing), leak_of(&drawing));
    let side: Vec<_> = voice.iter().chain(&drawing).cloned().collect();
    let floorplan = build_floorplan(model, p, &blocks, dies, die_area, &side);

    let mut metrics = Vec::new();
    let mut m = |id, section, label, value, unit, confidence, why: String| {
        metrics.push(Metric { id, section, label, value, unit, confidence, why });
    };
    use Confidence::*;

    m("model_params_g", "Model", "Parameters of the loaded model", included / 1e9, "G", Derived,
        "Sum of the config.json tensors with the active options.".into());
    m("model_weights_gb", "Model", "Model weights in memory", store.model_bits / 8e9, "GB", Derived,
        "Bits per weight, scales and biases per group, and storage optimizations.".into());
    m("chip_capacity_gb", "Model", "Chip weight capacity", store.chip_bits / 8e9, "GB", Derived,
        "The chip is sized for the maximum parameters, not just for this model.".into());
    m("load_seconds", "Model", "Image load time", load_seconds, "s", Derived,
        if p.weight_backend == WeightBackend::Rom { "The weights come burnt into the chip and are not loaded.".into() } else { "Image size divided by the load interface.".into() });

    m("dies", "Silicon", "Dies", d, "", Assumed, "The fewest that meet the maximum area per die.".into());
    m("packages", "Silicon", "Packages", plan.packages as f64, "", Assumed, format!("Up to {PACKAGE_MAX_MM2:.0} mm² of silicon in each."));
    m("die_area_mm2", "Silicon", "Area per die", die_area, "mm²", Assumed, "Sum of the die's blocks.".into());
    if side.is_empty() {
        m("total_area_mm2", "Silicon", "Total area", total_area, "mm²", Assumed, "Area per die times the number of dies.".into());
    } else {
        let why = match (voice.is_empty(), drawing.is_empty()) {
            (false, true) => format!("{total_area:.0} mm² of text (the language model) and {voice_area:.0} mm² of listening and speaking."),
            (true, false) => format!("{total_area:.0} mm² of text (the language model) and {draw_area:.0} mm² of drawing."),
            _ => format!("{total_area:.0} mm² of text (the language model), {voice_area:.0} mm² of listening and speaking and {draw_area:.0} mm² of drawing."),
        };
        m("total_area_mm2", "Silicon", "Total area", total_area + voice_area + draw_area, "mm²", Assumed, why);
        m("text_area_mm2", "Silicon", "Text (language model)", total_area, "mm²", Assumed, "Area per die times the number of dies.".into());
    }
    if !voice.is_empty() {
        let reference = voice.iter().any(|v| v.reference);
        let parts = match (p.speech_in, p.speech_out) {
            (true, true) => "Listening and speaking",
            (true, false) => "Listening",
            _ => "Speaking",
        };
        m("voice_area_mm2", "Silicon", parts, voice_area, "mm²", Assumed,
            if reference { format!("{voice_dies} dies of reference, from plans measured with Moonshine-tiny, OuteTTS and DAC in N6: plan them with your models in the Listen or Speak view.") }
            else { format!("{voice_dies} dies planned in N6 with your models, in the Listen or Speak view.") });
        m("voice_leakage_w", "Energy", "Leakage of listening and speaking", voice_leak, "W", Assumed,
            format!("{voice_dies} dies while they are on; not in the power while generating text."));
    }
    if !drawing.is_empty() {
        m("draw_area_mm2", "Silicon", "Image drawing", draw_area, "mm²", Assumed,
            format!("{draw_dies} die of reference, measured with Show-o's transformer in N6; its embedding table, {:.0} MB, stays in external memory, and MAGVIT-v2 runs on the host.", crate::drawing::OUTSIDE_TABLE_BYTES / 1e6));
        m("draw_leakage_w", "Energy", "Leakage of drawing", draw_leak, "W", Assumed,
            format!("{draw_dies} die while it is on; not in the power while generating text."));
    }
    m("macs_total", "Silicon", "Weight multipliers in total", n * d, "", Derived,
        "With a single user only one die's work at a time.".into());
    m("cell_sram_kb", "Silicon", "Weight memory per cell", cell_bytes / 1e3, "KB", Derived,
        "Total capacity spread over all the cells.".into());

    m("tok_s", "Speed", "Generation with one user", effective_rate, "tok/s", Assumed,
        if depth > 0 { format!("Includes MTP: {tokens_per_round:.2} tokens per round with the acceptance rates MTPLX measured.") }
        else { "A token goes through every stage before the next one starts.".into() });
    m("sampling_cycles", "Speed", "Sampling per token", sampling, "cycles", Derived,
        "Filters the logits as they leave lm_head; only what does not overlap the computation counts.".into());
    m("tok_s_base", "Speed", "Without speculation", stream_rate, "tok/s", Assumed,
        "Inverse of the time of one token.".into());
    m("prefill_tok_s", "Speed", "Prompt reading", prefill_rate, "tok/s", Assumed,
        "The tokens are already known, so every die works at once.".into());
    if system > 0 {
        m("system_prompt_tokens", "Model", "System prompt", system as f64, "tokens", Assumed,
            if p.weight_backend == WeightBackend::Rom { "About four characters a token, with its framing; the chip carries it in its description, burnt into ROM with the weights: changing it takes a new chip.".into() }
            else { "About four characters a token, with its framing; the chip carries it in its description, in the image loaded at power-up: changing it takes a new image.".into() });
        m("system_prompt_ms", "Speed", "System prompt at the start of a conversation", system as f64 / prefill_rate.max(1e-9) * 1e3, "ms", Assumed,
            "The chip reads it after power-up and after each clear, at the prompt reading speed, while it waits for the first question; the turns after go on from its cache. It also takes that much of the context.".into());
    }
    // The clear pin zeros the rows of the cache the conversation used, an element every
    // three cycles on each die at once, then reads the system prompt again.
    let clear_ms = model.state.kv_values_per_token as f64 * context / d * CLEAR_CYCLES_PER_ELEMENT / (freq * 1e9) * 1e3 + system as f64 / prefill_rate.max(1e-9) * 1e3;
    m("clear_ms", "Speed", "Clearing a full conversation", clear_ms, "ms", Assumed,
        "The clear pin zeros the rows of the cache the conversation used, an element every three cycles on each die at once, and reads the system prompt again: here after a conversation that filled the context, a shorter one takes less.".into());
    if let (true, Some(vision)) = (p.include_vision, model.vision) {
        // The encoder runs on one die's cells, before the prompt's text.
        let macs = vision.macs_per_image(512, 512) as f64;
        m("image_ms", "Speed", "512×512 image", macs / (p.macs_per_die.max(1) as f64 * freq * 1e9) * 1e3, "ms", Assumed,
            format!("{:.1} G encoder multiplications per image, on one die's multipliers.", macs / 1e9));
    }
    // The host port's serial links: a serial port carries a byte in ten bits at its baud
    // rate; a quad SPI target four bits an edge, its clock up to an eighth of the chip's.
    if p.host_uart || p.host_qspi || p.host_i2c {
        let uart = if p.host_uart { p.uart_baud as f64 / 10.0 } else { 0.0 };
        let qspi = if p.host_qspi { freq * 1e9 / 16.0 } else { 0.0 };
        let i2c = if p.host_i2c { p.i2c_khz as f64 * 1e3 / 9.0 } else { 0.0 };
        m("host_link_kb_s", "Bandwidth", "Fastest serial link to the host", uart.max(qspi).max(i2c) / 1e3, "KB/s", Derived,
            "A serial port moves a byte in ten bits at its baud rate; a quad SPI target four bits each edge of its clock, which may be up to an eighth of the chip's; an I2C target a byte in nine clocks. The byte port moves a byte a cycle.".into());
    }
    m("freq_ghz", "Speed", "Effective clock", freq, "GHz", Assumed,
        format!("Limited to {fmax:.2} GHz by the multiplier stages."));
    m("cycles_token", "Speed", "Cycles per token", total_cycles, "", Assumed,
        format!("Weights {weight_cycles:.0}, vectors {vector_cycles:.0}, latency {latency_cycles:.0}, links {link_cycles:.0}."));

    m("weight_bytes_token", "Bandwidth", "Weights read per token", read_bytes / 1e9, "GB", Derived,
        "Each weight of the matrices is used once per token.".into());
    m("weight_bandwidth", "Bandwidth", "Weight bandwidth needed", read_bytes * stream_rate / 1e12, "TB/s", Derived,
        "Weights per token times the speed.".into());
    m("link_bandwidth", "Bandwidth", "Die-to-die traffic", model.hidden_size as f64 * p.activation_bits as f64 / 8.0 * stream_rate / 1e6, "MB/s", Derived,
        "Only the activation vector travels between layers.".into());

    m("kv_gb", "State", "KV cache", kv_bits / 8e9, "GB", Derived,
        "Values per context token times bits times context tokens.".into());
    m("delta_state_mb", "State", "DeltaNet and convolution state", state_bits / 8e6, "MB", Derived,
        "Recurrent matrices of the linear layers and the convolutions' history.".into());
    m("kv_kib_token", "State", "KV per context token", model.state.kv_values_per_token as f64 * p.kv_bits as f64 / 8.0 / 1024.0, "KiB", Derived,
        "Grows linearly with the context.".into());

    m("energy_token_mj", "Energy", "Energy per token", energy_token_mj, "mJ", Assumed,
        "Multiplying, reading weights, vector units, state and network.".into());
    m("power_w", "Energy", "Power while generating", power_w, "W", Assumed,
        format!("Dynamic {dynamic_w:.0} W and leakage {leakage_w:.0} W."));

    Ok(Report { model: model.name.clone(), dies, die_area_mm2: die_area, total_area_mm2: total_area, blocks, metrics, violations, floorplan, decisions: resolved.decisions.clone(), macs_per_die: p.macs_per_die, resolved: p.clone() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::ChipSplit;
    use std::time::Instant;

    const QWEN: &str = include_str!("../../../models/qwen3.8-27b.json");

    fn qwen() -> ModelGraph {
        ModelGraph::from_config_json("qwen", QWEN).unwrap()
    }

    #[test]
    fn sharing_each_layer_among_the_chips_makes_one_user_faster() {
        let model = qwen();
        let speed = |chip_split, tensor_group| {
            let p = ChipParams { dies: 8, link: LinkKind::Ucie, link_words: 128, chip_split, tensor_group, ..Default::default() };
            let report = estimate(&model, &p).unwrap();
            (report.metric("tok_s_base").unwrap(), report.metric("prefill_tok_s").unwrap())
        };
        let (layers, layers_prompt) = speed(ChipSplit::Layers, 1);
        let (mixed, _) = speed(ChipSplit::Mixed, 4);
        let (tensor, tensor_prompt) = speed(ChipSplit::Tensor, 1);
        assert!(layers < mixed && mixed < tensor, "{layers} {mixed} {tensor}");
        assert!(tensor > 3.0 * layers, "{layers} {tensor}");
        // A chain reads a prompt with every stage busy; a single group has one stage.
        assert!(layers_prompt / layers > tensor_prompt / tensor);
        assert_eq!(speed(ChipSplit::Mixed, 1).0, layers);
    }

    #[test]
    fn the_generator_adapts_the_circuit_to_each_set_of_parameters() {
        let model = qwen();
        let cell = |p: &ChipParams| estimate(&model, p).unwrap().decisions;
        let slow = cell(&ChipParams { freq_ghz: 0.5, use_model_mix: false, weight_bits: 4, ..Default::default() });
        let fast = cell(&ChipParams { freq_ghz: 2.5, use_model_mix: false, weight_bits: 16, ..Default::default() });
        let (a, b) = (slow[0].clone(), fast[0].clone());
        assert!(a.multiplier != b.multiplier || a.mac_stages != b.mac_stages || a.adder_stages != b.adder_stages, "{a:?} {b:?}");
        assert!(fast[0].fmax_ghz >= 2.0, "{:?}", fast[0]);

        // Each width of a mixed checkpoint gets its own cell, and never a worse one.
        let mixed = cell(&ChipParams::default());
        assert_eq!(mixed.len(), 2);
        assert!(mixed[0].weight_bits > mixed[1].weight_bits);
        assert!(mixed[1].area_um2 < mixed[0].area_um2);
        assert!((mixed[0].share + mixed[1].share - 1.0).abs() < 1e-9);
    }

    #[test]
    fn the_automatic_circuit_is_at_least_as_good_as_any_fixed_choice() {
        let model = qwen();
        let cost = |p: &ChipParams| {
            let report = estimate(&model, p).unwrap();
            let mac = report.blocks.iter().find(|b| b.id == "cell_macs").unwrap().per_die_mm2;
            (mac, report.metric("freq_ghz").unwrap())
        };
        let automatic = ChipParams { circuit_goal: CircuitGoal::Area, use_model_mix: false, weight_bits: 8, ..Default::default() };
        let (best, frequency) = cost(&automatic);
        for multiplier_kind in [MultiplierKind::Array, MultiplierKind::Wallace, MultiplierKind::Booth] {
            for mac_stages in 1..=3 {
                let (area, reached) = cost(&ChipParams { auto_circuit: false, multiplier_kind, mac_stages, adder_stages: 1, ..automatic.clone() });
                assert!(best <= area * 1.0001 || reached < frequency, "{multiplier_kind:?} × {mac_stages}: {area} against {best}");
            }
        }
    }

    #[test]
    fn a_speed_target_sizes_the_multipliers_for_the_model() {
        let model = qwen();
        let small = estimate(&model, &ChipParams { target_tok_s: 2000.0, ..Default::default() }).unwrap();
        let fast = estimate(&model, &ChipParams { target_tok_s: 4000.0, ..Default::default() }).unwrap();
        for (report, target) in [(&small, 2000.0), (&fast, 4000.0)] {
            assert!((report.metric("tok_s_base").unwrap() / target - 1.0).abs() < 0.02);
        }
        assert!(fast.macs_per_die > small.macs_per_die * 3 / 2);
    }

    #[test]
    fn identical_dies_cost_more_than_custom_ones_and_check_their_limits() {
        let model = qwen();
        let custom = estimate(&model, &ChipParams::default()).unwrap();
        let repeated = ChipParams { die_mode: DieMode::Identical, ..Default::default() };
        let identical = estimate(&model, &repeated).unwrap();
        assert_eq!(identical.decisions.len(), 1, "every cell the same");
        assert!(identical.total_area_mm2 > custom.total_area_mm2);
        let errors = |p: &ChipParams| estimate(&model, p).unwrap().violations.iter().filter(|v| v.severity == Severity::Error).count();
        assert_eq!(errors(&repeated), 0);
        assert_eq!(errors(&ChipParams { max_layers: 32, ..repeated.clone() }), 1);
        assert_eq!(errors(&ChipParams { weight_backend: WeightBackend::Rom, ..repeated }), 1);
    }

    #[test]
    fn real_mixed_checkpoint_size_is_reproduced() {
        // Sum of the text tensors in the local MTPLX Speed checkpoint: 19.523 GB.
        let report = estimate(&qwen(), &ChipParams::default()).unwrap();
        let gb = report.metric("model_weights_gb").unwrap();
        assert!((gb / 19.523 - 1.0).abs() < 0.015, "{gb}");
    }

    #[test]
    fn state_sizes_match_the_earlier_analysis() {
        let report = estimate(&qwen(), &ChipParams::default()).unwrap();
        assert!((report.metric("kv_kib_token").unwrap() - 64.0).abs() < 1e-9);
        let state = report.metric("delta_state_mb").unwrap();
        assert!(state > 151.0 && state < 156.0, "{state}");
    }

    #[test]
    fn default_design_needs_several_dies_and_is_fast() {
        let report = estimate(&qwen(), &ChipParams::default()).unwrap();
        assert!((4..=14).contains(&report.dies), "{} dies", report.dies);
        assert!(report.violations.iter().all(|v| v.severity != Severity::Error));
        let rate = report.metric("tok_s").unwrap();
        assert!(rate > 1_000.0 && rate < 8_000.0, "{rate}");
    }

    #[test]
    fn estimator_tracks_the_published_hc1_within_twenty_percent() {
        // Taalas HC1: Llama 3.1 8B in ROM, 815 mm², 14.4-17 k tok/s measured, 200-250 W.
        let llama = ModelGraph::from_config_json("llama", include_str!("../../../models/llama-3.1-8b.json")).unwrap();
        let p = ChipParams {
            max_params_g: 8.1,
            weight_backend: WeightBackend::Rom,
            use_model_mix: false,
            group_size: 0,
            weight_bits: 4,
            context_tokens: 1024,
            vector_lanes_per_die: 65_536,
            ..Default::default()
        };
        let r = estimate(&llama, &p).unwrap();
        let rate = r.metric("tok_s").unwrap();
        let power = r.metric("power_w").unwrap();
        assert_eq!(r.dies, 1);
        assert!((r.die_area_mm2 / 815.0 - 1.0).abs() < 0.2, "area {}", r.die_area_mm2);
        assert!((14_400.0 * 0.8..17_000.0 * 1.2).contains(&rate), "velocidad {rate}");
        assert!((200.0 * 0.8..250.0 * 1.2).contains(&power), "potencia {power}");
    }

    #[test]
    fn a_die_that_fits_on_no_count_is_said_without_searching_hundreds() {
        // At 180 nm the CPU's memories alone pass the die limit, and every die repeats them.
        let stories = ModelGraph::from_config_json("s", include_str!("../../../models/stories260k.json")).unwrap();
        let p = ChipParams { node: "gf180".into(), max_params_g: 0.00028, context_tokens: 64, use_model_mix: false, group_size: 0, weight_bits: 8, ..Default::default() };
        let r = estimate(&stories, &p).unwrap();
        assert_eq!(r.dies, 1);
        let error = r.violations.iter().find(|v| v.severity == Severity::Error && v.message.contains("however many")).expect("it does not fit");
        assert_eq!(error.field, None);
    }

    #[test]
    fn the_cpu_memory_is_the_data_memory_the_soc_builds() {
        // A power of two words of data memory: the firmware's own words, the tables, the text
        // and the tokenizer's working memory, rounded up.
        let stories = ModelGraph::from_config_json("s", include_str!("../../../models/stories260k.json")).unwrap();
        let p = ChipParams { node: "gf180".into(), max_params_g: 0.00028, context_tokens: 64, ..Default::default() };
        let r = estimate(&stories, &p).unwrap();
        let tech = node("gf180").unwrap();
        let area = |id: &str| r.blocks.iter().find(|b| b.id == id).unwrap().per_die_mm2;
        let (text, arena) = tokenizer_rt::memory_for_context(64);
        let tables = (stories.vocab_size as f64 * TOKENIZER_BITS_PER_TOKEN / 32.0).ceil();
        let words = (netlist::soc::TOKENIZER_WORD as f64 + tables + (text as f64 / 4.0).ceil() + arena as f64).log2().ceil().exp2();
        let bits = 8.0 * FIRMWARE_PROGRAM_BYTES as f64 + 32.0 * (words - tables);
        assert!(words >= 2.0 * netlist::soc::TOKENIZER_WORD as f64);
        assert!((area("cpu_memory") - bits / 1e6 / tech.sram_density(1024.0)).abs() < 1e-9, "{}", area("cpu_memory"));
    }

    #[test]
    fn fixed_rom_needs_less_silicon_than_sram() {
        let sram = estimate(&qwen(), &ChipParams::default()).unwrap();
        let rom = estimate(&qwen(), &ChipParams { weight_backend: WeightBackend::Rom, ..Default::default() }).unwrap();
        assert!(rom.total_area_mm2 < sram.total_area_mm2);
        let metric = |report: &Report, id: &str| report.metrics.iter().find(|m| m.id == id).unwrap().value;
        assert!(metric(&rom, "load_seconds") < metric(&sram, "load_seconds") / 100.0, "burnt-in weights are not loaded");
    }

    #[test]
    fn longer_context_grows_kv_and_slows_generation() {
        let short = estimate(&qwen(), &ChipParams::default()).unwrap();
        let long = estimate(&qwen(), &ChipParams { context_tokens: 262_144, ..Default::default() }).unwrap();
        assert!(long.metric("kv_gb").unwrap() > 30.0 * short.metric("kv_gb").unwrap());
        assert!(long.metric("tok_s").unwrap() < short.metric("tok_s").unwrap());
    }

    #[test]
    fn a_million_token_context_is_sized_and_flagged() {
        let sram = estimate(&qwen(), &ChipParams { context_tokens: 1_048_576, ..Default::default() }).unwrap();
        assert!((sram.metric("kv_gb").unwrap() - 68.7).abs() < 0.2);
        assert!(sram.violations.iter().any(|v| v.severity == Severity::Warning && v.message.contains("262144")));
        let base = estimate(&qwen(), &ChipParams::default()).unwrap();
        assert!(sram.dies > base.dies, "a cache in SRAM must cost more silicon");

        let hbm = estimate(&qwen(), &ChipParams { context_tokens: 1_048_576, kv_backend: KvBackend::Hbm4, ..Default::default() }).unwrap();
        assert!(hbm.total_area_mm2 < sram.total_area_mm2);

        let narrow = estimate(&qwen(), &ChipParams { context_tokens: 1_048_576, kv_backend: KvBackend::Hbm4, hbm_stacks: 2, ..Default::default() }).unwrap();
        assert!(narrow.metric("tok_s").unwrap() < hbm.metric("tok_s").unwrap(), "with few stacks the bandwidth must limit");
    }

    #[test]
    fn hbm_is_limited_by_memory_bandwidth() {
        let p = ChipParams { weight_backend: WeightBackend::Hbm4, ..Default::default() };
        let report = estimate(&qwen(), &p).unwrap();
        let rate = report.metric("tok_s").unwrap();
        assert!(rate > 500.0 && rate < 1_500.0, "{rate}");
    }

    #[test]
    fn mtp_speeds_up_generation_and_costs_area() {
        let base = estimate(&qwen(), &ChipParams::default()).unwrap();
        let mtp = estimate(&qwen(), &ChipParams { mtp_enabled: true, ..Default::default() }).unwrap();
        assert!(mtp.metric("tok_s").unwrap() > base.metric("tok_s").unwrap());
        assert!(mtp.blocks.iter().any(|b| b.id == "mtp_rollback"));
    }

    #[test]
    fn every_optimization_changes_the_design() {
        for option in catalog() {
            // Hardwired weights are the only place this optimization applies.
            let start = ChipParams { weight_backend: if option.id == "csd_weights" { WeightBackend::Rom } else { WeightBackend::Sram }, ..Default::default() };
            let base_report = estimate(&qwen(), &start).unwrap();
            let base = serde_json::to_string(&base_report.metrics).unwrap();
            let mut p = start.clone();
            p.optimizations.insert(option.id.to_string());
            let report = estimate(&qwen(), &p).unwrap();
            let blocks = report.blocks.iter().map(|b| b.per_die_mm2).sum::<f64>();
            let default_blocks = base_report.die_area_mm2;
            let metrics = serde_json::to_string(&report.metrics).unwrap();
            assert!(metrics != base || (blocks - default_blocks).abs() > 1e-9, "{} changes nothing", option.id);
        }
    }

    #[test]
    fn incompatible_optimizations_are_reported() {
        let mut p = ChipParams::default();
        p.optimizations.insert("multiplier_free".into());
        p.optimizations.insert("analog_cim".into());
        let report = estimate(&qwen(), &p).unwrap();
        assert!(report.violations.iter().any(|v| v.severity == Severity::Error));
    }

    #[test]
    fn oversized_model_is_rejected_with_a_fix() {
        let report = estimate(&qwen(), &ChipParams { max_params_g: 10.0, ..Default::default() }).unwrap();
        let v = report.violations.iter().find(|v| v.severity == Severity::Error).unwrap();
        assert!(v.message.contains("does not fit") && !v.fix.is_empty());
    }

    #[test]
    fn fpga_preset_is_slow_but_runs_the_full_model() {
        let p = ChipParams {
            node: "fpga_u250".into(),
            fpga_board: "alveo-u250".into(),
            max_params_g: 28.0,
            context_tokens: 2048,
            macs_per_die: 1024,
            vector_lanes_per_die: 256,
            vector_units_per_die: 32,
            freq_ghz: 0.2,
            weight_backend: WeightBackend::ExternalDdr,
            kv_backend: KvBackend::ExternalDdr,
            ..Default::default()
        };
        let report = estimate(&qwen(), &p).unwrap();
        let rate = report.metric("tok_s").unwrap();
        assert_eq!(report.dies, 1);
        assert!(report.violations.iter().all(|v| v.severity != Severity::Error));
        assert!(rate > 2.0 && rate < 7.0, "{rate}");
    }

    #[test]
    fn a_measured_cell_replaces_the_estimate_only_for_that_cell_and_process() {
        let stories = ModelGraph::from_config_json("s", include_str!("../../../models/stories260k.json")).unwrap();
        let p = ChipParams { node: "sky130".into(), max_params_g: 0.00026, use_model_mix: false, group_size: 0, weight_bits: 8, context_tokens: 256, ..Default::default() };
        let estimated = estimate(&stories, &p).unwrap().decisions[0].clone();
        let key = format!("sky130:{}", estimated.cell_key);
        // Anything that changes the gates changes the name, error correction included; the
        // memory's depth does not, once it has the same correction.
        let deep = CellConfig { addr_bits: 12, ecc: true, ..estimated.cell };
        let other = |change: &dyn Fn(&mut CellConfig)| {
            let mut cell = deep;
            change(&mut cell);
            cell_key(&cell)
        };
        assert_eq!(other(&|c| c.addr_bits += 3), cell_key(&deep));
        for change in [&(|c: &mut CellConfig| c.skip_zeros = !c.skip_zeros) as &dyn Fn(&mut CellConfig), &|c| c.ecc = false, &|c| c.addr_bits = 1, &|c| c.mac_stages += 1, &|c| c.accumulator_bits += 40] {
            assert_ne!(other(change), cell_key(&deep));
        }
        let measured = ChipParams { measured_cell: key, measured_cell_um2: 100.0, measured_cell_fmax_ghz: 0.5, ..p.clone() };
        // The measured cell is smaller and faster than any estimate, so the generator keeps it.
        let laid_out = estimate(&stories, &measured).unwrap().decisions[0].clone();
        assert_eq!((laid_out.multiplier, laid_out.mac_stages, laid_out.adder_stages), (estimated.multiplier, estimated.mac_stages, estimated.adder_stages));
        assert!(laid_out.area_um2 < estimated.area_um2, "{laid_out:?} {estimated:?}");
        // The measured clock, or the SRAM macros' if they are slower.
        let expected = 0.5f64.min(1.0 / node("sky130").unwrap().sram_min_period_ns.unwrap());
        assert!((laid_out.fmax_ghz - expected).abs() < 1e-9, "{laid_out:?}");
        // On another process it is not what was measured.
        let elsewhere = estimate(&stories, &ChipParams { node: "gf180".into(), ..measured }).unwrap().decisions[0].clone();
        assert!((elsewhere.fmax_ghz - expected).abs() > 1e-9, "{elsewhere:?}");
    }

    #[test]
    fn chips_from_an_open_shuttle_talk_over_their_pins() {
        let stories = ModelGraph::from_config_json("s", include_str!("../../../models/stories260k.json")).unwrap();
        let p = ChipParams { node: "sky130".into(), max_params_g: 0.0003, macs_per_die: 16, vector_lanes_per_die: 4, use_model_mix: false, group_size: 0, weight_bits: 8, context_tokens: 256, dies: 8, ..Default::default() };
        let pins = estimate(&stories, &p).unwrap();
        let serdes = estimate(&stories, &ChipParams { link: LinkKind::Serdes, ..p.clone() }).unwrap();
        assert!(pins.metric("tok_s").unwrap() < serdes.metric("tok_s").unwrap(), "{} {}", pins.metric("tok_s").unwrap(), serdes.metric("tok_s").unwrap());
        // A speed the links cannot give does not buy multipliers that would only wait.
        let hopeless = estimate(&stories, &ChipParams { target_tok_s: 1e6, ..p.clone() }).unwrap();
        assert!(hopeless.resolved.macs_per_die < 100_000, "{}", hopeless.resolved.macs_per_die);
        // A process a foundry makes in advanced packages keeps its UCIe.
        assert_eq!(effective_link(&ChipParams { node: "n6".into(), ..p }, node("n6").unwrap()), LinkKind::Auto);
    }

    #[test]
    fn small_models_fit_on_one_small_die() {
        let stories = ModelGraph::from_config_json("s", include_str!("../../../models/stories260k.json")).unwrap();
        let p = ChipParams {
            max_params_g: 0.00026,
            macs_per_die: 16,
            vector_lanes_per_die: 4,
            use_model_mix: false,
            group_size: 0,
            weight_bits: 8,
            context_tokens: 256,
            ..Default::default()
        };
        let report = estimate(&stories, &p).unwrap();
        assert_eq!(report.dies, 1);
        assert!(report.die_area_mm2 < 20.0, "{}", report.die_area_mm2);
    }

    #[test]
    fn the_host_links_are_counted_and_speech_warns_on_a_slow_serial_port() {
        let plain = estimate(&qwen(), &ChipParams::default()).unwrap();
        assert!(plain.metric("host_link_kb_s").is_none());
        assert!(plain.blocks.iter().all(|b| b.id != "host_links"));
        let serial = estimate(&qwen(), &ChipParams { host_uart: true, uart_baud: 115_200, speech_out: true, ..Default::default() }).unwrap();
        assert!((serial.metric("host_link_kb_s").unwrap() - 11.52).abs() < 0.01);
        assert!(serial.blocks.iter().any(|b| b.id == "host_links"));
        assert!(serial.violations.iter().any(|v| v.field == Some("uart_baud")), "speech does not fit a slow serial port");
        let quad = estimate(&qwen(), &ChipParams { host_uart: true, uart_baud: 115_200, host_qspi: true, speech_out: true, ..Default::default() }).unwrap();
        assert!(quad.violations.iter().all(|v| v.field != Some("uart_baud")));
        // A quad SPI clock an eighth of 1 GHz, four bits an edge.
        assert!(quad.metric("host_link_kb_s").unwrap() > 60_000.0);
        // I2C at 1 MHz: enough to listen, not to speak.
        let i2c = estimate(&qwen(), &ChipParams { host_i2c: true, speech_in: true, ..Default::default() }).unwrap();
        assert!((i2c.metric("host_link_kb_s").unwrap() - 111.1).abs() < 0.1);
        assert!(i2c.violations.iter().all(|v| v.field != Some("host_qspi")));
        let speaking = estimate(&qwen(), &ChipParams { host_i2c: true, speech_out: true, ..Default::default() }).unwrap();
        assert!(speaking.violations.iter().any(|v| v.field == Some("host_qspi")), "speech does not fit I2C");
        assert!(speaking.blocks.iter().any(|b| b.id == "host_links"));
    }

    #[test]
    fn the_firmware_fits_the_program_memory_the_estimate_counts() {
        let elf = include_bytes!("../../../firmware/prebuilt/firmware.elf");
        let word = |at: usize| u32::from_le_bytes(elf[at..at + 4].try_into().unwrap()) as usize;
        let entries = u16::from_le_bytes(elf[44..46].try_into().unwrap()) as usize;
        let at_address_zero = (0..entries).map(|i| word(28) + 32 * i).find(|at| word(*at) == 1 && word(*at + 8) == 0).unwrap();
        assert!(word(at_address_zero + 16) <= FIRMWARE_PROGRAM_BYTES as usize);
    }

    #[test]
    fn a_system_prompt_is_counted_where_the_image_keeps_it() {
        let plain = estimate(&qwen(), &ChipParams::default()).unwrap();
        assert!(plain.metric("system_prompt_tokens").is_none());
        let system = "You are a voice assistant. Answer in one short sentence.".to_string();
        let p = ChipParams { system_prompt: system.clone(), ..Default::default() };
        let report = estimate(&qwen(), &p).unwrap();
        let tokens = report.metric("system_prompt_tokens").unwrap();
        assert_eq!(tokens, system_prompt_tokens(&system) as f64);
        let seconds = report.metric("system_prompt_ms").unwrap() / 1e3;
        assert!((seconds - tokens / report.metric("prefill_tok_s").unwrap()).abs() < 1e-9);
        let why = |r: &Report| r.metrics.iter().find(|m| m.id == "system_prompt_tokens").unwrap().why.clone();
        assert!(why(&report).contains("new image"));
        let rom = estimate(&qwen(), &ChipParams { weight_backend: WeightBackend::Rom, ..p.clone() }).unwrap();
        assert!(why(&rom).contains("ROM"));
        // Clearing takes the cache's rows and the system prompt again, longer with a longer context.
        assert!(report.metric("clear_ms").unwrap() > report.metric("system_prompt_ms").unwrap());
        let long_context = estimate(&qwen(), &ChipParams { context_tokens: p.context_tokens * 4, ..p.clone() }).unwrap();
        assert!(long_context.metric("clear_ms").unwrap() > 2.0 * report.metric("clear_ms").unwrap());
        // One too long for the description is refused.
        let long = estimate(&qwen(), &ChipParams { system_prompt: "word ".repeat(1000), ..Default::default() }).unwrap();
        assert!(long.violations.iter().any(|v| v.field == Some("system_prompt") && v.severity == Severity::Error));
    }

    #[test]
    fn links_follow_the_packages_the_area_needs() {
        assert_eq!(link_plan(LinkKind::Auto, 4, 800.0), LinkPlan { packages: 1, ucie_hops: 4, serdes_hops: 0, pin_hops: 0 });
        assert_eq!(link_plan(LinkKind::Auto, 12, 800.0), LinkPlan { packages: 3, ucie_hops: 9, serdes_hops: 3, pin_hops: 0 });
        assert_eq!(link_plan(LinkKind::Ucie, 12, 800.0).serdes_hops, 0);
    }

    #[test]
    fn working_memory_follows_the_context() {
        let area = |context| {
            let report = estimate(&qwen(), &ChipParams { context_tokens: context, ..Default::default() }).unwrap();
            report.blocks.iter().find(|b| b.id == "cpu_memory").unwrap().per_die_mm2
        };
        // The data memory grows in powers of two words, so a longer context can fit in the
        // rounding of a shorter one.
        assert!(area(32768) >= area(8192));
        assert!(area(131_072) > 2.0 * area(8192));
    }

    #[test]
    fn estimate_is_fast_enough_for_live_sliders() {
        let model = qwen();
        let start = Instant::now();
        for _ in 0..100 {
            estimate(&model, &ChipParams::default()).unwrap();
        }
        // Release, the build the app uses, runs this in about a second alone; the suite's
        // other tests and slower machines stretch it, so each profile's bound has room.
        let limit = if cfg!(debug_assertions) { 60_000 } else { 15_000 };
        assert!(start.elapsed().as_millis() < limit, "{:?}", start.elapsed());
    }
}
