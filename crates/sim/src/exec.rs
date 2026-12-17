//! The microprogram interpreter. One call to `step` is one token through the chip.

use crate::weights::Weights;
use compiler::{GateFn, Op, Program};
use rayon::prelude::*;
use std::collections::HashMap;
use web_time::Instant;

const EPS: f32 = 1e-6;

/// How intermediate values are represented while the program runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Numeric {
    Float,
    /// Round activations and state to signed fixed point after every operation.
    Fixed { activation_bits: u32, activation_frac: u32, state_bits: u32, state_frac: u32 },
    /// Each vector keeps its own exponent; only the mantissas are rounded.
    Block { activation_bits: u32, state_bits: u32, table_bits: Option<u32> },
}

/// Elementary functions: exact, or read from tables of `2^bits` entries like the hardware.
#[derive(Clone, Copy, Debug)]
struct Functions {
    table_bits: Option<u32>,
}

const TABLE_RANGE: f32 = 8.0;

impl Functions {
    /// The centre of the table cell that `x` falls in, over `[-RANGE, RANGE)`.
    fn snap(self, x: f32) -> f32 {
        match self.table_bits {
            None => x,
            Some(bits) => {
                let cells = (1u32 << bits) as f32;
                let step = 2.0 * TABLE_RANGE / cells;
                let clamped = x.clamp(-TABLE_RANGE, TABLE_RANGE - step);
                ((clamped + TABLE_RANGE) / step).floor() * step - TABLE_RANGE + step / 2.0
            }
        }
    }

    fn sigmoid(self, x: f32) -> f32 {
        let x = self.snap(x);
        1.0 / (1.0 + (-x).exp())
    }

    fn silu(self, x: f32) -> f32 {
        x * self.sigmoid(x)
    }

    fn tanh(self, x: f32) -> f32 {
        self.snap(x).tanh()
    }

    fn gelu(self, x: f32, approximate: bool) -> f32 {
        x * gelu_share(self.snap(x) as f64, approximate) as f32
    }

    fn exp(self, x: f32) -> f32 {
        self.snap(x).exp()
    }

    fn softplus(self, x: f32) -> f32 {
        (1.0 + self.snap(x).exp()).ln()
    }

    /// Applies `f` to the mantissa in `[low, 1)`, as a table over the mantissa does.
    fn mantissa_table(self, value: f32, low: f32, f: impl Fn(f32) -> f32, undo: impl Fn(i32) -> f32) -> f32 {
        let Some(bits) = self.table_bits else {
            return f(value);
        };
        if value <= 0.0 {
            return 0.0;
        }
        let mut exponent = value.log2().floor() as i32 + 1;
        if low < 0.5 && exponent % 2 != 0 {
            exponent += 1;
        }
        let mantissa = value / 2f32.powi(exponent);
        // Signed tables give half of their cells to positive mantissas.
        let step = 2f32.powi(1 - bits as i32);
        f((mantissa / step).floor() * step + step / 2.0) * undo(exponent)
    }

    fn inv_sqrt(self, value: f32) -> f32 {
        self.mantissa_table(value, 0.25, |v| 1.0 / v.sqrt(), |e| 2f32.powi(-e / 2))
    }

    fn reciprocal(self, value: f32) -> f32 {
        self.mantissa_table(value, 0.5, |v| 1.0 / v, |e| 2f32.powi(-e))
    }
}

#[derive(Clone, Debug, Default)]
pub struct StepStats {
    pub seconds: f64,
    pub saturated: u64,
}

/// The fraction of `x` GELU lets through: the normal distribution, or its tanh fit.
pub fn gelu_share(x: f64, approximate: bool) -> f64 {
    if approximate {
        0.5 * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
    } else {
        0.5 * (1.0 + libm::erf(x / std::f64::consts::SQRT_2))
    }
}

struct Kv {
    keys: Vec<f32>,
    values: Vec<f32>,
    width: usize,
}

/// One PLE layer's state: the hash metadata of its n-gram table, the shards' row counts,
/// the token history the rows are hashed from, and the dilated convolution's state.
struct PleState {
    multipliers: Vec<i64>,
    offsets: Vec<i64>,
    sizes: Vec<i64>,
    scale: f32,
    /// The base name of each shard, and the first row of each in the joined table.
    shard_names: Vec<String>,
    shard_offsets: Vec<usize>,
    /// The token that ends a segment in the history, filling the shifts before it.
    eos: i64,
    history: Vec<i64>,
    conv: Vec<f32>,
}

/// One Qwen Sparse Attention layer's indexer state: the raw keys cached in token order,
/// the rotary positions they took, and the token selection the latest step made.
struct QsaState {
    keys: Vec<f32>,
    positions: Vec<[u64; 3]>,
    selected: Vec<bool>,
    active: bool,
}

pub struct Engine {
    program: Program,
    weights: Weights,
    floats: HashMap<String, Vec<f32>>,
    buffers: Vec<Vec<f32>>,
    kv: Vec<Kv>,
    delta: Vec<Vec<f32>>,
    conv: Vec<Vec<f32>>,
    /// One entry per PLE layer, in the order its slot numbers them.
    ple: Vec<PleState>,
    /// One entry per sparse-attention layer, in the order its slot numbers them.
    qsa: Vec<QsaState>,
    position: u64,
    numeric: Numeric,
    inverse_freq: [Vec<f32>; 2],
    saturated: u64,
    functions: Functions,
    rope_position: u64,
    draft_tokens: usize,
    /// Time, row and column positions of the token being run, for models whose rotary
    /// frequencies follow three positions; text has the same in all three.
    rope_positions: [u64; 3],
    /// How many of the rotary frequencies follow each of the three positions, interleaved.
    mrope_section: Option<[usize; 3]>,
    /// Added to the token count to give text its position: an image takes fewer
    /// positions than tokens.
    rope_offset: i64,
    /// A vector that takes the place of the next token's embedding, such as an image's.
    input: Option<Vec<f32>>,
}

fn round_fixed(values: &mut [f32], bits: u32, frac: u32, saturated: &mut u64) {
    let scale = (1u64 << frac) as f32;
    let top = (1u64 << (bits - 1)) as f32;
    for v in values.iter_mut() {
        let scaled = (*v * scale).round();
        if scaled >= top || scaled < -top {
            *saturated += 1;
        }
        *v = scaled.clamp(-top, top - 1.0) / scale;
    }
}

fn round_block(values: &mut [f32], bits: u32) {
    let largest = values.iter().fold(0f32, |m, v| m.max(v.abs()));
    if largest == 0.0 || !largest.is_finite() {
        return;
    }
    let exponent = largest.log2().floor() as i32 + 1;
    let scale = 2f32.powi(bits as i32 - 1 - exponent);
    let top = 2f32.powi(bits as i32 - 1) - 1.0;
    for v in values.iter_mut() {
        *v = (*v * scale).round().clamp(-top, top) / scale;
    }
}

/// The position rotary frequency `i` follows among the three, as `Engine::frequency_position`.
fn frequency_position_in(i: usize, mrope: Option<[usize; 3]>, positions: &[u64; 3]) -> u64 {
    match mrope {
        Some([_, rows, _]) if i % 3 == 1 && i < 3 * rows => positions[1],
        Some([_, _, cols]) if i % 3 == 2 && i < 3 * cols => positions[2],
        _ => positions[0],
    }
}

/// The rotary transform of the leading dimensions of `x`, as the Rope operation applies
/// it: each pair `(i, half + i)` turns by the frequency `i` at its position.
fn rotate_at(x: &mut [f32], freq: &[f32], mrope: Option<[usize; 3]>, positions: [u64; 3]) {
    let (cos, sin): (Vec<f32>, Vec<f32>) = freq
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let position = frequency_position_in(i, mrope, &positions) as f32;
            ((position * f).cos(), (position * f).sin())
        })
        .unzip();
    let half = cos.len();
    let original: Vec<f32> = x[..2 * half].to_vec();
    for i in 0..half {
        x[i] = original[i] * cos[i] - original[half + i] * sin[i];
        x[half + i] = original[half + i] * cos[i] + original[i] * sin[i];
    }
}

impl Engine {
    pub fn new(program: Program, weights: Weights, numeric: Numeric) -> Result<Self, String> {
        let mut floats = HashMap::new();
        let draft_ops = program.draft.iter().flat_map(|d| d.ops.iter());
        for inst in program.ops.iter().chain(draft_ops) {
            let names: Vec<String> = match &inst.op {
                Op::RmsNorm { weight, .. } | Op::RmsGated { weight, .. } => vec![format!("{weight}.weight")],
                Op::LayerNorm { weight, .. } => vec![format!("{weight}.weight"), format!("{weight}.bias")],
                Op::Dconv { weight, .. } => vec![format!("{weight}.weight")],
                Op::DeltaStep { a_log, dt_bias, .. } => vec![a_log.clone(), dt_bias.clone()],
                Op::AddWeight { weight, .. } | Op::MulWeight { weight, .. } => vec![weight.clone()],
                Op::HyperMix { norm, .. } => vec![format!("{norm}.weight")],
                Op::Ple { prefix, .. } => vec![
                    format!("{prefix}.norm_key.weight"),
                    format!("{prefix}.norm_query.weight"),
                    format!("{prefix}.norm_conv.weight"),
                    format!("{prefix}.conv1d.weight"),
                ],
                Op::QsaIndex { q_norm, k_norm, .. } => vec![format!("{q_norm}.weight"), format!("{k_norm}.weight")],
                _ => vec![],
            };
            for name in names {
                let mut values = weights.floats(&name)?;
                // MLX converters store these centred on 1; the program expects 0.
                if program.family == "qwen3_5" && matches!(inst.op, Op::RmsNorm { offset, .. } if offset != 0.0) && values.iter().sum::<f32>() / values.len() as f32 > 0.5 {
                    values.iter_mut().for_each(|v| *v -= 1.0);
                }
                floats.insert(name.clone(), values);
            }
        }
        let mut ple = Vec::new();
        for inst in program.ops.iter().chain(program.draft.iter().flat_map(|d| d.ops.iter())) {
            if let Op::Ple { prefix, slot, ngram_size, heads, hidden, hc_count, kernel, dilation, eos, .. } = &inst.op {
                if *slot != ple.len() {
                    return Err(format!("the n-gram embedding slots are out of order: {slot} after {}", ple.len()));
                }
                let meta = format!("{prefix}.ple_embedding");
                let multipliers = weights.ints(&format!("{meta}.layer_multipliers"))?;
                let offsets = weights.ints(&format!("{meta}.ngram_heads_offsets"))?;
                let sizes = weights.ints(&format!("{meta}.ngram_heads_vocab_sizes"))?;
                if multipliers.len() != *ngram_size || offsets.len() != *heads || sizes.len() != *heads {
                    return Err(format!("{prefix}: the n-gram hash metadata does not match the config"));
                }
                // The shards under one base name: the padded split, or one table per head.
                let mut shard_names = Vec::new();
                for base in [format!("{meta}.ngram_embedding.shards."), format!("{meta}.ngram_embedding.")] {
                    for k in 0.. {
                        if weights.shape(&format!("{base}{k}.weight")).is_none() {
                            break;
                        }
                        shard_names.push(format!("{base}{k}"));
                    }
                    if !shard_names.is_empty() {
                        break;
                    }
                }
                if shard_names.is_empty() {
                    return Err(format!("{prefix}: the n-gram embedding has no table shards"));
                }
                let shard_rows: Vec<usize> = shard_names.iter().map(|name| weights.shape(&format!("{name}.weight")).map(|s| s[0]).unwrap_or(0)).collect();
                let mut shard_offsets = vec![0usize];
                shard_offsets.extend(shard_rows.iter().scan(0usize, |total, rows| { *total += rows; Some(*total) }));
                let scale = weights.floats(&format!("{meta}.ngram_embedding.weight_scale"))?.first().copied().unwrap_or(1.0);
                let conv = vec![0f32; (*kernel - 1) * *dilation * *hc_count * *hidden];
                ple.push(PleState { multipliers, offsets, sizes, scale, shard_names, shard_offsets, eos: *eos as i64, history: vec![*eos as i64; *ngram_size - 1], conv });
            }
        }
        let mut qsa = Vec::new();
        for inst in program.ops.iter() {
            if let Op::QsaIndex { slot, .. } = &inst.op {
                if *slot != qsa.len() {
                    return Err(format!("the sparse-attention slots are out of order: {slot} after {}", qsa.len()));
                }
                qsa.push(QsaState { keys: Vec::new(), positions: Vec::new(), selected: Vec::new(), active: false });
            }
        }
        let buffers = program.buffers.iter().map(|len| vec![0f32; *len]).collect();
        let kv = program.kv_slots.iter().map(|s| Kv { keys: Vec::new(), values: Vec::new(), width: s.heads * s.head_dim }).collect();
        let delta = program.delta_slots.iter().map(|len| vec![0f32; *len]).collect();
        let conv = program.conv_slots.iter().map(|(dim, kernel)| vec![0f32; dim * (kernel - 1)]).collect();
        let rotary = program
            .ops
            .iter()
            .find_map(|i| if let Op::Rope { rotary, .. } = i.op { Some(rotary) } else { None })
            .unwrap_or(0);
        let inverse_freq = [
            (0..rotary / 2)
                .map(|i| {
                    let base = 1.0 / program.rope_theta.powf((2 * i) as f32 / rotary as f32);
                    program.rope_scaling.map_or(base, |s| s.frequency(base as f64) as f32)
                })
                .collect(),
            (0..rotary / 2).map(|i| 1.0 / program.local_rope_theta.unwrap_or(program.rope_theta).powf((2 * i) as f32 / rotary as f32)).collect(),
        ];
        let table_bits = if let Numeric::Block { table_bits, .. } = numeric { table_bits } else { None };
        Ok(Self { program, weights, floats, buffers, kv, delta, conv, ple, qsa, position: 0, numeric, inverse_freq, saturated: 0, functions: Functions { table_bits }, rope_position: 0, draft_tokens: 0, rope_positions: [0; 3], mrope_section: None, rope_offset: 0, input: None })
    }

    /// Everything the recurrent layers remember, one slice per layer.
    pub fn recurrent_state(&self) -> impl Iterator<Item = &[f32]> {
        self.delta.iter().map(Vec::as_slice)
    }

    pub fn vocabulary(&self) -> usize {
        self.program.vocab
    }

    pub fn reset(&mut self) {
        self.position = 0;
        self.draft_tokens = 0;
        self.rope_offset = 0;
        for k in &mut self.kv {
            k.keys.clear();
            k.values.clear();
        }
        for d in &mut self.delta {
            d.fill(0.0);
        }
        for c in &mut self.conv {
            c.fill(0.0);
        }
        for p in &mut self.ple {
            p.history.fill(p.eos);
            p.conv.fill(0.0);
        }
        for q in &mut self.qsa {
            q.keys.clear();
            q.positions.clear();
            q.selected.clear();
            q.active = false;
        }
    }

    pub fn position(&self) -> u64 {
        self.position
    }

    pub fn buffer(&self, index: usize) -> &[f32] {
        &self.buffers[index]
    }

    pub fn program(&self) -> &Program {
        &self.program
    }

    pub fn delta_state(&self, slot: usize) -> &[f32] {
        &self.delta[slot]
    }

    fn quantize(&mut self, buf: usize) {
        match self.numeric {
            Numeric::Float => {}
            Numeric::Fixed { activation_bits, activation_frac, .. } => {
                round_fixed(&mut self.buffers[buf], activation_bits, activation_frac, &mut self.saturated);
            }
            Numeric::Block { activation_bits, .. } => round_block(&mut self.buffers[buf], activation_bits),
        }
    }

    /// Runs one token. Logits are only produced when `want_logits` is set.
    pub fn step(&mut self, token: u32, want_logits: bool) -> Result<(Option<&[f32]>, StepStats), String> {
        let text = (self.position as i64 + self.rope_offset) as u64;
        self.run_token(token, [text; 3], want_logits)
    }

    /// Runs a vector in place of a token's embedding, such as one of an image's tokens,
    /// at its own time, row and column positions.
    pub fn step_embedding(&mut self, embedding: &[f32], positions: [u64; 3], want_logits: bool) -> Result<(Option<&[f32]>, StepStats), String> {
        self.input = Some(embedding.to_vec());
        self.run_token(0, positions, want_logits)
    }

    /// Runs a token, or a vector in its place, up to the product that makes the logits,
    /// and gives the vector that product would take: the last hidden state, normalised.
    /// Heads other than the text's read it, such as an image generator's.
    pub fn step_hidden(&mut self, token: u32, embedding: Option<&[f32]>) -> Result<Vec<f32>, String> {
        let last = self.program.ops.len() - 1;
        let Op::Matvec { src, dst, .. } = self.program.ops[last].op else {
            return Err("the model does not end with the logits' product".into());
        };
        debug_assert_eq!(dst, self.program.logits);
        self.input = embedding.map(<[f32]>::to_vec);
        let position = (self.position as i64 + self.rope_offset) as u64;
        self.rope_position = position;
        self.rope_positions = [position; 3];
        for index in 0..last {
            let op = self.program.ops[index].op.clone();
            self.run_op(&op, token)?;
        }
        self.position += 1;
        Ok(self.buffers[src].clone())
    }

    /// Rotary frequencies follow three positions, `section` of them each, interleaved.
    pub fn set_mrope(&mut self, section: [usize; 3]) {
        self.mrope_section = Some(section);
    }

    /// Where the text after an image goes on from: its next token takes `position`.
    pub fn continue_text_at(&mut self, position: u64) {
        self.rope_offset = position as i64 - self.position as i64;
    }

    fn run_token(&mut self, token: u32, positions: [u64; 3], want_logits: bool) -> Result<(Option<&[f32]>, StepStats), String> {
        let started = Instant::now();
        self.saturated = 0;
        self.rope_position = positions[0];
        self.rope_positions = positions;
        let limit = if want_logits { self.program.ops.len() } else { self.program.logits_from };
        for index in 0..limit {
            let op = self.program.ops[index].op.clone();
            self.run_op(&op, token)?;
        }
        self.position += 1;
        let stats = StepStats { seconds: started.elapsed().as_secs_f64(), saturated: self.saturated };
        let logits = want_logits.then(|| self.buffers[self.program.logits].as_slice());
        Ok((logits, stats))
    }

    pub fn has_draft_head(&self) -> bool {
        self.program.draft.is_some()
    }

    pub fn draft_tokens(&self) -> usize {
        self.draft_tokens
    }

    /// Forgets speculative draft tokens, back to `tokens` entries in the draft cache.
    pub fn truncate_draft(&mut self, tokens: usize) {
        let Some(draft) = &self.program.draft else { return };
        let k = &mut self.kv[draft.kv_slot];
        k.keys.truncate(tokens * k.width);
        k.values.truncate(tokens * k.width);
        self.draft_tokens = tokens;
    }

    /// Copies the main model's final hidden state — or, when the draft head reads another
    /// buffer, that one — into the draft head's input.
    pub fn feed_draft_from_main(&mut self) {
        let Some(draft) = &self.program.draft else { return };
        let (src, dst) = (draft.source.unwrap_or(self.program.final_hidden), draft.hidden_in);
        let (x, y) = pair(&mut self.buffers, src, dst);
        y.copy_from_slice(x);
    }

    /// Feeds the draft head its own previous output, for deeper speculation.
    pub fn feed_draft_from_draft(&mut self) {
        let Some(draft) = &self.program.draft else { return };
        let (src, dst) = (draft.hidden_out, draft.hidden_in);
        let (x, y) = pair(&mut self.buffers, src, dst);
        y.copy_from_slice(x);
    }

    /// One step of the draft head for `next_token`. Logits only when asked.
    pub fn draft(&mut self, next_token: u32, want_logits: bool) -> Result<Option<&[f32]>, String> {
        let draft = self.program.draft.as_ref().ok_or("this model has no MTP head")?.clone();
        self.rope_position = self.draft_tokens as u64;
        self.rope_positions = [self.draft_tokens as u64; 3];
        let limit = if want_logits { draft.ops.len() } else { draft.logits_from };
        for inst in &draft.ops[..limit] {
            self.run_op(&inst.op, next_token)?;
        }
        self.draft_tokens += 1;
        Ok(want_logits.then(|| self.buffers[draft.logits].as_slice()))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe(&mut self, prefix: &str, src: usize, dst: usize, experts: usize, top_k: usize, intermediate: usize, shared: usize) -> Result<(), String> {
        let x = self.buffers[src].clone();
        let hidden = x.len();
        let f = self.functions;
        let mut gates = vec![0f32; experts];
        self.weights.matrix(&format!("{prefix}.gate"))?.apply(&x, &mut gates);
        let top = gates.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probabilities: Vec<(usize, f32)> = gates.iter().enumerate().map(|(i, g)| (i, (g - top).exp())).collect();
        probabilities.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
        probabilities.truncate(top_k);
        let total: f32 = probabilities.iter().map(|(_, p)| p).sum();

        let gate = self.weights.matrix(&format!("{prefix}.switch_mlp.gate_proj"))?;
        let up = self.weights.matrix(&format!("{prefix}.switch_mlp.up_proj"))?;
        let down = self.weights.matrix(&format!("{prefix}.switch_mlp.down_proj"))?;
        let mut result = vec![0f32; hidden];
        let (mut gated, mut lifted) = (vec![0f32; intermediate], vec![0f32; intermediate]);
        let mut out = vec![0f32; hidden];
        for (expert, probability) in probabilities {
            gate.apply_rows(expert * intermediate, &x, &mut gated);
            up.apply_rows(expert * intermediate, &x, &mut lifted);
            let product: Vec<f32> = gated.iter().zip(&lifted).map(|(g, u)| f.silu(*g) * u).collect();
            down.apply_rows(expert * hidden, &product, &mut out);
            let score = probability / total;
            result.iter_mut().zip(&out).for_each(|(r, o)| *r += score * o);
        }

        let (mut g, mut u) = (vec![0f32; shared], vec![0f32; shared]);
        self.weights.matrix(&format!("{prefix}.shared_expert.gate_proj"))?.apply(&x, &mut g);
        self.weights.matrix(&format!("{prefix}.shared_expert.up_proj"))?.apply(&x, &mut u);
        let product: Vec<f32> = g.iter().zip(&u).map(|(a, b)| f.silu(*a) * b).collect();
        self.weights.matrix(&format!("{prefix}.shared_expert.down_proj"))?.apply(&product, &mut out);
        let mut gate_value = [0f32; 1];
        self.weights.matrix(&format!("{prefix}.shared_expert_gate"))?.apply(&x, &mut gate_value);
        let shared_gate = f.sigmoid(gate_value[0]);
        result.iter_mut().zip(&out).for_each(|(r, o)| *r += shared_gate * o);

        self.buffers[dst].copy_from_slice(&result);
        self.quantize(dst);
        Ok(())
    }

    /// DeepSeek's routing: top scores by sigmoid plus correction, weighted by plain sigmoid.
    #[allow(clippy::too_many_arguments)]
    fn run_sigmoid_moe(&mut self, prefix: &str, src: usize, dst: usize, experts: usize, top_k: usize, intermediate: usize, shared: usize, scaling: f32, normalize: bool) -> Result<(), String> {
        let x = self.buffers[src].clone();
        let hidden = x.len();
        let f = self.functions;
        let mut gates = vec![0f32; experts];
        self.weights.matrix(&format!("{prefix}.gate"))?.apply(&x, &mut gates);
        let correction = self.weights.floats(&format!("{prefix}.gate.e_score_correction_bias")).unwrap_or_else(|_| vec![0.0; experts]);
        let plain: Vec<f32> = gates.iter().map(|g| f.sigmoid(*g)).collect();
        let mut order: Vec<usize> = (0..experts).collect();
        order.select_nth_unstable_by(top_k - 1, |a, b| (plain[*b] + correction[*b]).total_cmp(&(plain[*a] + correction[*a])));
        order.truncate(top_k);
        let total: f32 = order.iter().map(|e| plain[*e]).sum();

        let gate = self.weights.matrix(&format!("{prefix}.switch_mlp.gate_proj"))?;
        let up = self.weights.matrix(&format!("{prefix}.switch_mlp.up_proj"))?;
        let down = self.weights.matrix(&format!("{prefix}.switch_mlp.down_proj"))?;
        let mut result = vec![0f32; hidden];
        let (mut gated, mut lifted) = (vec![0f32; intermediate], vec![0f32; intermediate]);
        let mut out = vec![0f32; hidden];
        for expert in order {
            gate.apply_rows(expert * intermediate, &x, &mut gated);
            up.apply_rows(expert * intermediate, &x, &mut lifted);
            let product: Vec<f32> = gated.iter().zip(&lifted).map(|(g, u)| f.silu(*g) * u).collect();
            down.apply_rows(expert * hidden, &product, &mut out);
            let share = if top_k > 1 && normalize { plain[expert] / total } else { plain[expert] };
            result.iter_mut().zip(&out).for_each(|(r, o)| *r += share * scaling * o);
        }
        if shared > 0 {
            let (mut g, mut u) = (vec![0f32; shared], vec![0f32; shared]);
            self.weights.matrix(&format!("{prefix}.shared_experts.gate_proj"))?.apply(&x, &mut g);
            self.weights.matrix(&format!("{prefix}.shared_experts.up_proj"))?.apply(&x, &mut u);
            let product: Vec<f32> = g.iter().zip(&u).map(|(a, b)| f.silu(*a) * b).collect();
            self.weights.matrix(&format!("{prefix}.shared_experts.down_proj"))?.apply(&product, &mut out);
            result.iter_mut().zip(&out).for_each(|(r, o)| *r += o);
        }
        self.buffers[dst].copy_from_slice(&result);
        self.quantize(dst);
        Ok(())
    }

    /// Rotates consecutive pairs by this position's angle for each pair.
    fn rotate_pairs(&self, values: &mut [f32]) {
        let dims = values.len();
        let position = self.rope_position as f32;
        for (i, pair) in values.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let angle = position / self.program.rope_theta.powf((2 * i) as f32 / dims as f32);
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * angle.cos() - b * angle.sin();
            pair[1] = a * angle.sin() + b * angle.cos();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mla(&mut self, slot: usize, query: usize, latent: usize, rope_key: usize, embed: &str, unembed: &str, heads: usize, nope: usize, rope: usize, lora: usize, value_dim: usize, scale: f32, dst: usize) -> Result<(), String> {
        let mut key = self.buffers[rope_key].clone();
        self.rotate_pairs(&mut key);
        let kv = &mut self.kv[slot];
        kv.keys.extend_from_slice(&key);
        kv.values.extend_from_slice(&self.buffers[latent]);
        let tokens = kv.keys.len() / rope;
        let (keys, values) = (kv.keys.clone(), kv.values.clone());

        let embed = self.weights.matrix(embed)?;
        let unembed = self.weights.matrix(unembed)?;
        let f = self.functions;
        let q_head = nope + rope;
        let q = self.buffers[query].clone();
        let mut output = vec![0f32; heads * value_dim];
        let mut embedded = vec![0f32; lora];
        let mut summed = vec![0f32; lora];
        for h in 0..heads {
            let head = &q[h * q_head..(h + 1) * q_head];
            let mut rotary = head[nope..].to_vec();
            self.rotate_pairs(&mut rotary);
            embed.apply_rows(h * lora, &head[..nope], &mut embedded);
            let scores: Vec<f32> = (0..tokens)
                .map(|t| {
                    let latent_score: f32 = embedded.iter().zip(&values[t * lora..(t + 1) * lora]).map(|(a, b)| a * b).sum();
                    let rope_score: f32 = rotary.iter().zip(&keys[t * rope..(t + 1) * rope]).map(|(a, b)| a * b).sum();
                    (latent_score + rope_score) * scale
                })
                .collect();
            let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| f.exp(*s - top)).collect();
            let inverse = f.reciprocal(weights.iter().sum());
            summed.iter_mut().for_each(|v| *v = 0.0);
            for (t, weight) in weights.iter().enumerate() {
                let share = weight * inverse;
                summed.iter_mut().zip(&values[t * lora..(t + 1) * lora]).for_each(|(s, v)| *s += share * v);
            }
            unembed.apply_rows(h * value_dim, &summed, &mut output[h * value_dim..(h + 1) * value_dim]);
        }
        self.buffers[dst].copy_from_slice(&output);
        self.quantize(dst);
        Ok(())
    }

    /// The position rotary frequency `i` follows: with three positions interleaved, the
    /// row takes every third from the second and the column from the third, as far as
    /// their sections reach; time takes the rest.
    fn frequency_position(&self, i: usize) -> u64 {
        frequency_position_in(i, self.mrope_section, &self.rope_positions)
    }

    /// The token selection the indexer at `slot` made for the latest step: the keys the
    /// attention may read, once the selection binds.
    pub fn qsa_selection(&self, slot: usize) -> Option<&[bool]> {
        self.qsa.get(slot).filter(|q| q.active).map(|q| q.selected.as_slice())
    }

    fn run_op(&mut self, op: &Op, token: u32) -> Result<(), String> {
        match op {
            Op::EmbRead { table, dst } => {
                // The given vector serves this token only.
                match self.input.take() {
                    Some(given) if given.len() == self.buffers[*dst].len() => self.buffers[*dst].copy_from_slice(&given),
                    Some(given) => return Err(format!("the input has {} values and the model expects {}", given.len(), self.buffers[*dst].len())),
                    None => {
                        let matrix = self.weights.matrix(table)?;
                        let len = self.buffers[*dst].len();
                        let row = matrix.row(token as usize, len)?;
                        self.buffers[*dst].copy_from_slice(&row);
                    }
                }
                self.quantize(*dst);
            }
            Op::Matvec { matrix, src, dst } => {
                let m = self.weights.matrix(matrix)?;
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                m.apply(x, y);
                self.quantize(*dst);
            }
            Op::Copy { src, dst } => {
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                y.copy_from_slice(x);
            }
            Op::Add { a, b, dst } => {
                let sum: Vec<f32> = self.buffers[*a].iter().zip(&self.buffers[*b]).map(|(p, q)| p + q).collect();
                self.buffers[*dst].copy_from_slice(&sum);
                self.quantize(*dst);
            }
            Op::MulElem { a, b, dst } => {
                let product: Vec<f32> = self.buffers[*a].iter().zip(&self.buffers[*b]).map(|(p, q)| p * q).collect();
                self.buffers[*dst].copy_from_slice(&product);
                self.quantize(*dst);
            }
            Op::Gelu { src, approximate, dst } => {
                let f = self.functions;
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                y.iter_mut().zip(x).for_each(|(o, v)| *o = f.gelu(*v, *approximate));
                self.quantize(*dst);
            }
            Op::Slice { src, from, dst } => {
                let length = self.buffers[*dst].len();
                let part = self.buffers[*src][*from..*from + length].to_vec();
                self.buffers[*dst].copy_from_slice(&part);
            }
            Op::Mla { slot, query, latent, rope_key, embed, unembed, heads, nope, rope, lora, value_dim, scale, dst } => {
                self.run_mla(*slot, *query, *latent, *rope_key, embed, unembed, *heads, *nope, *rope, *lora, *value_dim, *scale, *dst)?;
            }
            Op::SigmoidMoe { prefix, src, dst, experts, top_k, intermediate, shared_intermediate, scaling, normalize } => {
                self.run_sigmoid_moe(prefix, *src, *dst, *experts, *top_k, *intermediate, *shared_intermediate, *scaling, *normalize)?;
            }
            Op::SoftCap { src, cap, dst } => {
                let f = self.functions;
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                y.iter_mut().zip(x).for_each(|(o, v)| *o = f.tanh(*v / cap) * cap);
                self.quantize(*dst);
            }
            Op::Scale { src, factor, dst } => {
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                y.iter_mut().zip(x).for_each(|(o, v)| *o = v * factor);
                self.quantize(*dst);
            }
            Op::AddWeight { src, weight, dst } => {
                let w = self.floats[weight].clone();
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                y.iter_mut().zip(x).zip(&w).for_each(|((o, v), b)| *o = v + b);
                self.quantize(*dst);
            }
            Op::MulWeight { src, weight, dst } => {
                let w = self.floats[weight].clone();
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                y.iter_mut().zip(x).zip(&w).for_each(|((o, v), m)| *o = v * m);
                self.quantize(*dst);
            }
            Op::Sin { src, dst } => {
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                y.iter_mut().zip(x).for_each(|(o, v)| *o = v.sin());
                self.quantize(*dst);
            }
            Op::Asinh { src, dst } => {
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                y.iter_mut().zip(x).for_each(|(o, v)| *o = v.asinh());
                self.quantize(*dst);
            }
            Op::Silu { src, dst } => {
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                let f = self.functions;
                y.iter_mut().zip(x).for_each(|(o, v)| *o = f.silu(*v));
                self.quantize(*dst);
            }
            Op::Sigmoid { src, dst } => {
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                let f = self.functions;
                y.iter_mut().zip(x).for_each(|(o, v)| *o = f.sigmoid(*v));
                self.quantize(*dst);
            }
            Op::RmsNorm { src, weight, offset, block, dst } => {
                let w = self.floats[&format!("{weight}.weight")].clone();
                let f = self.functions;
                let epsilon = self.program.rms_epsilon as f32;
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                for (xs, ys) in x.chunks_exact(*block).zip(y.chunks_exact_mut(*block)) {
                    let mean = xs.iter().map(|v| v * v).sum::<f32>() / *block as f32;
                    let inv = f.inv_sqrt(mean + epsilon);
                    for i in 0..*block {
                        ys[i] = xs[i] * inv * (offset + w[i]);
                    }
                }
                self.quantize(*dst);
            }
            Op::SplitQueryGate { src, query, gate, block } => {
                let joined = self.buffers[*src].clone();
                for (h, pair) in joined.chunks_exact(block * 2).enumerate() {
                    self.buffers[*query][h * block..(h + 1) * block].copy_from_slice(&pair[..*block]);
                    self.buffers[*gate][h * block..(h + 1) * block].copy_from_slice(&pair[*block..]);
                }
            }
            Op::Rope { buf, block, rotary, table } => {
                let (cos, sin): (Vec<f32>, Vec<f32>) = self.inverse_freq[*table]
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        let position = self.frequency_position(i) as f32;
                        ((position * f).cos(), (position * f).sin())
                    })
                    .unzip();
                let half = rotary / 2;
                for head in self.buffers[*buf].chunks_exact_mut(*block) {
                    let original: Vec<f32> = head[..*rotary].to_vec();
                    for i in 0..half {
                        // rotate_half(x) = (-x2, x1), and cos/sin repeat over both halves.
                        head[i] = original[i] * cos[i] - original[half + i] * sin[i];
                        head[half + i] = original[half + i] * cos[i] + original[i] * sin[i];
                    }
                }
                self.quantize(*buf);
            }
            Op::KvAppend { slot, key, value, window } => {
                let (k, v) = (self.buffers[*key].clone(), self.buffers[*value].clone());
                let kv = &mut self.kv[*slot];
                kv.keys.extend_from_slice(&k);
                kv.values.extend_from_slice(&v);
                if let Some(limit) = window {
                    let excess = (kv.keys.len() / kv.width).saturating_sub(*limit) * kv.width;
                    kv.keys.drain(..excess);
                    kv.values.drain(..excess);
                }
            }
            Op::AttnSum { slot, query, head_dim, scale_dim, heads, kv_heads, softcap, dst, .. } => {
                let kv = &self.kv[*slot];
                let group = heads / kv_heads;
                let scale = 1.0 / (*scale_dim as f32).sqrt();
                let tokens = kv.keys.len() / kv.width;
                let q = &self.buffers[*query];
                let f = self.functions;
                let results: Vec<Vec<f32>> = (0..*heads)
                    .into_par_iter()
                    .map(|h| {
                        let kv_head = h / group;
                        let qh = &q[h * head_dim..(h + 1) * head_dim];
                        let mut scores = vec![0f32; tokens];
                        for (t, s) in scores.iter_mut().enumerate() {
                            let key = &kv.keys[t * kv.width + kv_head * head_dim..t * kv.width + (kv_head + 1) * head_dim];
                            *s = qh.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale;
                            if let Some(cap) = softcap {
                                *s = f.tanh(*s / cap) * cap;
                            }
                        }
                        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0f32;
                        for s in scores.iter_mut() {
                            *s = f.exp(*s - top);
                            sum += *s;
                        }
                        let inverse = f.reciprocal(sum);
                        let mut out = vec![0f32; *head_dim];
                        for (t, s) in scores.iter().enumerate() {
                            let p = s * inverse;
                            let value = &kv.values[t * kv.width + kv_head * head_dim..t * kv.width + (kv_head + 1) * head_dim];
                            out.iter_mut().zip(value).for_each(|(o, v)| *o += p * v);
                        }
                        out
                    })
                    .collect();
                for (h, r) in results.iter().enumerate() {
                    self.buffers[*dst][h * head_dim..(h + 1) * head_dim].copy_from_slice(r);
                }
                self.quantize(*dst);
            }
            Op::Dconv { slot, weight, src, dst } => {
                let w = &self.floats[&format!("{weight}.weight")];
                let (dim, kernel) = self.program.conv_slots[*slot];
                let input = self.buffers[*src].clone();
                let state = &mut self.conv[*slot];
                let output = &mut self.buffers[*dst];
                let history = kernel - 1;
                for c in 0..dim {
                    let taps = &w[c * kernel..(c + 1) * kernel];
                    let mut y = taps[history] * input[c];
                    for t in 0..history {
                        y += taps[t] * state[t * dim + c];
                    }
                    output[c] = y;
                }
                state.copy_within(dim.., 0);
                let keep = dim * (history - 1);
                state[keep..keep + dim].copy_from_slice(&input);
                self.quantize(*dst);
            }
            Op::DeltaStep { slot, mixed, a, b, a_log, dt_bias, key_dim, key_heads, value_dim, value_heads, dst } => {
                self.delta_step(*slot, *mixed, *a, *b, a_log, dt_bias, *key_dim, *key_heads, *value_dim, *value_heads, *dst);
            }
            Op::Concat { a, b, dst } => {
                let joined: Vec<f32> = self.buffers[*a].iter().chain(&self.buffers[*b]).copied().collect();
                self.buffers[*dst].copy_from_slice(&joined);
            }
            Op::Moe { prefix, src, dst, experts, top_k, intermediate, shared_intermediate } => {
                self.run_moe(prefix, *src, *dst, *experts, *top_k, *intermediate, *shared_intermediate)?;
            }
            Op::LayerNorm { src, weight, block, dst } => {
                let (w, b) = (self.floats[&format!("{weight}.weight")].clone(), self.floats[&format!("{weight}.bias")].clone());
                let f = self.functions;
                let epsilon = self.program.rms_epsilon as f32;
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                for (xs, ys) in x.chunks_exact(*block).zip(y.chunks_exact_mut(*block)) {
                    let mean = xs.iter().sum::<f32>() / *block as f32;
                    let variance = xs.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / *block as f32;
                    let inv = f.inv_sqrt(variance + epsilon);
                    for i in 0..*block {
                        ys[i] = (xs[i] - mean) * inv * w[i] + b[i];
                    }
                }
                self.quantize(*dst);
            }
            Op::LoadRow { store, dst } => {
                let width = self.buffers[*dst].len();
                let row = self.buffers[*store][token as usize * width..][..width].to_vec();
                self.buffers[*dst].copy_from_slice(&row);
            }
            Op::StoreRow { src, store } => {
                let row = self.buffers[*src].clone();
                self.buffers[*store][token as usize * row.len()..][..row.len()].copy_from_slice(&row);
            }
            Op::LoadRows { store, dst, offsets } => {
                let width = self.buffers[*dst].len() / offsets.len();
                let rows: Vec<f32> = offsets.iter().flat_map(|o| self.buffers[*store][(token as usize + o) * width..][..width].to_vec()).collect();
                self.buffers[*dst].copy_from_slice(&rows);
            }
            Op::GroupNorm { src, sums, squares, count, weight, groups, dst } => {
                let (w, b) = (self.floats[&format!("{weight}.weight")].clone(), self.floats[&format!("{weight}.bias")].clone());
                let (sums, squares, x) = (self.buffers[*sums].clone(), self.buffers[*squares].clone(), self.buffers[*src].clone());
                let per = x.len() / groups;
                let f = self.functions;
                for (i, y) in self.buffers[*dst].iter_mut().enumerate() {
                    let g = i / per;
                    let mean = sums[g] / *count as f32;
                    let inv = f.inv_sqrt(squares[g] / *count as f32 - mean * mean + 1e-6);
                    *y = (x[i] - mean) * inv * w[i] + b[i];
                }
                self.quantize(*dst);
            }
            Op::RmsGated { src, z, weight, block, gate, dst } => {
                let w = self.floats[&format!("{weight}.weight")].clone();
                let zs = self.buffers[*z].clone();
                let f = self.functions;
                let sigmoid = matches!(gate, GateFn::Sigmoid);
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                for (h, (xs, ys)) in x.chunks_exact(*block).zip(y.chunks_exact_mut(*block)).enumerate() {
                    let mean = xs.iter().map(|v| v * v).sum::<f32>() / *block as f32;
                    let inv = f.inv_sqrt(mean + EPS);
                    for i in 0..*block {
                        let g = zs[h * block + i];
                        let activated = if sigmoid { f.sigmoid(g) } else { f.silu(g) };
                        ys[i] = w[i] * xs[i] * inv * activated;
                    }
                }
                self.quantize(*dst);
            }
            Op::StreamInit { src, dst, hc_count } => {
                let emb = self.buffers[*src].clone();
                let len = emb.len();
                for s in 0..*hc_count {
                    self.buffers[*dst][s * len..(s + 1) * len].copy_from_slice(&emb);
                }
            }
            Op::HyperMix { src, norm, down, up, inject, hc_count, hidden, lowrank, mixed, gains } => {
                self.run_hyper_mix(*src, norm, down, up, inject.as_deref(), *hc_count, *hidden, *lowrank, *mixed, *gains)?;
            }
            Op::HyperWrite { streams, branch, gains, hidden, dst, .. } => {
                self.run_hyper_write(*streams, *branch, *gains, *hidden, *dst);
            }
            Op::StreamMatvec { matrix, src, dst, hc_count, hidden } => {
                let m = self.weights.matrix(matrix)?;
                let (x, y) = pair(&mut self.buffers, *src, *dst);
                for s in 0..*hc_count {
                    m.apply(&x[s * *hidden..(s + 1) * *hidden], &mut y[s * *hidden..(s + 1) * *hidden]);
                }
                self.quantize(*dst);
            }
            Op::StreamBroadcastAdd { embed, streams, hidden, dst } => {
                let e = self.buffers[*embed].clone();
                let (s, d) = pair(&mut self.buffers, *streams, *dst);
                for (i, o) in d.iter_mut().enumerate() {
                    *o = s[i] + e[i % *hidden];
                }
                self.quantize(*dst);
            }
            Op::Ple { .. } => {
                self.run_ple(op, token)?;
            }
            Op::QsaIndex { .. } => {
                self.run_qsa_index(op)?;
            }
            Op::QsaAttn { slot, query, head_dim, scale_dim, heads, kv_heads, softcap, index, dst } => {
                let (slot, query, head_dim, scale_dim, heads, kv_heads, index, dst) = (*slot, *query, *head_dim, *scale_dim, *heads, *kv_heads, *index, *dst);
                let softcap = *softcap;
                let kv = &self.kv[slot];
                let state = &self.qsa[index];
                let tokens = kv.keys.len() / kv.width;
                // The keys the indexer selected, or every causal key while it does not
                // bind: the selection is the same arithmetic, over a smaller set.
                let allowed: Vec<usize> = if state.active && state.selected.len() == tokens {
                    (0..tokens).filter(|t| state.selected[*t]).collect()
                } else {
                    (0..tokens).collect()
                };
                let group = heads / kv_heads;
                let scale = 1.0 / (scale_dim as f32).sqrt();
                let q = &self.buffers[query];
                let f = self.functions;
                let results: Vec<Vec<f32>> = (0..heads)
                    .into_par_iter()
                    .map(|h| {
                        let kv_head = h / group;
                        let qh = &q[h * head_dim..(h + 1) * head_dim];
                        let scores: Vec<f32> = allowed
                            .iter()
                            .map(|&t| {
                                let key = &kv.keys[t * kv.width + kv_head * head_dim..t * kv.width + (kv_head + 1) * head_dim];
                                let mut s = qh.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale;
                                if let Some(cap) = softcap {
                                    s = f.tanh(s / cap) * cap;
                                }
                                s
                            })
                            .collect();
                        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let weights: Vec<f32> = scores.iter().map(|s| f.exp(*s - top)).collect();
                        let sum: f32 = weights.iter().sum();
                        let inverse = f.reciprocal(sum);
                        let mut out = vec![0f32; head_dim];
                        for (t, w) in allowed.iter().zip(&weights) {
                            let p = *w * inverse;
                            let value = &kv.values[t * kv.width + kv_head * head_dim..t * kv.width + (kv_head + 1) * head_dim];
                            out.iter_mut().zip(value).for_each(|(o, v)| *o += p * v);
                        }
                        out
                    })
                    .collect();
                for (h, r) in results.iter().enumerate() {
                    self.buffers[dst][h * head_dim..(h + 1) * head_dim].copy_from_slice(r);
                }
                self.quantize(dst);
            }
        }
        Ok(())
    }

    /// Qwen Sparse Attention's indexer for one step: project, normalize and rotate the
    /// queries, cache the raw key, pool the completed blocks of the key history, and keep
    /// the top blocks by the summed positive head scores, widened to tokens and joined
    /// with the incomplete tail. While the history holds no more complete blocks than the
    /// budget, the selection does not bind and the attention reads every causal key.
    fn run_qsa_index(&mut self, op: &Op) -> Result<(), String> {
        let Op::QsaIndex { prefix, src, slot, heads, head_dim, ratio, topk, q_norm, k_norm } = op else { unreachable!() };
        let (src, slot, heads, head_dim, ratio, topk) = (*src, *slot, *heads, *head_dim, *ratio, *topk);
        let f = self.functions;
        let eps = self.program.rms_epsilon as f32;

        // The projection: query heads, then the one key head, cached raw.
        let m = self.weights.matrix(&format!("{prefix}.index_qk_proj"))?;
        let qk = {
            let x = &self.buffers[src];
            let mut v = vec![0f32; (heads + 1) * head_dim];
            m.apply(x, &mut v);
            v
        };
        {
            let state = &mut self.qsa[slot];
            state.keys.extend_from_slice(&qk[heads * head_dim..]);
            state.positions.push(self.rope_positions);
        }

        // The queries: each head normalized, then rotated at the token's position.
        let qw = self.floats[&format!("{q_norm}.weight")].clone();
        let mut queries = vec![vec![0f32; head_dim]; heads];
        for h in 0..heads {
            let raw = &qk[h * head_dim..(h + 1) * head_dim];
            let mean = raw.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
            let inv = f.inv_sqrt(mean + eps);
            queries[h] = raw.iter().zip(&qw).map(|(r, w)| r * inv * (1.0 + w)).collect();
            rotate_at(&mut queries[h], &self.inverse_freq[0], self.mrope_section, self.rope_positions);
        }

        let state = &mut self.qsa[slot];
        let tokens = state.keys.len() / head_dim;
        let complete = tokens / ratio;
        if complete <= topk {
            // No more complete blocks than the budget: every key is read, the selection
            // does not bind.
            state.active = false;
            return Ok(());
        }

        // The pooled keys: each complete block's mean, normalized and rotated at its
        // first token's position, scored against every query head.
        let kw = self.floats[&format!("{k_norm}.weight")].clone();
        let mut scores = vec![0f32; complete];
        for (b, score) in scores.iter_mut().enumerate() {
            let mut pooled = vec![0f32; head_dim];
            for r in 0..ratio {
                let key = &state.keys[(b * ratio + r) * head_dim..(b * ratio + r + 1) * head_dim];
                for (p, &k) in pooled.iter_mut().zip(key) {
                    *p += k;
                }
            }
            pooled.iter_mut().for_each(|v| *v /= ratio as f32);
            let mean = pooled.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
            let inv = f.inv_sqrt(mean + eps);
            let normalized: Vec<f32> = pooled.iter().zip(&kw).map(|(p, w)| p * inv * (1.0 + w)).collect();
            pooled = normalized;
            rotate_at(&mut pooled, &self.inverse_freq[0], self.mrope_section, state.positions[b * ratio]);
            for q in queries.iter() {
                let dot: f32 = q.iter().zip(&pooled).map(|(a, b)| a * b).sum();
                *score += dot.max(0.0);
            }
        }
        scores.iter_mut().for_each(|v| *v /= (head_dim as f32).sqrt());

        // The top blocks — ties to the lower index — widened to their tokens, and the
        // incomplete tail after them.
        let mut order: Vec<usize> = (0..complete).collect();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
        let mut selected = vec![false; tokens];
        for b in order.iter().take(topk) {
            for r in 0..ratio {
                selected[b * ratio + r] = true;
            }
        }
        selected[complete * ratio..].fill(true);
        state.selected = selected;
        state.active = true;
        Ok(())
    }

    /// Qwen4's per-layer n-gram embedding: hash the token history into one row per head
    /// of the sharded table, project the joined rows into keys and values, gate the values
    /// per residual stream, convolve them with a dilated depthwise convolution, and hand
    /// back the gated values plus the convolution's output.
    fn run_ple(&mut self, op: &Op, token: u32) -> Result<(), String> {
        let Op::Ple { prefix, src, dst, slot, ngram_size, heads, embed_dim, hidden, hc_count, kernel, dilation, .. } = op else { unreachable!() };
        let (src, dst, slot) = (*src, *dst, *slot);
        let (ngram_size, heads, embed_dim, hidden, hc_count, kernel, dilation) = (*ngram_size, *heads, *embed_dim, *hidden, *hc_count, *kernel, *dilation);
        let f = self.functions;
        let eps = self.program.rms_epsilon as f32;

        // The token history with the current token, and its shifted views: a shift fills
        // with the end-of-sequence token before the segment the token belongs to — the
        // segment starts after the last end-of-sequence token strictly before it.
        let mut history = self.ple[slot].history.clone();
        let eos = self.ple[slot].eos;
        history.push(token as i64);
        let mut shifted = vec![vec![eos; history.len()]; ngram_size];
        for (s, row) in shifted.iter_mut().enumerate() {
            let mut segment_start = 0i64;
            for (p, &t) in history.iter().enumerate() {
                let source = p as i64 - s as i64;
                if source >= 0 && p as i64 - segment_start >= s as i64 {
                    row[p] = history[source as usize];
                }
                if t == eos {
                    segment_start = p as i64 + 1;
                }
            }
        }

        // One row per head: the hash of the last `ngram` tokens, within the head's slice
        // of the joined table, read from the shard that holds it.
        let dim = embed_dim / heads;
        let mut emb = vec![0f32; embed_dim];
        let per_ngram = heads / (ngram_size - 1);
        let last = history.len() - 1;
        {
            let state = &self.ple[slot];
            for ngram in 2..=ngram_size {
                let start = (ngram - 2) * per_ngram;
                let mut mixed = shifted[0][last] * state.multipliers[0];
                for (row, &multiplier) in shifted[1..ngram].iter().zip(&state.multipliers[1..ngram]) {
                    mixed ^= row[last] * multiplier;
                }
                for j in 0..per_ngram {
                    let h = start + j;
                    let row = mixed % state.sizes[h] + state.offsets[h];
                    let shard = state.shard_offsets.partition_point(|&start| start <= row as usize) - 1;
                    let m = self.weights.matrix(&state.shard_names[shard])?;
                    let values = m.row(row as usize - state.shard_offsets[shard], dim)?;
                    emb[h * dim..(h + 1) * dim].copy_from_slice(&values.iter().map(|v| v * state.scale).collect::<Vec<_>>());
                }
            }
        }

        // The grouped norm the keys and the streams take, with the weights centred at one.
        let normed = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let mut out = vec![0f32; x.len()];
            for (g, chunk) in x.chunks_exact(hidden).enumerate() {
                let mean = chunk.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
                let inv = f.inv_sqrt(mean + eps);
                for (j, (o, &c)) in out[g * hidden..(g + 1) * hidden].iter_mut().zip(chunk).enumerate() {
                    *o = c * inv * (1.0 + w[g * hidden + j]);
                }
            }
            out
        };
        let keys = {
            let m = self.weights.matrix(&format!("{prefix}.key_proj"))?;
            let mut v = vec![0f32; hc_count * hidden];
            m.apply(&emb, &mut v);
            v
        };
        let keys = normed(&keys, &self.floats[&format!("{prefix}.norm_key.weight")]);
        let queries = {
            let streams = self.buffers[src].clone();
            normed(&streams, &self.floats[&format!("{prefix}.norm_query.weight")])
        };
        let values = {
            let m = self.weights.matrix(&format!("{prefix}.value_proj"))?;
            let mut v = vec![0f32; hidden];
            m.apply(&emb, &mut v);
            v
        };

        // Each stream gates the values with a signed root of its keys' dot with the
        // residual stream it reads.
        let mut gated = vec![0f32; hc_count * hidden];
        for s in 0..hc_count {
            let dot: f32 = keys[s * hidden..(s + 1) * hidden].iter().zip(&queries[s * hidden..(s + 1) * hidden]).map(|(a, b)| a * b).sum();
            let g = dot / (hidden as f32).sqrt();
            let g = g.signum() * g.abs().max(1e-6).sqrt();
            let sigmoid = f.sigmoid(g);
            for j in 0..hidden {
                gated[s * hidden + j] = sigmoid * values[j];
            }
        }
        let normed = normed(&gated, &self.floats[&format!("{prefix}.norm_conv.weight")]);

        // The dilated depthwise convolution over the state and this token's values, and
        // the state that carries the next token's.
        let channels = hc_count * hidden;
        let state_rows = (kernel - 1) * dilation;
        let w = &self.floats[&format!("{prefix}.conv1d.weight")];
        let mut out = vec![0f32; channels];
        let state = &mut self.ple[slot];
        for c in 0..channels {
            let mut acc = 0f32;
            for i in 0..kernel {
                let row = i * dilation;
                let v = if row < state_rows { state.conv[row * channels + c] } else { normed[row - state_rows] };
                acc += v * w[c * kernel + i];
            }
            out[c] = f.silu(acc);
        }
        state.conv.copy_within(channels.., 0);
        state.conv[(state_rows - 1) * channels..].copy_from_slice(&normed);
        state.history = history[history.len() - (ngram_size - 1)..].to_vec();

        let added: Vec<f32> = gated.iter().zip(&out).map(|(a, b)| a + b).collect();
        self.buffers[dst].copy_from_slice(&added);
        self.quantize(dst);
        Ok(())
    }

    /// Qwen4's gated-residual mixture: a grouped RMS norm of the streams, a low-rank
    /// sigmoid gate, and the mean over streams of the gated streams; with `inject`, the
    /// per-stream gains a sub-block's output is written back with.
    #[allow(clippy::too_many_arguments)]
    fn run_hyper_mix(&mut self, src: usize, norm: &str, down: &str, up: &str, inject: Option<&str>, hc_count: usize, hidden: usize, lowrank: usize, mixed: usize, gains: Option<usize>) -> Result<(), String> {
        let f = self.functions;
        let eps = self.program.rms_epsilon as f32;
        let streams = self.buffers[src].clone();
        let w = self.floats[&format!("{norm}.weight")].clone();
        let mut normed = vec![0f32; streams.len()];
        for (g, chunk) in streams.chunks_exact(hidden).enumerate() {
            let mean = chunk.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
            let inv = f.inv_sqrt(mean + eps);
            for (j, (o, &c)) in normed[g * hidden..(g + 1) * hidden].iter_mut().zip(chunk).enumerate() {
                *o = c * inv * (1.0 + w[g * hidden + j]);
            }
        }
        let mix_low = {
            let m = self.weights.matrix(down)?;
            let mut v = vec![0f32; lowrank];
            m.apply(&normed, &mut v);
            v.iter_mut().for_each(|x| *x = f.silu(*x / hc_count as f32));
            v
        };
        let mix = {
            let m = self.weights.matrix(up)?;
            let mut v = vec![0f32; streams.len()];
            m.apply(&mix_low, &mut v);
            v.iter_mut().for_each(|x| *x = f.sigmoid(*x));
            v
        };
        let mut out = vec![0f32; hidden];
        for s in 0..hc_count {
            for j in 0..hidden {
                out[j] += mix[s * hidden + j] * normed[s * hidden + j];
            }
        }
        out.iter_mut().for_each(|v| *v /= hc_count as f32);
        self.buffers[mixed].copy_from_slice(&out);
        self.quantize(mixed);
        if let (Some(inject_name), Some(gains_dst)) = (inject, gains) {
            let inj = {
                let m = self.weights.matrix(inject_name)?;
                let mut v = vec![0f32; hc_count];
                m.apply(&normed, &mut v);
                v
            };
            let mut g = vec![0f32; hc_count];
            for (s, x) in g.iter_mut().zip(&inj) {
                *s = 2.0 * f.sigmoid(*x / hc_count as f32);
            }
            self.buffers[gains_dst].copy_from_slice(&g);
            self.quantize(gains_dst);
        }
        Ok(())
    }

    /// Write a sub-block's output back into the streams: each stream gains `gains[s] · branch`.
    fn run_hyper_write(&mut self, streams: usize, branch: usize, gains: usize, hidden: usize, dst: usize) {
        let (s, b, g) = (&self.buffers[streams], &self.buffers[branch], &self.buffers[gains]);
        let mut out = vec![0f32; s.len()];
        for (i, o) in out.iter_mut().enumerate() {
            *o = s[i] + g[i / hidden] * b[i % hidden];
        }
        self.buffers[dst].copy_from_slice(&out);
        self.quantize(dst);
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_step(&mut self, slot: usize, mixed: usize, a: usize, b: usize, a_log: &str, dt_bias: &str, key_dim: usize, key_heads: usize, value_dim: usize, value_heads: usize, dst: usize) {
        let m = &self.buffers[mixed];
        let key_len = key_dim * key_heads;
        let (query, key, value) = (&m[..key_len], &m[key_len..2 * key_len], &m[2 * key_len..]);
        let ratio = value_heads / key_heads;
        let log_a = &self.floats[a_log];
        let bias = &self.floats[dt_bias];
        let f = self.functions;
        let beta: Vec<f32> = self.buffers[b].iter().map(|v| f.sigmoid(*v)).collect();
        let decay: Vec<f32> = self.buffers[a]
            .iter()
            .enumerate()
            .map(|(h, v)| f.exp(-log_a[h].exp() * f.softplus(v + bias[h])))
            .collect();

        let normalize = |x: &[f32]| -> Vec<f32> {
            let inv = f.inv_sqrt(x.iter().map(|v| v * v).sum::<f32>() + EPS);
            x.iter().map(|v| v * inv).collect()
        };
        let q_heads: Vec<Vec<f32>> = query.chunks_exact(key_dim).map(|c| {
            let scale = (key_dim as f32).sqrt();
            normalize(c).into_iter().map(|v| v / scale).collect()
        }).collect();
        let k_heads: Vec<Vec<f32>> = key.chunks_exact(key_dim).map(normalize).collect();

        let state = &mut self.delta[slot];
        let cell = key_dim * value_dim;
        let outputs: Vec<Vec<f32>> = state
            .par_chunks_exact_mut(cell)
            .enumerate()
            .map(|(h, s)| {
                let q = &q_heads[h / ratio];
                let k = &k_heads[h / ratio];
                let v = &value[h * value_dim..(h + 1) * value_dim];
                s.iter_mut().for_each(|x| *x *= decay[h]);
                let mut memory = vec![0f32; value_dim];
                for (i, row) in s.chunks_exact(value_dim).enumerate() {
                    memory.iter_mut().zip(row).for_each(|(m, x)| *m += x * k[i]);
                }
                let delta: Vec<f32> = v.iter().zip(&memory).map(|(a, b)| (a - b) * beta[h]).collect();
                for (i, row) in s.chunks_exact_mut(value_dim).enumerate() {
                    row.iter_mut().zip(&delta).for_each(|(x, d)| *x += k[i] * d);
                }
                let mut out = vec![0f32; value_dim];
                for (i, row) in s.chunks_exact(value_dim).enumerate() {
                    out.iter_mut().zip(row).for_each(|(o, x)| *o += x * q[i]);
                }
                out
            })
            .collect();
        for (h, r) in outputs.iter().enumerate() {
            self.buffers[dst][h * value_dim..(h + 1) * value_dim].copy_from_slice(r);
        }
        match self.numeric {
            Numeric::Float => {}
            Numeric::Fixed { state_bits, state_frac, .. } => {
                round_fixed(&mut self.delta[slot], state_bits, state_frac, &mut self.saturated);
            }
            Numeric::Block { state_bits, .. } => {
                let cell = key_dim * value_dim;
                self.delta[slot].chunks_exact_mut(cell).for_each(|head| round_block(head, state_bits));
            }
        }
        self.quantize(dst);
    }
}

fn pair(buffers: &mut [Vec<f32>], src: usize, dst: usize) -> (&[f32], &mut [f32]) {
    if src < dst {
        let (left, right) = buffers.split_at_mut(dst);
        (&left[src], &mut right[0])
    } else {
        let (left, right) = buffers.split_at_mut(src);
        (&right[0], &mut left[dst])
    }
}

