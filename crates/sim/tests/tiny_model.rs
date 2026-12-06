//! A complete Qwen3.5-shaped model, weights and all, executed on the gates.

use compiler::compile_qwen3_5;
use netlist::block::tables;
use netlist::demo::read_block_value;
use netlist::{die_design, DieConfig, Microprogram, Simulator};
use sim::lower::{Layout, ENTRY_DRAFT, ENTRY_DRAFT_LOGITS, ENTRY_FEED_FROM_MAIN, ENTRY_LOGITS, ENTRY_TOKEN};
use sim::{ExactEngine, Engine, Numeric, Weights};
use std::path::Path;

mod common;
use chip_trace::board::{loaded_die, run_joined};
use common::*;

fn make_moe_checkpoint(dir: &Path) {
    let mut rng = Rng(0x0FED_CBA9_8765_4321);
    let mut w = Writer::default();
    w.matrix("model.embed_tokens", 8, 8, &mut rng);
    w.matrix("lm_head", 8, 8, &mut rng);
    w.floats("model.norm.weight", &[1.0; 8]);
    let p = |s: &str| format!("model.layers.0.{s}");
    w.floats(&p("input_layernorm.weight"), &[1.0; 8]);
    w.floats(&p("post_attention_layernorm.weight"), &[1.0; 8]);
    w.matrix(&p("self_attn.q_proj"), 32, 8, &mut rng);
    w.matrix(&p("self_attn.k_proj"), 8, 8, &mut rng);
    w.matrix(&p("self_attn.v_proj"), 8, 8, &mut rng);
    w.matrix(&p("self_attn.o_proj"), 8, 16, &mut rng);
    w.floats(&p("self_attn.q_norm.weight"), &[1.0; 8]);
    w.floats(&p("self_attn.k_norm.weight"), &[1.0; 8]);
    w.matrix(&p("mlp.gate"), 4, 8, &mut rng);
    w.matrix(&p("mlp.switch_mlp.gate_proj"), 32, 8, &mut rng);
    w.matrix(&p("mlp.switch_mlp.up_proj"), 32, 8, &mut rng);
    w.matrix(&p("mlp.switch_mlp.down_proj"), 32, 8, &mut rng);
    w.matrix(&p("mlp.shared_expert.gate_proj"), 8, 8, &mut rng);
    w.matrix(&p("mlp.shared_expert.up_proj"), 8, 8, &mut rng);
    w.matrix(&p("mlp.shared_expert.down_proj"), 8, 8, &mut rng);
    w.matrix(&p("mlp.shared_expert_gate"), 1, 8, &mut rng);
    w.write(&dir.join("model.safetensors"));
}

/// A two-layer Qwen4 (one Gated DeltaNet, one full attention) with the gated residual
/// streams, small enough to build and run in a test. The MTP head is written but only
/// compiled when `mtp_num_hidden_layers` is set to 1; no n-gram embedding: it is not
/// compiled yet. hidden 8, vocab 16, query 16, kv 8, conv_dim 48,
/// value_dim 16, 4 experts of 8, hc_count 2, lowrank 8, streams 16.
fn qwen4_tiny_config() -> String {
    serde_json::json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 8, "vocab_size": 16,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "linear_num_key_heads": 2, "linear_key_head_dim": 8,
            "linear_num_value_heads": 2, "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "num_experts": 4, "num_experts_per_tok": 2,
            "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8,
            "hc_count": 2, "hc_lowrank": 8,
            "layer_types": ["linear_attention", "full_attention"],
            "full_attention_interval": 2, "num_hidden_layers": 2,
            "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.25,
            "rope_parameters": { "rope_theta": 10000.0 },
            "max_position_embeddings": 64, "rms_norm_eps": 1e-6,
            "mtp_num_hidden_layers": 0
        }
    })
    .to_string()
}

/// The tiny Qwen4 with Qwen Sparse Attention on its full-attention layer: two query
/// heads of 8 over one key head, blocks of two keys, a budget of one block — the
/// selection binds at the fourth token.
fn qwen4_qsa_config() -> String {
    qwen4_tiny_config().replace(
        r#""mtp_num_hidden_layers":0"#,
        r#""mtp_num_hidden_layers":0,"indexer_n_heads":2,"indexer_head_dim":8,"indexer_budget":2,"indexer_compress_ratio":2"#,
    )
}

/// The tiny Qwen4 with its n-gram embedding at layer 0 (`ple_layer_ids` is one-indexed):
/// two heads of 8, a table of two shards of 12 rows, an eos of 15.
fn qwen4_ple_config() -> String {
    qwen4_tiny_config().replace(
        r#""mtp_num_hidden_layers":0"#,
        r#""mtp_num_hidden_layers":0,"ngram_size":3,"heads_per_ngram":1,"ple_layer_ids":[1],"ple_embed_dim":16,"ple_conv_kernel_size":4,"eos_token_id":15"#,
    )
}

fn make_qwen4_checkpoint(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let mut rng = Rng(0x0FEE_CBA9_8765_4321);
    let mut w = Writer::default();
    w.matrix("model.embed_tokens", 16, 8, &mut rng);
    w.matrix("lm_head", 16, 8, &mut rng);
    for l in 0..2 {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        // The two gated residual connections of this layer.
        for n in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let h = p(n);
            w.floats(&format!("{h}.hc_norm.weight"), &[1.0; 16]);
            w.matrix(&format!("{h}.input_mix_weight_down"), 8, 16, &mut rng);
            w.matrix(&format!("{h}.input_mix_weight_up"), 16, 8, &mut rng);
            w.matrix(&format!("{h}.block_inject_weight"), 2, 16, &mut rng);
        }
        // The mixture of experts.
        w.matrix(&p("mlp.gate"), 4, 8, &mut rng);
        w.matrix(&p("mlp.switch_mlp.gate_proj"), 32, 8, &mut rng);
        w.matrix(&p("mlp.switch_mlp.up_proj"), 32, 8, &mut rng);
        w.matrix(&p("mlp.switch_mlp.down_proj"), 32, 8, &mut rng);
        w.matrix(&p("mlp.shared_expert.gate_proj"), 8, 8, &mut rng);
        w.matrix(&p("mlp.shared_expert.up_proj"), 8, 8, &mut rng);
        w.matrix(&p("mlp.shared_expert.down_proj"), 8, 8, &mut rng);
        w.matrix(&p("mlp.shared_expert_gate"), 1, 8, &mut rng);
        if l == 0 {
            // Gated DeltaNet.
            w.matrix(&p("linear_attn.in_proj_qkv"), 48, 8, &mut rng);
            w.matrix(&p("linear_attn.in_proj_z"), 16, 8, &mut rng);
            w.matrix(&p("linear_attn.in_proj_a"), 2, 8, &mut rng);
            w.matrix(&p("linear_attn.in_proj_b"), 2, 8, &mut rng);
            w.floats(&format!("{}.weight", p("linear_attn.conv1d")), &[0.1; 192]);
            w.floats(&p("linear_attn.A_log"), &[0.0; 2]);
            w.floats(&p("linear_attn.dt_bias"), &[0.0; 2]);
            w.floats(&format!("{}.weight", p("linear_attn.norm")), &[1.0; 16]);
            w.matrix(&p("linear_attn.out_proj"), 8, 16, &mut rng);
        } else {
            // Full attention with an output gate.
            w.matrix(&p("self_attn.q_proj"), 32, 8, &mut rng);
            w.matrix(&p("self_attn.k_proj"), 8, 8, &mut rng);
            w.matrix(&p("self_attn.v_proj"), 8, 8, &mut rng);
            w.matrix(&p("self_attn.o_proj"), 8, 16, &mut rng);
            w.floats(&format!("{}.weight", p("self_attn.q_norm")), &[1.0; 8]);
            w.floats(&format!("{}.weight", p("self_attn.k_norm")), &[1.0; 8]);
        }
    }
    // The mixer that combines the streams for the head.
    w.floats("model.hyper_connection_mixer.hc_norm.weight", &[1.0; 16]);
    w.matrix("model.hyper_connection_mixer.input_mix_weight_down", 8, 16, &mut rng);
    w.matrix("model.hyper_connection_mixer.input_mix_weight_up", 16, 8, &mut rng);
    // The MTP draft head: the fused input, one attention layer inside the streams, the
    // mixer, and the shared vocabulary head.
    w.floats("mtp.pre_fc_norm_embedding.weight", &[1.0; 8]);
    w.floats("mtp.pre_fc_norm_hidden.weight", &[1.0; 16]);
    w.matrix("mtp.fc_embedding", 8, 8, &mut rng);
    w.matrix("mtp.fc_hidden", 8, 8, &mut rng);
    let p = |s: &str| format!("mtp.layers.0.{s}");
    for n in ["attn_hyper_connection", "mlp_hyper_connection"] {
        let h = p(n);
        w.floats(&format!("{h}.hc_norm.weight"), &[1.0; 16]);
        w.matrix(&format!("{h}.input_mix_weight_down"), 8, 16, &mut rng);
        w.matrix(&format!("{h}.input_mix_weight_up"), 16, 8, &mut rng);
        w.matrix(&format!("{h}.block_inject_weight"), 2, 16, &mut rng);
    }
    w.matrix(&p("mlp.gate"), 4, 8, &mut rng);
    w.matrix(&p("mlp.switch_mlp.gate_proj"), 32, 8, &mut rng);
    w.matrix(&p("mlp.switch_mlp.up_proj"), 32, 8, &mut rng);
    w.matrix(&p("mlp.switch_mlp.down_proj"), 32, 8, &mut rng);
    w.matrix(&p("mlp.shared_expert.gate_proj"), 8, 8, &mut rng);
    w.matrix(&p("mlp.shared_expert.up_proj"), 8, 8, &mut rng);
    w.matrix(&p("mlp.shared_expert.down_proj"), 8, 8, &mut rng);
    w.matrix(&p("mlp.shared_expert_gate"), 1, 8, &mut rng);
    w.matrix(&p("self_attn.q_proj"), 32, 8, &mut rng);
    w.matrix(&p("self_attn.k_proj"), 8, 8, &mut rng);
    w.matrix(&p("self_attn.v_proj"), 8, 8, &mut rng);
    w.matrix(&p("self_attn.o_proj"), 8, 16, &mut rng);
    w.floats(&format!("{}.weight", p("self_attn.q_norm")), &[1.0; 8]);
    w.floats(&format!("{}.weight", p("self_attn.k_norm")), &[1.0; 8]);
    w.floats("mtp.hyper_connection_mixer.hc_norm.weight", &[1.0; 16]);
    w.matrix("mtp.hyper_connection_mixer.input_mix_weight_down", 8, 16, &mut rng);
    w.matrix("mtp.hyper_connection_mixer.input_mix_weight_up", 16, 8, &mut rng);
    // The n-gram embedding of layer 0, only compiled when the config asks for it: the
    // hash metadata as the checkpoint stores it, a table in two shards of twelve rows,
    // and the projections, norms and convolution of the PLE layer.
    let ints = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let q = "model.layers.0.ple";
    w.tensor(&format!("{q}.ple_embedding.layer_multipliers"), "I64", &[3], ints(&[5, 7, 11]));
    w.tensor(&format!("{q}.ple_embedding.ngram_heads_offsets"), "I64", &[2], ints(&[0, 13]));
    w.tensor(&format!("{q}.ple_embedding.ngram_heads_vocab_sizes"), "I64", &[2], ints(&[13, 11]));
    w.floats(&format!("{q}.ple_embedding.ngram_embedding.weight_scale"), &[1.0]);
    w.matrix(&format!("{q}.ple_embedding.ngram_embedding.shards.0"), 12, 8, &mut rng);
    w.matrix(&format!("{q}.ple_embedding.ngram_embedding.shards.1"), 12, 8, &mut rng);
    w.matrix(&format!("{q}.key_proj"), 16, 16, &mut rng);
    w.matrix(&format!("{q}.value_proj"), 8, 16, &mut rng);
    w.floats(&format!("{q}.norm_key.weight"), &[1.0; 16]);
    w.floats(&format!("{q}.norm_query.weight"), &[1.0; 16]);
    w.floats(&format!("{q}.norm_conv.weight"), &[1.0; 16]);
    w.floats(&format!("{q}.conv1d.weight"), &[0.1; 64]);
    // Qwen Sparse Attention's indexer of the full-attention layer: the query and key
    // projection of two heads of 8 plus one key head, and the two norms, only compiled
    // when the config gives the indexer.
    let x = "model.layers.1.self_attn.indexer";
    w.matrix(&format!("{x}.index_qk_proj"), 24, 8, &mut rng);
    w.floats(&format!("{x}.q_layernorm.weight"), &[1.0; 8]);
    w.floats(&format!("{x}.k_layernorm.weight"), &[1.0; 8]);
    w.write(&dir.join("model.safetensors"));
}

#[test]
fn qwen4_runs_on_the_engine() {
    let config = qwen4_tiny_config();
    let dir = std::env::temp_dir().join(format!("llm2chip-qwen4-{}", std::process::id()));
    make_qwen4_checkpoint(&dir);
    let program = compiler::compile_qwen4(&config).unwrap();
    let mut engine = Engine::new(program, Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let (logits, _) = engine.step(3, true).unwrap();
    assert!(logits.is_some(), "the engine produced no logits for Qwen4");
    assert_eq!(logits.unwrap().len(), 16);
    std::fs::remove_dir_all(&dir).ok();
}

/// The same Qwen4 run on the gates: the exact engine, with its weights in registers,
/// computes the program in integer arithmetic, and every buffer it keeps must match the
/// circuit bit for bit. This is what checks the gated-residual lowering.
#[test]
fn qwen4_runs_on_the_gates_and_matches_the_exact_engine() {
    let config = qwen4_tiny_config();
    let dir = std::env::temp_dir().join(format!("llm2chip-qwen4-gates-{}", std::process::id()));
    make_qwen4_checkpoint(&dir);
    let program = compiler::compile_qwen4(&config).unwrap();
    let tokens = [3u32, 7];
    let c = DieConfig { reg_bits: 10, index_bits: 9, ..die_config() };
    let GateRun { mut sim, layout, .. } = gates_after(&program, &dir, c, &tokens);
    let mut vm = ExactEngine::new(compiler::compile_qwen4(&config).unwrap(), Weights::open(&dir).unwrap(), c.cell.activation_bits).unwrap().with_weights_in_registers();
    for (position, token) in tokens.iter().enumerate() {
        vm.step(*token, position + 1 == tokens.len()).unwrap();
    }
    let mut checked = 0;
    for (buffer, length) in program.buffers.iter().enumerate().filter(|(b, _)| !layout.is_spread(*b) && !layout.is_overwritten(*b)) {
        let (gates, fast) = (layout.register_of(buffer), vm.register_of(buffer));
        for index in 0..*length as u32 {
            let (mantissa, _) = read_block_value(&mut sim, c, gates, index);
            assert_eq!(mantissa, vm.mantissa(fast, index), "buffer {buffer}, element {index}");
            checked += 1;
        }
    }
    assert!(checked > 0, "no buffers were compared");
    std::fs::remove_dir_all(&dir).ok();
}

/// The Qwen4 MTP draft head on the gates: fed from the residual streams — not the mixed
/// vector — it fuses the next token, runs its attention layer inside the streams, and its
/// logits must match the exact engine bit for bit.
#[test]
fn qwen4_draft_head_runs_on_the_gates() {
    let config = qwen4_tiny_config().replace(r#""mtp_num_hidden_layers":0"#, r#""mtp_num_hidden_layers":1"#);
    let dir = std::env::temp_dir().join(format!("llm2chip-qwen4-mtp-{}", std::process::id()));
    make_qwen4_checkpoint(&dir);
    let program = compiler::compile_qwen4(&config).unwrap();
    let draft = program.draft.as_ref().expect("the config asks for an MTP head");
    let tokens = [3u32, 7];
    let next = 5u32;

    let mut vm = ExactEngine::new(compiler::compile_qwen4(&config).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap().with_weights_in_registers();
    for (position, token) in tokens.iter().enumerate() {
        vm.step(*token, position + 1 == tokens.len()).unwrap();
    }
    vm.feed_draft_from_main();
    vm.draft(next, true).unwrap();

    let c = DieConfig { reg_bits: 10, index_bits: 9, ..die_config() };
    let GateRun { mut sim, layout, code, .. } = gates_after(&program, &dir, c, &tokens);
    enter(&mut sim, &code, ENTRY_FEED_FROM_MAIN, next, 0);
    enter(&mut sim, &code, ENTRY_DRAFT, next, 0);
    enter(&mut sim, &code, ENTRY_DRAFT_LOGITS, next, 0);
    for index in 0..program.vocab as u32 {
        let (mantissa, _) = read_block_value(&mut sim, c, layout.register_of(draft.logits), index);
        assert_eq!(mantissa, vm.mantissa(vm.register_of(draft.logits), index), "elemento {index}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Qwen4's n-gram embedding on the engine: the token history hashed into rows across the
/// shards, the values gated per stream and convolved — the branch's buffer must be the
/// one computed here from the checkpoint, step by step.
#[test]
fn qwen4_reads_its_n_gram_table_on_the_engine() {
    use compiler::Op;
    let config = qwen4_ple_config();
    let dir = std::env::temp_dir().join(format!("llm2chip-qwen4-ple-{}", std::process::id()));
    make_qwen4_checkpoint(&dir);
    let program = compiler::compile_qwen4(&config).unwrap();
    let index = program
        .ops
        .iter()
        .position(|i| matches!(i.op, Op::Ple { .. }))
        .expect("the config asks for a PLE layer");
    let ple = &program.ops[index];
    let Op::Ple { prefix, dst, ngram_size, heads, embed_dim, hidden, hc_count, kernel, dilation, eos, .. } = &ple.op else { unreachable!() };
    let (prefix, dst, ngram_size, heads, embed_dim, hidden, hc_count, kernel, dilation, eos) = (prefix.clone(), *dst, *ngram_size, *heads, *embed_dim, *hidden, *hc_count, *kernel, *dilation, *eos);

    let weights = Weights::open(&dir).unwrap();
    let multipliers = weights.ints(&format!("{prefix}.ple_embedding.layer_multipliers")).unwrap();
    let offsets = weights.ints(&format!("{prefix}.ple_embedding.ngram_heads_offsets")).unwrap();
    let sizes = weights.ints(&format!("{prefix}.ple_embedding.ngram_heads_vocab_sizes")).unwrap();
    let scale = weights.floats(&format!("{prefix}.ple_embedding.ngram_embedding.weight_scale")).unwrap()[0];
    // The first row of each shard in the joined table.
    let mut shard_offsets = vec![0usize];
    for k in 0.. {
        match weights.shape(&format!("{prefix}.ple_embedding.ngram_embedding.shards.{k}.weight")) {
            Some(shape) => shard_offsets.push(shard_offsets[k] + shape[0]),
            None => break,
        }
    }
    let embed = weights.matrix("model.embed_tokens").unwrap();
    let key_proj = weights.matrix(&format!("{prefix}.key_proj")).unwrap();
    let value_proj = weights.matrix(&format!("{prefix}.value_proj")).unwrap();
    let norm_key = weights.floats(&format!("{prefix}.norm_key.weight")).unwrap();
    let norm_query = weights.floats(&format!("{prefix}.norm_query.weight")).unwrap();
    let norm_conv = weights.floats(&format!("{prefix}.norm_conv.weight")).unwrap();
    let conv_w = weights.floats(&format!("{prefix}.conv1d.weight")).unwrap();

    let group_norm = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let mut out = vec![0f32; x.len()];
        for (g, chunk) in x.chunks_exact(hidden).enumerate() {
            let mean = chunk.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
            let inv = 1.0 / (mean + 1e-6).sqrt();
            for (j, (o, &c)) in out[g * hidden..(g + 1) * hidden].iter_mut().zip(chunk).enumerate() {
                *o = c * inv * (1.0 + w[g * hidden + j]);
            }
        }
        out
    };

    let mut engine = Engine::new(program, Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let tokens = [3u32, 7, 5];
    let mut history = vec![eos as i64; ngram_size - 1];
    let channels = hc_count * hidden;
    let state_rows = (kernel - 1) * dilation;
    let mut conv_state = vec![0f32; state_rows * channels];
    for (step, &token) in tokens.iter().enumerate() {
        // The streams at this layer: the embedding tiled, as StreamInit leaves them.
        let row = embed.row(token as usize, hidden).unwrap();
        let streams: Vec<f32> = (0..hc_count).flat_map(|_| row.clone()).collect();

        // The shifted views of the history and the hashed rows, head by head.
        let mut full = history.clone();
        full.push(token as i64);
        let mut shifted = vec![vec![eos as i64; full.len()]; ngram_size];
        for s in 0..ngram_size {
            let mut segment_start = 0i64;
            for (p, &t) in full.iter().enumerate() {
                let source = p as i64 - s as i64;
                if source >= 0 && p as i64 - segment_start >= s as i64 {
                    shifted[s][p] = full[source as usize];
                }
                if t == eos as i64 {
                    segment_start = p as i64 + 1;
                }
            }
        }
        let dim = embed_dim / heads;
        let per_ngram = heads / (ngram_size - 1);
        let last = full.len() - 1;
        let mut emb = vec![0f32; embed_dim];
        for ngram in 2..=ngram_size {
            let mut mixed = shifted[0][last] * multipliers[0];
            for p in 1..ngram {
                mixed ^= shifted[p][last] * multipliers[p];
            }
            for j in 0..per_ngram {
                let h = (ngram - 2) * per_ngram + j;
                let r = mixed % sizes[h] + offsets[h];
                let shard = shard_offsets.partition_point(|&start| start <= r as usize) - 1;
                let m = weights.matrix(&format!("{prefix}.ple_embedding.ngram_embedding.shards.{shard}")).unwrap();
                let values = m.row(r as usize - shard_offsets[shard], dim).unwrap();
                emb[h * dim..(h + 1) * dim].copy_from_slice(&values.iter().map(|v| v * scale).collect::<Vec<_>>());
            }
        }

        // The keys and the queries, the per-stream gate, the convolution, the branch.
        let mut keys = vec![0f32; channels];
        key_proj.apply(&emb, &mut keys);
        let keys = group_norm(&keys, &norm_key);
        let queries = group_norm(&streams, &norm_query);
        let mut values = vec![0f32; hidden];
        value_proj.apply(&emb, &mut values);
        let mut gated = vec![0f32; channels];
        for s in 0..hc_count {
            let dot: f32 = keys[s * hidden..(s + 1) * hidden].iter().zip(&queries[s * hidden..(s + 1) * hidden]).map(|(a, b)| a * b).sum();
            let g = dot / (hidden as f32).sqrt();
            let g = g.signum() * g.abs().max(1e-6).sqrt();
            let sigmoid = 1.0 / (1.0 + (-g).exp());
            for j in 0..hidden {
                gated[s * hidden + j] = sigmoid * values[j];
            }
        }
        let normed = group_norm(&gated, &norm_conv);
        let mut conv_out = vec![0f32; channels];
        for c in 0..channels {
            let mut acc = 0f32;
            for i in 0..kernel {
                let r = i * dilation;
                let v = if r < state_rows { conv_state[r * channels + c] } else { normed[r - state_rows] };
                acc += v * conv_w[c * kernel + i];
            }
            conv_out[c] = acc * (1.0 / (1.0 + (-acc).exp()));
        }
        conv_state.copy_within(channels.., 0);
        conv_state[(state_rows - 1) * channels..].copy_from_slice(&normed);
        let expected: Vec<f32> = gated.iter().zip(&conv_out).map(|(a, b)| a + b).collect();

        let (logits, _) = engine.step(token, true).unwrap();
        assert!(logits.is_some(), "the engine produced no logits for Qwen4");
        assert_eq!(engine.buffer(dst).len(), expected.len());
        assert!(expected.iter().any(|v| v.abs() > 1e-3), "the branch is all zeros at step {step}, the check would be vacuous");
        for (i, (got, want)) in engine.buffer(dst).iter().zip(&expected).enumerate() {
            assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0), "elemento {i} del paso {step}: {got} contra {want}");
        }
        history.push(token as i64);
        history.drain(..history.len() - (ngram_size - 1));
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Qwen4's sparse attention on the engine: while the key history holds no more complete
/// blocks than the budget, the attention reads every causal key — the same logits as the
/// model without the indexer. Once the selection binds, the mask is the top blocks by
/// score widened to their tokens plus the incomplete tail, computed here from the
/// checkpoint, and the attention reads only those keys.
#[test]
fn qwen4_attends_over_the_keys_its_indexer_selected() {
    use compiler::Op;
    let dir = std::env::temp_dir().join(format!("llm2chip-qwen4-qsa-{}", std::process::id()));
    make_qwen4_checkpoint(&dir);

    let weights = Weights::open(&dir).unwrap();
    let prefix = "model.layers.1.self_attn.indexer";
    let projection = weights.matrix(&format!("{prefix}.index_qk_proj")).unwrap();
    let q_norm = weights.floats(&format!("{prefix}.q_layernorm.weight")).unwrap();
    let k_norm = weights.floats(&format!("{prefix}.k_layernorm.weight")).unwrap();
    let (heads, head_dim, ratio, topk) = (2usize, 8usize, 2usize, 1usize);

    let plain = qwen4_tiny_config();
    let sparse = qwen4_qsa_config();
    let program = compiler::compile_qwen4(&sparse).unwrap();
    let index = program.ops.iter().position(|i| matches!(i.op, Op::QsaIndex { .. })).expect("the config asks for an indexer");
    let src = match &program.ops[index].op {
        Op::QsaIndex { src, .. } => *src,
        _ => unreachable!(),
    };
    let mut dense = Engine::new(compiler::compile_qwen4(&plain).unwrap(), Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let mut selected_engine = Engine::new(program, Weights::open(&dir).unwrap(), Numeric::Float).unwrap();

    // The keys and positions the indexer caches, and the queries it rotates, computed
    // here as it computes them.
    let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (mean + 1e-6).sqrt();
        x.iter().zip(w).map(|(v, &g)| v * inv * (1.0 + g)).collect()
    };
    let rotate = |x: &mut [f32], position: u64| {
        // One frequency pair: the rotary takes the first two of the eight dimensions,
        // and at theta 10000 its single frequency turns by one radian per position.
        let (c, s) = ((position as f32).cos(), (position as f32).sin());
        let original = x[..2].to_vec();
        x[0] = original[0] * c - original[1] * s;
        x[1] = original[1] * c + original[0] * s;
    };
    let mut keys: Vec<Vec<f32>> = Vec::new();
    let mut positions: Vec<u64> = Vec::new();

    let tokens = [3u32, 7, 5, 2, 9];
    for (step, &token) in tokens.iter().enumerate() {
        let dense_logits = dense.step(token, true).unwrap().0.map(|l| l.to_vec());
        let sparse_logits = selected_engine.step(token, true).unwrap().0.map(|l| l.to_vec());
        // This step's projection: the queries and the raw key the indexer caches.
        let mixed = selected_engine.buffer(src).to_vec();
        let mut qk = vec![0f32; (heads + 1) * head_dim];
        projection.apply(&mixed, &mut qk);
        let queries: Vec<Vec<f32>> = qk[..heads * head_dim]
            .chunks_exact(head_dim)
            .map(|h| {
                let mut v = rms(h, &q_norm);
                rotate(&mut v, step as u64);
                v
            })
            .collect();
        keys.push(qk[heads * head_dim..].to_vec());
        positions.push(step as u64);
        let complete = keys.len() / ratio;

        if complete <= topk {
            // The selection does not bind: both engines read every causal key.
            assert_eq!(dense_logits, sparse_logits, "los logits difieren antes de que vincule la selección");
            assert!(selected_engine.qsa_selection(0).is_none(), "la selección se activó temprano en el paso {step}");
            continue;
        }

        // The pooled blocks: each one's mean, normalized and rotated at its first
        // token's position, scored against every query head.
        let mut scores = vec![0f32; complete];
        for b in 0..complete {
            let mut pooled = vec![0f32; head_dim];
            for r in 0..ratio {
                for (p, &k) in pooled.iter_mut().zip(&keys[b * ratio + r]) {
                    *p += k;
                }
            }
            pooled.iter_mut().for_each(|v| *v /= ratio as f32);
            let normed = rms(&pooled, &k_norm);
            let mut normed = normed;
            rotate(&mut normed, positions[b * ratio]);
            for h in 0..heads {
                let dot: f32 = queries[h].iter().zip(&normed).map(|(a, b)| a * b).sum();
                scores[b] += dot.max(0.0);
            }
        }
        scores.iter_mut().for_each(|v| *v /= (head_dim as f32).sqrt());

        // The top blocks by score, ties to the lower index, widened to their tokens, and
        // the incomplete tail after them.
        let winner = scores
            .iter()
            .enumerate()
            .max_by(|(i, a), (j, b)| a.total_cmp(b).then(j.cmp(i)))
            .map(|(i, _)| i)
            .expect("there is at least one block");
        let tokens_count = keys.len();
        let mut expected = vec![false; tokens_count];
        for r in 0..ratio {
            expected[winner * ratio + r] = true;
        }
        for t in complete * ratio..tokens_count {
            expected[t] = true;
        }
        assert_eq!(selected_engine.qsa_selection(0), Some(expected.as_slice()), "la selección difiere en el paso {step}");
        assert_ne!(dense_logits, sparse_logits, "los logits coinciden aunque la atención se restringió en el paso {step}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The longest context the die of these tests is built for.
const CHIP_TOKENS: usize = 8;

struct GateRun {
    sim: Simulator,
    layout: Layout,
    code: Microprogram,
    cycles: u64,
}

fn gates_after(program: &compiler::Program, dir: &Path, c: DieConfig, tokens: &[u32]) -> GateRun {
    let layout = Layout::new(program, &Weights::open(dir).unwrap(), c, Some(CHIP_TOKENS)).unwrap();
    let code = layout.microprogram(program).unwrap();
    let mut sim = Simulator::new(&die_design(c)).unwrap();
    load_microprogram(&mut sim, &c, &code);
    load_assembly(&mut sim, &c, &layout.setup().initial);
    sim.set("load_fn", 1).unwrap();
    for (address, value) in tables(&c).iter().enumerate() {
        sim.set("fn_addr", address as u64).unwrap();
        sim.set("cell_data", *value as u64 & mask(&c)).unwrap();
        sim.tick();
    }
    sim.set("load_fn", 0).unwrap();
    let mut cycles = 0;
    for (position, token) in tokens.iter().enumerate() {
        cycles += enter(&mut sim, &code, ENTRY_TOKEN, *token, position as u32);
        if position + 1 == tokens.len() {
            cycles += enter(&mut sim, &code, ENTRY_LOGITS, *token, position as u32);
        }
    }
    GateRun { sim, layout, code, cycles }
}

fn assert_vm_matches_gates(program: &compiler::Program, config: &str, dir: &Path, c: DieConfig, tokens: &[u32], sim: &mut Simulator, layout: &Layout) {
    let mut vm = ExactEngine::new(compile_qwen3_5(config).unwrap(), Weights::open(dir).unwrap(), c.cell.activation_bits).unwrap().with_weights_in_registers();
    for (position, token) in tokens.iter().enumerate() {
        vm.step(*token, position + 1 == tokens.len()).unwrap();
    }
    for (buffer, length) in program.buffers.iter().enumerate().filter(|(buffer, _)| !layout.is_spread(*buffer) && !layout.is_overwritten(*buffer)) {
        let gates = layout.register_of(buffer);
        let fast = vm.register_of(buffer);
        for index in 0..*length as u32 {
            let (mantissa, _) = read_block_value(sim, c, gates, index);
            assert_eq!(mantissa, vm.mantissa(fast, index), "buffer {buffer}, element {index}");
        }
    }
}

fn draft_config() -> String {
    CONFIG.replacen(r#""model_type": "qwen3_5_text","#, r#""model_type": "qwen3_5_text", "mtp_num_hidden_layers": 1,"#, 1)
}

fn draft_checkpoint(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    make_checkpoint(dir);
    let mut rng = Rng(0xABCD_0123_4567_89EF);
    let mut w = Writer::default();
    for name in ["mtp.pre_fc_norm_embedding", "mtp.pre_fc_norm_hidden", "mtp.norm", "mtp.layers.0.input_layernorm", "mtp.layers.0.post_attention_layernorm", "mtp.layers.0.self_attn.q_norm", "mtp.layers.0.self_attn.k_norm"] {
        w.floats(&format!("{name}.weight"), &[1.0; 8]);
    }
    w.matrix("mtp.fc", 8, 16, &mut rng);
    let p = |s: &str| format!("mtp.layers.0.{s}");
    w.matrix(&p("self_attn.q_proj"), 32, 8, &mut rng);
    w.matrix(&p("self_attn.k_proj"), 8, 8, &mut rng);
    w.matrix(&p("self_attn.v_proj"), 8, 8, &mut rng);
    w.matrix(&p("self_attn.o_proj"), 8, 16, &mut rng);
    w.matrix(&p("mlp.gate_proj"), 16, 8, &mut rng);
    w.matrix(&p("mlp.up_proj"), 16, 8, &mut rng);
    w.matrix(&p("mlp.down_proj"), 8, 16, &mut rng);
    w.write(&dir.join("mtp.safetensors"));
}

#[test]
fn draft_head_runs_on_the_gates() {
    let config = draft_config();
    let dir = std::env::temp_dir().join(format!("llm2chip-mtp-{}", std::process::id()));
    draft_checkpoint(&dir);

    let program = compile_qwen3_5(&config).unwrap();
    let tokens = [3u32, 7];
    let next = 5u32;
    let mut reference = Engine::new(compile_qwen3_5(&config).unwrap(), Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    for (i, t) in tokens.iter().enumerate() {
        reference.step(*t, i + 1 == tokens.len()).unwrap();
    }
    reference.feed_draft_from_main();
    let expected = reference.draft(next, true).unwrap().unwrap().to_vec();

    let c = DieConfig { reg_bits: 10, index_bits: 9, ..die_config() };
    let GateRun { mut sim, layout, code, .. } = gates_after(&program, &dir, c, &tokens);
    enter(&mut sim, &code, ENTRY_FEED_FROM_MAIN, next, 0);
    enter(&mut sim, &code, ENTRY_DRAFT, next, 0);
    enter(&mut sim, &code, ENTRY_DRAFT_LOGITS, next, 0);

    let draft = program.draft.as_ref().unwrap();
    let got: Vec<f32> = (0..8).map(|i| read_block_value(&mut sim, c, layout.register_of(draft.logits), i).1 as f32).collect();
    let best = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(best(&got), best(&expected), "{got:?} {expected:?}");
    let spread: f32 = expected.iter().map(|v| v.abs()).sum::<f32>() / 8.0;
    let error: f32 = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).sum::<f32>() / 8.0;
    assert!(error < 0.1 * spread.max(0.2), "error medio {error}, magnitud {spread}");

    let mut vm = ExactEngine::new(compile_qwen3_5(&config).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap().with_weights_in_registers();
    for (position, token) in tokens.iter().enumerate() {
        vm.step(*token, position + 1 == tokens.len()).unwrap();
    }
    vm.feed_draft_from_main();
    vm.draft(next, true).unwrap();
    for index in 0..8 {
        let (mantissa, _) = read_block_value(&mut sim, c, layout.register_of(draft.logits), index);
        assert_eq!(mantissa, vm.mantissa(vm.register_of(draft.logits), index), "elemento {index}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn other_mantissa_widths_match_the_gates_bit_for_bit() {
    let dir = std::env::temp_dir().join(format!("llm2chip-widths-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let program = compile_qwen3_5(CONFIG).unwrap();
    let tokens = [3u32, 7, 1];
    for bits in [12u32, 18, 20] {
        let mut base = die_config();
        base.cell.activation_bits = bits;
        base.cell.accumulator_bits = 2 * bits;
        base.function_bits = 12.min(bits);
        let GateRun { mut sim, layout, .. } = gates_after(&program, &dir, base, &tokens);
        assert_vm_matches_gates(&program, CONFIG, &dir, base, &tokens, &mut sim, &layout);
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn mixture_of_experts_runs_on_the_gates() {
    const MOE: &str = r#"{
      "model_type": "qwen3_5_moe_text",
      "hidden_size": 8, "vocab_size": 8,
      "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
      "linear_num_key_heads": 1, "linear_key_head_dim": 4,
      "linear_num_value_heads": 2, "linear_value_head_dim": 4,
      "linear_conv_kernel_dim": 4, "partial_rotary_factor": 0.25,
      "layer_types": ["full_attention"],
      "num_experts": 4, "num_experts_per_tok": 2,
      "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8,
      "rope_parameters": { "rope_theta": 10000.0 }
    }"#;
    let dir = std::env::temp_dir().join(format!("llm2chip-moe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_moe_checkpoint(&dir);
    let program = compile_qwen3_5(MOE).unwrap();
    let tokens = [2u32, 5];

    let mut reference = Engine::new(compile_qwen3_5(MOE).unwrap(), Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let mut expected = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        if let (Some(l), _) = reference.step(*t, i + 1 == tokens.len()).unwrap() {
            expected = l.to_vec();
        }
    }

    let c = DieConfig { reg_bits: 10, index_bits: 9, ..die_config() };
    let GateRun { mut sim, layout, .. } = gates_after(&program, &dir, c, &tokens);
    let got: Vec<f32> = (0..8).map(|i| read_block_value(&mut sim, c, layout.logits_register(&program), i).1 as f32).collect();
    let best = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(best(&got), best(&expected), "{got:?} {expected:?}");
    let spread: f32 = expected.iter().map(|v| v.abs()).sum::<f32>() / 8.0;
    let error: f32 = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).sum::<f32>() / 8.0;
    assert!(error < 0.08 * spread.max(0.2), "error medio {error}, magnitud {spread}");
    assert_vm_matches_gates(&program, MOE, &dir, c, &tokens, &mut sim, &layout);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn tiny_model_runs_whole_on_the_gates() {
    let dir = std::env::temp_dir().join(format!("llm2chip-tiny-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let program = compile_qwen3_5(CONFIG).unwrap();

    let tokens = [3u32, 7, 1];
    let mut reference = Engine::new(compile_qwen3_5(CONFIG).unwrap(), Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let mut expected = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        let (logits, _) = reference.step(*t, i + 1 == tokens.len()).unwrap();
        if let Some(l) = logits {
            expected = l.to_vec();
        }
    }

    let c = die_config();
    let GateRun { mut sim, layout, code, cycles: total_cycles } = gates_after(&program, &dir, c, &tokens);
    eprintln!("microprogram: {} words, {} parameters", code.words.len(), code.parameters.len());

    let logits_reg = layout.logits_register(&program);
    let got: Vec<f32> = (0..8).map(|i| read_block_value(&mut sim, c, logits_reg, i).1 as f32).collect();
    let best = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    eprintln!("cycles: {total_cycles}\nreference: {expected:?}\ngates:      {got:?}");
    assert_eq!(best(&got), best(&expected), "the most likely token must match");
    let spread: f32 = expected.iter().map(|v| v.abs()).sum::<f32>() / 8.0;
    let error: f32 = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).sum::<f32>() / 8.0;
    assert!(error < 0.08 * spread.max(0.2), "error medio {error}, magnitud {spread}");

    // The fast machine must reach the same bits as the gates, in every buffer.
    let mut vm = ExactEngine::new(compile_qwen3_5(CONFIG).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap().with_weights_in_registers();
    for (position, token) in tokens.iter().enumerate() {
        vm.step(*token, position + 1 == tokens.len()).unwrap();
    }
    for (buffer, length) in program.buffers.iter().enumerate().filter(|(buffer, _)| !layout.is_spread(*buffer) && !layout.is_overwritten(*buffer)) {
        let gates = layout.register_of(buffer);
        let fast = vm.register_of(buffer);
        for index in 0..*length as u32 {
            let (mantissa, _) = read_block_value(&mut sim, c, gates, index);
            assert_eq!(mantissa, vm.mantissa(fast, index), "buffer {buffer}, element {index}");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
#[ignore = "slow: hundreds of thousands of cycles: only with optimizations"]
fn a_die_built_for_its_program_runs_it_identically_with_less_logic() {
    let dir = std::env::temp_dir().join(format!("llm2chip-trim-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let program = compile_qwen3_5(CONFIG).unwrap();
    let c = die_config();
    let mut general = gates_after(&program, &dir, c, &[3, 5]);
    let trimmed = DieConfig { features: netlist::DieFeatures::of(&general.code), ..c };
    let mut specific = gates_after(&program, &dir, trimmed, &[3, 5]);
    assert_eq!(specific.code.words.len(), general.code.words.len(), "the program does not depend on the trimming");
    assert_eq!(specific.cycles, general.cycles, "cycles");
    let register = general.layout.logits_register(&program);
    let read = |run: &mut GateRun, config: &DieConfig| -> Vec<u64> {
        (0..8u32).map(|i| {
            run.sim.set("vec_addr", (register as u64) << config.index_bits | i as u64).unwrap();
            run.sim.tick();
            run.sim.settle();
            run.sim.get("vec_out").unwrap()
        }).collect()
    };
    assert_eq!(read(&mut specific, &trimmed), read(&mut general, &c), "logits");
    let count = |config: DieConfig| netlist::die_design(config).flat_counts().iter().filter(|(k, _)| *k != "sram").map(|(_, v)| *v).sum::<u64>();
    let (before, after) = (count(c), count(trimmed));
    eprintln!("gates and flip-flops: {before} general, {after} for this program");
    assert!(after < before);
    assert!(netlist::word_bits(&trimmed) < netlist::word_bits(&c));
    std::fs::remove_dir_all(dir).unwrap();
}

/// Runs the tokens with every matrix in the cells.
fn gates_in_cells(program: &compiler::Program, dir: &Path, c: DieConfig, tokens: &[u32]) -> GateRun {
    let weights = Weights::open(dir).unwrap();
    let layout = Layout::with_cells(program, &weights, c, CHIP_TOKENS).unwrap();
    let code = layout.microprogram(program).unwrap();
    // Each register takes only the vector memory its routines reach.
    let c = sim::chip::compact_die(c, &layout);
    let mut sim = Simulator::new(&die_design(c)).unwrap();
    load_microprogram(&mut sim, &c, &code);
    load_register_table(&mut sim, &c, &layout);
    load_assembly(&mut sim, &c, &layout.setup().initial);
    let data_mask = (1u64 << c.scale_bits.max(c.cell.weight_bits).max(c.cell.activation_bits)) - 1;
    sim.set("load_fn", 1).unwrap();
    for (address, value) in tables(&c).iter().enumerate() {
        sim.set("fn_addr", address as u64).unwrap();
        sim.set("cell_data", *value as u64 & mask(&c)).unwrap();
        sim.tick();
    }
    sim.set("load_fn", 0).unwrap();
    let put = |sim: &mut Simulator, address: u64, value: i64| {
        sim.set("cell_addr", address).unwrap();
        sim.set("cell_data", value as u64 & data_mask).unwrap();
        sim.tick();
    };
    for cell in 0..c.cells {
        let (codes, factors) = layout.cell_contents(&weights, cell).unwrap();
        assert!(codes.len() <= 1 << c.cell.addr_bits && 2 * factors.len() <= 1 << c.cell.addr_bits, "the cells are not enough");
        sim.set("load_cell", 1 << cell).unwrap();
        sim.set("load_scale", 0).unwrap();
        for (address, code) in codes.iter().enumerate() {
            put(&mut sim, address as u64, *code);
        }
        sim.set("load_scale", 1).unwrap();
        for (group, (scale, bias)) in factors.iter().enumerate() {
            put(&mut sim, 2 * group as u64, *scale);
            put(&mut sim, 2 * group as u64 + 1, *bias);
        }
    }
    sim.set("load_cell", 0).unwrap();
    sim.set("load_scale", 0).unwrap();
    let mut cycles = 0;
    for (position, token) in tokens.iter().enumerate() {
        cycles += enter(&mut sim, &code, ENTRY_TOKEN, *token, position as u32);
        if position + 1 == tokens.len() {
            cycles += enter(&mut sim, &code, ENTRY_LOGITS, *token, position as u32);
        }
    }
    GateRun { sim, layout, code, cycles }
}

#[test]
#[ignore = "slow: hundreds of thousands of cycles: only with optimizations"]
fn the_cells_reach_the_same_bits_as_the_exact_machine() {
    let dir = std::env::temp_dir().join(format!("llm2chip-cells-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let program = compile_qwen3_5(CONFIG).unwrap();
    let tokens = [3u32, 5, 1];
    let mut vm = ExactEngine::new(compile_qwen3_5(CONFIG).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap();
    for (position, token) in tokens.iter().enumerate() {
        vm.step(*token, position + 1 == tokens.len()).unwrap();
    }
    let base = die_config();
    let serial = gates_after(&program, &dir, base, &tokens).cycles;
    let mut cycles = Vec::new();
    for (cells, lane_bits, cluster_bits) in [(1u32, 0u32, 0u32), (2, 0, 0), (8, 0, 0), (8, 2, 0), (4, 0, 1), (8, 1, 2), (16, 2, 2), (16, 3, 1)] {
        let c = DieConfig { cells, features: cell_die_config().features.with_lane_bits(lane_bits).with_cluster_bits(cluster_bits), ..cell_die_config() };
        let mut run = gates_in_cells(&program, &dir, c, &tokens);
        // Some buffers stay a slice per unit: what reads them takes the same slices.
        for (buffer, length) in program.buffers.iter().enumerate().filter(|(buffer, _)| !run.layout.is_spread(*buffer) && !run.layout.is_overwritten(*buffer)) {
            let gates = run.layout.register_of(buffer);
            let fast = vm.register_of(buffer);
            for index in 0..*length as u32 {
                let (mantissa, _) = read_block_value(&mut run.sim, c, gates, index);
                assert_eq!(mantissa, vm.mantissa(fast, index), "{cells} cells, buffer {buffer}, element {index}");
            }
        }
        // Several units run the two query heads of the key head and keep its cache once.
        assert_eq!(run.layout.group_field().is_some(), cluster_bits > 0, "{cells} cells, {cluster_bits} unit bits");
        if cluster_bits > 0 {
            assert!(cache_words(&run.layout) < cache_words(&apart(&program, &dir, c)), "{cells} cells, {cluster_bits} unit bits");
        }
        cycles.push(run.cycles);
    }
    eprintln!("cycles: {serial} in series; with 1, 2 and 8 cells, with 8 and 4 lanes, and with lanes and units {cycles:?}");
    assert!(cycles[2] < cycles[1] && cycles[1] < cycles[0], "{cycles:?}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "slow: hundreds of thousands of cycles: only with optimizations"]
fn quantisation_groups_cut_among_the_units_keep_the_bits() {
    // Groups of four columns over four units: each unit takes two columns of a group, and
    // its cells move on to the next scale and bias only where the whole group ends.
    GROUP.with(|g| g.set(4));
    let dir = std::env::temp_dir().join(format!("llm2chip-cut-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let program = compile_qwen3_5(CONFIG).unwrap();
    let tokens = [3u32, 5, 1];
    let mut vm = ExactEngine::new(compile_qwen3_5(CONFIG).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap();
    for (position, token) in tokens.iter().enumerate() {
        vm.step(*token, position + 1 == tokens.len()).unwrap();
    }
    // The factors applied at once, over two cycles in parts of groups, and over four.
    for (lane_bits, cluster_bits, steps) in [(2, 2, 1), (2, 2, 2), (1, 0, 4)] {
        let c = DieConfig { cells: 16, features: cell_die_config().features.with_lane_bits(lane_bits).with_cluster_bits(cluster_bits).with_factor_steps(steps), ..cell_die_config() };
        let mut run = gates_in_cells(&program, &dir, c, &tokens);
        for (buffer, length) in program.buffers.iter().enumerate().filter(|(buffer, _)| !run.layout.is_spread(*buffer) && !run.layout.is_overwritten(*buffer)) {
            let (gates, fast) = (run.layout.register_of(buffer), vm.register_of(buffer));
            for index in 0..*length as u32 {
                let (mantissa, _) = read_block_value(&mut run.sim, c, gates, index);
                assert_eq!(mantissa, vm.mantissa(fast, index), "{steps} cycles per factor, buffer {buffer}, element {index}");
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn two_bit_codes_share_each_word_four_at_a_time() {
    // Words of eight bits: each keeps four codes, and the cells pick them in turn.
    GROUP.with(|g| g.set(4));
    BITS.with(|b| b.set(2));
    let dir = std::env::temp_dir().join(format!("llm2chip-two-bits-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let program = compile_qwen3_5(CONFIG).unwrap();
    let tokens = [3u32, 5, 1];
    let mut vm = ExactEngine::new(compile_qwen3_5(CONFIG).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap();
    for (position, token) in tokens.iter().enumerate() {
        vm.step(*token, position + 1 == tokens.len()).unwrap();
    }
    for (lane_bits, cluster_bits) in [(2, 0), (1, 1)] {
        let c = DieConfig { cells: 16, features: cell_die_config().features.with_lane_bits(lane_bits).with_cluster_bits(cluster_bits), ..cell_die_config() };
        let mut run = gates_in_cells(&program, &dir, c, &tokens);
        // On a real chip, buffers that are never alive at once share a register.
        assert!((0..program.buffers.len()).any(|b| run.layout.is_overwritten(b)), "no shared register");
        for (buffer, length) in program.buffers.iter().enumerate().filter(|(buffer, _)| !run.layout.is_spread(*buffer) && !run.layout.is_overwritten(*buffer)) {
            let (gates, fast) = (run.layout.register_of(buffer), vm.register_of(buffer));
            for index in 0..*length as u32 {
                let (mantissa, _) = read_block_value(&mut run.sim, c, gates, index);
                assert_eq!(mantissa, vm.mantissa(fast, index), "{lane_bits} and {cluster_bits}, buffer {buffer}, element {index}");
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn parallel_lanes_compute_the_same_bits_in_fewer_cycles() {
    let dir = std::env::temp_dir().join(format!("llm2chip-lanes-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let program = compile_qwen3_5(CONFIG).unwrap();
    let c = die_config();
    let mut one = gates_after(&program, &dir, c, &[3, 5]);
    let register = one.layout.logits_register(&program);
    let read = |run: &mut GateRun, config: &DieConfig| -> Vec<u64> {
        (0..8u32).map(|i| {
            run.sim.set("vec_addr", (register as u64) << config.index_bits | i as u64).unwrap();
            run.sim.tick();
            run.sim.settle();
            run.sim.get("vec_out").unwrap()
        }).collect()
    };
    let expected = read(&mut one, &c);
    let mut cycles = vec![one.cycles];
    for lane_bits in [1, 2] {
        let wider = DieConfig { features: c.features.with_lane_bits(lane_bits), ..c };
        let mut run = gates_after(&program, &dir, wider, &[3, 5]);
        assert_eq!(read(&mut run, &wider), expected, "logits with {} lanes", 1 << lane_bits);
        cycles.push(run.cycles);
    }
    eprintln!("cycles with 1, 2 and 4 lanes: {cycles:?}");
    // Vectors of 8 and 16 elements are too short for four lanes to beat two.
    assert!(cycles[1] < cycles[0] && cycles[2] < cycles[0], "{cycles:?}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn sliding_windows_and_biases_run_on_the_gates() {
    for family in ["gemma3_text", "qwen2", "deepseek_v3"] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/plain").join(family);
        let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let program = compiler::compile_model(&config).unwrap();
        // More tokens than the window holds, so the ring wraps around.
        let tokens = [3u32, 1, 4, 1, 5];
        let c = DieConfig { index_bits: 10, microcode_bits: 18, ..die_config() };
        let mut run = gates_after(&program, &dir, c, &tokens);
        let mut vm = ExactEngine::new(compiler::compile_model(&config).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap().with_weights_in_registers();
        for (position, token) in tokens.iter().enumerate() {
            vm.step(*token, position + 1 == tokens.len()).unwrap();
        }
        // Some buffers stay a slice per unit: what reads them takes the same slices.
        for (buffer, length) in program.buffers.iter().enumerate().filter(|(buffer, _)| !run.layout.is_spread(*buffer) && !run.layout.is_overwritten(*buffer)) {
            let gates = run.layout.register_of(buffer);
            let fast = vm.register_of(buffer);
            for index in 0..*length as u32 {
                let (mantissa, _) = read_block_value(&mut run.sim, c, gates, index);
                assert_eq!(mantissa, vm.mantissa(fast, index), "{family}, buffer {buffer}, element {index}");
            }
        }
    }
}

#[test]
fn a_die_with_only_the_registers_its_routines_reach_computes_the_same() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/plain/llama");
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let program = compiler::compile_model(&config).unwrap();
    let roomy = DieConfig { index_bits: 10, microcode_bits: 18, ..die_config() };
    let layout = Layout::new(&program, &Weights::open(&dir).unwrap(), roomy, Some(CHIP_TOKENS)).unwrap();
    layout.microprogram(&program).unwrap();
    let trimmed = sim::chip::with_registers_needed(roomy, &layout);
    // The working registers past what the routines use are left out, and the die is smaller.
    assert!(trimmed.reg_bits < roomy.reg_bits, "{} registers of {} used", layout.registers_needed(), layout.registers_used());
    // Only the logic and the function tables its microprogram uses: a Llama needs four of eight.
    let code = Layout::new(&program, &Weights::open(&dir).unwrap(), trimmed, Some(CHIP_TOKENS)).unwrap().microprogram(&program).unwrap();
    let c = DieConfig { features: netlist::DieFeatures::of(&code), ..trimmed };
    assert!(netlist::die::function_address_bits(&c) < c.function_bits + c.function_select_bits, "function tables");
    let tokens = [3u32, 1, 4];
    let mut run = gates_after(&program, &dir, c, &tokens);
    let mut vm = ExactEngine::new(compiler::compile_model(&config).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap().with_weights_in_registers();
    for (position, token) in tokens.iter().enumerate() {
        vm.step(*token, position + 1 == tokens.len()).unwrap();
    }
    for (buffer, length) in program.buffers.iter().enumerate().filter(|(buffer, _)| !run.layout.is_spread(*buffer) && !run.layout.is_overwritten(*buffer)) {
        let (gates, fast) = (run.layout.register_of(buffer), vm.register_of(buffer));
        for index in 0..*length as u32 {
            assert_eq!(read_block_value(&mut run.sim, c, gates, index).0, vm.mantissa(fast, index), "buffer {buffer}, element {index}");
        }
    }
    // A die with fewer registers than the routines reach is refused, not run wrong.
    let short = DieConfig { reg_bits: trimmed.reg_bits - 1, ..trimmed };
    let refused = Layout::new(&program, &Weights::open(&dir).unwrap(), short, Some(CHIP_TOKENS)).and_then(|l| l.microprogram(&program).map(|_| ()));
    assert!(refused.is_err());
}

#[test]
fn the_firmware_scores_the_draft_head_like_the_software() {
    use netlist::chip::{chip_info, ChipModel, GenerationSetup};
    use netlist::image::build_image;
    use netlist::rv32::Rv32Iss;
    use netlist::sampler::{exponential_table, SamplerConfig, SamplerModel};
    use netlist::soc::{FirmwareImage, SocBus, SocConfig};
    use netlist::Parameter;
    use sim::chip::{RunnerEngine, FLOW_DRAFT_REGISTER, FLOW_INDEX_BITS, FLOW_REGISTER_BITS};

    let dir = std::env::temp_dir().join(format!("llm2chip-mtp-firmware-{}", std::process::id()));
    draft_checkpoint(&dir);
    let config = draft_config();
    let engine = || Engine::new(compile_qwen3_5(&config).unwrap(), Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let best = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    let (prompt, depth, count) = ([3u32, 7, 1], 2usize, 6usize);

    let (mut hits, mut tries) = ([0u32; 4], [0u32; 4]);
    let mut software = engine();
    let mut next = 0;
    for (i, id) in prompt.iter().enumerate() {
        let (logits, _) = software.step(*id, true).unwrap();
        if i + 1 == prompt.len() {
            next = best(logits.unwrap());
        }
        software.feed_draft_from_main();
        let following = if i + 1 == prompt.len() { next } else { prompt[i + 1] };
        software.draft(following, false).unwrap();
    }
    let mut output: Vec<u32> = Vec::new();
    let mut pending: Vec<(usize, Vec<u32>)> = Vec::new();
    for _ in 0..count {
        output.push(next);
        let (logits, _) = software.step(next, true).unwrap();
        next = best(logits.unwrap());
        let position = output.len();
        pending.retain(|(from, guesses)| {
            let ahead = position - from;
            if ahead >= 1 && ahead <= guesses.len() {
                tries[ahead - 1] += 1;
                hits[ahead - 1] += (guesses[ahead - 1] == output[position - 1]) as u32;
            }
            ahead < guesses.len()
        });
        let mark = software.draft_tokens();
        let (mut guess, mut guesses) = (next, Vec::new());
        software.feed_draft_from_main();
        for _ in 0..depth {
            guess = best(software.draft(guess, true).unwrap().unwrap());
            guesses.push(guess);
            software.feed_draft_from_draft();
        }
        software.truncate_draft(mark);
        pending.push((position + 1, guesses));
        software.feed_draft_from_main();
        software.draft(next, false).unwrap();
    }

    let firmware = FirmwareImage::from_elf(include_bytes!("../../../firmware/prebuilt/firmware.elf")).unwrap();
    let cell = die_config().cell;
    let die = DieConfig { reg_bits: FLOW_REGISTER_BITS, index_bits: FLOW_INDEX_BITS, microcode_bits: 2, ..die_config() };
    let _ = cell;
    let code = Microprogram { words: Vec::new(), entries: (0..6).collect(), parameters: vec![Parameter { register: 1, token: 1, position: 0, constant: 0, window_length: 0, window_slot: 0, window: 0 }, Parameter { register: 2, token: 0, position: 1, constant: 0, window_length: 0, window_slot: 0, window: 0 }], group: (0, 0), marks: Vec::new() };
    let setup = GenerationSetup { max_new: count as u32 + 1, greedy: true, limit: 1, temperature: 256, seed: 1, raw_tokens: true, stop: Vec::new(), draft_depth: depth as u32, draft_logits: FLOW_DRAFT_REGISTER << FLOW_INDEX_BITS, think: None, think_budget: u32::MAX };
    let info = chip_info(&die, &code, 1, 8, &setup);
    let image = build_image(&firmware.program, &firmware.data, &info, &[], &[]).unwrap();
    let input = netlist::port::tokens(&prompt);
    let mut chip_engine = engine();
    let runner = RunnerEngine::new(&mut chip_engine, 16, 0);
    let sampler = SamplerModel { config: SamplerConfig { logit_bits: 16, index_bits: 4, entries: 4, lanes: 1 }, rng: 1, table: exponential_table() };
    let mut bus = SocBus::booted_with(SocConfig { program_words: netlist::soc::PROGRAM_WORDS, data_bits: 13, fifo_bits: 6, links: Default::default() }, &image, &input, ChipModel::new(runner, code, sampler)).unwrap();
    let mut cpu = Rv32Iss::default();
    while !cpu.halted {
        cpu.step(&mut bus);
        assert!(cpu.cycle < 200_000_000, "the firmware does not finish");
    }
    assert!(bus.peripheral.engine.error.is_none(), "{:?}", bus.peripheral.engine.error);
    let tokens: Vec<u32> = netlist::port::answers(&bus.tx).concat();
    assert_eq!(tokens[..count], output[..count], "the generated tokens");
    assert_eq!(bus.peripheral.draft_tries[..depth], tries[..depth], "intentos");
    assert_eq!(bus.peripheral.draft_hits[..depth], hits[..depth], "hits");
    assert!(tries[0] > 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_firmware_closes_the_reasoning_when_its_budget_runs_out() {
    use netlist::chip::{chip_info, ChipModel, GenerationSetup};
    use netlist::image::build_image;
    use netlist::rv32::Rv32Iss;
    use netlist::sampler::{exponential_table, SamplerConfig, SamplerModel};
    use netlist::soc::{FirmwareImage, SocBus, SocConfig};
    use netlist::Parameter;
    use sim::chip::{RunnerEngine, FLOW_DRAFT_REGISTER, FLOW_INDEX_BITS, FLOW_REGISTER_BITS};

    let dir = std::env::temp_dir().join(format!("llm2chip-think-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let engine = || Engine::new(compile_qwen3_5(CONFIG).unwrap(), Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let best = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    // The prompt ends opening the reasoning, as a chat template does.
    let (prompt, count, budget) = ([3u32, 5, 6], 6usize, 2u32);
    let generate = |close: u32, budget: u32| -> Vec<u32> {
        let mut software = engine();
        let mut next = 0;
        for (i, id) in prompt.iter().enumerate() {
            let (logits, _) = software.step(*id, i + 1 == prompt.len()).unwrap();
            next = logits.map_or(next, best);
        }
        let (mut output, mut spent, mut inside) = (Vec::new(), 0, true);
        for _ in 0..count {
            if inside && next != close && spent >= budget {
                next = close;
            }
            if next == close {
                inside = false;
            } else if inside {
                spent += 1;
            }
            output.push(next);
            next = best(software.step(next, true).unwrap().0.unwrap());
        }
        output
    };
    // A closing token the model would not choose by itself in the first steps.
    let free = generate(u32::MAX, u32::MAX);
    let close = (0..8).find(|t| !free[..=budget as usize].contains(t) && *t != 6).unwrap();
    let expected = generate(close, budget);
    assert_eq!(expected[budget as usize], close, "{expected:?}");

    let firmware = FirmwareImage::from_elf(include_bytes!("../../../firmware/prebuilt/firmware.elf")).unwrap();
    let die = DieConfig { reg_bits: FLOW_REGISTER_BITS, index_bits: FLOW_INDEX_BITS, microcode_bits: 2, ..die_config() };
    let code = Microprogram { words: Vec::new(), entries: (0..6).collect(), parameters: vec![Parameter { register: 1, token: 1, position: 0, constant: 0, window_length: 0, window_slot: 0, window: 0 }, Parameter { register: 2, token: 0, position: 1, constant: 0, window_length: 0, window_slot: 0, window: 0 }], group: (0, 0), marks: Vec::new() };
    let setup = GenerationSetup { max_new: count as u32, greedy: true, limit: 1, temperature: 256, seed: 1, raw_tokens: true, stop: Vec::new(), draft_depth: 0, draft_logits: FLOW_DRAFT_REGISTER << FLOW_INDEX_BITS, think: Some((6, close)), think_budget: budget };
    let info = chip_info(&die, &code, 1, 8, &setup);
    let image = build_image(&firmware.program, &firmware.data, &info, &[], &[]).unwrap();
    let input = netlist::port::tokens(&prompt);
    let mut chip_engine = engine();
    let runner = RunnerEngine::new(&mut chip_engine, 16, 0);
    let sampler = SamplerModel { config: SamplerConfig { logit_bits: 16, index_bits: 4, entries: 4, lanes: 1 }, rng: 1, table: exponential_table() };
    let mut bus = SocBus::booted_with(SocConfig { program_words: netlist::soc::PROGRAM_WORDS, data_bits: 13, fifo_bits: 6, links: Default::default() }, &image, &input, ChipModel::new(runner, code, sampler)).unwrap();
    let mut cpu = Rv32Iss::default();
    while !cpu.halted {
        cpu.step(&mut bus);
        assert!(cpu.cycle < 200_000_000, "the firmware does not finish");
    }
    assert!(bus.peripheral.engine.error.is_none(), "{:?}", bus.peripheral.engine.error);
    let tokens: Vec<u32> = netlist::port::answers(&bus.tx).concat();
    assert_eq!(tokens, expected, "the chip must close the reasoning after {budget} tokens");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_firmware_runs_the_chips_system_prompt_before_the_hosts() {
    use netlist::chip::{add_system_prompt, chip_info, ChipModel, GenerationSetup};
    use netlist::image::build_image;
    use netlist::rv32::Rv32Iss;
    use netlist::sampler::{exponential_table, SamplerConfig, SamplerModel};
    use netlist::soc::{FirmwareImage, SocBus, SocConfig};
    use netlist::Parameter;
    use sim::chip::{RunnerEngine, FLOW_DRAFT_REGISTER, FLOW_INDEX_BITS, FLOW_REGISTER_BITS};

    let dir = std::env::temp_dir().join(format!("llm2chip-system-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let engine = || Engine::new(compile_qwen3_5(CONFIG).unwrap(), Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let best = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    let (system, question, count) = ([3u32, 5, 6, 1], [2u32, 7], 5usize);
    // The software reads the whole conversation, the system prompt first.
    let mut software = engine();
    let whole: Vec<u32> = system.iter().chain(&question).copied().collect();
    let mut next = 0;
    for (i, id) in whole.iter().enumerate() {
        next = software.step(*id, i + 1 == whole.len()).unwrap().0.map_or(next, best);
    }
    let mut expected = Vec::new();
    for _ in 0..count {
        expected.push(next);
        next = best(software.step(next, true).unwrap().0.unwrap());
    }

    // The chip carries the system prompt and the host sends only the question.
    let firmware = FirmwareImage::from_elf(include_bytes!("../../../firmware/prebuilt/firmware.elf")).unwrap();
    let die = DieConfig { reg_bits: FLOW_REGISTER_BITS, index_bits: FLOW_INDEX_BITS, microcode_bits: 2, ..die_config() };
    let code = Microprogram { words: Vec::new(), entries: (0..6).collect(), parameters: vec![Parameter { register: 1, token: 1, position: 0, constant: 0, window_length: 0, window_slot: 0, window: 0 }, Parameter { register: 2, token: 0, position: 1, constant: 0, window_length: 0, window_slot: 0, window: 0 }], group: (0, 0), marks: Vec::new() };
    let setup = GenerationSetup { max_new: count as u32, greedy: true, limit: 1, temperature: 256, seed: 1, raw_tokens: true, stop: Vec::new(), draft_depth: 0, draft_logits: FLOW_DRAFT_REGISTER << FLOW_INDEX_BITS, think: None, think_budget: u32::MAX };
    let mut info = chip_info(&die, &code, 1, 8, &setup);
    let mut full = info.clone();
    add_system_prompt(&mut info, &system).unwrap();
    let image = build_image(&firmware.program, &firmware.data, &info, &[], &[]).unwrap();
    let input = netlist::port::tokens(&question);
    let mut chip_engine = engine();
    let runner = RunnerEngine::new(&mut chip_engine, 16, 0);
    let sampler = SamplerModel { config: SamplerConfig { logit_bits: 16, index_bits: 4, entries: 4, lanes: 1 }, rng: 1, table: exponential_table() };
    let mut bus = SocBus::booted_with(SocConfig { program_words: netlist::soc::PROGRAM_WORDS, data_bits: 13, fifo_bits: 6, links: Default::default() }, &image, &input, ChipModel::new(runner, code, sampler)).unwrap();
    let mut cpu = Rv32Iss::default();
    while !cpu.halted {
        cpu.step(&mut bus);
        assert!(cpu.cycle < 200_000_000, "the firmware does not finish");
    }
    assert!(bus.peripheral.engine.error.is_none(), "{:?}", bus.peripheral.engine.error);
    // Every token of the system prompt and the question, and each answer token but the last.
    assert_eq!(bus.peripheral.engine.steps as usize, whole.len() + count - 1);
    let tokens: Vec<u32> = netlist::port::answers(&bus.tx).concat();
    assert_eq!(tokens, expected);

    // A description with no room left for it refuses the system prompt.
    assert!(add_system_prompt(&mut full, &vec![1; 1000]).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_cpu_profile_adds_up_and_tells_waiting_from_work() {
    use netlist::activity::{ChipActivity, CpuProfile, CpuTask};
    use netlist::chip::{chip_info, ChipModel, GenerationSetup, REG_ENTRY};
    use netlist::image::build_image;
    use netlist::rv32::Rv32Iss;
    use netlist::sampler::{exponential_table, SamplerConfig, SamplerModel};
    use netlist::soc::{FirmwareImage, SocBus, SocConfig};
    use netlist::Parameter;
    use sim::chip::{RunnerEngine, FLOW_DRAFT_REGISTER, FLOW_INDEX_BITS, FLOW_REGISTER_BITS};

    let dir = std::env::temp_dir().join(format!("llm2chip-profile-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let elf = include_bytes!("../../../firmware/prebuilt/firmware.elf");
    let firmware = FirmwareImage::from_elf(elf).unwrap();
    let die = DieConfig { reg_bits: FLOW_REGISTER_BITS, index_bits: FLOW_INDEX_BITS, microcode_bits: 2, ..die_config() };
    let code = Microprogram { words: Vec::new(), entries: (0..6).collect(), parameters: vec![Parameter { register: 1, token: 1, position: 0, constant: 0, window_length: 0, window_slot: 0, window: 0 }, Parameter { register: 2, token: 0, position: 1, constant: 0, window_length: 0, window_slot: 0, window: 0 }], group: (0, 0), marks: Vec::new() };
    let setup = GenerationSetup { max_new: 4, greedy: true, limit: 1, temperature: 256, seed: 1, raw_tokens: true, stop: Vec::new(), draft_depth: 0, draft_logits: FLOW_DRAFT_REGISTER << FLOW_INDEX_BITS, think: None, think_budget: u32::MAX };
    let info = chip_info(&die, &code, 1, 8, &setup);
    let image = build_image(&firmware.program, &firmware.data, &info, &[], &[]).unwrap();
    let input = netlist::port::tokens(&[3u32, 5, 6]);
    let mut engine = Engine::new(compile_qwen3_5(CONFIG).unwrap(), Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let runner = RunnerEngine::new(&mut engine, 16, 1000);
    let sampler = SamplerModel { config: SamplerConfig { logit_bits: 16, index_bits: 4, entries: 4, lanes: 1 }, rng: 1, table: exponential_table() };
    let mut bus = SocBus::booted_with(SocConfig { program_words: netlist::soc::PROGRAM_WORDS, data_bits: 13, fifo_bits: 6, links: Default::default() }, &image, &input, ChipModel::new(runner, code, sampler)).unwrap();
    let mut cpu = Rv32Iss::default();
    let mut profile = CpuProfile::from_elf(elf);
    let mut orders = 0;
    // The steps cut as the simulator's server cuts them: a prompt token's step ends just
    // before the order of the next routine, an answer's when its token reaches the host.
    let (mut last, mut prompt_steps, mut answer_steps) = (ChipActivity::default(), Vec::new(), Vec::new());
    let (mut reader, mut read, mut tokens_out) = (netlist::port::Reader::default(), 0, 0);
    while !cpu.halted {
        let before = ChipActivity::of(&profile, &bus.peripheral);
        let pc = cpu.pc;
        cpu.step(&mut bus);
        let access = bus.last_access.take();
        orders += access.is_some_and(|a| a.write && a.address == 0x4000_0000 + 4 * REG_ENTRY) as u64;
        profile.record(pc, access, cpu.cycle);
        if prompt_steps.len() < bus.peripheral.engine.steps.min(3) {
            prompt_steps.push(before.since(&last));
            last = before;
        }
        tokens_out += reader.read(&bus.tx[read..]).iter().filter(|m| m.kind == netlist::port::kind::TOKENS).count();
        read = bus.tx.len();
        if tokens_out > answer_steps.len() {
            let now = ChipActivity::of(&profile, &bus.peripheral);
            answer_steps.push(now.since(&last));
            last = now;
        }
        assert!(cpu.cycle < 50_000_000, "the firmware does not finish");
    }
    // Each prompt step runs its own token through the layers once, and no more.
    for (i, step) in prompt_steps.iter().enumerate() {
        assert_eq!(step.routines[ENTRY_TOKEN], (1, 1000), "prompt step {i}: {:?}", step.routines);
    }
    // An answer's step picks it: the logits, the sampler and the host; from the second on it
    // also runs the token before it.
    for (i, step) in answer_steps.iter().enumerate() {
        assert_eq!((step.routines[ENTRY_LOGITS].0, step.samples.0, step.routines[ENTRY_TOKEN].0), (1, 1, (i > 0) as u64), "respuesta {i}: {step:?}");
    }
    profile.settle();
    let (counts, chip) = (profile.counts, &bus.peripheral);
    // Every cycle is somewhere, and every order the CPU gave is a routine the die ran.
    assert_eq!(counts.total_cycles(), cpu.cycle);
    assert_eq!(chip.routines.iter().map(|r| r.0).sum::<u64>(), orders);
    assert_eq!(chip.routines[ENTRY_TOKEN].0, 3 + 4, "one step per prompt token and per generated one");
    // The CPU waits while the die works: at most the few cycles of one poll apart per order.
    let waited = counts.cycles_of(CpuTask::WaitDie);
    assert!(waited.abs_diff(chip.die_busy) <= 16 * orders, "wait {waited}, die {}", chip.die_busy);
    for task in [CpuTask::Receive, CpuTask::Order, CpuTask::Sample, CpuTask::Send] {
        assert!(counts.cycles_of(task) > 0, "{task:?}: {:?}", counts.entries());
    }
    // The tokens arrive ready, so nothing is tokenized.
    assert_eq!(counts.cycles_of(CpuTask::Tokenize), 0);
    eprintln!("{:?}", counts.entries());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "slow: hundreds of thousands of cycles: only with optimizations"]
fn heads_in_groups_of_three_run_on_units_a_power_of_two_apart() {
    // With heads of eight elements, eight units give the three of a key head 3, 3 and 2 of
    // its columns: the last share is shorter. One lane and four: registers are shared among
    // buffers differently, and a unit must never keep a slice of one meant to be whole.
    for (head_dim, lane_bits) in [(4, 2), (8, 2), (4, 0), (8, 0)] {
        heads_in_groups_of_three(head_dim, lane_bits);
    }
}

fn heads_in_groups_of_three(head_dim: usize, lane_bits: u32) {
    let dir = std::env::temp_dir().join(format!("llm2chip-grouped-{head_dim}-{lane_bits}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    grouped_checkpoint(&dir, head_dim);
    let config = grouped_config(head_dim);
    let program = compile_qwen3_5(&config).unwrap();
    let tokens = [3u32, 5, 1];
    let mut vm = ExactEngine::new(compile_qwen3_5(&config).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap();
    for (position, token) in tokens.iter().enumerate() {
        vm.step(*token, position + 1 == tokens.len()).unwrap();
    }
    // Two and four units take their heads in rounds, each keeping only its heads' keys;
    // eight units take one part of each head; sixteen take two.
    for cluster_bits in [1, 2, 3, 4] {
        let c = DieConfig { cells: (1 << lane_bits) << cluster_bits, features: cell_die_config().features.with_lane_bits(lane_bits).with_cluster_bits(cluster_bits), ..cell_die_config() };
        let mut run = gates_in_cells(&program, &dir, c, &tokens);
        // Some buffers stay a slice per unit: what reads them takes the same slices.
        for (buffer, length) in program.buffers.iter().enumerate().filter(|(buffer, _)| !run.layout.is_spread(*buffer) && !run.layout.is_overwritten(*buffer)) {
            let (gates, fast) = (run.layout.register_of(buffer), vm.register_of(buffer));
            for index in 0..*length as u32 {
                let (mantissa, _) = read_block_value(&mut run.sim, c, gates, index);
                assert_eq!(mantissa, vm.mantissa(fast, index), "heads of {head_dim}, {} lanes, {} units, buffer {buffer}, element {index}", 1 << lane_bits, 1 << cluster_bits);
            }
        }
        // With every head in one round, the three units of a key head keep its cache once
        // between them, each a share of the columns, and read the others' shares.
        assert_eq!(run.layout.group_field().is_some(), cluster_bits >= 3, "{} units", 1 << cluster_bits);
        if cluster_bits >= 3 {
            assert!(cache_words(&run.layout) < cache_words(&apart(&program, &dir, c)), "{} units", 1 << cluster_bits);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Words of each unit's vector memory that hold the attention cache.
fn cache_words(layout: &Layout) -> u64 {
    layout.vector_words_by_kind().iter().filter(|(kind, _)| matches!(*kind, "keys" | "values")).map(|(_, words)| words).sum()
}

/// The same die's layout with every unit keeping its own copy of its key head's cache.
fn apart(program: &compiler::Program, dir: &Path, c: DieConfig) -> Layout {
    let mut alone = c;
    alone.features.widths[netlist::die::FROM_GROUP_FIELD] = 0;
    let layout = Layout::with_cells(program, &Weights::open(dir).unwrap(), alone, CHIP_TOKENS).unwrap();
    layout.microprogram(program).unwrap();
    assert!(layout.group_field().is_none());
    layout
}

#[test]
fn an_image_rotates_by_three_positions_on_the_chip_as_in_float() {
    // Every dimension rotates, so the row's and column's frequencies show.
    let config = CONFIG.replace("\"partial_rotary_factor\": 0.25", "\"partial_rotary_factor\": 1.0");
    let dir = std::env::temp_dir().join(format!("llm2chip-mrope-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let section = [2, 1, 1];
    let picture: Vec<Vec<f32>> = (0..4).map(|k| (0..8).map(|i| ((i * 7 + k * 3) % 11) as f32 / 11.0 - 0.45).collect()).collect();
    // Text, a 2×2 picture at time 1 with its rows and columns, then text from position 3.
    let grid = [[1u64, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2]];
    let run = |engine: &mut dyn sim::Runner| -> Vec<f32> {
        engine.set_mrope(section);
        engine.step(3, false).unwrap();
        for (vector, positions) in picture.iter().zip(grid) {
            engine.step_embedding(vector, positions, false).unwrap();
        }
        engine.continue_text_at(3);
        engine.step(5, true).unwrap().0.unwrap().to_vec()
    };
    let mut float = Engine::new(compile_qwen3_5(&config).unwrap(), Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let expected = run(&mut float);
    let mut exact = ExactEngine::new(compile_qwen3_5(&config).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap();
    let got = run(&mut exact);
    let scale = expected.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let error = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(error < 0.02 * scale, "{error} over {scale}: {got:?} {expected:?}");

    // The same picture as if all its tokens sat at one place gives other logits: the rows
    // and columns really move them.
    let mut flat = ExactEngine::new(compile_qwen3_5(&config).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap();
    flat.set_mrope(section);
    flat.step(3, false).unwrap();
    for (k, vector) in picture.iter().enumerate() {
        flat.step_embedding(vector, [k as u64 + 1; 3], false).unwrap();
    }
    flat.continue_text_at(5);
    let other = flat.step(5, true).unwrap().unwrap();
    let moved = other.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(moved > 4.0 * error, "{moved} against {error}");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn the_hidden_state_an_image_head_reads_comes_from_the_chip_as_in_float() {
    let dir = std::env::temp_dir().join(format!("llm2chip-hidden-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let input: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) / 6.0).collect();
    let mut float = Engine::new(compile_qwen3_5(CONFIG).unwrap(), Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let mut exact = ExactEngine::new(compile_qwen3_5(CONFIG).unwrap(), Weights::open(&dir).unwrap(), 16).unwrap();
    for (token, embedding) in [(3u32, None), (5, None), (0, Some(input.as_slice()))] {
        let expected = float.step_hidden(token, embedding).unwrap();
        let got = exact.step_hidden(token, embedding).unwrap();
        let scale = expected.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let error = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(error < 0.02 * scale, "{error} over {scale}: {got:?} {expected:?}");
    }
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn two_groups_of_two_dies_run_a_token_over_their_links() {
    let dir = std::env::temp_dir().join(format!("llm2chip-groups-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    make_checkpoint(&dir);
    let program = compile_qwen3_5(CONFIG).unwrap();
    let weights = Weights::open(&dir).unwrap();
    let base = DieConfig { microcode_bits: 15, ..cell_die_config() };
    let share = sim::chip::ShareOut::new(&program, &weights, 4, CHIP_TOKENS, base.cell.activation_bits, sim::chip::Sharing::Mixed(2)).unwrap();
    let mut first = None;
    let mut dies: Vec<(Simulator, Microprogram)> = (0..4)
        .map(|chip| {
            let mut layout = Layout::with_cells(&program, &weights, base, CHIP_TOKENS).unwrap();
            let code = share.microprogram(&mut layout, &program, chip).unwrap();
            let die = loaded_die(&layout, &code, &weights, base);
            if chip == 0 {
                first = Some((layout.logits_register(&program), sim::chip::compact_die(base, &layout)));
            }
            (die, code)
        })
        .collect();
    // The link goes round all four; each group's last closes its ring to its first.
    let wires = [(0, 1, "link"), (1, 2, "link"), (2, 3, "link"), (3, 0, "link"), (1, 0, "loop"), (3, 2, "loop")];
    for routine in [ENTRY_TOKEN, ENTRY_LOGITS] {
        for (sim, code) in &mut dies {
            sim.set("start", 0).unwrap();
            sim.set("param_write", 1).unwrap();
            for parameter in &code.parameters {
                sim.set("param_index", parameter.register as u64).unwrap();
                sim.set("param_data", parameter.value(3, 0) as u64).unwrap();
                sim.tick();
            }
            sim.set("param_write", 0).unwrap();
            sim.set("entry", code.entries[routine] as u64).unwrap();
            sim.set("start", 1).unwrap();
            sim.tick();
            sim.set("start", 0).unwrap();
        }
        let mut cycles = 0u64;
        let mut traffic = vec![0u64; wires.len()];
        while dies.iter().any(|(sim, _)| sim.get("halted").unwrap() == 0) {
            let outputs: Vec<_> = wires.iter().map(|(from, to, p)| {
                let (a, b) = (&dies[*from].0, &dies[*to].0);
                (a.get(&format!("{p}_tx_valid")).unwrap(), a.get_wide(&format!("{p}_tx_bits")).unwrap(), b.get(&format!("{p}_rx_ready")).unwrap(), b.get(&format!("{p}_rx_ack")).unwrap())
            }).collect();
            for (count, (valid, _, ready, _)) in traffic.iter_mut().zip(&outputs) {
                *count += valid & ready;
            }
            for ((from, to, p), (valid, bits, ready, ack)) in wires.iter().zip(outputs) {
                dies[*to].0.set(&format!("{p}_rx_valid"), valid).unwrap();
                dies[*to].0.set_wide(&format!("{p}_rx_bits"), bits).unwrap();
                dies[*from].0.set(&format!("{p}_tx_ready"), ready).unwrap();
                dies[*from].0.set(&format!("{p}_tx_ack"), ack).unwrap();
            }
            for (sim, _) in &mut dies {
                sim.tick();
            }
            cycles += 1;
            if cycles >= 300_000 {
                let pcs: Vec<String> = dies.iter().map(|(sim, code)| {
                    let pc = sim.snapshot("").and_then(|nets| nets.get("pc").map(|bits| usize::from_str_radix(bits, 2).unwrap())).unwrap_or(0);
                    let word = code.words.get(pc).map(|w| format!("op {} send {} loop {}", w.op, w.link_send, w.link_loop)).unwrap_or_default();
                    format!("pc {pc} ({word}), detenido {}", sim.get("halted").unwrap())
                }).collect();
                panic!("routine {routine}: the dies do not finish: {pcs:?}; words per wire {:?}", wires.iter().zip(&traffic).collect::<Vec<_>>());
            }
        }
        eprintln!("routine {routine}: {cycles} cycles");
    }
    // The logits the first chip made are, bit for bit, those of one die on its own.
    let mut alone = gates_in_cells(&program, &dir, base, &[3]);
    let (logits, c) = first.unwrap();
    let single = alone.layout.logits_register(&program);
    let alone_c = sim::chip::compact_die(base, &alone.layout);
    for index in 0..8 {
        let (got, _) = read_block_value(&mut dies[0].0, c, logits, index);
        let (want, _) = read_block_value(&mut alone.sim, alone_c, single, index);
        assert_eq!(got, want, "logit {index}");
    }
    std::fs::remove_dir_all(dir).ok();
}

/// stories260K's first token on the die alone, as the FPGA chip lays it out: its logits
/// against the exact machine of the same die. The model comes from `LLM2CHIP_STORIES` or
/// `~/.llm2chip/models`.
///
/// Its microprogram is longer than 2^13 words: it found that immediates laid out for a
/// die with narrower jump targets lost their sign on the real one.
#[test]
#[ignore = "slow: a real model on the die, gate by gate"]
fn a_real_model_s_token_on_the_die_matches_the_exact_machine() {
    use netlist::chip::DieEngine;
    use sim::chip::{fpga_chip_for, FpgaChip, FpgaOptions, VmEngine};
    let dir = std::env::var_os("LLM2CHIP_STORIES").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".llm2chip/models/stories260K"));
    if !dir.join("model.safetensors").exists() {
        return;
    }
    let context = 32;
    let bits_for = |count: u64| (u64::BITS - count.max(2).saturating_sub(1).leading_zeros()).max(1);
    let program = compiler::compile_model(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let weights = Weights::open(&dir).unwrap();
    let base = fpga_die_config();
    let roomy = DieConfig { reg_bits: 12, index_bits: 20, cell: netlist::CellConfig { addr_bits: 20, weight_bits: base.cell.activation_bits, ..base.cell }, features: base.features.with_key_shift(bits_for(context as u64)), ..base };
    let (code_bits, _) = Layout::with_cells(&program, &weights, roomy, context).unwrap().cell_shape(&weights).unwrap();
    let roomy = DieConfig { cell: netlist::CellConfig { weight_bits: code_bits, ..roomy.cell }, ..roomy };
    let (depth, groups) = Layout::with_cells(&program, &weights, roomy, context).unwrap().cell_depths();
    let addr_bits = bits_for(depth.max(2 * groups));
    let index_bits = bits_for(program.buffers.iter().map(|b| *b as u64).max().unwrap_or(1).max(context as u64 * 512).max((program.vocab * program.hidden) as u64)).max(addr_bits);
    let trial = DieConfig { index_bits, cell: netlist::CellConfig { addr_bits, ..roomy.cell }, ..roomy };
    let options = FpgaOptions { factor_steps: 1, table_inside: true, dictionary: false, tokenizer_words: 0, chain: false, links: Default::default() };
    let FpgaChip { config, models, .. } = fpga_chip_for(&[(&program, &weights)], trial, context, options).unwrap();
    let (layout, code) = &models[0];
    let c = config.die;

    let mut sim = Simulator::new(&die_design(c)).unwrap();
    load_microprogram(&mut sim, &c, code);
    load_register_table(&mut sim, &c, layout);
    load_assembly(&mut sim, &c, &layout.setup().initial);
    sim.set("load_fn", 1).unwrap();
    for (address, value) in tables(&c).iter().enumerate() {
        sim.set("fn_addr", address as u64).unwrap();
        sim.set("cell_data", *value as u64 & mask(&c)).unwrap();
        sim.tick();
    }
    sim.set("load_fn", 0).unwrap();
    let data_mask = (1u64 << c.scale_bits.max(c.cell.weight_bits).max(c.cell.activation_bits)) - 1;
    let put = |sim: &mut Simulator, address: u64, value: i64| {
        sim.set("cell_addr", address).unwrap();
        sim.set("cell_data", value as u64 & data_mask).unwrap();
        sim.tick();
    };
    for cell in 0..c.cells {
        let (codes, factors) = layout.cell_contents(&weights, cell).unwrap();
        sim.set("load_cell", 1 << cell).unwrap();
        sim.set("load_scale", 0).unwrap();
        for (address, code) in codes.iter().enumerate() {
            put(&mut sim, address as u64, *code);
        }
        sim.set("load_scale", 1).unwrap();
        for (group, (scale, bias)) in factors.iter().enumerate() {
            put(&mut sim, 2 * group as u64, *scale);
            put(&mut sim, 2 * group as u64 + 1, *bias);
        }
    }
    sim.set("load_cell", 0).unwrap();
    sim.set("load_scale", 0).unwrap();
    enter(&mut sim, code, ENTRY_TOKEN, 1, 0);
    enter(&mut sim, code, ENTRY_LOGITS, 1, 0);

    let mut vm = VmEngine::new(program.clone(), Weights::open(&dir).unwrap(), c, context).unwrap();
    vm.run(ENTRY_TOKEN, 1, 0);
    vm.run(sim::lower::ENTRY_LOGITS, 1, 0);
    let logits = layout.logits_register(&program);
    let gates: Vec<i64> = (0..program.vocab as u32).map(|i| read_block_value(&mut sim, c, logits, i).0).collect();
    let exact: Vec<i64> = (0..program.vocab as u32).map(|i| vm.read(logits << c.index_bits | i)).collect();
    assert_eq!(gates, exact, "logits");
}



/// Chips that share the products by rows share the attention's heads too: each keeps and
/// attends with its own heads and the chips gather the attention's output. Over a few tokens,
/// so the cache counts, the first chip's logits are those of one die alone, bit for bit:
/// two chips in one ring, and two groups of two. Six chips in one ring hold each key head
/// on three of them, and three share rows in whole blocks that overlap where they do not
/// divide.
#[test]
#[ignore = "slow: several dies gate by gate over several tokens"]
fn chips_that_share_the_heads_give_the_logits_of_one_die() {
    let dir = std::env::temp_dir().join(format!("llm2chip-heads-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    grouped_checkpoint(&dir, 8);
    let config = grouped_config(8);
    let program = compile_qwen3_5(&config).unwrap();
    let weights = Weights::open(&dir).unwrap();
    let tokens = [3u32, 5, 1];
    // Two chips in one ring sharing the heads; two in a chain by layers, which share none;
    // and two groups of two sharing them, on dies of several units.
    let ring = |chips: usize| (0..chips).map(|c| (c, (c + 1) % chips, "link")).collect::<Vec<_>>();
    for (cluster_bits, lane_bits, sharing, chips, wires, heads, wide) in [
        (1u32, 2u32, sim::chip::Sharing::Rows, 2usize, vec![(0usize, 1usize, "link"), (1, 0, "link")], true, false),
        (1, 2, sim::chip::Sharing::Layers, 2, vec![(0, 1, "link"), (1, 0, "link")], false, false),
        (2, 2, sim::chip::Sharing::Mixed(2), 4, vec![(0, 1, "link"), (1, 2, "link"), (2, 3, "link"), (3, 0, "link"), (1, 0, "loop"), (3, 2, "loop")], true, false),
        // Four chips in one ring pass each block on as it arrives; the attention's heads do
        // not divide, but the element-wise steps still take a slice each.
        (1, 2, sim::chip::Sharing::Rows, 4, ring(4), true, false),
        // Six: a query head each, and each of the two key heads on three chips.
        (1, 1, sim::chip::Sharing::Rows, 6, ring(6), true, false),
        // Three: the rows' last share overlaps the one before; the key heads do not divide.
        (1, 1, sim::chip::Sharing::Rows, 3, ring(3), false, false),
        // Two, with shares of several blocks: each unit narrows a slice of this chip's rows,
        // which the chips gather only once every unit holds them all.
        (1, 1, sim::chip::Sharing::Rows, 2, ring(2), true, false),
        // Over links a block wide: two groups of two, whose rings close over the loop back,
        // and six in a ring, whose products of one pass agree on their shifts in one round.
        (2, 2, sim::chip::Sharing::Mixed(2), 4, vec![(0, 1, "link"), (1, 2, "link"), (2, 3, "link"), (3, 0, "link"), (1, 0, "loop"), (3, 2, "loop")], true, true),
        (1, 1, sim::chip::Sharing::Rows, 6, ring(6), true, true),
    ] {
        let base = DieConfig { microcode_bits: 15, cells: 4 << cluster_bits, features: cell_die_config().features.with_lane_bits(lane_bits).with_cluster_bits(cluster_bits).with_wide_link(wide), ..cell_die_config() };
        let share = sim::chip::ShareOut::new(&program, &weights, chips, CHIP_TOKENS, base.cell.activation_bits, sharing).unwrap();
        let mut first = None;
        let mut shared = false;
        let mut dies: Vec<(Simulator, Microprogram)> = (0..chips)
            .map(|chip| {
                let mut layout = Layout::with_cells(&program, &weights, base, CHIP_TOKENS).unwrap();
                let code = share.microprogram(&mut layout, &program, chip).unwrap();
                shared |= layout.shares_heads();
                let die = loaded_die(&layout, &code, &weights, base);
                if chip == 0 {
                    first = Some((layout.logits_register(&program), sim::chip::compact_die(base, &layout)));
                }
                (die, code)
            })
            .collect();
        // The chips share heads or slices, unless they share no rows.
        assert_eq!(shared, heads, "{chips} chips, {sharing:?}, wide {wide}");
        for (position, token) in tokens.iter().enumerate() {
            run_joined(&mut dies, &wires, ENTRY_TOKEN, *token, position as u32);
        }
        run_joined(&mut dies, &wires, ENTRY_LOGITS, tokens[2], 2);
        let mut alone = gates_in_cells(&program, &dir, base, &tokens);
        let (logits, c) = first.unwrap();
        let single = alone.layout.logits_register(&program);
        let alone_c = sim::chip::compact_die(base, &alone.layout);
        for index in 0..8 {
            let (got, _) = read_block_value(&mut dies[0].0, c, logits, index);
            let (want, _) = read_block_value(&mut alone.sim, alone_c, single, index);
            assert_eq!(got, want, "{chips} chips, {sharing:?}, wide {wide}, logit {index}");
        }
    }
    std::fs::remove_dir_all(dir).ok();
}

/// The firmware holds a conversation on a software die that keeps its engine, as the
/// simulator runs it: the second turn goes on from the cache the first left, as the whole
/// conversation fed at once does, and the clear pin empties the engine's cache, so the
/// first question gets its first answer again.
#[test]
fn the_firmware_holds_a_conversation_on_a_kept_engine_until_the_clear_pin() {
    use netlist::chip::{add_conversation, chip_info, ChipModel, GenerationSetup};
    use netlist::image::build_image;
    use netlist::rv32::Rv32Iss;
    use netlist::sampler::{exponential_table, SamplerConfig, SamplerModel};
    use netlist::soc::{FirmwareImage, SocBus, SocConfig};
    use netlist::Parameter;
    use sim::chip::{runner_conversation, RunnerEngine, FLOW_DRAFT_REGISTER, FLOW_INDEX_BITS, FLOW_REGISTER_BITS};

    let dir = std::env::temp_dir().join(format!("llm2chip-kept-conversation-{}", std::process::id()));
    draft_checkpoint(&dir);
    let config = draft_config();
    let engine = || Engine::new(compile_qwen3_5(&config).unwrap(), Weights::open(&dir).unwrap(), Numeric::Float).unwrap();
    let best = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    let count = 3usize;
    let (first, second) = ([3u32, 7, 1], [2u32, 5]);

    // The whole conversation in one engine: each turn on top of the last answer.
    let mut software = engine();
    let mut turn = |prompt: &[u32]| {
        let mut next = 0;
        for id in prompt {
            next = best(software.step(*id, true).unwrap().0.unwrap());
        }
        let mut answer = Vec::new();
        for _ in 0..count {
            answer.push(next);
            next = best(software.step(next, true).unwrap().0.unwrap());
        }
        answer
    };
    let expected = [turn(&first), turn(&second)];

    let firmware = FirmwareImage::from_elf(include_bytes!("../../../firmware/prebuilt/firmware.elf")).unwrap();
    let die = DieConfig { reg_bits: FLOW_REGISTER_BITS, index_bits: FLOW_INDEX_BITS, microcode_bits: 2, ..die_config() };
    let code = Microprogram { words: Vec::new(), entries: (0..6).collect(), parameters: vec![Parameter { register: 1, token: 1, position: 0, constant: 0, window_length: 0, window_slot: 0, window: 0 }, Parameter { register: 2, token: 0, position: 1, constant: 0, window_length: 0, window_slot: 0, window: 0 }], group: (0, 0), marks: Vec::new() };
    let setup = GenerationSetup { max_new: count as u32, greedy: true, limit: 1, temperature: 256, seed: 1, raw_tokens: true, stop: Vec::new(), draft_depth: 0, draft_logits: FLOW_DRAFT_REGISTER << FLOW_INDEX_BITS, think: None, think_budget: u32::MAX };
    let mut info = chip_info(&die, &code, 1, 8, &setup);
    add_conversation(&mut info, 64, &runner_conversation()).unwrap();
    let image = build_image(&firmware.program, &firmware.data, &info, &[], &[]).unwrap();
    let runner = RunnerEngine::keeping(Box::new(engine()), 16, 0);
    let sampler = SamplerModel { config: SamplerConfig { logit_bits: 16, index_bits: 4, entries: 4, lanes: 1 }, rng: 1, table: exponential_table() };
    let mut bus = SocBus::booted_with(SocConfig { program_words: netlist::soc::PROGRAM_WORDS, data_bits: 13, fifo_bits: 6, links: Default::default() }, &image, &[], ChipModel::new(runner, code, sampler)).unwrap();
    let mut cpu = Rv32Iss::default();
    let mut ask = |bus: &mut SocBus<_>, prompt: &[u32]| {
        let start = bus.tx.len();
        bus.send(&netlist::port::tokens(prompt));
        while netlist::port::answers(&bus.tx[start..]).is_empty() {
            cpu.step(bus);
            assert!(!cpu.halted && cpu.cycle < 200_000_000, "the chip stopped or never answered");
        }
        netlist::port::answers(&bus.tx[start..])[0].clone()
    };
    assert_eq!(ask(&mut bus, &first), expected[0]);
    assert_eq!(bus.peripheral.engine.cache_tokens(), first.len() + count);
    assert_eq!(ask(&mut bus, &second), expected[1], "the second turn goes on from the first");
    assert_eq!(bus.peripheral.engine.cache_tokens(), first.len() + second.len() + 2 * count);

    // The clear pin empties the engine's cache: the first question, its first answer.
    bus.clear();
    assert_eq!(ask(&mut bus, &first), expected[0], "a new conversation starts as the first did");
    assert_eq!(bus.peripheral.engine.cache_tokens(), first.len() + count);
    assert!(bus.peripheral.engine.error.is_none(), "{:?}", bus.peripheral.engine.error);
    assert!(bus.peripheral.engine.into_engine().is_some(), "the die gives its engine back");
    std::fs::remove_dir_all(dir).unwrap();
}
