//! Adapter for `Qwen4MoeForConditionalGeneration`, following the released
//! Qwen4-35B-A3B checkpoint. It keeps the Qwen3.5 body — Gated DeltaNet, full
//! attention with an output gate and a mixture of experts — and adds the four
//! things Qwen4 changes:
//!
//! * **Gated residual streams** (hyper-connections): the residual path carries
//!   `hc_count` streams of `hidden` each, mixed by a low-rank projector before
//!   every block and by one global mixer at the input.
//! * **Qwen Sparse Attention**: every full-attention layer carries an indexer
//!   that scores the cached keys and keeps only `indexer_budget` of them.
//! * **A per-layer n-gram embedding** (PLE): a large hashed table read by the
//!   token's n-gram context, projected and convolved into the layer.
//! * **A multi-token prediction head** with its own streams and indexer.
//!
//! The parameter counts below are checked against the released checkpoint in
//! the tests; the per-token operation counts of the new blocks are models of
//! their arithmetic, not transcriptions of `modeling_qwen4.py`.

use crate::{
    matvec, require_u64, tensor, vector, Block, ModelError, ModelGraph, Stage, StageKind,
    StateInfo, WeightTensor,
};
use serde_json::Value;

struct Dims {
    hidden: u64,
    vocab: u64,
    head_dim: u64,
    query: u64,
    kv: u64,
    linear_key_dim: u64,
    linear_value_heads: u64,
    linear_value_dim: u64,
    conv_kernel: u64,
    conv_dim: u64,
    value_dim: u64,
    moe: Option<Moe>,
    /// Gated residual streams.
    hc_count: u64,
    hc_lowrank: u64,
    streams: u64,
    /// Qwen Sparse Attention indexer.
    indexer_n_heads: u64,
    indexer_head_dim: u64,
    indexer_out: u64,
    /// Per-layer n-gram embedding.
    ple_embed_dim: u64,
    ple_conv_kernel: u64,
    ple_layers: Vec<u32>,
    ngram_vocab_base: u64,
    /// The n-gram table's heads, `(ngram_size − 1) × heads_per_ngram`; the table
    /// is `ngram_vocab_size_base × ple_embed_dim` whatever this count, so it only
    /// shapes the tensor.
    ngram_heads: u64,
}

#[derive(Clone, Copy)]
struct Moe {
    experts: u64,
    top_k: u64,
    intermediate: u64,
    shared: u64,
}

pub(crate) fn build(name: &str, config: &Value) -> Result<ModelGraph, ModelError> {
    let text = config.get("text_config").unwrap_or(config);
    let moe = if text.get("num_experts").is_some() {
        Some(Moe {
            experts: require_u64(text, "num_experts")?,
            top_k: require_u64(text, "num_experts_per_tok")?,
            intermediate: require_u64(text, "moe_intermediate_size")?,
            shared: require_u64(text, "shared_expert_intermediate_size")?,
        })
    } else {
        None
    };
    let or = |key: &str, default: u64| text.get(key).and_then(Value::as_u64).unwrap_or(default);
    let hidden = require_u64(text, "hidden_size")?;
    let heads = require_u64(text, "num_attention_heads")?;
    let head_dim = require_u64(text, "head_dim")?;
    let kv_heads = require_u64(text, "num_key_value_heads")?;
    let linear_key_heads = require_u64(text, "linear_num_key_heads")?;
    let linear_key_dim = require_u64(text, "linear_key_head_dim")?;
    let linear_value_heads = require_u64(text, "linear_num_value_heads")?;
    let linear_value_dim = require_u64(text, "linear_value_head_dim")?;
    let linear_key_dim_total = linear_key_heads * linear_key_dim;
    let value_dim = linear_value_heads * linear_value_dim;
    let hc_count = or("hc_count", 1);
    let indexer_n_heads = or("indexer_n_heads", 0);
    let indexer_kv_heads = or("indexer_kv_heads", 0);
    let indexer_head_dim = or("indexer_head_dim", 0);
    let d = Dims {
        hidden,
        vocab: require_u64(text, "vocab_size")?,
        head_dim,
        query: heads * head_dim,
        kv: kv_heads * head_dim,
        linear_key_dim,
        linear_value_heads,
        linear_value_dim,
        conv_kernel: require_u64(text, "linear_conv_kernel_dim")?,
        conv_dim: 2 * linear_key_dim_total + value_dim,
        value_dim,
        moe,
        hc_count,
        hc_lowrank: or("hc_lowrank", 0),
        streams: hc_count * hidden,
        indexer_n_heads,
        indexer_head_dim,
        // The indexer projects the hidden state onto query and key indexes:
        // one row per attention head plus one per key head, each `indexer_head_dim` wide.
        indexer_out: (indexer_n_heads + indexer_kv_heads) * indexer_head_dim,
        ple_embed_dim: or("ple_embed_dim", 0),
        ple_conv_kernel: or("ple_conv_kernel_size", 4),
        // `ple_layer_ids` is one-indexed in the config — the reference validates
        // `1 ≤ id` and reads `layer_types[id − 1]` — so the graph keeps id − 1.
        ple_layers: text
            .get("ple_layer_ids")
            .and_then(Value::as_array)
            .map(|list| list.iter().filter_map(Value::as_u64).map(|v| v.saturating_sub(1) as u32).collect())
            .unwrap_or_default(),
        ngram_vocab_base: or("ngram_vocab_size_base", 0),
        ngram_heads: or("ngram_size", 0).saturating_sub(1) * or("heads_per_ngram", 0),
    };
    let layer_types: Vec<Value> = match text.get("layer_types").and_then(Value::as_array) {
        Some(list) => list.clone(),
        None => {
            let interval = require_u64(text, "full_attention_interval")?;
            (1..=require_u64(text, "num_hidden_layers")?)
                .map(|i| Value::from(if i % interval == 0 { "full_attention" } else { "linear_attention" }))
                .collect()
        }
    };

    let mut tensors = vec![tensor(
        "embed_tokens".into(),
        d.vocab,
        d.hidden,
        Block::Embedding,
        None,
        true,
    )];
    let mut stages = vec![Stage {
        name: "embedding".into(),
        layer: None,
        block: Block::Embedding,
        kind: StageKind::EmbeddingRead { values: d.hidden },
    }];
    let mut state = StateInfo::default();

    // The global mixer turns the embedding into the residual streams.
    add_hyper_connection(&d, "hyper_connection_mixer", false, None, Block::FullAttention, &mut tensors, &mut stages);

    for (i, kind) in layer_types.iter().enumerate() {
        let layer = i as u32;
        if d.ple_layers.contains(&layer) {
            add_ple(&d, layer, &mut tensors, &mut stages);
        }
        match kind.as_str() {
            Some("full_attention") => add_full_attention(&d, layer, &mut tensors, &mut stages, &mut state),
            Some("linear_attention") => add_delta_net(&d, layer, &mut tensors, &mut stages, &mut state),
            other => return Err(ModelError(format!("unknown layer type: {other:?}"))),
        }
        add_hyper_connection(&d, &format!("layers.{layer}.attn_hyper_connection"), true, Some(layer), Block::FullAttention, &mut tensors, &mut stages);
        add_mlp(&d, layer, &mut tensors, &mut stages);
        add_hyper_connection(&d, &format!("layers.{layer}.mlp_hyper_connection"), true, Some(layer), Block::Mlp, &mut tensors, &mut stages);
        add_layer_norms(&d, layer, &mut tensors);
    }

    // Qwen4 has no final norm: the streams go straight to the head.
    tensors.push(tensor("lm_head".into(), d.vocab, d.hidden, Block::Head, None, true));
    stages.push(matvec("lm_head", None, Block::Head, d.vocab * d.hidden));

    if text.get("mtp_num_hidden_layers").and_then(Value::as_u64).unwrap_or(0) > 0 {
        add_mtp_head(&d, &mut tensors, &mut stages);
    }
    let vision = match config.get("vision_config") {
        Some(v) => {
            tensors.extend(crate::qwen3_5::vision_tensors(v)?);
            Some(crate::qwen3_5::vision_shape(v)?)
        }
        None => None,
    };

    Ok(ModelGraph {
        name: name.into(),
        family: "qwen4".into(),
        hidden_size: d.hidden,
        num_layers: layer_types.len() as u32,
        vocab_size: d.vocab,
        max_context: text.get("max_position_embeddings").and_then(Value::as_u64).unwrap_or(0),
        tensors,
        stages,
        state,
        vision,
    })
}

fn add_full_attention(
    d: &Dims,
    layer: u32,
    tensors: &mut Vec<WeightTensor>,
    stages: &mut Vec<Stage>,
    state: &mut StateInfo,
) {
    let l = Some(layer);
    let b = Block::FullAttention;
    let query = d.query;
    let kv = d.kv;
    let p = |s: &str| format!("layers.{layer}.self_attn.{s}");

    tensors.push(tensor(p("q_proj"), d.hidden, query * 2, b, l, false));
    tensors.push(tensor(p("k_proj"), d.hidden, kv, b, l, false));
    tensors.push(tensor(p("v_proj"), d.hidden, kv, b, l, false));
    tensors.push(tensor(p("o_proj"), query, d.hidden, b, l, false));
    tensors.push(tensor(p("q_norm"), 1, d.head_dim, Block::Norm, l, false));
    tensors.push(tensor(p("k_norm"), 1, d.head_dim, Block::Norm, l, false));
    // The indexer scores every cached key and keeps only a budget of them.
    let ip = |s: &str| format!("layers.{layer}.self_attn.indexer.{s}");
    tensors.push(tensor(ip("index_qk_proj"), d.hidden, d.indexer_out, b, l, false));
    tensors.push(tensor(ip("q_layernorm"), 1, d.indexer_head_dim, Block::Norm, l, false));
    tensors.push(tensor(ip("k_layernorm"), 1, d.indexer_head_dim, Block::Norm, l, false));
    add_layer_norms(d, layer, tensors);

    let qkv = d.hidden * (query * 2 + 2 * kv);
    stages.push(vector("input norm", l, Block::Norm, 3 * d.hidden, 0));
    stages.push(matvec("q/k/v_proj", l, b, qkv));
    stages.push(vector("q/k norm and RoPE", l, b, 4 * (query + kv), 0));
    stages.push(matvec("indexer qk", l, b, d.hidden * d.indexer_out));
    stages.push(vector("indexer norms", l, b, 6 * d.indexer_head_dim, 0));
    // Score against every cached key, then keep the budget. The attention that
    // follows reads only the selected keys; the `sparse_attention` option scales
    // its context-dependent cost down to that budget.
    stages.push(vector(
        "indexer scores and select",
        l,
        b,
        4 * d.indexer_n_heads * d.indexer_head_dim,
        2 * d.indexer_n_heads * d.indexer_head_dim,
    ));
    stages.push(vector("attention (Q·K, softmax, V sum)", l, b, 3 * query, 2 * query));
    stages.push(vector("sigmoid gate", l, b, 2 * query, 0));
    stages.push(matvec("o_proj", l, b, query * d.hidden));

    state.kv_values_per_token += 2 * kv;
}

fn add_delta_net(
    d: &Dims,
    layer: u32,
    tensors: &mut Vec<WeightTensor>,
    stages: &mut Vec<Stage>,
    state: &mut StateInfo,
) {
    let l = Some(layer);
    let b = Block::DeltaNet;
    let value_dim = d.value_dim;
    let conv_dim = d.conv_dim;
    let p = |s: &str| format!("layers.{layer}.linear_attn.{s}");

    tensors.push(tensor(p("in_proj_qkv"), d.hidden, conv_dim, b, l, false));
    tensors.push(tensor(p("in_proj_z"), d.hidden, value_dim, b, l, false));
    tensors.push(tensor(p("in_proj_a"), d.hidden, d.linear_value_heads, b, l, false));
    tensors.push(tensor(p("in_proj_b"), d.hidden, d.linear_value_heads, b, l, false));
    tensors.push(tensor(p("out_proj"), value_dim, d.hidden, b, l, true));
    tensors.push(tensor(p("conv1d"), conv_dim, d.conv_kernel, b, l, false));
    tensors.push(tensor(p("A_log"), 1, d.linear_value_heads, b, l, false));
    tensors.push(tensor(p("dt_bias"), 1, d.linear_value_heads, b, l, false));
    tensors.push(tensor(p("norm"), 1, value_dim, Block::Norm, l, false));
    add_layer_norms(d, layer, tensors);

    let state_values = d.linear_value_heads * d.linear_key_dim * d.linear_value_dim;
    let input = d.hidden * (conv_dim + value_dim + 2 * d.linear_value_heads);
    stages.push(vector("input norm", l, Block::Norm, 3 * d.hidden, 0));
    stages.push(matvec("in_proj qkv/z/a/b", l, b, input));
    stages.push(vector("causal convolution", l, b, conv_dim * (d.conv_kernel + 1), 0));
    stages.push(vector("β and decay", l, b, 3 * d.linear_value_heads, 0));
    let l2 = 4 * d.linear_value_heads * d.linear_key_dim;
    stages.push(vector("delta rule", l, b, 4 * state_values + l2, 0));
    stages.push(vector("gated norm", l, b, 4 * value_dim, 0));
    stages.push(matvec("out_proj", l, b, value_dim * d.hidden));

    state.delta_values += state_values;
    state.conv_values += conv_dim * (d.conv_kernel - 1);
}

/// One gated-residual hyper-connection: the block's output is injected into the
/// `hc_count` streams, which a low-rank projector mixes before the next block.
/// The mixing weights are matrices read every token, so they ride along with the
/// block they wrap; the stream norm is a norm.
fn add_hyper_connection(
    d: &Dims,
    prefix: &str,
    inject: bool,
    layer: Option<u32>,
    block: Block,
    tensors: &mut Vec<WeightTensor>,
    stages: &mut Vec<Stage>,
) {
    if d.hc_count == 1 || d.hc_lowrank == 0 {
        return;
    }
    let streams = d.streams;
    if inject {
        // The injection reads the whole stream vector: one gain per stream.
        tensors.push(tensor(format!("{prefix}.block_inject_weight"), d.hc_count, d.streams, block, layer, false));
    }
    tensors.push(tensor(format!("{prefix}.hc_norm"), 1, streams, Block::Norm, layer, false));
    tensors.push(tensor(format!("{prefix}.input_mix_weight_down"), d.hc_lowrank, streams, block, layer, false));
    tensors.push(tensor(format!("{prefix}.input_mix_weight_up"), streams, d.hc_lowrank, block, layer, false));

    stages.push(vector("hyper-connection norm", layer, Block::Norm, 3 * streams, 0));
    stages.push(matvec("hyper-connection mix down", layer, block, d.hc_lowrank * streams));
    stages.push(matvec("hyper-connection mix up", layer, block, streams * d.hc_lowrank));
    if inject {
        stages.push(matvec("hyper-connection inject", layer, block, d.streams * d.hc_count));
    }
}

/// The per-layer n-gram embedding: a hashed table read by the token's n-gram
/// context, projected and convolved into the layer's streams.
fn add_ple(d: &Dims, layer: u32, tensors: &mut Vec<WeightTensor>, stages: &mut Vec<Stage>) {
    if d.ple_embed_dim == 0 || d.ngram_vocab_base == 0 || d.ngram_heads == 0 {
        return;
    }
    let l = Some(layer);
    let b = Block::Mlp;
    let p = format!("layers.{layer}.ple");
    let rows = d.ngram_vocab_base * d.ngram_heads;
    let cols = d.ple_embed_dim / d.ngram_heads;
    // The table is read-only, like the token embedding.
    tensors.push(tensor(format!("{p}.ple_embedding.ngram_embedding"), rows, cols, Block::Embedding, l, false));
    tensors.push(tensor(format!("{p}.key_proj"), d.hidden, d.streams, b, l, false));
    tensors.push(tensor(format!("{p}.value_proj"), d.hidden, d.hidden, b, l, false));
    tensors.push(tensor(format!("{p}.conv1d"), d.streams, d.ple_conv_kernel, b, l, false));
    tensors.push(tensor(format!("{p}.norm_query"), 1, d.streams, Block::Norm, l, false));
    tensors.push(tensor(format!("{p}.norm_key"), 1, d.streams, Block::Norm, l, false));
    tensors.push(tensor(format!("{p}.norm_conv"), 1, d.streams, Block::Norm, l, false));

    stages.push(Stage {
        name: "n-gram embedding read".into(),
        layer: l,
        block: Block::Embedding,
        kind: StageKind::EmbeddingRead { values: d.ple_embed_dim },
    });
    stages.push(matvec("ple key proj", l, b, d.hidden * d.streams));
    stages.push(vector("ple causal convolution", l, b, d.streams * (d.ple_conv_kernel + 1), 0));
    stages.push(matvec("ple value proj", l, b, d.hidden * d.hidden));
    stages.push(vector("ple norms", l, b, 9 * d.streams, 0));
}

fn add_layer_norms(d: &Dims, layer: u32, tensors: &mut Vec<WeightTensor>) {
    let l = Some(layer);
    tensors.push(tensor(format!("layers.{layer}.input_layernorm"), 1, d.hidden, Block::Norm, l, false));
    tensors.push(tensor(
        format!("layers.{layer}.post_attention_layernorm"),
        1,
        d.hidden,
        Block::Norm,
        l,
        false,
    ));
}

fn add_mlp(d: &Dims, layer: u32, tensors: &mut Vec<WeightTensor>, stages: &mut Vec<Stage>) {
    let m = match d.moe {
        Some(m) => m,
        None => return,
    };
    let l = Some(layer);
    let b = Block::Mlp;
    let p = |s: &str| format!("layers.{layer}.mlp.{s}");
    tensors.push(tensor(p("gate"), d.hidden, m.experts, b, l, false));
    tensors.push(tensor(p("switch_mlp.gate_proj"), d.hidden, m.experts * m.intermediate, b, l, false));
    tensors.push(tensor(p("switch_mlp.up_proj"), d.hidden, m.experts * m.intermediate, b, l, false));
    tensors.push(tensor(p("switch_mlp.down_proj"), m.experts * m.intermediate, d.hidden, b, l, false));
    tensors.push(tensor(p("shared_expert.gate_proj"), d.hidden, m.shared, b, l, true));
    tensors.push(tensor(p("shared_expert.up_proj"), d.hidden, m.shared, b, l, true));
    tensors.push(tensor(p("shared_expert.down_proj"), m.shared, d.hidden, b, l, true));
    tensors.push(tensor(p("shared_expert_gate"), d.hidden, 1, b, l, false));

    stages.push(vector("residual and norm", l, Block::Norm, 4 * d.hidden, 0));
    stages.push(matvec("expert router", l, b, d.hidden * m.experts));
    stages.push(vector("softmax and selection", l, b, 3 * m.experts, 0));
    stages.push(matvec("active experts", l, b, m.top_k * 3 * d.hidden * m.intermediate));
    stages.push(vector("SiLU(gate)·up", l, b, 2 * m.top_k * m.intermediate, 0));
    stages.push(matvec("shared expert", l, b, 3 * d.hidden * m.shared + d.hidden));
    stages.push(vector("residual", l, Block::Norm, d.hidden, 0));
}

/// The draft head: it folds the token embedding and the residual streams into a
/// hidden state, runs one full-attention and MoE layer with its own streams and
/// indexer, and reads the shared head. It has its own input mixer.
fn add_mtp_head(d: &Dims, tensors: &mut Vec<WeightTensor>, stages: &mut Vec<Stage>) {
    let b = Block::Mtp;
    let query = d.query;
    let kv = d.kv;
    tensors.push(tensor("mtp.pre_fc_norm_embedding".into(), 1, d.hidden, Block::Norm, None, false));
    tensors.push(tensor("mtp.pre_fc_norm_hidden".into(), 1, d.streams, Block::Norm, None, false));
    tensors.push(tensor("mtp.fc_embedding".into(), d.hidden, d.hidden, b, None, false));
    tensors.push(tensor("mtp.fc_hidden".into(), d.hidden, d.hidden, b, None, false));
    tensors.push(tensor("mtp.layers.0.self_attn.q_proj".into(), d.hidden, query * 2, b, None, false));
    tensors.push(tensor("mtp.layers.0.self_attn.k_proj".into(), d.hidden, kv, b, None, false));
    tensors.push(tensor("mtp.layers.0.self_attn.v_proj".into(), d.hidden, kv, b, None, false));
    tensors.push(tensor("mtp.layers.0.self_attn.o_proj".into(), query, d.hidden, b, None, false));
    tensors.push(tensor("mtp.layers.0.self_attn.q_norm".into(), 1, d.head_dim, Block::Norm, None, false));
    tensors.push(tensor("mtp.layers.0.self_attn.k_norm".into(), 1, d.head_dim, Block::Norm, None, false));
    tensors.push(tensor("mtp.layers.0.self_attn.indexer.index_qk_proj".into(), d.hidden, d.indexer_out, b, None, false));
    tensors.push(tensor("mtp.layers.0.self_attn.indexer.q_layernorm".into(), 1, d.indexer_head_dim, Block::Norm, None, false));
    tensors.push(tensor("mtp.layers.0.self_attn.indexer.k_layernorm".into(), 1, d.indexer_head_dim, Block::Norm, None, false));
    if let Some(m) = d.moe {
        tensors.push(tensor("mtp.layers.0.mlp.gate".into(), d.hidden, m.experts, b, None, false));
        tensors.push(tensor("mtp.layers.0.mlp.switch_mlp.gate_proj".into(), d.hidden, m.experts * m.intermediate, b, None, false));
        tensors.push(tensor("mtp.layers.0.mlp.switch_mlp.up_proj".into(), d.hidden, m.experts * m.intermediate, b, None, false));
        tensors.push(tensor("mtp.layers.0.mlp.switch_mlp.down_proj".into(), m.experts * m.intermediate, d.hidden, b, None, false));
        tensors.push(tensor("mtp.layers.0.mlp.shared_expert.gate_proj".into(), d.hidden, m.shared, b, None, true));
        tensors.push(tensor("mtp.layers.0.mlp.shared_expert.up_proj".into(), d.hidden, m.shared, b, None, true));
        tensors.push(tensor("mtp.layers.0.mlp.shared_expert.down_proj".into(), m.shared, d.hidden, b, None, true));
        tensors.push(tensor("mtp.layers.0.mlp.shared_expert_gate".into(), d.hidden, 1, b, None, false));
    }
    // Its own streams around the attention and the MLP, and an input mixer.
    for prefix in ["mtp.layers.0.attn_hyper_connection", "mtp.layers.0.mlp_hyper_connection"] {
        tensors.push(tensor(format!("{prefix}.block_inject_weight"), d.hc_count, d.streams, b, None, false));
        tensors.push(tensor(format!("{prefix}.hc_norm"), 1, d.streams, Block::Norm, None, false));
        tensors.push(tensor(format!("{prefix}.input_mix_weight_down"), d.hc_lowrank, d.streams, b, None, false));
        tensors.push(tensor(format!("{prefix}.input_mix_weight_up"), d.streams, d.hc_lowrank, b, None, false));
    }
    tensors.push(tensor("mtp.hyper_connection_mixer.hc_norm".into(), 1, d.streams, Block::Norm, None, false));
    tensors.push(tensor("mtp.hyper_connection_mixer.input_mix_weight_down".into(), d.hc_lowrank, d.streams, b, None, false));
    tensors.push(tensor("mtp.hyper_connection_mixer.input_mix_weight_up".into(), d.streams, d.hc_lowrank, b, None, false));

    let attn = d.hidden * (query * 2 + 2 * kv) + query * d.hidden + d.hidden * d.indexer_out;
    let mlp = match d.moe {
        Some(m) => m.top_k * 3 * d.hidden * m.intermediate + 3 * d.hidden * m.shared + d.hidden,
        None => 0,
    };
    stages.push(vector("mtp: pre-fc norms", None, b, 3 * (d.hidden + d.streams), 0));
    stages.push(matvec("mtp: fc", None, b, 2 * d.hidden * d.hidden));
    stages.push(matvec("mtp: attention", None, b, attn));
    stages.push(vector("mtp: attention compute", None, b, 8 * query + 4 * d.indexer_n_heads * d.indexer_head_dim, 0));
    stages.push(matvec("mtp: mlp", None, b, mlp));
    stages.push(vector("mtp: activation", None, b, 2 * match d.moe { Some(m) => m.top_k * m.intermediate, None => 0 }, 0));
    for _ in 0..2 {
        stages.push(vector("mtp: hyper-connection norm", None, b, 3 * d.streams, 0));
        stages.push(matvec("mtp: hyper-connection mix down", None, b, d.hc_lowrank * d.streams));
        stages.push(matvec("mtp: hyper-connection mix up", None, b, d.streams * d.hc_lowrank));
        stages.push(matvec("mtp: hyper-connection inject", None, b, d.streams * d.hc_count));
    }
    stages.push(vector("mtp: mixer norm", None, b, 3 * d.streams, 0));
    stages.push(matvec("mtp: mixer down", None, b, d.hc_lowrank * d.streams));
    stages.push(matvec("mtp: mixer up", None, b, d.streams * d.hc_lowrank));
    stages.push(matvec("mtp: lm_head", None, b, d.vocab * d.hidden));
}