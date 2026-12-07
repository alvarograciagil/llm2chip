//! The scales and biases of a packed matrix carry their own type: the FP16 converters
//! write F16, and the oQ converters write BF16. Both must decode to the same weights.

use sim::Weights;
use std::path::Path;

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect()
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect()
}

/// Writes one 2×8 matrix of 4-bit codes — one group of eight columns — with scales and
/// biases stored as `dtype`, and reads its rows back.
fn rows_stored_with(dir: &Path, dtype: &str, scale_bytes: Vec<u8>, bias_bytes: Vec<u8>) -> Vec<Vec<f32>> {
    std::fs::create_dir_all(dir).unwrap();
    let mut w = chip_trace::tiny::Writer::default();
    // Row 0: codes 1..=8 by nibble; row 1: code fifteen eight times.
    let row0: u32 = (1..=8).enumerate().fold(0, |acc, (i, c)| acc | (c << (4 * i)));
    let row1: u32 = 0xFFFF_FFFF;
    let words: Vec<u8> = row0.to_le_bytes().into_iter().chain(row1.to_le_bytes()).collect();
    w.tensor("m.weight", "U32", &[2, 1], words);
    w.tensor("m.scales", dtype, &[2, 1], scale_bytes);
    w.tensor("m.biases", dtype, &[2, 1], bias_bytes);
    w.write(&dir.join("model.safetensors"));
    let weights = Weights::open(dir).unwrap();
    let m = weights.matrix("m").unwrap();
    (0..2).map(|row| m.row(row, 8).unwrap()).collect()
}

#[test]
fn bf16_scales_decode_to_the_weights_f16_stores() {
    let base = std::env::temp_dir().join(format!("llm2chip-scale-fmt-{}", std::process::id()));
    // Row 0: scale 0.5, bias 0.25 → code·0.5 + 0.25. Row 1: scale 0.25, bias -0.5 → 3.25.
    // Powers of two, so F16 and BF16 store them exactly and must agree bit for bit.
    let scales = [0.5f32, 0.25];
    let biases = [0.25f32, -0.5];
    let from_bf16 = rows_stored_with(&base.join("bf16"), "BF16", bf16_bytes(&scales), bf16_bytes(&biases));
    let from_f16 = rows_stored_with(&base.join("f16"), "F16", f16_bytes(&scales), f16_bytes(&biases));

    let expected = [
        (1..=8).map(|c| c as f32 * 0.5 + 0.25).collect::<Vec<f32>>(),
        vec![3.25f32; 8],
    ];
    for (row, (got, want)) in from_bf16.iter().zip(&expected).enumerate() {
        for (j, (g, e)) in got.iter().zip(want).enumerate() {
            assert!((g - e).abs() < 1e-6, "BF16 row {row} column {j}: {g} against {e}");
        }
    }
    assert_eq!(from_bf16, from_f16, "the two storages decode differently");
    std::fs::remove_dir_all(&base).ok();
}