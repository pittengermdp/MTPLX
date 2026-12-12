//! Time of one `Sampler::sample` call on a single row of Qwen4 logits.
//!
//! The row holds 248,320 deterministic pseudo-random bf16 values, so no model
//! pack is read. Greedy decoding is an argmax on the GPU; the other cases copy
//! the row to the host and run temperature, top-k and top-p there.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use mtplx_engine::{Sampler, SamplingParams};
use mtplx_mlx::mlx_rs::{Array, Dtype};

/// Qwen4's vocabulary.
const VOCAB: usize = 248_320;

/// One `[1, 1, VOCAB]` bf16 row of values in about [-10, 10), evaluated.
fn logits() -> Array {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let values: Vec<f32> = (0..VOCAB)
        .map(|_| {
            // splitmix64
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let top = u16::try_from(z >> 48).expect("the top 16 bits fit in a u16");
            f32::from(top) / 65_536.0 * 20.0 - 10.0
        })
        .collect();
    let vocab = i32::try_from(VOCAB).expect("the vocabulary fits in an i32");
    let row = Array::from_slice(&values, &[1, 1, vocab])
        .as_dtype(Dtype::Bfloat16)
        .expect("cast the logits to bf16");
    row.eval().expect("evaluate the logits");
    row
}

fn sampling(c: &mut Criterion) {
    let logits = logits();
    let cases = [
        ("greedy", 0.0, 1.0, 0),
        ("top_k_40", 0.7, 1.0, 40),
        ("top_p_0.95", 0.7, 0.95, 0),
        ("top_k_20_top_p_0.8", 0.7, 0.8, 20),
    ];
    let mut group = c.benchmark_group("sampling");
    for (name, temperature, top_p, top_k) in cases {
        let mut sampler = Sampler::new(SamplingParams {
            temperature,
            top_p,
            top_k,
            seed: Some(0),
        });
        group.bench_function(name, |b| {
            b.iter(|| black_box(sampler.sample(black_box(&logits)).expect("sample a token")));
        });
    }
    group.finish();
}

criterion_group!(benches, sampling);
criterion_main!(benches);
