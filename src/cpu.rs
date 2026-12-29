use crate::gguf::{Tensor, Weights};

fn quantize(x: &[f32; 32]) -> ([i8; 32], f32) {
    let d = x.iter().fold(0f32, |a, b| a.max(b.abs())) / 127.;
    if d == 0. {
        return ([0; 32], 0.);
    }
    (std::array::from_fn(|i| (x[i] / d).round() as i8), d)
}

// A reference for --cuda-mxfp8: every projection with e4m3 operands.
#[cfg(test)]
pub mod mxfp8 {
    use crate::{
        cuda::{e4m3, e4m3_value, mxfp8_block},
        gguf::Tensor,
    };
    use std::{
        collections::HashMap,
        sync::{Arc, LazyLock, Mutex},
    };
    pub static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    type Decoded = Arc<Vec<[f32; 32]>>;
    static WEIGHTS: LazyLock<Mutex<HashMap<usize, Decoded>>> = LazyLock::new(Default::default);

    fn decode(codes: [u8; 32], sf: u8) -> [f32; 32] {
        let scale = 2f32.powi(i32::from(sf) - 127);
        codes.map(|c| e4m3_value(c & 0x7f) * if c < 0x80 { scale } else { -scale })
    }

    pub fn linear(w: &Tensor, x: &[f32]) -> Vec<f32> {
        let table: [f32; 127] = std::array::from_fn(|i| e4m3_value(i as u8));
        let weights = WEIGHTS
            .lock()
            .unwrap()
            .entry(w as *const Tensor as usize)
            .or_insert_with(|| {
                Arc::new(
                    w.blocks
                        .iter()
                        .map(|(q, d)| {
                            let (codes, sf) = mxfp8_block(q, *d, &table);
                            decode(codes, sf)
                        })
                        .collect(),
                )
            })
            .clone();
        let input: Vec<[f32; 32]> = x
            .as_chunks::<32>()
            .0
            .iter()
            .map(|block| {
                let peak = block.iter().fold(0f32, |a, b| a.max(b.abs()));
                let sf = crate::cuda::ue8m0_for(peak);
                let inverse = 2f32.powi(127 - i32::from(sf));
                decode(block.map(|v| e4m3(v * inverse, &table)), sf)
            })
            .collect();
        weights
            .chunks_exact(input.len())
            .map(|row| {
                row.iter()
                    .zip(&input)
                    .map(|(w, a)| w.iter().zip(a).map(|(w, a)| w * a).sum::<f32>())
                    .sum()
            })
            .collect()
    }
}

fn linear(w: &Tensor, x: &[f32]) -> Vec<f32> {
    #[cfg(test)]
    if mxfp8::ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return mxfp8::linear(w, x);
    }
    let input: Vec<_> = x.as_chunks::<32>().0.iter().map(quantize).collect();
    w.blocks
        .chunks_exact(input.len())
        .map(|row| {
            row.iter()
                .zip(&input)
                .map(|((q, d), (a, s))| {
                    let mut sum = 0i32;
                    for i in 0..32 {
                        sum += q[i] as i32 * a[i] as i32;
                    }
                    sum as f32 * d * s
                })
                .sum()
        })
        .collect()
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn norm(x: &[f32], w: &Tensor) -> Vec<f32> {
    let inv = (dot(x, x) / x.len() as f32 + 1e-5).sqrt().recip();
    x.iter().zip(&w.floats).map(|(v, s)| v * inv * s).collect()
}
fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}

fn rope(x: &mut [f32], pos: usize) {
    for head in x.as_chunks_mut::<64>().0 {
        for i in 0..32 {
            let (s, c) = (pos as f32 * 1e11f32.powf(-(i as f32) / 32.)).sin_cos();
            let (a, b) = (head[i], head[i + 32]);
            head[i] = a * c - b * s;
            head[i + 32] = a * s + b * c;
        }
    }
}

use crate::cli::Format;
use half::f16;

enum CacheRow {
    Full(Vec<f32>),
    Half(Vec<f16>),
    Int8(Vec<([i8; 64], f16)>),
}
impl CacheRow {
    fn pack(x: Vec<f32>, format: Option<Format>) -> Self {
        match format {
            None => Self::Full(x),
            Some(Format::Fp16) => Self::Half(x.into_iter().map(f16::from_f32).collect()),
            Some(Format::Int8) => Self::Int8(
                x.as_chunks::<64>()
                    .0
                    .iter()
                    .map(|head| {
                        let scale = head.iter().fold(0f32, |a, b| a.max(b.abs())) / 127.;
                        let denom = if scale == 0. { 1. } else { scale };
                        (
                            head.map(|v| (v / denom).round() as i8),
                            f16::from_f32(scale),
                        )
                    })
                    .collect(),
            ),
        }
    }
    fn get(&self, i: usize) -> f32 {
        match self {
            Self::Full(x) => x[i],
            Self::Half(x) => x[i].to_f32(),
            Self::Int8(x) => {
                let (q, d) = &x[i / 64];
                q[i % 64] as f32 * d.to_f32()
            }
        }
    }
}

struct Layer<'a> {
    weights: std::collections::HashMap<&'a str, &'a Tensor>,
    kv: Vec<(CacheRow, CacheRow)>,
    format: Option<Format>,
    history: Vec<[f32; 4]>,
    state: Vec<[f32; 64]>,
}
impl Layer<'_> {
    fn attention(&mut self, x: &[f32]) -> Vec<f32> {
        let w = &self.weights;
        let mut q = linear(w["attn_q.weight"], x);
        let mut k = linear(w["attn_k.weight"], x);
        rope(&mut q, self.kv.len());
        rope(&mut k, self.kv.len());
        self.kv.push((
            CacheRow::pack(k, self.format),
            CacheRow::pack(linear(w["attn_v.weight"], x), self.format),
        ));
        let mut y = vec![0.; 512];
        for (h, query) in q.as_chunks::<64>().0.iter().enumerate() {
            let offset = h / 4 * 64;
            let mut scores: Vec<_> = self
                .kv
                .iter()
                .map(|(k, _)| {
                    query
                        .iter()
                        .enumerate()
                        .map(|(i, q)| q * k.get(offset + i))
                        .sum::<f32>()
                        / 8.
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for s in &mut scores {
                *s = (*s - max).exp();
            }
            let total: f32 = scores.iter().sum();
            for ((_, v), score) in self.kv.iter().zip(scores) {
                for j in 0..64 {
                    y[64 * h + j] += score / total * v.get(offset + j);
                }
            }
        }
        linear(w["attn_output.weight"], &y)
    }

    fn mamba(&mut self, x: &[f32]) -> Vec<f32> {
        let w = &self.weights;
        let input = linear(w["ssm_in.weight"], x);
        // Projection order: gate, convolution input (X, B, C), time steps.
        let (gate, rest) = input.split_at(768);
        let (xbc, dt) = rest.split_at(896);
        let mut conv = [0.; 896];
        for (i, hist) in self.history.iter_mut().enumerate() {
            hist.rotate_left(1);
            hist[3] = xbc[i];
            conv[i] = silu(
                dot(hist, &w["ssm_conv1d.weight"].floats[i * 4..i * 4 + 4])
                    + w["ssm_conv1d.bias"].floats[i],
            );
        }
        let (values, bc) = conv.split_at(768);
        let (b, c) = bc.split_at(64);
        let mut y = [0.; 768];
        for (h, &step) in dt.iter().enumerate() {
            let t = step + w["ssm_dt.bias"].floats[h];
            let delta = t.max(0.) + (-t.abs()).exp().ln_1p();
            let decay = (delta * w["ssm_a"].floats[h]).exp();
            for i in h * 32..h * 32 + 32 {
                let state = &mut self.state[i];
                for j in 0..64 {
                    state[j] = decay * state[j] + delta * values[i] * b[j];
                }
                y[i] = (dot(state, c) + values[i] * w["ssm_d"].floats[h]) * silu(gate[i]);
            }
        }
        linear(w["ssm_out.weight"], &y)
    }
    fn forward(&mut self, x: &mut [f32]) {
        let input = norm(x, self.weights["attn_norm.weight"]);
        let a = self.attention(&input);
        let m = self.mamba(&input);
        for i in 0..512 {
            x[i] += a[i] + m[i];
        }
        let w = &self.weights;
        let input = norm(x, w["ffn_norm"]);
        let mut up = linear(w["ffn_up.weight"], &input);
        let gate = linear(w["ffn_gate.weight"], &input);
        for i in 0..768 {
            up[i] *= silu(gate[i]);
        }
        let down = linear(w["ffn_down.weight"], &up);
        for i in 0..512 {
            x[i] += down[i];
        }
    }
}
pub struct Engine<'a> {
    layers: Vec<Layer<'a>>,
    embedding: &'a Tensor,
    output_norm: &'a Tensor,
    // Of the last sampled step.
    #[cfg(test)]
    pub logits: Vec<f32>,
}
impl<'a> Engine<'a> {
    pub fn with_format(w: &'a Weights, format: Option<Format>) -> Self {
        let layers = (0..24)
            .map(|i| {
                let prefix = format!("blk.{i}.");
                Layer {
                    weights: w
                        .iter()
                        .filter_map(|(name, t)| name.strip_prefix(&prefix).map(|key| (key, t)))
                        .collect(),
                    kv: vec![],
                    format,
                    history: vec![[0.; 4]; 896],
                    state: vec![[0.; 64]; 768],
                }
            })
            .collect();
        Self {
            layers,
            embedding: &w["token_embd.weight"],
            output_norm: &w["output_norm.weight"],
            #[cfg(test)]
            logits: Vec::new(),
        }
    }
    pub fn step(&mut self, id: usize, sample: bool) -> usize {
        let mut x: Vec<_> = self.embedding.blocks[id * 16..id * 16 + 16]
            .iter()
            .flat_map(|(q, d)| q.map(|v| v as f32 * d))
            .collect();
        for layer in &mut self.layers {
            layer.forward(&mut x);
        }
        if !sample {
            return 0;
        }
        let logits = linear(self.embedding, &norm(&x, self.output_norm));
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        #[cfg(test)]
        {
            self.logits = logits;
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_block() {
        assert_eq!(quantize(&[0.; 32]), ([0; 32], 0.));
    }
    #[test]
    fn signed_dot_applies_each_blocks_scale() {
        let w = Tensor {
            floats: vec![],
            blocks: vec![([-128; 32], 0.5), ([127; 32], 0.25)],
        };
        let mut x = [127.; 64];
        x[32..].fill(-254.);
        assert_eq!(linear(&w, &x), [32. * (-64. * 127. - 127. * 0.25 * 254.)]);
    }
}

#[test]
fn int8_heads_have_independent_scales() {
    let mut x = vec![0.; 128];
    x[64] = -127.;
    x[127] = 63.;
    let packed = CacheRow::pack(x, Some(Format::Int8));
    assert_eq!(packed.get(0), 0.);
    assert_eq!(packed.get(64), -127.);
    assert_eq!(packed.get(127), 63.);
}
