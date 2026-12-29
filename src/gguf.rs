use std::{
    collections::HashMap,
    io::{self, ErrorKind::InvalidData, Read},
};

pub type Weights = HashMap<String, Tensor>;
#[derive(Default)]
pub struct Tensor {
    pub floats: Vec<f32>,
    pub blocks: Vec<([i8; 32], f32)>,
}
pub struct Model {
    pub weights: Weights,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
}

fn int<const N: usize>(r: &mut &[u8]) -> io::Result<usize> {
    let mut bytes = [0; 8];
    r.read_exact(&mut bytes[..N])?;
    Ok(u64::from_le_bytes(bytes) as usize)
}

fn string(r: &mut &[u8]) -> io::Result<String> {
    let n = int::<8>(r)?;
    let bytes = r.split_off(..n).ok_or(InvalidData)?;
    String::from_utf8(bytes.to_vec()).map_err(|_| InvalidData.into())
}

fn scale(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exp = (bits >> 10) & 31;
    let mantissa = (bits & 1023) as f32;
    sign * if exp == 0 {
        mantissa * 2f32.powi(-24)
    } else {
        (1024.0 + mantissa) * 2f32.powi(exp as i32 - 25)
    }
}

// GGUF v3 subset for Falcon H1 Tiny Q8_0, with default 32-byte alignment.
pub fn load(bytes: &[u8]) -> io::Result<Model> {
    let mut r = bytes;
    if r.split_off(..4) != Some(b"GGUF".as_slice()) || int::<4>(&mut r)? != 3 {
        return Err(io::Error::new(InvalidData, "Expected GGUF v3"));
    }
    let count = int::<8>(&mut r)?;
    let mut model = Model {
        weights: HashMap::new(),
        tokens: vec![],
        merges: vec![],
    };
    let mut meta = HashMap::new();
    for _ in 0..int::<8>(&mut r)? {
        let key = string(&mut r)?;
        match int::<4>(&mut r)? {
            4 | 6 => {
                meta.insert(key, int::<4>(&mut r)?);
            }
            8 => {
                let value = string(&mut r)?;
                if key == "general.architecture" && value != "falcon-h1" {
                    return Err(InvalidData.into());
                }
            }
            9 => {
                let kind = int::<4>(&mut r)?;
                let len = int::<8>(&mut r)?;
                match kind {
                    8 => {
                        let values = (0..len)
                            .map(|_| string(&mut r))
                            .collect::<io::Result<Vec<_>>>()?;
                        match key.as_str() {
                            "tokenizer.ggml.tokens" => model.tokens = values,
                            "tokenizer.ggml.merges" => model.merges = values,
                            _ => {}
                        }
                    }
                    4..=6 => {
                        r.split_off(..len.checked_mul(4).ok_or(InvalidData)?)
                            .ok_or(InvalidData)?;
                    }
                    _ => return Err(InvalidData.into()),
                }
            }
            _ => return Err(InvalidData.into()),
        }
    }
    for (key, expected) in [
        ("block_count", 24),
        ("embedding_length", 512),
        ("ssm.inner_size", 768),
        ("attention.head_count", 8),
        ("attention.head_count_kv", 2),
        ("ssm.state_size", 64),
        ("ssm.time_step_rank", 24),
        ("feed_forward_length", 768),
    ] {
        if meta.get(&format!("falcon-h1.{key}")) != Some(&expected) {
            return Err(io::Error::new(InvalidData, "Expected Falcon H1 Tiny 90M"));
        }
    }
    let mut tensors = vec![];
    for _ in 0..count {
        let name = string(&mut r)?;
        let mut size = 1usize;
        for _ in 0..int::<4>(&mut r)? {
            size = size.checked_mul(int::<8>(&mut r)?).ok_or(InvalidData)?;
        }
        tensors.push((name, size, int::<4>(&mut r)?, int::<8>(&mut r)?));
    }
    let data = bytes
        .get((bytes.len() - r.len()).next_multiple_of(32)..)
        .ok_or(InvalidData)?;
    for (name, size, kind, offset) in tensors {
        let src = data.get(offset..).ok_or(InvalidData)?;
        let mut w = Tensor::default();
        match kind {
            0 if size <= src.len() / 4 => {
                w.floats.extend(
                    src[..size * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b)),
                );
            }
            8 if size % 32 == 0 && size / 32 <= src.len() / 34 => {
                w.blocks.reserve(size / 32);
                for block in src[..size / 32 * 34].as_chunks::<34>().0 {
                    let d = scale(u16::from_le_bytes([block[0], block[1]]));
                    let q: [u8; 32] = block[2..].try_into().unwrap();
                    w.blocks.push((q.map(|x| x as i8), d));
                }
            }
            _ => {
                return Err(io::Error::new(
                    InvalidData,
                    format!("Invalid or unsupported tensor {name} type {kind}"),
                ));
            }
        }
        model.weights.insert(name, w);
    }
    validate(&model.weights).map_err(|e| io::Error::new(InvalidData, e))?;
    Ok(model)
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    F32,
    Q8,
}

// Every tensor the engines read, with its number of values. cpu.rs, cuda.rs and
// the kernels index these without further checks, on the GPU out of bounds.
fn expected_tensors() -> Vec<(String, Kind, usize)> {
    use Kind::*;
    let mut all = vec![
        ("token_embd.weight".into(), Q8, 32768 * 512),
        ("output_norm.weight".into(), F32, 512),
    ];
    for i in 0..24 {
        for (name, kind, size) in [
            ("attn_norm.weight", F32, 512),
            // Projections: rows times the columns of their input. The CUDA engine
            // concatenates the first four, and the two FFN ones, row after row.
            ("attn_q.weight", Q8, 512 * 512),
            ("attn_k.weight", Q8, 128 * 512),
            ("attn_v.weight", Q8, 128 * 512),
            ("ssm_in.weight", Q8, 1688 * 512),
            ("attn_output.weight", Q8, 512 * 512),
            // Four taps and a bias for each of the 896 convolution channels.
            ("ssm_conv1d.weight", F32, 896 * 4),
            ("ssm_conv1d.bias", F32, 896),
            // One value per head of 32 channels.
            ("ssm_dt.bias", F32, 24),
            ("ssm_a", F32, 24),
            ("ssm_d", F32, 24),
            ("ssm_out.weight", Q8, 512 * 768),
            ("ffn_norm", F32, 512),
            ("ffn_up.weight", Q8, 768 * 512),
            ("ffn_gate.weight", Q8, 768 * 512),
            ("ffn_down.weight", Q8, 512 * 768),
        ] {
            all.push((format!("blk.{i}.{name}"), kind, size));
        }
    }
    all
}

fn validate(weights: &Weights) -> Result<(), String> {
    let kind_name = |kind| if kind == Kind::F32 { "f32" } else { "Q8_0" };
    for (name, kind, size) in expected_tensors() {
        let expected = format!("{size} {} values", kind_name(kind));
        let Some(tensor) = weights.get(&name) else {
            return Err(format!("Tensor {name} is missing: expected {expected}"));
        };
        // The loader fills only the vector of the tensor's type.
        let (found, actual) = if tensor.blocks.is_empty() {
            (Kind::F32, tensor.floats.len())
        } else {
            (Kind::Q8, tensor.blocks.len() * 32)
        };
        if (found, actual) != (kind, size) {
            return Err(format!(
                "Tensor {name}: expected {expected}, found {actual} {} values",
                kind_name(found)
            ));
        }
    }
    Ok(())
}

#[test]
fn weight_validation() {
    let tensor = |kind, size| match kind {
        Kind::F32 => Tensor {
            floats: vec![0.; size],
            blocks: vec![],
        },
        Kind::Q8 => Tensor {
            floats: vec![],
            blocks: vec![([0; 32], 0.); size / 32],
        },
    };
    let mut weights: Weights = expected_tensors()
        .into_iter()
        .map(|(name, kind, size)| (name, tensor(kind, size)))
        .collect();
    assert_eq!(validate(&weights), Ok(()));
    // Replaces one tensor, or removes it, and returns the error.
    let mut broken = |name: &str, replacement: Option<Tensor>| {
        let original = weights.remove(name).unwrap();
        if let Some(t) = replacement {
            weights.insert(name.into(), t);
        }
        let error = validate(&weights).unwrap_err();
        weights.insert(name.into(), original);
        error
    };
    assert_eq!(
        broken("blk.23.ssm_a", None),
        "Tensor blk.23.ssm_a is missing: expected 24 f32 values"
    );
    assert_eq!(
        broken("blk.3.ssm_conv1d.weight", Some(tensor(Kind::F32, 3583))),
        "Tensor blk.3.ssm_conv1d.weight: expected 3584 f32 values, found 3583 f32 values"
    );
    assert_eq!(
        broken("output_norm.weight", Some(tensor(Kind::F32, 513))),
        "Tensor output_norm.weight: expected 512 f32 values, found 513 f32 values"
    );
    assert_eq!(
        broken(
            "blk.0.ffn_up.weight",
            Some(tensor(Kind::Q8, 768 * 512 - 32))
        ),
        "Tensor blk.0.ffn_up.weight: expected 393216 Q8_0 values, found 393184 Q8_0 values"
    );
    assert_eq!(
        broken("token_embd.weight", Some(tensor(Kind::F32, 32768 * 512))),
        "Tensor token_embd.weight: expected 16777216 Q8_0 values, found 16777216 f32 values"
    );
    assert_eq!(
        broken("blk.1.ffn_norm", Some(tensor(Kind::Q8, 512))),
        "Tensor blk.1.ffn_norm: expected 512 f32 values, found 512 Q8_0 values"
    );
}

#[test]
fn half_scales() {
    assert_eq!(scale(0x3c00), 1.);
    assert_eq!(scale(0xb800), -0.5);
    assert_eq!(scale(1), 2f32.powi(-24));
}
