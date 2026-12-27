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
    Ok(model)
}

#[test]
fn half_scales() {
    assert_eq!(scale(0x3c00), 1.);
    assert_eq!(scale(0xb800), -0.5);
    assert_eq!(scale(1), 2f32.powi(-24));
}
