use crate::tokenizer;
use std::{
    collections::HashMap,
    io::{self, ErrorKind::InvalidData},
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

fn bad(message: impl Into<String>) -> io::Error {
    io::Error::new(InvalidData, message.into())
}

// The next n bytes; n may come from the file.
fn take<'a>(r: &mut &'a [u8], n: usize) -> io::Result<&'a [u8]> {
    let left = r.len();
    r.split_off(..n).ok_or_else(|| {
        bad(format!(
            "Truncated GGUF: expected {n} more bytes, found {left}"
        ))
    })
}

fn int<const N: usize>(r: &mut &[u8]) -> io::Result<usize> {
    let mut bytes = [0; 8];
    bytes[..N].copy_from_slice(take(r, N)?);
    Ok(u64::from_le_bytes(bytes) as usize)
}

fn string(r: &mut &[u8]) -> io::Result<String> {
    let n = int::<8>(r)?;
    String::from_utf8(take(r, n)?.to_vec()).map_err(|_| bad("GGUF string is not UTF-8"))
}

fn scale(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exp = (bits >> 10) & 31;
    let mantissa = (bits & 1023) as f32;
    sign * if exp == 0 {
        mantissa * 2f32.powi(-24)
    } else if exp == 31 {
        if mantissa == 0.0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1024.0 + mantissa) * 2f32.powi(exp as i32 - 25)
    }
}

// What the header says about one tensor. dims are in GGUF order: the first one
// is contiguous in memory (for a projection, the columns of its input).
struct Info {
    dims: Vec<usize>,
    kind: usize,
    offset: usize,
}

// GGUF v3 subset for Falcon H1 Tiny Q8_0, with default 32-byte alignment.
// Reads the header only and returns the tensor data that follows it.
fn parse(bytes: &[u8]) -> io::Result<(Model, HashMap<String, Info>, &[u8])> {
    let mut r = bytes;
    if take(&mut r, 4).ok() != Some(b"GGUF".as_slice()) || int::<4>(&mut r)? != 3 {
        return Err(bad("Expected GGUF v3"));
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
                    return Err(bad(format!("{key}: expected falcon-h1, found {value}")));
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
                        let size = len
                            .checked_mul(4)
                            .ok_or_else(|| bad(format!("{key}: array of {len} is too long")))?;
                        take(&mut r, size)?;
                    }
                    _ => return Err(bad(format!("{key}: unsupported array type {kind}"))),
                }
            }
            kind => return Err(bad(format!("{key}: unsupported value type {kind}"))),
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
        let found = meta.get(&format!("falcon-h1.{key}"));
        if found != Some(&expected) {
            return Err(bad(format!(
                "Expected Falcon H1 Tiny 90M: falcon-h1.{key} should be {expected}, found {}",
                found.map_or("nothing".into(), usize::to_string)
            )));
        }
    }
    let mut tensors = HashMap::new();
    for _ in 0..count {
        let name = string(&mut r)?;
        let n = int::<4>(&mut r)?;
        if n > 4 {
            return Err(bad(format!(
                "Tensor {name}: expected at most 4 dimensions, found {n}"
            )));
        }
        let dims = (0..n)
            .map(|_| int::<8>(&mut r))
            .collect::<io::Result<Vec<_>>>()?;
        let kind = int::<4>(&mut r)?;
        let offset = int::<8>(&mut r)?;
        // Q8_0 rows are whole blocks of 32 values.
        if kind == Kind::Q8 as usize && !dims.first().is_some_and(|d| d % 32 == 0) {
            return Err(bad(format!(
                "Tensor {name}: expected a first Q8_0 dimension that is a multiple of 32, found shape {dims:?}"
            )));
        }
        let info = Info { dims, kind, offset };
        if tensors.insert(name.clone(), info).is_some() {
            return Err(bad(format!("Tensor {name} appears twice")));
        }
    }
    let data = bytes
        .get((bytes.len() - r.len()).next_multiple_of(32)..)
        .unwrap_or_default();
    Ok((model, tensors, data))
}

// src starts at the tensor's offset. values matches the expected shape, so the
// sizes here are small.
fn read_tensor(name: &str, kind: Kind, values: usize, src: &[u8]) -> io::Result<Tensor> {
    let size = match kind {
        Kind::F32 => values * 4,
        Kind::Q8 => values / 32 * 34,
    };
    let Some(src) = src.get(..size) else {
        return Err(bad(format!(
            "Tensor {name}: expected {size} bytes of data, found {}",
            src.len()
        )));
    };
    let mut w = Tensor::default();
    match kind {
        Kind::F32 => {
            w.floats.extend(
                src.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b)),
            );
            if let Some(i) = w.floats.iter().position(|v| !v.is_finite()) {
                return Err(bad(format!(
                    "Tensor {name}: expected finite weights, found {} at {i}",
                    w.floats[i]
                )));
            }
        }
        Kind::Q8 => {
            w.blocks.reserve(values / 32);
            for block in src.as_chunks::<34>().0 {
                let d = scale(u16::from_le_bytes([block[0], block[1]]));
                let q: [u8; 32] = block[2..].try_into().unwrap();
                w.blocks.push((q.map(|x| x as i8), d));
            }
            if let Some(i) = w.blocks.iter().position(|(_, d)| !d.is_finite()) {
                return Err(bad(format!(
                    "Tensor {name}: expected finite scales, found {} in block {i}",
                    w.blocks[i].1
                )));
            }
        }
    }
    Ok(w)
}

pub fn load(bytes: &[u8]) -> io::Result<Model> {
    let (mut model, tensors, data) = parse(bytes)?;
    tokenizer::check(&model.tokens, &model.merges).map_err(bad)?;
    let expected = expected_tensors();
    check_tensors(&tensors, &expected)?;
    // Only what the engines use is read: other tensors cannot make us allocate.
    for (name, kind, shape) in expected {
        let src = data.get(tensors[&name].offset..).unwrap_or_default();
        let tensor = read_tensor(&name, kind, shape.iter().product(), src)?;
        model.weights.insert(name, tensor);
    }
    Ok(model)
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    F32 = 0,
    Q8 = 8,
}

// Every tensor the engines read, with its shape in GGUF order. cpu.rs, cuda.rs
// and the kernels index these without further checks, on the GPU out of bounds.
fn expected_tensors() -> Vec<(String, Kind, &'static [usize])> {
    use Kind::*;
    let mut all: Vec<(String, Kind, &[usize])> = vec![
        ("token_embd.weight".into(), Q8, &[512, 32768]),
        ("output_norm.weight".into(), F32, &[512]),
    ];
    for i in 0..24 {
        let block: [(&str, Kind, &[usize]); 16] = [
            ("attn_norm.weight", F32, &[512]),
            // Projections: the columns of their input, then rows. The CUDA engine
            // concatenates the first four, and the two FFN ones, row after row.
            ("attn_q.weight", Q8, &[512, 512]),
            ("attn_k.weight", Q8, &[512, 128]),
            ("attn_v.weight", Q8, &[512, 128]),
            ("ssm_in.weight", Q8, &[512, 1688]),
            ("attn_output.weight", Q8, &[512, 512]),
            // Four taps and a bias for each of the 896 convolution channels.
            ("ssm_conv1d.weight", F32, &[4, 896]),
            ("ssm_conv1d.bias", F32, &[896]),
            // One value per head of 32 channels.
            ("ssm_dt.bias", F32, &[24]),
            ("ssm_a", F32, &[1, 24]),
            ("ssm_d", F32, &[1, 24]),
            ("ssm_out.weight", Q8, &[768, 512]),
            ("ffn_norm", F32, &[512]),
            ("ffn_up.weight", Q8, &[512, 768]),
            ("ffn_gate.weight", Q8, &[512, 768]),
            ("ffn_down.weight", Q8, &[768, 512]),
        ];
        for (name, kind, shape) in block {
            all.push((format!("blk.{i}.{name}"), kind, shape));
        }
    }
    all
}

// The exact shape, not only the number of values: swapped dimensions would be
// read as a different matrix.
fn check_tensors(
    tensors: &HashMap<String, Info>,
    expected: &[(String, Kind, &[usize])],
) -> io::Result<()> {
    let kind_name = |kind| match kind {
        0 => "f32".into(),
        8 => "Q8_0".into(),
        other => format!("type {other}"),
    };
    for (name, kind, shape) in expected {
        let wanted = format!("{} shape {shape:?}", kind_name(*kind as usize));
        let Some(info) = tensors.get(name) else {
            return Err(bad(format!("Tensor {name} is missing: expected {wanted}")));
        };
        if info.kind != *kind as usize || info.dims != *shape {
            return Err(bad(format!(
                "Tensor {name}: expected {wanted}, found {} shape {:?}",
                kind_name(info.kind),
                info.dims
            )));
        }
    }
    Ok(())
}

// A GGUF with the hyperparameters and tensor headers only, without data.
#[cfg(test)]
fn header(tensors: &[(&str, &[usize], usize)]) -> Vec<u8> {
    fn put(out: &mut Vec<u8>, value: usize, bytes: usize) {
        out.extend(&(value as u64).to_le_bytes()[..bytes]);
    }
    fn text(out: &mut Vec<u8>, s: &str) {
        put(out, s.len(), 8);
        out.extend(s.bytes());
    }
    let meta = [
        ("block_count", 24),
        ("embedding_length", 512),
        ("ssm.inner_size", 768),
        ("attention.head_count", 8),
        ("attention.head_count_kv", 2),
        ("ssm.state_size", 64),
        ("ssm.time_step_rank", 24),
        ("feed_forward_length", 768),
    ];
    let mut out = b"GGUF".to_vec();
    put(&mut out, 3, 4);
    put(&mut out, tensors.len(), 8);
    put(&mut out, meta.len(), 8);
    for (key, value) in meta {
        text(&mut out, &format!("falcon-h1.{key}"));
        put(&mut out, 4, 4);
        put(&mut out, value, 4);
    }
    for &(name, dims, kind) in tensors {
        text(&mut out, name);
        put(&mut out, dims.len(), 4);
        for &d in dims {
            put(&mut out, d, 8);
        }
        put(&mut out, kind, 4);
        put(&mut out, 0, 8);
    }
    out
}

#[cfg(test)]
fn error<T>(result: io::Result<T>) -> String {
    let e = result.err().expect("expected an error");
    assert_eq!(e.kind(), InvalidData);
    e.to_string()
}

#[test]
fn header_validation() {
    let one: &[(&str, &[usize], usize)] = &[("a", &[32, 2], 8)];
    assert!(parse(&header(one)).is_ok());
    // Also of a tensor the engines do not read.
    assert_eq!(
        error(parse(&header(&[one[0], one[0]]))),
        "Tensor a appears twice"
    );
    assert_eq!(
        error(parse(&header(&[("a", &[1; 5], 0)]))),
        "Tensor a: expected at most 4 dimensions, found 5"
    );
    assert_eq!(
        error(parse(&header(&[("a", &[24, 32], 8)]))),
        "Tensor a: expected a first Q8_0 dimension that is a multiple of 32, found shape [24, 32]"
    );
    let bytes = header(one);
    for end in 0..bytes.len() {
        error(parse(&bytes[..end]));
    }
    // A string length beyond the file must not be allocated or overflow.
    let mut huge = bytes;
    huge[24..32].fill(255);
    assert!(error(parse(&huge)).starts_with("Truncated GGUF"));
    assert_eq!(
        error(read_tensor("a", Kind::F32, 2, &[0; 7])),
        "Tensor a: expected 8 bytes of data, found 7"
    );
}

#[test]
fn tensor_validation() {
    let expected = expected_tensors();
    let mut tensors: HashMap<String, Info> = expected
        .iter()
        .map(|(name, kind, shape)| {
            let info = Info {
                dims: shape.to_vec(),
                kind: *kind as usize,
                offset: 0,
            };
            (name.clone(), info)
        })
        .collect();
    assert!(check_tensors(&tensors, &expected).is_ok());
    // Replaces one tensor's header, or removes it, and returns the error.
    let mut broken = |name: &str, replacement: Option<(Kind, &[usize])>| {
        let original = tensors.remove(name).unwrap();
        if let Some((kind, dims)) = replacement {
            let info = Info {
                dims: dims.to_vec(),
                kind: kind as usize,
                offset: 0,
            };
            tensors.insert(name.into(), info);
        }
        let message = error(check_tensors(&tensors, &expected));
        tensors.insert(name.into(), original);
        message
    };
    assert_eq!(
        broken("blk.23.ssm_a", None),
        "Tensor blk.23.ssm_a is missing: expected f32 shape [1, 24]"
    );
    // The same number of values with swapped dimensions.
    assert_eq!(
        broken("blk.0.attn_k.weight", Some((Kind::Q8, &[128, 512]))),
        "Tensor blk.0.attn_k.weight: expected Q8_0 shape [512, 128], found Q8_0 shape [128, 512]"
    );
    assert_eq!(
        broken("blk.3.ssm_conv1d.weight", Some((Kind::F32, &[896, 4]))),
        "Tensor blk.3.ssm_conv1d.weight: expected f32 shape [4, 896], found f32 shape [896, 4]"
    );
    assert_eq!(
        broken("output_norm.weight", Some((Kind::F32, &[513]))),
        "Tensor output_norm.weight: expected f32 shape [512], found f32 shape [513]"
    );
    assert_eq!(
        broken("token_embd.weight", Some((Kind::F32, &[512, 32768]))),
        "Tensor token_embd.weight: expected Q8_0 shape [512, 32768], found f32 shape [512, 32768]"
    );
}

#[test]
fn half_scales() {
    assert_eq!(scale(0x3c00), 1.);
    assert_eq!(scale(0xb800), -0.5);
    assert_eq!(scale(1), 2f32.powi(-24));
    assert_eq!(scale(0x7bff), 65504.);
    assert_eq!(scale(0x7c00), f32::INFINITY);
    assert_eq!(scale(0xfc00), f32::NEG_INFINITY);
    assert!(scale(0x7c01).is_nan());
}

#[test]
fn non_finite_values() {
    let floats = [1.0, f32::NAN].map(f32::to_le_bytes).concat();
    assert_eq!(
        error(read_tensor("a", Kind::F32, 2, &floats)),
        "Tensor a: expected finite weights, found NaN at 1"
    );
    // Two blocks of a scale and 32 values; the second scale is infinite.
    let mut blocks = [0; 68];
    blocks[35] = 0x7c;
    assert_eq!(
        error(read_tensor("b", Kind::Q8, 64, &blocks)),
        "Tensor b: expected finite scales, found inf in block 1"
    );
}
