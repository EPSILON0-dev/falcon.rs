use crate::{
    BATCH,
    cli::{Args, Format},
    gguf::{Tensor, Weights},
};
use ocl::{Buffer, Device, Kernel, Platform, ProQue, Result, flags};

// Kernels retain their buffer arguments. The in-order queue allows all layers
// to reuse scratch buffers while each layer owns its KV and recurrent state.
pub struct Engine {
    meta: Buffer<i32>,
    result: Buffer<i32>,
    kernels: Vec<(Kernel, usize, usize)>,
    prefill_end: usize,
    pos: usize,
    context: usize,
    capacity: usize,
    cpu: bool,
}

fn matrix(
    p: &ProQue,
    t: &Tensor,
    rows: usize,
    cols: usize,
    vnni: bool,
) -> Result<(Buffer<i8>, Buffer<f32>)> {
    if t.blocks.len() != rows * cols / 32 {
        return Err("unexpected Q8 matrix shape".into());
    }
    assert!(rows.is_multiple_of(8));
    if vnni {
        // VPDPBUSD multiplies unsigned weights by signed activations. Shift
        // weights by 128 here. pack() computes the per-block correction once.
        // Each 64-byte vector holds four weights for each of 16 outputs.
        let groups = rows.div_ceil(16);
        let mut q = vec![0i8; groups * cols / 32 * 8 * 64];
        let mut d = vec![0f32; groups * cols / 32 * 16];
        for (r, blocks) in t.blocks.chunks_exact(cols / 32).enumerate() {
            for (b, (block, scale)) in blocks.iter().enumerate() {
                let k = r / 16 * (cols / 32) + b;
                d[k * 16 + r % 16] = *scale;
                let start = k * 512 + r % 16 * 4;
                for (j, &v) in block.iter().enumerate() {
                    q[start + j / 4 * 64 + j % 4] = v ^ i8::MIN;
                }
            }
        }
        return Ok((
            p.buffer_builder()
                .len(q.len())
                .copy_host_slice(&q)
                .build()?,
            p.buffer_builder()
                .len(d.len())
                .copy_host_slice(&d)
                .build()?,
        ));
    }
    // Portable layout interleaves eight outputs for each activation.
    let mut q = vec![0i8; rows * cols];
    let mut d = vec![0f32; t.blocks.len()];
    for (r, blocks) in t.blocks.chunks_exact(cols / 32).enumerate() {
        let base = r / 8 * cols;
        for (b, (block, scale)) in blocks.iter().enumerate() {
            d[(base / 32 + b) * 8 + r % 8] = *scale;
            for (j, &v) in block.iter().enumerate() {
                q[(base + b * 32 + j) * 8 + r % 8] = v;
            }
        }
    }
    Ok((
        p.buffer_builder()
            .len(q.len())
            .copy_host_slice(&q)
            .build()?,
        p.buffer_builder()
            .len(d.len())
            .copy_host_slice(&d)
            .build()?,
    ))
}

pub type Target = (Platform, Device);

pub fn devices() -> Vec<Target> {
    let mut devices = vec![];
    for id in ocl::core::get_platform_ids().unwrap_or_default() {
        let p = Platform::new(id);
        let gpus = Device::list(p, Some(flags::DEVICE_TYPE_GPU)).unwrap_or_default();
        for d in Device::list(p, Some(flags::DEVICE_TYPE_ALL)).unwrap_or_default() {
            devices.push((!gpus.contains(&d), (p, d)));
        }
    }
    devices.sort_by_key(|x| x.0);
    devices.into_iter().map(|x| x.1).collect()
}

impl Engine {
    pub fn from_args(w: &Weights, capacity: usize, target: Target, args: &Args) -> Result<Self> {
        Self::configured(
            w,
            capacity,
            std::env::var_os("FALCON_SINGLE_KERNEL").is_some(),
            target,
            args.context_length as usize,
            args.kv_cache_format == Some(Format::Int8),
        )
    }
    #[cfg(test)]
    pub fn new(w: &Weights) -> Result<Self> {
        Self::with_capacity(w, 1)
    }
    #[cfg(test)]
    pub fn with_capacity(w: &Weights, capacity: usize) -> Result<Self> {
        Self::configured(
            w,
            capacity,
            std::env::var_os("FALCON_SINGLE_KERNEL").is_some(),
            *devices().first().ok_or("No OpenCL device")?,
            crate::CONTEXT,
            false,
        )
    }
    fn configured(
        w: &Weights,
        capacity: usize,
        single: bool,
        (platform, device): Target,
        context: usize,
        int8: bool,
    ) -> Result<Self> {
        assert!((1..=BATCH).contains(&capacity));
        // Two heads, each 64 half words or 64 bytes plus one half scale.
        let kv_words = context * if int8 { 66 } else { 128 };
        let cpu = Device::list(platform, Some(flags::DEVICE_TYPE_CPU))?.contains(&device);
        eprintln!("OpenCL: {}", device.name()?);
        #[cfg(target_arch = "x86_64")]
        let vnni = cpu
            && platform.name()? == "Portable Computing Language"
            && std::is_x86_feature_detected!("avx512vnni")
            && std::env::var_os("FALCON_PORTABLE").is_none();
        #[cfg(not(target_arch = "x86_64"))]
        let vnni = false;
        eprintln!("VNNI: {vnni}");
        let build = |vnni: bool| {
            ProQue::builder()
                .platform(platform)
                .device(device)
                .dims(1)
                .src(format!(
                    "#define CONTEXT {context}\n#define KV_INT8 {}\n#define VNNI {}\n{}",
                    int8 as u8,
                    vnni as u8,
                    concat!(
                        include_str!("../kernels/falcon.cl"),
                        "\n",
                        include_str!("../kernels/token.cl")
                    )
                ))
                .build()
        };
        let (p, vnni) = match build(vnni) {
            Ok(p) => (p, vnni),
            Err(err) if vnni => {
                eprintln!("VNNI kernel compilation failed ({err}), using portable kernels");
                (build(false)?, false)
            }
            Err(err) => return Err(err),
        };
        let zeros = |n: usize| {
            p.buffer_builder::<f32>()
                .len(n * capacity)
                .fill_val(0.)
                .build()
        };
        let floats = |t: &Tensor, n: usize| -> Result<Buffer<f32>> {
            if t.floats.len() != n {
                return Err("unexpected F32 tensor shape".into());
            }
            p.buffer_builder().len(n).copy_host_slice(&t.floats).build()
        };
        let meta = p.buffer_builder::<i32>().len(capacity * 4 + 1).build()?;
        let result = p.buffer_builder::<i32>().len(capacity).build()?;

        let mut kernels = vec![];
        macro_rules! run {
            ("gemm",$size:expr,$($arg:expr),+) => {
                let kernel = p.kernel_builder("gemm")$(.arg($arg))+.arg(&meta).build()?;
                let (columns, streams) = if vnni { (16, 8) } else { (8, 4) };
                kernels.push((kernel, ($size as usize).div_ceil(columns), streams));
            };
            ($name:literal,$size:expr,$($arg:expr),+) => {
                kernels.push((p.kernel_builder($name)$(.arg($arg))+.build()?, $size as usize,1usize));
            }
        }
        let x = zeros(512)?;
        let norm = zeros(512)?;
        let q = zeros(if vnni { 2456 } else { 512 })?;
        let k = zeros(128)?;
        let v = zeros(128)?;
        let scores = zeros(context * if vnni { 4 } else { 8 })?;
        let att = zeros(512)?;
        let att_out = zeros(512)?;
        let input = zeros(1688)?;
        let conv = zeros(896)?;
        let mamba = zeros(768)?;
        let m_out = zeros(512)?;
        let up = zeros(if vnni { 1536 } else { 768 })?;
        let gate = zeros(768)?;
        let down = zeros(512)?;
        // dot_tile computes all eight lanes, masking stores in the final tile.
        let padded = capacity.next_multiple_of(8);
        let a = p
            .buffer_builder::<i8>()
            .len(768 * padded)
            .fill_val(0)
            .build()?;
        let s = p
            .buffer_builder::<f32>()
            .len(48 * padded)
            .fill_val(0.)
            .build()?;
        let mut table = vec![0f32; context * 64];
        for pos in 0..context {
            for i in 0..32 {
                let (sin, cos) = (pos as f32 * 1e11f32.powf(-(i as f32) / 32.)).sin_cos();
                table[pos * 64 + i] = cos;
                table[pos * 64 + i + 32] = sin;
            }
        }
        let rope = p
            .buffer_builder::<f32>()
            .len(table.len())
            .copy_host_slice(&table)
            .build()?;
        let att_x = p
            .buffer_builder::<i8>()
            .len(768 * padded)
            .fill_val(0)
            .build()?;
        let att_s = p
            .buffer_builder::<f32>()
            .len(48 * padded)
            .fill_val(0.)
            .build()?;
        let embedding = matrix(&p, &w["token_embd.weight"], 32768, 512, vnni)?;
        if single {
            if !vnni {
                return Err("Single-kernel mode requires PoCL with AVX-512 VNNI".into());
            }
            // The one-launch path stores layers consecutively, allowing a single
            // kernel to address them without any device-side pointer tables.
            let mut kernel = p.kernel_builder("token_step");
            kernel
                .arg(&meta)
                .arg(&result)
                .arg(capacity as i32)
                .arg(0i32)
                .arg(24i32)
                .arg(&embedding.0)
                .arg(&embedding.1)
                .arg(&rope)
                .arg(&x)
                .arg(&q)
                .arg(&conv)
                .arg(&scores)
                .arg(&att_out)
                .arg(&m_out)
                .arg(&up)
                .arg(&down)
                .arg(zeros(32768)?)
                .arg(&a)
                .arg(&s)
                .arg(&att_x)
                .arg(&att_s);
            let half = |n: usize| p.buffer_builder::<u16>().len(24 * n * capacity).build();
            kernel
                .arg(half(kv_words)?)
                .arg(half(kv_words)?)
                .arg(half(768 * 64)?)
                .arg(zeros(24 * 896 * 4)?);
            for (names, rows, cols) in [
                (
                    &[
                        "attn_q.weight",
                        "attn_k.weight",
                        "attn_v.weight",
                        "ssm_in.weight",
                    ][..],
                    2456usize,
                    512,
                ),
                (&["attn_output.weight"], 512, 512),
                (&["ssm_out.weight"], 512, 768),
                (&["ffn_up.weight", "ffn_gate.weight"], 1536, 512),
                (&["ffn_down.weight"], 512, 768),
            ] {
                let mut tensor = Tensor::default();
                let padded = rows.next_multiple_of(16);
                for i in 0..24 {
                    for name in names {
                        tensor
                            .blocks
                            .extend_from_slice(&w[&format!("blk.{i}.{name}")].blocks);
                    }
                    if tensor.blocks.len() != (i * padded + rows) * cols / 32 {
                        return Err("Invalid layer projection".into());
                    }
                    tensor
                        .blocks
                        .resize((i + 1) * padded * cols / 32, ([0; 32], 0.));
                }
                let (data, scale) = matrix(&p, &tensor, padded * 24, cols, true)?;
                kernel.arg(data).arg(scale);
            }
            for (name, n) in [
                ("attn_norm.weight", 512),
                ("ffn_norm", 512),
                ("output_norm.weight", 512),
                ("ssm_conv1d.weight", 3584),
                ("ssm_conv1d.bias", 896),
                ("ssm_dt.bias", 24),
                ("ssm_a", 24),
                ("ssm_d", 24),
            ] {
                if name == "output_norm.weight" {
                    kernel.arg(floats(&w[name], n)?);
                    continue;
                }
                let mut values = vec![0f32; n * 24];
                for i in 0..24 {
                    let src = &w[&format!("blk.{i}.{name}")].floats;
                    if src.len() != n {
                        return Err("Invalid layer vector".into());
                    }
                    for (j, &v) in src.iter().enumerate() {
                        values[i * n
                            + if name == "ssm_conv1d.weight" {
                                (j % 4) * 896 + j / 4
                            } else {
                                j
                            }] = v;
                    }
                }
                kernel.arg(
                    p.buffer_builder()
                        .len(values.len())
                        .copy_host_slice(&values)
                        .build()?,
                );
            }
            eprintln!("Single OpenCL launch per token step");
            let span = std::env::var("SPAN")
                .unwrap_or("24".into())
                .parse::<usize>()
                .unwrap();
            for start in (0..24).step_by(span) {
                let k = kernel.build()?;
                k.set_arg(3, start as i32)?;
                k.set_arg(4, span as i32)?;
                kernels.push((k, 1, 8));
            }
            return Ok(Self {
                meta,
                result,
                prefill_end: kernels.len(),
                kernels,
                pos: 0,
                context,
                capacity,
                cpu,
            });
        }
        run!("embed", 512, &meta, &embedding.0, &embedding.1, &x);
        for i in 0..24 {
            let weight = |name: &str| &w[&format!("blk.{i}.{name}")];
            macro_rules! project {
                ($name:literal,$cols:literal,$dst:ident) => {{
                    let (data, scales) =
                        matrix(&p, weight($name), ($dst.len() / capacity), $cols, vnni)?;
                    run!(
                        "gemm",
                        ($dst.len() / capacity),
                        &data,
                        &scales,
                        &a,
                        &s,
                        $cols / 32i32,
                        &$dst
                    );
                }};
            }
            let att_norm = floats(weight("attn_norm.weight"), 512)?;
            if vnni {
                run!(
                    "norm_pack",
                    1,
                    &x,
                    &att_norm,
                    &down,
                    &down,
                    i32::from(i > 0),
                    &a,
                    &s
                );
            } else {
                run!("rms", 1, &x, &att_norm, &norm);
                run!("quantize", 16, &norm, &a, &s);
            }
            // Combine projections that share their input into one weight matrix.
            let combined = |names: &[&str], dst: &Buffer<f32>| {
                let tensor = Tensor {
                    floats: vec![],
                    blocks: names
                        .iter()
                        .flat_map(|name| weight(name).blocks.iter().copied())
                        .collect(),
                };
                matrix(&p, &tensor, dst.len() / capacity, 512, true)
            };
            if vnni {
                let (data, scales) = combined(
                    &[
                        "attn_q.weight",
                        "attn_k.weight",
                        "attn_v.weight",
                        "ssm_in.weight",
                    ],
                    &q,
                )?;
                run!("gemm", 2456, &data, &scales, &a, &s, 16i32, &q);
            } else {
                project!("attn_q.weight", 512, q);
                project!("attn_k.weight", 512, k);
                project!("attn_v.weight", 512, v);
                project!("ssm_in.weight", 512, input);
            }
            let input = if vnni { &q } else { &input };
            let keys = p.buffer_builder::<u16>().len(kv_words * capacity).build()?;
            let values = p.buffer_builder::<u16>().len(kv_words * capacity).build()?;
            if !vnni {
                run!("rotary", 256, &rope, &meta, &q, &k, &v, &keys, &values);
                run!("attention", 8, &meta, &q, &keys, &scores);
                run!("weighted_values", 512, &meta, &values, &scores, &att);
                run!("quantize", 16, &att, &a, &s);
                project!("attn_output.weight", 512, att_out);
            }
            let history = zeros(896 * 4)?;

            let conv_w = weight("ssm_conv1d.weight");
            let conv_weights = if vnni {
                let mut transposed = vec![0f32; 896 * 4];
                if conv_w.floats.len() != 896 * 4 {
                    return Err("bad convolution weights".into());
                }
                for (j, &v) in conv_w.floats.iter().enumerate() {
                    transposed[(j % 4) * 896 + j / 4] = v;
                }
                p.buffer_builder()
                    .len(transposed.len())
                    .copy_host_slice(&transposed)
                    .build()?
            } else {
                floats(conv_w, 896 * 4)?
            };
            if !vnni {
                run!(
                    "conv",
                    896,
                    &meta,
                    input,
                    &history,
                    &conv_weights,
                    &floats(weight("ssm_conv1d.bias"), 896)?,
                    &conv
                );
            }
            let dt = floats(weight("ssm_dt.bias"), 24)?;
            let decay = floats(weight("ssm_a"), 24)?;
            let skip = floats(weight("ssm_d"), 24)?;
            if vnni {
                let state = p.buffer_builder::<u16>().len(768 * 64 * capacity).build()?;
                run!(
                    "mixer",
                    1,
                    &meta,
                    input,
                    &conv,
                    &history,
                    &conv_weights,
                    &floats(weight("ssm_conv1d.bias"), 896)?,
                    &rope,
                    &keys,
                    &values,
                    &scores,
                    &att_x,
                    &att_s,
                    &state,
                    &dt,
                    &decay,
                    &skip,
                    &a,
                    &s
                );
                let (data, scales) = matrix(&p, weight("attn_output.weight"), 512, 512, true)?;
                let (out, ds) = matrix(&p, weight("ssm_out.weight"), 512, 768, true)?;
                kernels.push((
                    p.kernel_builder("outputs")
                        .arg(&data)
                        .arg(&scales)
                        .arg(&att_x)
                        .arg(&att_s)
                        .arg(&att_out)
                        .arg(&out)
                        .arg(&ds)
                        .arg(&a)
                        .arg(&s)
                        .arg(&m_out)
                        .arg(&meta)
                        .build()?,
                    64,
                    8,
                ));
            } else {
                let state = zeros(768 * 64)?;
                run!(
                    "mamba", 768, &meta, input, &conv, &state, &dt, &decay, &skip, &mamba
                );
                run!("quantize", 24, &mamba, &a, &s);
                project!("ssm_out.weight", 768, m_out);
            }
            let ffn_norm = floats(weight("ffn_norm"), 512)?;
            if vnni {
                run!(
                    "norm_pack",
                    1,
                    &x,
                    &ffn_norm,
                    &att_out,
                    &m_out,
                    2i32,
                    &a,
                    &s
                );
            } else {
                run!("residual", 512, &x, &att_out, &m_out);
                run!("rms", 1, &x, &ffn_norm, &norm);
                run!("quantize", 16, &norm, &a, &s);
            }
            if vnni {
                let (data, scales) = combined(&["ffn_up.weight", "ffn_gate.weight"], &up)?;
                run!("gemm", 1536, &data, &scales, &a, &s, 16i32, &up);
                run!("gate_pack", 24, &up, &a, &s);
            } else {
                project!("ffn_up.weight", 512, up);
                project!("ffn_gate.weight", 512, gate);
                run!("swiglu", 768, &up, &gate);
                run!("quantize", 24, &up, &a, &s);
            }
            project!("ffn_down.weight", 768, down);
            if !vnni {
                run!("add_down", 512, &x, &down);
            }
        }
        let prefill_end = kernels.len();
        let logits = zeros(32768)?;
        let final_norm = floats(&w["output_norm.weight"], 512)?;
        if vnni {
            run!("norm_pack", 1, &x, &final_norm, &down, &down, 1i32, &a, &s);
        } else {
            run!("rms", 1, &x, &final_norm, &norm);
            run!("quantize", 16, &norm, &a, &s);
        }
        run!(
            "gemm",
            32768,
            &embedding.0,
            &embedding.1,
            &a,
            &s,
            16i32,
            &logits
        );
        run!("greedy", 1, &logits, &result);
        Ok(Self {
            meta,
            result,
            kernels,
            prefill_end,
            pos: 0,
            context,
            capacity,
            cpu,
        })
    }

    pub fn step(&mut self, id: usize, sample: bool) -> Result<usize> {
        let result = self.batch(&[(0, self.pos, id)], sample)?;
        self.pos += 1;
        Ok(result[0] as usize)
    }

    // One token per active sequence. Scratch rows are compact, persistent
    // state is indexed by slot. Position zero starts a fresh sequence.
    pub fn batch(&mut self, rows: &[(usize, usize, usize)], sample: bool) -> Result<Vec<i32>> {
        let mut meta = Vec::with_capacity(rows.len() * 4 + 1);
        let mut seen = 0u64;
        for &(slot, pos, id) in rows {
            if slot >= self.capacity
                || pos >= self.context
                || id >= 32768
                || seen & (1 << slot) != 0
            {
                return Err("Invalid or duplicate OpenCL row".into());
            }
            seen |= 1 << slot;
            meta.extend([id as i32, pos as i32, slot as i32, rows.len() as i32]);
        }
        if rows.is_empty() {
            return Ok(vec![]);
        }
        // token_step reads the sample flag after the last active row.
        meta.push(i32::from(sample));
        self.meta.write(&meta[..]).enq()?;
        let end = if sample {
            self.kernels.len()
        } else {
            self.prefill_end
        };
        for (kernel, width, tile) in &self.kernels[..end] {
            // SAFETY: distinct bounded slots imply rows.len() <= capacity.
            // Every scratch allocation has capacity rows, commands run in order.
            unsafe {
                // VNNI traverses stream tiles first to share hot weights.
                let mut cmd = kernel.cmd().global_work_size(if *tile == 8 {
                    [rows.len().div_ceil(8), *width]
                } else {
                    [*width, rows.len().div_ceil(*tile)]
                });
                // PoCL may otherwise put an entire projection on a single worker.
                // Keep groups within a single stream tile to expose CPU parallelism.
                if self.cpu {
                    let local = if *tile == 8 {
                        1
                    } else if *tile > 1 {
                        if *width % 8 == 0 { 8 } else { 1 }
                    } else {
                        (*width).min(128)
                    };
                    cmd = cmd.local_work_size([local, 1]);
                }
                cmd.enq()?;
            }
        }
        let mut output = vec![0; rows.len()];
        if sample {
            self.result.read(&mut output[..]).enq()?;
        }
        Ok(output)
    }
}

// Avoid the binding's long retry loop on machines with only the ICD loader.
#[test]
#[ignore = "requires local GGUF and PoCL with AVX-512 VNNI"]
fn token_step_matches_staged() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let model = crate::gguf::load(&std::fs::read(crate::model_path()?)?)?;
    let tokenizer = crate::tokenizer::Tokenizer::new(&model.tokens, &model.merges);
    let prompts: Vec<_> = (0..BATCH)
        .map(|i| tokenizer.chat(&format!("Write a long story about planet {}.", 100 + i)))
        .collect();
    let run = |single| -> Result<Vec<Vec<i32>>> {
        let mut engine = Engine::configured(
            &model.weights,
            BATCH,
            single,
            *devices().first().ok_or("No device")?,
            crate::CONTEXT,
            false,
        )?;
        let mut trace = vec![];
        let len = prompts[0].len();
        let mut next = vec![0; BATCH];
        for pos in 0..len + 64 {
            let rows: Vec<_> = (0..BATCH)
                .map(|slot| {
                    let id = prompts[slot]
                        .get(pos)
                        .copied()
                        .unwrap_or(next[slot] as usize);
                    (slot, pos, id)
                })
                .collect();
            let sample = pos + 1 >= len;
            next = engine.batch(&rows, sample)?;
            if sample {
                trace.push(next.clone());
            }
        }
        // Reorder persistent slots and start fresh sequences in a partial tile.
        let rows: Vec<_> = (0..13)
            .map(|i| (63 - i, if i % 2 == 0 { 0 } else { len + 64 }, 500 + i))
            .collect();
        trace.push(engine.batch(&rows, true)?);
        Ok(trace)
    };
    let expected = run(false)?;
    for (step, actual) in run(true)?.iter().enumerate() {
        assert_eq!(actual, &expected[step], "decode step {step}");
    }
    Ok(())
}
