//! CUDA driver API backend. The module is loaded dynamically so CPU-only
//! installations do not need the NVIDIA driver.
use crate::{
    cli::Args,
    gguf::{Tensor, Weights},
};
use std::{
    ffi::{CString, c_char, c_int, c_uint, c_void},
    ptr,
    sync::Arc,
};

type CuResult = c_int;
type DevicePtr = u64;
type Ctx = *mut c_void;
type Module = *mut c_void;
type Function = *mut c_void;
type Result<T> = std::result::Result<T, String>;

struct Driver {
    event_create: unsafe extern "C" fn(*mut Ctx, u32) -> CuResult,
    event_destroy: unsafe extern "C" fn(Ctx) -> CuResult,
    record: unsafe extern "C" fn(Ctx, Ctx) -> CuResult,
    wait: unsafe extern "C" fn(Ctx, Ctx, u32) -> CuResult,
    stream_create: unsafe extern "C" fn(*mut Ctx, u32) -> CuResult,
    stream_destroy: unsafe extern "C" fn(Ctx) -> CuResult,
    begin: unsafe extern "C" fn(Ctx, u32) -> CuResult,
    end: unsafe extern "C" fn(Ctx, *mut Ctx) -> CuResult,
    instantiate: unsafe extern "C" fn(*mut Ctx, Ctx, u64) -> CuResult,
    graph_destroy: unsafe extern "C" fn(Ctx) -> CuResult,
    exec_destroy: unsafe extern "C" fn(Ctx) -> CuResult,
    replay: unsafe extern "C" fn(Ctx, Ctx) -> CuResult,
    library: *mut c_void,
    init: unsafe extern "C" fn(c_uint) -> CuResult,
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> CuResult,
    attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> CuResult,
    device_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    device_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> CuResult,
    ctx_create: unsafe extern "C" fn(*mut Ctx, c_uint, c_int) -> CuResult,
    ctx_destroy: unsafe extern "C" fn(Ctx) -> CuResult,
    ctx_set_current: unsafe extern "C" fn(Ctx) -> CuResult,
    ctx_sync: unsafe extern "C" fn() -> CuResult,
    alloc: unsafe extern "C" fn(*mut DevicePtr, usize) -> CuResult,
    free: unsafe extern "C" fn(DevicePtr) -> CuResult,
    copy_in: unsafe extern "C" fn(DevicePtr, *const c_void, usize) -> CuResult,
    copy_out: unsafe extern "C" fn(*mut c_void, DevicePtr, usize) -> CuResult,
    memset: unsafe extern "C" fn(DevicePtr, u8, usize) -> CuResult,
    module_load: unsafe extern "C" fn(*mut Module, *const c_void) -> CuResult,
    module_unload: unsafe extern "C" fn(Module) -> CuResult,
    module_func: unsafe extern "C" fn(*mut Function, Module, *const c_char) -> CuResult,
    launch: unsafe extern "C" fn(
        Function,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
}

fn check(code: CuResult, op: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("CUDA {op} failed: error {code}"))
    }
}

impl Driver {
    fn load() -> Result<Arc<Self>> {
        unsafe {
            let library = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if library.is_null() {
                return Err("CUDA driver library not available".into());
            }
            macro_rules! sym {
                ($name:literal) => {{
                    let p = libc::dlsym(library, concat!($name, "\0").as_ptr().cast());
                    if p.is_null() {
                        libc::dlclose(library);
                        return Err(format!("Missing CUDA driver symbol {}", $name));
                    }
                    std::mem::transmute(p)
                }};
            }
            let d = Arc::new(Self {
                library,
                event_create: sym!("cuEventCreate"),
                event_destroy: sym!("cuEventDestroy_v2"),
                record: sym!("cuEventRecord"),
                wait: sym!("cuStreamWaitEvent"),
                stream_create: sym!("cuStreamCreate"),
                stream_destroy: sym!("cuStreamDestroy_v2"),
                begin: sym!("cuStreamBeginCapture_v2"),
                end: sym!("cuStreamEndCapture"),
                instantiate: sym!("cuGraphInstantiateWithFlags"),
                graph_destroy: sym!("cuGraphDestroy"),
                exec_destroy: sym!("cuGraphExecDestroy"),
                replay: sym!("cuGraphLaunch"),
                init: sym!("cuInit"),
                device_get: sym!("cuDeviceGet"),
                attribute: sym!("cuDeviceGetAttribute"),
                device_count: sym!("cuDeviceGetCount"),
                device_name: sym!("cuDeviceGetName"),
                ctx_create: sym!("cuCtxCreate_v2"),
                ctx_destroy: sym!("cuCtxDestroy_v2"),
                ctx_set_current: sym!("cuCtxSetCurrent"),
                ctx_sync: sym!("cuCtxSynchronize"),
                alloc: sym!("cuMemAlloc_v2"),
                free: sym!("cuMemFree_v2"),
                copy_in: sym!("cuMemcpyHtoD_v2"),
                copy_out: sym!("cuMemcpyDtoH_v2"),
                memset: sym!("cuMemsetD8_v2"),
                module_load: sym!("cuModuleLoadData"),
                module_unload: sym!("cuModuleUnload"),
                module_func: sym!("cuModuleGetFunction"),
                launch: sym!("cuLaunchKernel"),
            });
            check((d.init)(0), "initialization")?;
            Ok(d)
        }
    }
}
impl Drop for Driver {
    fn drop(&mut self) {
        unsafe {
            libc::dlclose(self.library);
        }
    }
}

pub fn devices() -> Vec<String> {
    let Ok(d) = Driver::load() else { return vec![] };
    unsafe {
        let mut count = 0;
        if (d.device_count)(&mut count) != 0 {
            return vec![];
        }
        (0..count)
            .filter_map(|i| {
                let mut dev = 0;
                let mut name = [0i8; 256];
                if (d.device_get)(&mut dev, i) != 0
                    || (d.device_name)(name.as_mut_ptr(), 256, dev) != 0
                {
                    return None;
                }
                Some(
                    std::ffi::CStr::from_ptr(name.as_ptr())
                        .to_string_lossy()
                        .into_owned(),
                )
            })
            .collect()
    }
}

struct Op {
    branch: bool,
    join: bool,
    function: Function,
    width: usize,
    tile: usize,
    args: Vec<u64>,
}
pub struct Engine {
    driver: Arc<Driver>,
    context: Ctx,
    module: Module,
    allocations: Vec<DevicePtr>,
    // Bound the cache to one prefill and one decode graph.
    graphs: [(usize, Ctx); 2],
    previous: [usize; 2],
    branch: Ctx,
    fence: Ctx,
    capture: Ctx,
    megakernel: bool,
    tensor: bool,
    fp16: bool,
    ops: Vec<Op>,
    prefill_end: usize,
    meta: DevicePtr,
    result: DevicePtr,
    capacity: usize,
    context_len: usize,
    pos: usize,
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.driver.ctx_set_current)(self.context);
            let _ = (self.driver.ctx_sync)();
            for (_, exec) in self.graphs {
                if !exec.is_null() {
                    (self.driver.exec_destroy)(exec);
                }
            }
            if !self.fence.is_null() {
                (self.driver.event_destroy)(self.fence);
            }
            if !self.branch.is_null() {
                (self.driver.stream_destroy)(self.branch);
            }
            if !self.capture.is_null() {
                (self.driver.stream_destroy)(self.capture);
            }
            for &p in &self.allocations {
                (self.driver.free)(p);
            }
            if !self.module.is_null() {
                (self.driver.module_unload)(self.module);
            }
            if !self.context.is_null() {
                (self.driver.ctx_destroy)(self.context);
            }
        }
    }
}

impl Engine {
    fn alloc(&mut self, bytes: usize, data: Option<*const c_void>) -> Result<DevicePtr> {
        let mut p = 0;
        unsafe {
            check((self.driver.alloc)(&mut p, bytes), "allocation")?;
            self.allocations.push(p);
            if let Some(data) = data {
                check((self.driver.copy_in)(p, data, bytes), "upload")?;
            } else {
                check((self.driver.memset)(p, 0, bytes), "clear")?;
            }
        }
        Ok(p)
    }
    fn floats(&mut self, data: &[f32]) -> Result<DevicePtr> {
        self.alloc(std::mem::size_of_val(data), Some(data.as_ptr().cast()))
    }
    fn zeros(&mut self, count: usize) -> Result<DevicePtr> {
        self.alloc(count * 4, None)
    }
    fn matrix(
        &mut self,
        parts: &[(&Tensor, usize)],
        cols: usize,
    ) -> Result<(DevicePtr, DevicePtr)> {
        // Stack projections sharing the same input directly in the packed layout.
        let rows: usize = parts.iter().map(|&(_, n)| n).sum();
        if parts
            .iter()
            .any(|&(t, n)| t.blocks.len() != n * cols / 32 || n % 8 != 0)
        {
            return Err("Unexpected CUDA matrix shape".into());
        }
        let weights = parts
            .iter()
            .flat_map(|(t, _)| t.blocks.chunks_exact(cols / 32));
        if self.fp16 {
            // Pack each 8x16 weight tile as two half2 registers per lane.
            let mut data = vec![0u16; rows * cols];
            for (r, blocks) in weights.enumerate() {
                for (b, (block, scale)) in blocks.iter().enumerate() {
                    for (j, &v) in block.iter().enumerate() {
                        let offset = ((b * 2 + j / 16) * rows + r / 8 * 8) * 16
                            + j % 16 / 8 * 64
                            + r % 8 * 8
                            + j % 8;
                        data[offset] = half::f16::from_f32(v as f32 * scale).to_bits();
                    }
                }
            }
            return Ok((self.alloc(data.len() * 2, Some(data.as_ptr().cast()))?, 0));
        }
        let mut q = vec![0i8; rows * cols];
        let mut d = vec![0f32; rows * cols / 32];
        for (r, blocks) in weights.enumerate() {
            for (b, (block, scale)) in blocks.iter().enumerate() {
                d[b * rows + r] = *scale;
                for (j, &v) in block.iter().enumerate() {
                    let word = if self.tensor {
                        (b * rows + r / 8 * 8) * 8 + j / 16 * 32 + r % 8 * 4 + j % 16 / 4
                    } else {
                        (b * 8 + j / 4) * rows + r
                    };
                    q[word * 4 + j % 4] = v;
                }
            }
        }
        Ok((
            self.alloc(q.len(), Some(q.as_ptr().cast()))?,
            self.floats(&d)?,
        ))
    }
    fn op(&mut self, name: &str, width: usize, tile: usize, args: &[u64]) -> Result<()> {
        let (name, width, tile) = if name == "gemm" && self.tensor {
            ("tensor", (args[7] as usize * 4).next_multiple_of(128), 16)
        } else {
            (name, width, tile)
        };
        let mut f = ptr::null_mut();
        let name = CString::new(name).unwrap();
        unsafe {
            check(
                (self.driver.module_func)(&mut f, self.module, name.as_ptr()),
                "find kernel",
            )?;
        }
        self.ops.push(Op {
            branch: false,
            join: false,
            function: f,
            width,
            tile,
            args: args.to_vec(),
        });
        Ok(())
    }
    pub fn from_args(
        w: &Weights,
        capacity: usize,
        device_index: usize,
        args: &Args,
    ) -> Result<Self> {
        let driver = Driver::load()?;
        let mut major = 0;
        let mut dev = 0;
        let mut context = ptr::null_mut();
        unsafe {
            check(
                (driver.device_get)(&mut dev, device_index as i32),
                "device selection",
            )?;
            check(
                (driver.attribute)(&mut major, 75, dev),
                "compute capability",
            )?;
            check(
                (driver.ctx_create)(&mut context, 0, dev),
                "context creation",
            )?;
        }
        let fp16 = args.cuda_fp16;
        let tensor = !args.megakernel && major >= 8 && (capacity >= 16 || fp16);
        let mut engine = Self {
            graphs: [(0, ptr::null_mut()); 2],
            previous: [0; 2],
            branch: ptr::null_mut(),
            fence: ptr::null_mut(),
            capture: ptr::null_mut(),
            megakernel: args.megakernel,
            tensor,
            fp16,
            driver,
            context,
            module: ptr::null_mut(),
            allocations: vec![],
            ops: vec![],
            prefill_end: 0,
            meta: 0,
            result: 0,
            capacity,
            context_len: args.context_length as usize,
            pos: 0,
        };
        let int8 = args.kv_cache_format == Some(crate::cli::Format::Int8);
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if fp16 && !tensor {
            return Err("FP16 projections require SM 8.0+".into());
        }
        let base = std::env::temp_dir().join(format!(
            "falcon-cuda-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&base)
            .map_err(|e| format!("Cannot create CUDA compilation directory: {e}"))?;
        struct TempDir(std::path::PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _dir = TempDir(base.clone());
        let source = base.join("kernels.cu");
        let output = base.join("kernels.ptx");
        std::fs::write(&source, include_str!("../kernels/cuda/falcon.cu"))
            .map_err(|e| e.to_string())?;
        if args.megakernel {
            std::fs::write(
                base.join("megakernel.cuh"),
                include_str!("../kernels/cuda/megakernel.cuh"),
            )
            .map_err(|e| e.to_string())?;
        }
        let i8_state = args.turbo || args.cuda_i8;
        let half_state = args.turbo || args.cuda_fast;
        let compile = std::process::Command::new("clang++")
            .args([
                "-O2",
                "-ffp-contract=off",
                "-x",
                "cuda",
                "--cuda-device-only",
                "-nocudainc",
                "-nocudalib",
                if tensor {
                    "--cuda-gpu-arch=sm_80"
                } else {
                    "--cuda-gpu-arch=sm_75"
                },
                "-S",
            ])
            .arg(format!("-DFP16_PROJ={}", u8::from(fp16)))
            .arg(format!("-DMEGA={}", u8::from(args.megakernel)))
            .arg(format!("-DTENSOR={}", u8::from(tensor)))
            .arg(format!("-DASYNC_LOAD={}", u8::from(args.cuda_async)))
            .arg(format!("-DI8_STATE={}", u8::from(i8_state)))
            .arg(format!("-DHALF_STATE={}", u8::from(half_state)))
            .arg(format!("-DCONTEXT={}", engine.context_len))
            .arg(format!("-DKV_INT8={}", u8::from(int8)))
            .arg(&source)
            .arg("-o")
            .arg(&output)
            .output();
        let _ = std::fs::remove_file(source);
        let compile = compile.map_err(|e| format!("Cannot run clang++ for CUDA: {e}"))?;
        if !compile.status.success() {
            return Err(format!(
                "CUDA compilation failed: {}",
                String::from_utf8_lossy(&compile.stderr)
            ));
        }
        let ptx = std::fs::read(&output).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(output);
        let ptx = CString::new(ptx).map_err(|e| e.to_string())?;
        unsafe {
            check(
                (engine.driver.module_load)(&mut engine.module, ptx.as_ptr().cast()),
                "module load",
            )?;
        }
        eprintln!(
            "CUDA: {}",
            devices()
                .get(device_index)
                .map(String::as_str)
                .unwrap_or("NVIDIA GPU")
        );
        engine.setup(w, int8, half_state, i8_state)?;
        if args.megakernel {
            return Ok(engine);
        }
        if args.turbo || args.cuda_graphs || args.cuda_parallel {
            unsafe {
                check(
                    (engine.driver.stream_create)(&mut engine.capture, 1),
                    "capture stream",
                )?;
            }
        }
        if args.turbo || args.cuda_parallel {
            unsafe {
                check(
                    (engine.driver.stream_create)(&mut engine.branch, 1),
                    "branch",
                )?;
                check((engine.driver.event_create)(&mut engine.fence, 2), "fence")?;
            }
        }
        Ok(engine)
    }
    fn setup(&mut self, w: &Weights, int8: bool, half_state: bool, i8_state: bool) -> Result<()> {
        let mega = self.megakernel;
        let c = self.capacity;
        let context = self.context_len;
        self.meta = self.alloc(c * 5 * 4, None)?;
        self.result = self.alloc(c * 64 * 4, None)?;
        let meta = self.meta;
        macro_rules! scratch {
            ($n:expr) => {
                if mega { 0 } else { self.zeros(($n) * c)? }
            };
        }
        let mut projections = Vec::new();
        macro_rules! op {
            ($name:expr,$width:expr,$($arg:expr),+ $(,)?) => {
                if !mega {
                    self.op($name, $width, 1, &[$($arg as u64),+])?;
                }
            };
        }
        macro_rules! proj {
            ($weight:expr,$rows:expr,$cols:expr,$dst:expr,$a:expr,$s:expr) => {{
                proj!([($weight, $rows)], $cols, $dst, $a, $s);
            }};
            ([$(($weight:expr, $rows:expr)),+], $cols:expr, $dst:expr, $a:expr, $s:expr) => {{
                let rows = 0usize $(+ $rows)+;
                let (q, d) = self.matrix(&[$(($weight, $rows)),+], $cols)?;
                if mega {
                    projections.extend([q, d]);
                } else {
                    self.op(
                        "gemm",
                        rows.next_multiple_of(128),
                        4,
                        &[q, d, $a, $s, ($cols / 32) as u64, $dst, meta, rows as u64],
                    )?;
                }
            }};
        }
        let x = scratch!(512);
        let qkv = scratch!(768);
        let scores = self.zeros(c * context * 8)?;
        let att_out = scratch!(512);
        let input = scratch!(1688);
        let conv = scratch!(896);
        let m_out = scratch!(512);
        let up_gate = scratch!(1536);
        let down = scratch!(512);
        // Both GEMMs read complete activation tiles and mask their stores.
        let mut activation = || -> Result<_> {
            if mega {
                return Ok((0, 0));
            }
            let rows = c.next_multiple_of(16);
            let bytes = if self.fp16 { 1536 } else { 768 };
            Ok((self.alloc(bytes * rows, None)?, self.zeros(24 * rows)?))
        };
        let (ma, ms) = activation()?;
        let (a, s) = activation()?;
        let mut table = vec![0f32; context * 64];
        for pos in 0..context {
            for i in 0..32 {
                let (sin, cos) = (pos as f32 * 1e11f32.powf(-(i as f32) / 32.)).sin_cos();
                table[pos * 64 + i] = cos;
                table[pos * 64 + i + 32] = sin;
            }
        }
        let rope = self.floats(&table)?;
        let (embedding, embedding_scale) = self.matrix(&[(&w["token_embd.weight"], 32768)], 512)?;
        op!("embed", 512, meta, embedding, embedding_scale, x);
        let mut layers = Vec::new();
        for i in 0..24 {
            let weight = |name: &str| &w[&format!("blk.{i}.{name}")];
            let norm_w = self.floats(&weight("attn_norm.weight").floats)?;
            op!(
                "norm_pack",
                128,
                x,
                norm_w,
                down,
                down,
                i32::from(i > 0),
                a,
                s
            );
            proj!(
                [
                    (weight("attn_q.weight"), 512),
                    (weight("attn_k.weight"), 128),
                    (weight("attn_v.weight"), 128)
                ],
                512,
                qkv,
                a,
                s
            );
            proj!(weight("ssm_in.weight"), 1688, 512, input, a, s);
            let kv_words = context * if int8 { 66 } else { 128 };
            let keys = self.alloc(kv_words * c * 2, None)?;
            let values = self.alloc(kv_words * c * 2, None)?;
            // Fork after all projections have consumed the normalized input.
            let branch_start = self.ops.len();
            op!("rotary", 256, rope, meta, qkv, keys, values);
            op!("attention", 256, meta, qkv, keys, values, scores, a, s);
            proj!(weight("attn_output.weight"), 512, 512, att_out, a, s);
            for op in &mut self.ops[branch_start..] {
                op.branch = true;
            }
            let history = self.zeros(c * 896 * 4)?;
            let conv_w = self.floats(&weight("ssm_conv1d.weight").floats)?;
            let conv_b = self.floats(&weight("ssm_conv1d.bias").floats)?;
            op!("conv", 896, meta, input, history, conv_w, conv_b, conv);
            let state = self.alloc(
                c * 768
                    * if i8_state {
                        68
                    } else if half_state {
                        128
                    } else {
                        256
                    },
                None,
            )?;
            let dt = self.floats(&weight("ssm_dt.bias").floats)?;
            let decay = self.floats(&weight("ssm_a").floats)?;
            let skip = self.floats(&weight("ssm_d").floats)?;
            op!(
                "mamba", 768, meta, input, conv, state, dt, decay, skip, ma, ms
            );
            proj!(weight("ssm_out.weight"), 512, 768, m_out, ma, ms);

            let ffn_norm = self.floats(&weight("ffn_norm").floats)?;
            op!("norm_pack", 128, x, ffn_norm, att_out, m_out, 2, a, s);
            // The residual reads both projections and must wait for attention.
            if !mega {
                self.ops.last_mut().unwrap().join = true;
            }
            proj!(
                [
                    (weight("ffn_up.weight"), 768),
                    (weight("ffn_gate.weight"), 768)
                ],
                512,
                up_gate,
                a,
                s
            );
            op!("swiglu", 768, up_gate, a, s);
            proj!(weight("ffn_down.weight"), 512, 768, down, a, s);
            if mega {
                // Matches Layer in megakernel.cuh, with projections in execution order.
                assert_eq!(projections.len(), 12);
                layers.extend([
                    norm_w, keys, values, history, conv_w, conv_b, state, dt, decay, skip, ffn_norm,
                ]);
                layers.append(&mut projections);
            }
        }
        self.prefill_end = self.ops.len();
        let logits = scratch!(32768);
        let final_norm = self.floats(&w["output_norm.weight"].floats)?;
        if mega {
            let table = self.alloc(layers.len() * 8, Some(layers.as_ptr().cast()))?;
            return self.op(
                "megakernel",
                256,
                1,
                &[
                    meta,
                    self.result,
                    embedding,
                    embedding_scale,
                    rope,
                    table,
                    final_norm,
                    scores,
                    0,
                ],
            );
        }
        op!("norm_pack", 128, x, final_norm, down, down, 1, a, s);
        self.op(
            "gemm",
            32768,
            4,
            &[embedding, embedding_scale, a, s, 16, logits, meta, 32768],
        )?;
        op!("greedy", 128, logits, self.result, meta);
        Ok(())
    }
    pub fn step(&mut self, id: usize, sample: bool) -> Result<usize> {
        let out = self.batch(&[(0, self.pos, id)], sample)?;
        self.pos += 1;
        Ok(out[0] as usize)
    }
    pub fn batch(&mut self, rows: &[(usize, usize, usize)], sample: bool) -> Result<Vec<i32>> {
        self.run_steps(rows, sample, 1)
    }
    // Fixed-workload decoding only. The caller deliberately continues past EOS.
    pub fn decode_chunk(
        &mut self,
        rows: &[(usize, usize, usize)],
        steps: usize,
    ) -> Result<Vec<i32>> {
        if !(1..=64).contains(&steps) {
            return Err("Expected 1..64 decode steps".into());
        }
        self.run_steps(rows, true, steps)
    }
    fn run_steps(
        &mut self,
        rows: &[(usize, usize, usize)],
        sample: bool,
        steps: usize,
    ) -> Result<Vec<i32>> {
        let mut meta = Vec::with_capacity(rows.len() * 5);
        let mut seen = [false; 256];
        for &(slot, pos, id) in rows {
            if slot >= self.capacity
                || pos.saturating_add(steps) > self.context_len
                || id >= 32768
                || seen[slot]
            {
                return Err("Invalid or duplicate CUDA row".into());
            }
            seen[slot] = true;
            meta.extend([id as i32, pos as i32, slot as i32, rows.len() as i32]);
        }
        meta.resize(rows.len() * 5, 0);
        if rows.is_empty() {
            return Ok(vec![]);
        }
        unsafe {
            check(
                (self.driver.ctx_set_current)(self.context),
                "context selection",
            )?;
            check(
                (self.driver.copy_in)(self.meta, meta.as_ptr().cast(), meta.len() * 4),
                "metadata upload",
            )?;
            let mega = self.megakernel;
            if mega {
                *self.ops[0].args.last_mut().unwrap() = sample as u64;
            }
            let end = if sample || mega {
                self.ops.len()
            } else {
                self.prefill_end
            };
            let mode = sample as usize;
            let (width, exec) = self.graphs[mode];
            let stable = self.previous[mode] == rows.len();
            self.previous[mode] = rows.len();
            let dispatch = |stream: Ctx| -> Result<()> {
                let mut in_branch = false;
                for op in &mut self.ops[..end] {
                    let parallel = !stream.is_null() && !self.branch.is_null();
                    if parallel && (op.branch && !in_branch || op.join) {
                        let (src, dst) = if op.branch {
                            (stream, self.branch)
                        } else {
                            (self.branch, stream)
                        };
                        check((self.driver.record)(self.fence, src), "record")?;
                        check((self.driver.wait)(dst, self.fence, 0), "wait")?;
                        in_branch = op.branch;
                    }
                    let stream = if parallel && op.branch {
                        self.branch
                    } else {
                        stream
                    };
                    let mut params = [ptr::null_mut(); 12];
                    for (p, arg) in params[..op.args.len()].iter_mut().zip(&mut op.args) {
                        *p = (arg as *mut u64).cast();
                    }
                    let block = if mega {
                        256
                    } else {
                        (op.width & op.width.wrapping_neg()).min(128)
                    };
                    check(
                        (self.driver.launch)(
                            op.function,
                            (op.width / block) as u32,
                            rows.len().div_ceil(op.tile) as u32,
                            1,
                            block as u32,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            ptr::null_mut(),
                        ),
                        "kernel launch",
                    )?;
                }
                Ok(())
            };
            let mut dispatch = dispatch;
            if width == rows.len() {
                check((self.driver.replay)(exec, ptr::null_mut()), "graph replay")?;
            } else if stable && !self.capture.is_null() {
                // Capture only repeated shapes. Replay on the default stream so
                // synchronous metadata and result copies remain ordered.
                check((self.driver.begin)(self.capture, 1), "begin capture")?;
                let launched = dispatch(self.capture);
                let mut graph = ptr::null_mut();
                let ended = (self.driver.end)(self.capture, &mut graph);
                let mut next = ptr::null_mut();
                let built = launched
                    .and_then(|_| check(ended, "end capture"))
                    .and_then(|_| {
                        check(
                            (self.driver.instantiate)(&mut next, graph, 0),
                            "instantiate",
                        )
                    });
                if !graph.is_null() {
                    (self.driver.graph_destroy)(graph);
                }
                built?;
                if !exec.is_null() {
                    (self.driver.exec_destroy)(exec);
                }
                self.graphs[mode] = (rows.len(), next);
                check((self.driver.replay)(next, ptr::null_mut()), "graph launch")?;
            } else {
                dispatch(ptr::null_mut())?;
            }
            // The default stream orders replays without a host round trip.
            for _ in 1..steps {
                let (cached_width, graph) = self.graphs[mode];
                if cached_width == rows.len() {
                    check((self.driver.replay)(graph, ptr::null_mut()), "chunk replay")?;
                } else {
                    dispatch(ptr::null_mut())?;
                }
            }
            let mut out = vec![0i32; rows.len() * steps];
            if sample {
                check(
                    (self.driver.copy_out)(out.as_mut_ptr().cast(), self.result, out.len() * 4),
                    "result download",
                )?;
            }
            Ok(out)
        }
    }
}
