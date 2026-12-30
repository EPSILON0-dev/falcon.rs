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
const OUT_OF_MEMORY: CuResult = 2;
// The error of an allocation that does not fit, replaced by a report of the sizes.
const NO_MEMORY: &str = "CUDA out of memory";
const FAILED: &str = "The CUDA engine stopped after an earlier error";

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
    memory_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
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
        Err(format!("CUDA {op} failed: {}", error_text(code)))
    }
}

// The driver's name and description of an error code. Looked up only when one
// occurs, through a handle of its own: check has no Driver.
fn error_text(code: CuResult) -> String {
    type Lookup = unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult;
    let mut parts = vec![];
    unsafe {
        let library = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if !library.is_null() {
            for symbol in [c"cuGetErrorName", c"cuGetErrorString"] {
                let p = libc::dlsym(library, symbol.as_ptr());
                if p.is_null() {
                    continue;
                }
                let lookup = std::mem::transmute::<*mut c_void, Lookup>(p);
                let mut text = ptr::null();
                if lookup(code, &mut text) == 0 && !text.is_null() {
                    let text = std::ffi::CStr::from_ptr(text);
                    parts.push(text.to_string_lossy().into_owned());
                }
            }
            libc::dlclose(library);
        }
    }
    match &parts[..] {
        [name, description] => format!("{name} ({description}), error {code}"),
        _ => format!("error {code}"),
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
                memory_info: sym!("cuMemGetInfo_v2"),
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

fn device_info(driver: &Driver, device_index: usize) -> Result<(i32, i32, i32)> {
    let mut major = 0;
    let mut minor = 0;
    let mut dev = 0;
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
            (driver.attribute)(&mut minor, 76, dev),
            "compute capability",
        )?;
    }
    Ok((dev, major, minor))
}

pub fn select_series(series: crate::cli::GpuSeries, index: Option<usize>) -> Result<usize> {
    let driver = Driver::load()?;
    let mut count = 0;
    unsafe {
        check((driver.device_count)(&mut count), "device count")?;
    }
    let target = series.capability();
    for i in 0..count as usize {
        if index.is_some_and(|id| id != i) {
            continue;
        }
        let (_, major, minor) = device_info(&driver, i)?;
        if (major, minor) == target {
            return Ok(i);
        }
    }
    let which = index.map_or_else(
        || "No available CUDA devices".to_string(),
        |id| format!("CUDA device {id} is missing or does not"),
    );
    Err(format!(
        "{which} match compute capability {}.{}; try --device-list",
        target.0, target.1
    ))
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

// Desktop and datacenter targets known to clang, as compute capability * 10.
const GPU_ARCHS: [i32; 7] = [75, 80, 86, 89, 90, 100, 120];

// The targets to try on a device, newest first: the known ones it supports, down
// to the oldest that has the code path (Tensor Cores need sm_80). Newer or
// unlisted devices start at the closest older target.
fn arch_candidates(major: i32, minor: i32, tensor: bool) -> Vec<i32> {
    let baseline = if tensor { 80 } else { GPU_ARCHS[0] };
    let supported = baseline..=major * 10 + minor;
    GPU_ARCHS
        .into_iter()
        .rev()
        .filter(|arch| supported.contains(arch))
        .collect()
}

fn check_device(major: i32, minor: i32) -> Result<()> {
    if major * 10 + minor < GPU_ARCHS[0] {
        return Err(format!(
            "This GPU has compute capability {major}.{minor}, the CUDA engine needs 7.5 \
             (Turing) or newer; without CUDA options, --runtime cpu still works"
        ));
    }
    Ok(())
}

enum BuildError {
    // No other target would do better.
    Stop(String),
    // This target failed, an older one may work.
    Target(String),
}

// Why clang++ could not be started.
fn clang_error(error: std::io::Error) -> String {
    if error.kind() == std::io::ErrorKind::NotFound {
        "clang++ not found: the CUDA kernels are compiled at every start, which needs \
         clang++ on PATH"
            .into()
    } else {
        format!("Cannot run clang++ for CUDA: {error}")
    }
}

// Builds for the first of the candidates that works and returns it.
fn first_target<T>(
    candidates: &[i32],
    mut build: impl FnMut(i32) -> std::result::Result<T, BuildError>,
) -> Result<(i32, T)> {
    for (i, &arch) in candidates.iter().enumerate() {
        match build(arch) {
            Ok(built) => return Ok((arch, built)),
            Err(BuildError::Stop(error)) => return Err(error),
            Err(BuildError::Target(error)) => match candidates.get(i + 1) {
                // Compiler logs end in a newline.
                Some(next) => {
                    eprintln!("CUDA: {}\nCUDA: retrying with sm_{next}", error.trim_end())
                }
                None => return Err(error),
            },
        }
    }
    Err("No CUDA target for this GPU".into())
}

// Row widths of the fused per-layer projection [q | k | v | SSM input], as in
// kernels/cuda/falcon.cu.
const QUERY_WIDTH: usize = 512;
const KV_WIDTH: usize = 128;
const SSM_INPUT_WIDTH: usize = 1688;
const PROJECTION_WIDTH: usize = QUERY_WIDTH + 2 * KV_WIDTH + SSM_INPUT_WIDTH;

// Positions per attention tile and floats per tile partial, as in
// kernels/cuda/falcon.cu.
const ATTENTION_TILE: usize = 128;
const PARTIAL_FLOATS: usize = 64 + 2;

// Which projections --cuda-mxfp8 runs in MXFP8. The others, named in
// --cuda-mxfp8-int8, stay INT8 together with the activations they read.
#[derive(Clone, Copy, Default)]
struct Mxfp8 {
    enabled: bool,
    proj: bool, // the fused [q | k | v | SSM input] projection
    attn_out: bool,
    ssm_out: bool,
    up: bool, // the fused FFN up and gate projections
    down: bool,
    head: bool,
}

impl Mxfp8 {
    fn new(enabled: bool, int8: Option<&str>) -> Result<Self> {
        let mut this = Self {
            enabled,
            proj: enabled,
            attn_out: enabled,
            ssm_out: enabled,
            up: enabled,
            down: enabled,
            head: enabled,
        };
        for name in int8.into_iter().flat_map(|list| list.split(',')) {
            *match name {
                "proj" => &mut this.proj,
                "attn_out" => &mut this.attn_out,
                "ssm_out" => &mut this.ssm_out,
                "up" => &mut this.up,
                "down" => &mut this.down,
                "head" => &mut this.head,
                _ => return Err(format!("Unknown projection {name:?} in --cuda-mxfp8-int8")),
            } = false;
        }
        Ok(this)
    }
}

// The magnitude of an e4m3 code 0..=126: 3 mantissa bits, exponent bias 7,
// subnormals below 2^-6. Code 127 is NaN and there is no infinity.
pub(crate) fn e4m3_value(code: u8) -> f32 {
    let (exponent, mantissa) = (i32::from(code >> 3), f32::from(code & 7));
    if exponent == 0 {
        mantissa / 8. / 64.
    } else {
        (1. + mantissa / 8.) * 2f32.powi(exponent - 7)
    }
}

// Round to nearest, ties to the even code, saturating at 448.
pub(crate) fn e4m3(x: f32, table: &[f32; 127]) -> u8 {
    let magnitude = x.abs();
    let above = table.partition_point(|&v| v < magnitude).min(126);
    let code = if above == 0 {
        0
    } else {
        let (low, high) = (magnitude - table[above - 1], table[above] - magnitude);
        if low < high || low == high && above % 2 == 1 {
            above - 1
        } else {
            above
        }
    };
    code as u8 | u8::from(x.is_sign_negative()) << 7
}

// The ue8m0 byte, a biased exponent, for values up to `peak`: the smallest power
// of two that keeps them within 448, as in store_activation.
pub(crate) fn ue8m0_for(peak: f32) -> u8 {
    (((peak.to_bits() + 0x1f_ffff) >> 23) as i32 - 8).clamp(0, 253) as u8
}

// One block of 32 weights: e4m3 codes and their shared scale byte.
pub(crate) fn mxfp8_block(block: &[i8; 32], scale: f32, table: &[f32; 127]) -> ([u8; 32], u8) {
    let values = block.map(|v| v as f32 * scale);
    let sf = ue8m0_for(values.iter().fold(0f32, |a, b| a.max(b.abs())));
    let inverse = f32::from_bits((254 - u32::from(sf)) << 23);
    (values.map(|v| e4m3(v * inverse, table)), sf)
}

// The split-K form of an attention op: a tile kernel writes partials to memory and
// a merge kernel folds them, with the same results as the single kernel.
struct Split {
    tiles: Function,
    merge: Function,
    tiles_args: Vec<u64>,
    merge_args: Vec<u64>,
}

// The single attention kernel runs one block per (row, KV head), and a block
// walks its tiles one after another, so few rows leave the GPU waiting on memory.
// Split-K spreads the tiles over `splits` blocks per (row, KV head): the tiles of
// the longest row rounded up to a power of two, with a limit on the blocks in all
// (tuned on an RTX 5080, 84 SMs). There can be more blocks than tiles, after the
// rounding or for shorter rows; those without a tile return at once.
// FP16: about 1024; with 256 rows every SM already has six blocks and splitting
// did not pay. INT8 blocks hold less in registers and kept gaining up to about
// 8192, also with 256 rows. Powers of two keep the splits, and with them the
// captured graph, stable as rows grow.
// On the 34-SM RTX 4060 Ti, 128 rows already fill the GPU with FP16
// work. Skip the partial writes and merge at that width and above.
fn attention_splits(rows: usize, longest: usize, int8: bool, small_ada: bool) -> usize {
    let (blocks, most_rows) = if int8 {
        (8192, 256)
    } else {
        (1024, if small_ada { 127 } else { 255 })
    };
    if rows > most_rows {
        return 1;
    }
    let tiles = longest.div_ceil(ATTENTION_TILE).next_power_of_two();
    tiles.min(1 << (blocks / (2 * rows)).ilog2())
}

// The matrix whose rows are those of the parts, one after another.
fn concat_rows<const N: usize>(parts: [&Tensor; N]) -> Tensor {
    Tensor {
        blocks: parts.iter().flat_map(|t| &t.blocks).copied().collect(),
        ..Default::default()
    }
}

// Captured graphs kept for reuse. Under changing load the row count wanders over
// a few dozen values; 64 graphs replayed 89-99% of the server's steps, and 128
// no more than that. A graph takes about 1.4 MB of GPU and 2.6 MB of host memory.
const GRAPHS: usize = 64;

// What a captured graph fixes: sampling or prefill, the rows and the splits.
type Shape = (bool, usize, usize);

struct Op {
    split: Option<Split>,
    branch: bool,
    join: bool,
    function: Function,
    // Blocks and threads per block of the grid's x dimension.
    grid: usize,
    block: usize,
    tile: usize,
    args: Vec<u64>,
}
pub struct Engine {
    driver: Arc<Driver>,
    context: Ctx,
    // The kernels looked up from here on. With --cuda-mxfp8 one of `modules`,
    // chosen by use_formats; otherwise the only one.
    module: Module,
    // Indexed by MX_IN + 2 * MX_OUT.
    modules: Vec<Module>,
    mxfp8: Mxfp8,
    #[cfg(test)]
    logits: DevicePtr,
    allocations: Vec<DevicePtr>,
    // While planning, buffers are only added up in bytes, not allocated.
    planning: bool,
    bytes: usize,
    // The least recently used graph comes first.
    graphs: Vec<(Shape, Ctx)>,
    // Tokens of the last submitted steps and whether they were sampled.
    submitted: (usize, bool),
    // A driver error while running: the context is usually unusable after one.
    failed: bool,
    // A graph did not fit in memory: no more of them are captured.
    graphs_oom: bool,
    // Steps replayed from a graph that an earlier call captured.
    #[cfg(test)]
    pub cached_steps: usize,
    branch: Ctx,
    fence: Ctx,
    capture: Ctx,
    tensor: bool,
    fp16: bool,
    ops: Vec<Op>,
    prefill_end: usize,
    meta: DevicePtr,
    result: DevicePtr,
    capacity: usize,
    context_len: usize,
    small_ada: bool,
    kv_int8: bool,
    pos: usize,
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.driver.ctx_set_current)(self.context);
            let _ = (self.driver.ctx_sync)();
            self.destroy_graphs();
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
            for &module in &self.modules {
                if !module.is_null() {
                    (self.driver.module_unload)(module);
                }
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
        if self.planning {
            self.bytes += bytes;
            return Ok(p);
        }
        unsafe {
            let code = (self.driver.alloc)(&mut p, bytes);
            if code == OUT_OF_MEMORY {
                return Err(NO_MEMORY.into());
            }
            check(code, "allocation")?;
            self.allocations.push(p);
            if let Some(data) = data {
                check((self.driver.copy_in)(p, data, bytes), "upload")?;
            } else {
                check((self.driver.memset)(p, 0, bytes), "clear")?;
            }
        }
        Ok(p)
    }
    // Free and total bytes of the device. Free excludes other processes.
    fn memory(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0, 0);
        unsafe {
            check(
                (self.driver.memory_info)(&mut free, &mut total),
                "memory query",
            )?;
        }
        Ok((free, total))
    }
    fn memory_error(&self, int8: bool, free: usize, total: usize) -> String {
        let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
        // The buffers fit by their sizes, yet allocating them failed.
        let shortage = if self.bytes > free {
            format!("but only {:.1} of {:.1} GiB is free", gib(free), gib(total))
        } else {
            format!(
                "and allocating them failed although {:.1} of {:.1} GiB was free: memory is \
                 fragmented, or another process took some in the meantime",
                gib(free),
                gib(total)
            )
        };
        format!(
            "Not enough GPU memory: {} slots of {} tokens need {:.1} GiB, {shortage}. \
             Lower --batch-size or --context-length{}.",
            self.capacity,
            self.context_len,
            gib(self.bytes),
            if int8 {
                ""
            } else {
                ", or use --kv-cache-format int8"
            }
        )
    }
    fn floats(&mut self, data: &[f32]) -> Result<DevicePtr> {
        self.alloc(std::mem::size_of_val(data), Some(data.as_ptr().cast()))
    }
    fn zeros(&mut self, count: usize) -> Result<DevicePtr> {
        self.alloc(count * 4, None)
    }
    fn matrix(&mut self, t: &Tensor, rows: usize, cols: usize) -> Result<(DevicePtr, DevicePtr)> {
        if t.blocks.len() != rows * cols / 32 || rows % 8 != 0 {
            return Err("Unexpected CUDA matrix shape".into());
        }
        if self.fp16 {
            // Pack each 8x16 weight tile as two half2 registers per lane.
            let mut data = vec![0u16; rows * cols];
            for (r, blocks) in t.blocks.chunks_exact(cols / 32).enumerate() {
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
        let mut d = vec![0f32; t.blocks.len()];
        for (r, blocks) in t.blocks.chunks_exact(cols / 32).enumerate() {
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
    // As matrix for the Tensor Core layout, converted to e4m3. The scale bytes
    // of four consecutive blocks of a weight row share a word.
    fn matrix_mxfp8(
        &mut self,
        t: &Tensor,
        rows: usize,
        cols: usize,
    ) -> Result<(DevicePtr, DevicePtr)> {
        if t.blocks.len() != rows * cols / 32
            || !rows.is_multiple_of(8)
            || !cols.is_multiple_of(128)
        {
            return Err("Unexpected CUDA matrix shape".into());
        }
        let table = std::array::from_fn(|i| e4m3_value(i as u8));
        let mut q = vec![0u8; rows * cols];
        let mut d = vec![0u8; t.blocks.len()];
        for (r, blocks) in t.blocks.chunks_exact(cols / 32).enumerate() {
            for (b, (block, scale)) in blocks.iter().enumerate() {
                let (codes, sf) = mxfp8_block(block, *scale, &table);
                d[(b / 4 * rows + r) * 4 + b % 4] = sf;
                for (j, &v) in codes.iter().enumerate() {
                    let word = (b * rows + r / 8 * 8) * 8 + j / 16 * 32 + r % 8 * 4 + j % 16 / 4;
                    q[word * 4 + j % 4] = v;
                }
            }
        }
        Ok((
            self.alloc(q.len(), Some(q.as_ptr().cast()))?,
            self.alloc(d.len(), Some(d.as_ptr().cast()))?,
        ))
    }
    // Picks the kernel variants for the ops added next.
    fn use_formats(&mut self, mx_in: bool, mx_out: bool) {
        if self.mxfp8.enabled {
            self.module = self.modules[usize::from(mx_in) + 2 * usize::from(mx_out)];
        }
    }
    // A block of most kernels has up to 128 threads and the grid covers width.
    fn layout(width: usize) -> (usize, usize) {
        let block = (1 << width.trailing_zeros()).min(128);
        (width / block, block)
    }
    // A projection of `blocks` 32-column blocks to `width` outputs per row, with
    // the epilogue "" or "_swiglu". Its kernels fix the number of blocks by name.
    fn gemm(&mut self, epilogue: &str, blocks: usize, width: usize, args: &[u64]) -> Result<()> {
        let (name, shape, tile) = if self.tensor {
            // A warp computes eight outputs of each of its 16 rows.
            let width = (width * 4).next_multiple_of(128);
            (format!("tensor{epilogue}{blocks}"), Self::layout(width), 16)
        } else {
            // One thread per 32-column block and output column of the block;
            // with swiglu, for each of its two projections.
            let (cols, projections) = if epilogue.is_empty() { (8, 1) } else { (32, 2) };
            (
                format!("gemm{epilogue}{blocks}"),
                (width / cols, cols * blocks * projections),
                4,
            )
        };
        self.push(&name, shape, tile, args)
    }
    // Every other kernel.
    fn op(&mut self, name: &str, width: usize, args: &[u64]) -> Result<()> {
        // norm_pack is one block per row, one thread per channel.
        let shape = if name == "norm_pack" {
            (1, width)
        } else {
            Self::layout(width)
        };
        self.push(name, shape, 1, args)
    }
    fn push(
        &mut self,
        name: &str,
        (grid, block): (usize, usize),
        tile: usize,
        args: &[u64],
    ) -> Result<()> {
        let function = self.function(name)?;
        self.ops.push(Op {
            split: None,
            branch: false,
            join: false,
            function,
            grid,
            block,
            tile,
            args: args.to_vec(),
        });
        Ok(())
    }
    fn function(&self, name: &str) -> Result<Function> {
        let mut f = ptr::null_mut();
        let name = CString::new(name).unwrap();
        unsafe {
            check(
                (self.driver.module_func)(&mut f, self.module, name.as_ptr()),
                "find kernel",
            )?;
        }
        Ok(f)
    }
    // Attach the split-K form to the attention op just added. Arguments after
    // scales are those of the rotary step inside attention_rope.
    fn split_attention(&mut self, partials: DevicePtr) -> Result<()> {
        let op = self.ops.last().ok_or("No attention op")?;
        let &[meta, q, keys, values, out, scales, ref rope @ ..] = op.args.as_slice() else {
            return Err("Unexpected attention arguments".into());
        };
        let tiles = self.function(if rope.is_empty() {
            "attention_split"
        } else {
            "attention_rope_split"
        })?;
        let merge = self.function("attention_merge")?;
        let tiles_args = [&[meta, q, keys, values, partials], rope].concat();
        let op = self.ops.last_mut().ok_or("No attention op")?;
        op.split = Some(Split {
            tiles,
            merge,
            tiles_args,
            merge_args: vec![meta, partials, out, scales],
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
        let mut context = ptr::null_mut();
        let (dev, major, minor) = device_info(&driver, device_index)?;
        check_device(major, minor)?;
        let mut sms = 0;
        if (major, minor) == (8, 9) {
            // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
            unsafe {
                check((driver.attribute)(&mut sms, 16, dev), "SM count")?;
            }
        }
        if args.cuda_mxfp8 && (major, minor) != (12, 0) {
            return Err(format!(
                "--cuda-mxfp8 needs a Blackwell GPU of compute capability 12.0, this one is \
                 {major}.{minor}"
            ));
        }
        let mxfp8 = Mxfp8::new(args.cuda_mxfp8, args.cuda_mxfp8_int8.as_deref())?;
        // Only the Engine destroys the context: nothing may return between its
        // creation and the Engine's.
        unsafe {
            check(
                (driver.ctx_create)(&mut context, 0, dev),
                "context creation",
            )?;
        }
        let fp16 = args.cuda_fp16;
        let tensor = major >= 8 && (capacity >= 16 || fp16 || mxfp8.enabled);
        let small_ada = (1..=34).contains(&sms);
        let int8 = args.int8_kv(small_ada);
        let mut engine = Self {
            graphs: Vec::with_capacity(GRAPHS),
            submitted: (0, false),
            failed: false,
            graphs_oom: false,
            #[cfg(test)]
            cached_steps: 0,
            branch: ptr::null_mut(),
            fence: ptr::null_mut(),
            capture: ptr::null_mut(),
            tensor,
            fp16,
            driver,
            context,
            module: ptr::null_mut(),
            modules: vec![],
            mxfp8,
            #[cfg(test)]
            logits: 0,
            allocations: vec![],
            planning: false,
            bytes: 0,
            ops: vec![],
            prefill_end: 0,
            meta: 0,
            result: 0,
            capacity,
            context_len: args.context_length as usize,
            small_ada,
            kv_int8: int8,
            pos: 0,
        };

        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if fp16 && !tensor {
            return Err("FP16 projections require SM 8.0+".into());
        }
        // Only the Tensor Core kernels read it, and unlike --cuda-fp16 it does not
        // select them.
        if args.cuda_async && !tensor {
            return Err(format!(
                "--cuda-async needs the Tensor Core kernels: compute capability 8.0+ \
                 and at least 16 slots (this GPU: {major}.{minor}, slots: {capacity}; \
                 generating one response uses one slot)"
            ));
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
        let state_bits: usize = if args.cuda_i4_state {
            4
        } else if args.turbo || args.cuda_i8 {
            8
        } else if args.cuda_fast {
            16
        } else {
            32
        };

        let build = |arch: &str, formats: usize| -> std::result::Result<Module, BuildError> {
            use BuildError::{Stop, Target};
            let compile = std::process::Command::new("clang++")
                .args([
                    "-O3",
                    "-ffp-contract=off",
                    "-x",
                    "cuda",
                    "--cuda-device-only",
                    "-nocudainc",
                    "-nocudalib",
                    "-S",
                ])
                .arg(format!("--cuda-gpu-arch=sm_{arch}"))
                .args(mxfp8.enabled.then(|| format!("-DMX_IN={}", formats & 1)))
                .args(mxfp8.enabled.then(|| format!("-DMX_OUT={}", formats >> 1)))
                .arg(format!("-DFP16_PROJ={}", u8::from(fp16)))
                .arg(format!("-DTENSOR={}", u8::from(tensor)))
                .arg(format!("-DASYNC_LOAD={}", u8::from(args.cuda_async)))
                .arg(format!("-DSTATE_BITS={state_bits}"))
                .arg(format!(
                    "-DFAST_NORM={}",
                    u8::from(args.turbo || args.cuda_fast)
                ))
                .arg(format!("-DCONTEXT={}", engine.context_len))
                .arg(format!("-DKV_INT8={}", u8::from(int8)))
                .arg(&source)
                .arg("-o")
                .arg(&output)
                .output()
                .map_err(|e| Stop(clang_error(e)))?;
            let log = String::from_utf8_lossy(&compile.stderr);
            if !compile.status.success() {
                // As clang words it for a target newer than itself.
                return Err(Target(
                    if log.contains("unsupported CUDA gpu architecture") {
                        format!("this clang++ does not support sm_{arch}: {log}")
                    } else {
                        format!("CUDA compilation for sm_{arch} failed: {log}")
                    },
                ));
            }
            let ptx = std::fs::read(&output).map_err(|e| Stop(e.to_string()))?;
            let ptx = CString::new(ptx).map_err(|e| Stop(e.to_string()))?;
            let mut module = ptr::null_mut();
            let code = unsafe { (engine.driver.module_load)(&mut module, ptx.as_ptr().cast()) };
            match check(code, "module load") {
                Ok(()) => Ok(module),
                Err(e) if code == OUT_OF_MEMORY => Err(Stop(e)),
                Err(e) => Err(Target(format!(
                    "the driver rejected the sm_{arch} PTX: {e}\n{log}"
                ))),
            }
        };
        if mxfp8.enabled {
            // The block-scaled mma exists only on sm_120a: no other target.
            for formats in 0..4 {
                let module = build("120a", formats)
                    .map_err(|(BuildError::Stop(e) | BuildError::Target(e))| e)?;
                engine.modules.push(module);
            }
        } else {
            // Older targets serve older compilers and drivers.
            let candidates = arch_candidates(major, minor, tensor);
            let (arch, module) = first_target(&candidates, |arch| build(&arch.to_string(), 0))?;
            if Some(&arch) != candidates.first() {
                eprintln!("CUDA: using kernels built for sm_{arch}");
            }
            engine.modules.push(module);
        }
        engine.module = engine.modules[0];
        eprintln!(
            "CUDA: {} (KV cache: {}, Mamba state: {}{state_bits})",
            devices()
                .get(device_index)
                .map(String::as_str)
                .unwrap_or("NVIDIA GPU"),
            if int8 { "INT8" } else { "FP16" },
            if state_bits <= 8 { "INT" } else { "FP" }
        );
        // Size every buffer first: a batch that cannot fit fails here with the
        // sizes, not somewhere in the middle of allocating it.
        engine.planning = true;
        engine.setup(w, int8, state_bits)?;
        engine.planning = false;
        engine.ops.clear();
        // Read before anything is allocated, also for the report of a failure.
        let (free, total) = engine.memory()?;
        if engine.bytes > free {
            return Err(engine.memory_error(int8, free, total));
        }
        if let Err(error) = engine.setup(w, int8, state_bits) {
            // Fragmentation, or another process took memory in the meantime.
            if error != NO_MEMORY {
                return Err(error);
            }
            return Err(engine.memory_error(int8, free, total));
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
    fn setup(&mut self, w: &Weights, int8: bool, state_bits: usize) -> Result<()> {
        let c = self.capacity;
        let context = self.context_len;
        self.meta = self.alloc(c * 5 * 4, None)?;
        self.result = self.alloc(c * 64 * 4, None)?;
        let meta = self.meta;
        macro_rules! z {
            ($n:expr) => {
                self.zeros(($n) * c)?
            };
        }
        macro_rules! op { ($name:expr,$width:expr,$($arg:expr),+ $(,)?) => { self.op($name, $width, &[$($arg as u64),+])? } }
        macro_rules! proj {
            ($mx:expr,$weight:expr,$rows:expr,$cols:expr,$dst:expr,$a:expr,$s:expr) => {{
                let (q, d) = if $mx {
                    self.matrix_mxfp8($weight, $rows, $cols)?
                } else {
                    self.matrix($weight, $rows, $cols)?
                };
                self.use_formats($mx, false);
                let args = [q, d, $a, $s, $dst, meta, $rows as u64];
                self.gemm("", $cols / 32, $rows as usize, &args)?;
            }};
        }
        let mx = self.mxfp8;
        let x = z!(512);
        // Each part is addressed by its first column in the fused projection.
        let projected = z!(PROJECTION_WIDTH);
        let part = |column: usize| projected + 4 * column as u64;
        let q = part(0);
        let k = part(QUERY_WIDTH);
        let v = part(QUERY_WIDTH + KV_WIDTH);
        let input = part(QUERY_WIDTH + 2 * KV_WIDTH);
        let att_out = z!(512);
        // Split-K attention: one partial per row, query head and tile.
        let partials = z!(8 * context.div_ceil(ATTENTION_TILE) * PARTIAL_FLOATS);
        let conv = z!(896);
        let m_out = z!(512);
        let down = z!(512);
        // Packed activations: [a, s] for most kernels, [ma, ms] for mamba and the
        // FFN. The tensor GEMMs read complete tiles of 16 rows.
        let ma = self.alloc(
            if self.fp16 { 1536 } else { 768 } * c.next_multiple_of(16),
            None,
        )?;
        let ms = self.zeros(24 * c.next_multiple_of(16))?;
        let a = self.alloc(
            if self.fp16 { 1536 } else { 768 } * c.next_multiple_of(16),
            None,
        )?;
        let s = self.zeros(24 * c.next_multiple_of(16))?;
        let mut table = vec![0f32; context * 64];
        for pos in 0..context {
            for i in 0..32 {
                let (sin, cos) = (pos as f32 * 1e11f32.powf(-(i as f32) / 32.)).sin_cos();
                table[pos * 64 + i] = cos;
                table[pos * 64 + i + 32] = sin;
            }
        }
        let rope = self.floats(&table)?;
        let (embedding, embedding_scale) = self.matrix(&w["token_embd.weight"], 32768, 512)?;
        self.use_formats(false, false);
        op!("embed", 512, meta, embedding, embedding_scale, x);
        for i in 0..24 {
            let weight = |name: &str| &w[&format!("blk.{i}.{name}")];
            let norm_w = self.floats(&weight("attn_norm.weight").floats)?;
            self.use_formats(false, mx.proj);
            op!(
                "norm_pack",
                512,
                x,
                norm_w,
                down,
                down,
                i32::from(i > 0),
                a,
                s
            );
            let fused = concat_rows(
                ["attn_q", "attn_k", "attn_v", "ssm_in"]
                    .map(|name| weight(&format!("{name}.weight"))),
            );
            proj!(mx.proj, &fused, PROJECTION_WIDTH, 512, projected, a, s);
            // Both heads of a position. INT8 heads are 64 bytes and a half
            // scale, kept in blocks of 16 positions (KvBlock in falcon.cu).
            let kv_bytes = if int8 {
                (c * context).next_multiple_of(16) * 132
            } else {
                c * context * 256
            };
            let keys = self.alloc(kv_bytes, None)?;
            let values = self.alloc(kv_bytes, None)?;
            // Fork after the projection has consumed the normalized input.
            let branch_start = self.ops.len();
            self.use_formats(false, mx.attn_out);
            if self.tensor {
                op!("rotary", 256, rope, meta, q, k, v, keys, values);
                op!("attention", 256, meta, q, keys, values, a, s);
            } else {
                op!(
                    "attention_rope",
                    256,
                    meta,
                    q,
                    keys,
                    values,
                    a,
                    s,
                    rope,
                    k,
                    v
                );
            }
            self.split_attention(partials)?;
            proj!(
                mx.attn_out,
                weight("attn_output.weight"),
                512,
                512,
                att_out,
                a,
                s
            );
            for op in &mut self.ops[branch_start..] {
                op.branch = true;
            }
            self.use_formats(false, mx.ssm_out);
            let history = z!(896 * 4);
            let conv_w = self.floats(&weight("ssm_conv1d.weight").floats)?;
            let conv_b = self.floats(&weight("ssm_conv1d.bias").floats)?;
            op!("conv", 896, meta, input, history, conv_w, conv_b, conv);
            // FP32 scales per channel: four for INT4 and one for INT8.
            let channel_bytes = 64 * state_bits / 8
                + match state_bits {
                    4 => 16,
                    8 => 4,
                    _ => 0,
                };
            let state = self.alloc(c * 768 * channel_bytes, None)?;
            let dt = self.floats(&weight("ssm_dt.bias").floats)?;
            let decay = self.floats(&weight("ssm_a").floats)?;
            let skip = self.floats(&weight("ssm_d").floats)?;
            op!(
                "mamba", 768, meta, input, conv, state, dt, decay, skip, ma, ms
            );
            proj!(
                mx.ssm_out,
                weight("ssm_out.weight"),
                512,
                768,
                m_out,
                ma,
                ms
            );

            let ffn_norm = self.floats(&weight("ffn_norm").floats)?;
            self.use_formats(false, mx.up);
            op!("norm_pack", 512, x, ffn_norm, att_out, m_out, 2, a, s);
            // The residual reads both projections and must wait for attention.
            self.ops.last_mut().unwrap().join = true;
            // One output per pair of weight rows, packed for ffn_down in the
            // buffer that ssm_out has consumed.
            let fused = concat_rows([weight("ffn_up.weight"), weight("ffn_gate.weight")]);
            let (q, d) = if mx.up {
                self.matrix_mxfp8(&fused, 1536, 512)?
            } else {
                self.matrix(&fused, 1536, 512)?
            };
            self.use_formats(mx.up, mx.down);
            let args = [q, d, a, s, ma, ms, meta, 1536];
            self.gemm("_swiglu", 16, 768, &args)?;
            proj!(mx.down, weight("ffn_down.weight"), 512, 768, down, ma, ms);
        }
        self.prefill_end = self.ops.len();
        let logits = z!(32768);
        let final_norm = self.floats(&w["output_norm.weight"].floats)?;
        self.use_formats(false, mx.head);
        op!("norm_pack", 512, x, final_norm, down, down, 1, a, s);
        // The tied embedding stays INT8 for the lookup; MXFP8 needs its own copy.
        let (head, head_scale) = if mx.head {
            self.matrix_mxfp8(&w["token_embd.weight"], 32768, 512)?
        } else {
            (embedding, embedding_scale)
        };
        self.use_formats(mx.head, false);
        #[cfg(test)]
        {
            self.logits = logits;
        }
        let args = [head, head_scale, a, s, logits, meta, 32768];
        self.gemm("", 16, 32768, &args)?;
        op!("greedy", 128, logits, self.result, meta);
        Ok(())
    }
    pub fn step(&mut self, id: usize, sample: bool) -> Result<usize> {
        let out = self.batch(&[(0, self.pos, id)], sample)?;
        self.pos += 1;
        Ok(out[0] as usize)
    }
    pub fn batch(&mut self, rows: &[(usize, usize, usize)], sample: bool) -> Result<Vec<i32>> {
        self.submit(rows, sample)?;
        self.collect()
    }
    // The logits of the rows of the last sampled step.
    #[cfg(test)]
    pub fn logits(&mut self, rows: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; rows * 32768];
        unsafe {
            check(
                (self.driver.ctx_set_current)(self.context),
                "context selection",
            )?;
            check(
                (self.driver.copy_out)(out.as_mut_ptr().cast(), self.logits, out.len() * 4),
                "logit download",
            )?;
        }
        Ok(out)
    }
    // Queues one step and returns while the GPU runs it, so the host can work
    // in the meantime. collect returns its tokens.
    pub fn submit(&mut self, rows: &[(usize, usize, usize)], sample: bool) -> Result<()> {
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
        self.run_steps(rows, true, steps)?;
        self.collect()
    }
    // Whether a GPU error has stopped the engine. A rejected call has not.
    pub fn failed(&self) -> bool {
        self.failed
    }
    fn destroy_graphs(&mut self) {
        for (_, exec) in self.graphs.drain(..) {
            unsafe {
                (self.driver.exec_destroy)(exec);
            }
        }
    }
    // Every driver error while running is final.
    fn stop_on_error<T>(&mut self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            self.failed = true;
            self.destroy_graphs();
        }
        result
    }
    // Waits for the last submitted steps and returns a token per row and step,
    // zeros if they did not sample. Kernel faults usually surface here.
    pub fn collect(&mut self) -> Result<Vec<i32>> {
        if self.failed {
            return Err(FAILED.into());
        }
        let mut out = vec![0i32; self.submitted.0];
        if self.submitted.1 {
            let copied = unsafe {
                check(
                    (self.driver.ctx_set_current)(self.context),
                    "context selection",
                )
                .and_then(|_| {
                    check(
                        (self.driver.copy_out)(out.as_mut_ptr().cast(), self.result, out.len() * 4),
                        "result download",
                    )
                })
            };
            self.stop_on_error(copied)?;
        }
        Ok(out)
    }
    fn run_steps(
        &mut self,
        rows: &[(usize, usize, usize)],
        sample: bool,
        steps: usize,
    ) -> Result<()> {
        self.submitted = (0, false);
        if self.failed {
            return Err(FAILED.into());
        }
        let mut meta = Vec::with_capacity(rows.len() * 5);
        let mut seen = vec![false; self.capacity];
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
            return Ok(());
        }
        let launched = self.launch_steps(rows, &meta, sample, steps);
        self.stop_on_error(launched)
    }
    // The part of run_steps that calls the driver, after the rows are checked.
    fn launch_steps(
        &mut self,
        rows: &[(usize, usize, usize)],
        meta: &[i32],
        sample: bool,
        steps: usize,
    ) -> Result<()> {
        unsafe {
            check(
                (self.driver.ctx_set_current)(self.context),
                "context selection",
            )?;
            check(
                (self.driver.copy_in)(self.meta, meta.as_ptr().cast(), meta.len() * 4),
                "metadata upload",
            )?;
            let end = if sample {
                self.ops.len()
            } else {
                self.prefill_end
            };
            // A graph fixes the grids, so the split count is fixed for the
            // whole chunk and is part of the cache key.
            let longest = rows.iter().map(|row| row.1).max().unwrap_or(0) + steps;
            let splits = attention_splits(rows.len(), longest, self.kv_int8, self.small_ada);
            let shape = (sample, rows.len(), splits);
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
                    let launch = |function, grid_x: usize, args: &mut Vec<u64>, block: usize| {
                        let mut params = [ptr::null_mut(); 12];
                        for (p, arg) in params[..args.len()].iter_mut().zip(args) {
                            *p = (arg as *mut u64).cast();
                        }
                        check(
                            (self.driver.launch)(
                                function,
                                grid_x as u32,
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
                        )
                    };
                    let (grid, block) = (op.grid, op.block);
                    match &mut op.split {
                        Some(split) if splits > 1 => {
                            launch(split.tiles, grid * splits, &mut split.tiles_args, block)?;
                            launch(split.merge, grid, &mut split.merge_args, block)?;
                        }
                        _ => launch(op.function, grid, &mut op.args, block)?,
                    }
                }
                Ok(())
            };
            let mut dispatch = dispatch;
            let cached = self.graphs.iter().position(|g| g.0 == shape);
            // Taken out of the cache; it returns once it has run.
            let mut graph = cached.map(|i| self.graphs.remove(i).1);
            if graph.is_none() && !self.capture.is_null() && !self.graphs_oom {
                // Capture a shape on first sight: most come back, and a capture
                // costs less than two steps without a graph. Replay on the default
                // stream so synchronous metadata and result copies remain ordered.
                check((self.driver.begin)(self.capture, 1), "begin capture")?;
                let launched = dispatch(self.capture);
                let mut captured = ptr::null_mut();
                let ended = (self.driver.end)(self.capture, &mut captured);
                let mut exec = ptr::null_mut();
                let built = launched
                    .and_then(|_| check(ended, "end capture"))
                    .map(|_| (self.driver.instantiate)(&mut exec, captured, 0));
                if !captured.is_null() {
                    (self.driver.graph_destroy)(captured);
                }
                match built? {
                    // Graphs only save time: run without this one and stop
                    // capturing. The cached ones have their memory and keep
                    // replaying; freed, they could not be captured again.
                    OUT_OF_MEMORY => {
                        self.graphs_oom = true;
                        eprintln!("CUDA: out of memory for a launch graph; capturing no more");
                    }
                    code => {
                        check(code, "instantiate")?;
                        graph = Some(exec);
                    }
                }
            }
            // The default stream orders replays without a host round trip.
            let ran = (0..steps).try_for_each(|_| match graph {
                Some(exec) => check((self.driver.replay)(exec, ptr::null_mut()), "graph replay"),
                None => dispatch(ptr::null_mut()),
            });
            if let Some(exec) = graph {
                if ran.is_err() {
                    (self.driver.exec_destroy)(exec);
                } else {
                    if self.graphs.len() == GRAPHS {
                        (self.driver.exec_destroy)(self.graphs.remove(0).1);
                    }
                    self.graphs.push((shape, exec));
                }
            }
            ran?;
            #[cfg(test)]
            if cached.is_some() {
                self.cached_steps += steps;
            }
            self.submitted = (rows.len() * steps, sample);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ada_attention_schedule() {
        assert_eq!(attention_splits(64, 2048, false, true), 8);
        assert_eq!(attention_splits(128, 2048, false, true), 1);
        assert_eq!(attention_splits(128, 2048, false, false), 4);
        assert_eq!(attention_splits(128, 2048, true, true), 16);
        assert_eq!(attention_splits(128, 84, false, true), 1);
    }
    #[test]
    fn targets() {
        assert_eq!(arch_candidates(12, 0, true), [120, 100, 90, 89, 86, 80]);
        assert_eq!(
            arch_candidates(12, 0, false),
            [120, 100, 90, 89, 86, 80, 75]
        );
        // Newer and unlisted devices start at the closest older target.
        assert_eq!(arch_candidates(13, 0, true)[0], 120);
        assert_eq!(arch_candidates(8, 7, true), [86, 80]);
        assert_eq!(arch_candidates(8, 0, true), [80]);
        assert_eq!(arch_candidates(7, 5, false), [75]);
        assert!(check_device(7, 5).is_ok());
        let old = check_device(7, 0).unwrap_err();
        assert!(old.contains("7.0") && old.contains("7.5"), "{old}");
    }
    #[test]
    fn target_cascade() {
        let mut tried = vec![];
        let built = first_target(&[90, 86, 80], |arch| {
            tried.push(arch);
            match arch {
                86 => Ok("module"),
                _ => Err(BuildError::Target(format!("sm_{arch}"))),
            }
        });
        assert_eq!((built, tried), (Ok((86, "module")), vec![90, 86]));
        let all_fail =
            first_target::<()>(&[90, 80], |arch| Err(BuildError::Target(format!("{arch}"))));
        assert_eq!(all_fail, Err("80".into()));
        let mut tried = 0;
        let stopped = first_target::<()>(&[90, 80], |_| {
            tried += 1;
            Err(BuildError::Stop("no clang".into()))
        });
        assert_eq!((stopped, tried), (Err("no clang".into()), 1));
    }
    #[test]
    fn mxfp8_weights() {
        let table = std::array::from_fn(|i| e4m3_value(i as u8));
        assert_eq!((table[0], table[1], table[126]), (0., 1. / 512., 448.));
        // Ties go to the even code, larger values saturate.
        assert_eq!(e4m3(17., &table), e4m3(16., &table));
        assert_eq!(e4m3(19., &table), e4m3(20., &table));
        assert_eq!(e4m3(-1000., &table), 0xfe);
        // 448 = 1.75 * 2^8 still fits, the next value needs a larger scale.
        assert_eq!(ue8m0_for(448.), 127);
        assert_eq!(ue8m0_for(449.), 128);
        let mut block = [0i8; 32];
        assert_eq!(mxfp8_block(&block, 0.5, &table), ([0; 32], 0));
        block[0] = -128;
        block[1] = 112;
        block[2] = 19;
        let (codes, sf) = mxfp8_block(&block, 0.25, &table);
        let decoded = codes.map(|c| {
            let sign = if c & 0x80 == 0 { 1. } else { -1. };
            sign * e4m3_value(c & 0x7f) * 2f32.powi(i32::from(sf) - 127)
        });
        // 19 has five significant bits, one more than e4m3 holds.
        assert_eq!(decoded[..3], [-32., 28., 5.]);
    }
}
