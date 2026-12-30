use crate::{BATCH, CONTEXT, MAX_BATCH, cuda};
use clap::{Parser, ValueEnum};

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Runtime {
    Cpu,
    Cuda,
}

#[derive(Clone, Copy, PartialEq, ValueEnum, Debug)]
pub enum Format {
    Fp16,
    Int8,
}

#[derive(Clone, Copy, ValueEnum, Debug)]
pub enum GpuSeries {
    #[value(name = "40xx")]
    Ada,
    #[value(name = "50xx")]
    Blackwell,
}

impl GpuSeries {
    pub fn capability(self) -> (i32, i32) {
        match self {
            Self::Ada => (8, 9),
            Self::Blackwell => (12, 0),
        }
    }
}

#[derive(Parser)]
#[command(
    version,
    next_line_help = true,
    about = "Run Falcon H1 Tiny from a Q8_0 GGUF in model/.",
    after_help = "Examples:
  falconrs \"Explain recursion briefly\"         Generate one response
  falconrs --runtime cpu \"Hello\"              Force CPU inference
  falconrs --turbo --server                   Serve 256 slots at 2K
  falconrs --turbo --server --batch-size 64 --context-length 8192
  falconrs --turbo --benchmark --trace ids.json

Turbo enables --cuda-fast, --cuda-i8 and --cuda-parallel. Explicit batch and
context values override its defaults. Longer contexts and more slots use more VRAM."
)]
pub struct Args {
    /// Auto-select CUDA, then CPU. Forcing CUDA disables fallback.
    #[arg(long, help_heading = "Device", value_enum, ignore_case = true)]
    runtime: Option<Runtime>,
    #[arg(long, hide = true, conflicts_with = "runtime")]
    cpu: bool,
    /// Zero-based index from --device-list within the runtime.
    #[arg(long, help_heading = "Device")]
    device: Option<usize>,
    /// Select the first matching CUDA GPU, or require --device to match.
    #[arg(long, help_heading = "CUDA", conflicts_with = "device_list")]
    gpu_series: Option<GpuSeries>,
    /// List devices and exit without loading weights.
    #[arg(long, help_heading = "Device")]
    pub device_list: bool,
    /// Tokens per slot including input and output (1–8192).
    #[arg(long, help_heading="Memory and batching", default_value_if("turbo","true","2048"), default_value_t=CONTEXT as u32, value_parser=clap::value_parser!(u32).range(1..=8192))]
    pub context_length: u32,
    /// Attention cache precision. Turbo defaults to INT8 on Ada GPUs with up to 34 SMs.
    /// Otherwise CUDA defaults to FP16 and CPU to FP32.
    #[arg(
        long,
        help_heading = "Memory and batching",
        value_enum,
        ignore_case = true
    )]
    pub kv_cache_format: Option<Format>,
    /// Serve HTTP instead of generating one response.
    #[arg(long, help_heading = "HTTP server")]
    pub server: bool,
    /// Bind locally or expose the unauthenticated API on all IPv4 interfaces.
    #[arg(long, help_heading="HTTP server", default_value="127.0.0.1", value_parser=["127.0.0.1","0.0.0.0"])]
    pub server_ip: String,
    #[arg(long, help_heading="HTTP server", value_parser=clap::value_parser!(u16).range(1..), help="HTTP port [default: 8080]")]
    server_port: Option<u16>,
    /// Maximum simultaneous streams (CUDA 1–1024, CPU 1–64).
    #[arg(long, help_heading="Memory and batching", default_value_if("turbo","true","256"), default_value_t=BATCH as u16, value_parser=clap::value_parser!(u16).range(1..=MAX_BATCH as i64))]
    pub batch_size: u16,
    /// Measure CUDA decode throughput over 64 steps after a 20-token prompt.
    #[arg(long, help_heading="Benchmark", conflicts_with_all=["server","prompt","device_list"])]
    pub benchmark: bool,
    /// Decode N steps before reading GPU results (1–64, default 1).
    #[arg(long, help_heading="Benchmark", requires="benchmark", value_parser=clap::value_parser!(u32).range(1..=64))]
    pub sync_every: Option<u32>,
    /// Run the timed decode steps at positions P..P+63 [default: after the prompt].
    #[arg(
        long,
        value_name = "P",
        help_heading = "Benchmark",
        requires = "benchmark"
    )]
    pub benchmark_position: Option<u32>,
    /// Write generated token IDs as a JSON array.
    #[arg(long, help_heading = "Benchmark", requires = "benchmark")]
    pub trace: Option<std::path::PathBuf>,
    /// CUDA fast + INT8 state + parallel graphs. Defaults to 256 slots and 2K context.
    #[arg(long, help_heading = "CUDA")]
    pub turbo: bool,
    /// Use FP16 Mamba state and parallel normalization. May change generated text.
    #[arg(long, help_heading = "CUDA")]
    pub cuda_fast: bool,
    /// Store Mamba state in INT8 (overrides FP16, can change output).
    #[arg(long, help_heading = "CUDA")]
    pub cuda_i8: bool,
    /// Experimental signed INT4 Mamba state. Overrides Turbo's INT8 state. May reduce quality.
    #[arg(long, help_heading = "CUDA", conflicts_with = "cuda_i8")]
    pub cuda_i4_state: bool,
    /// Reuse captured GPU launch plans for steps with the same number of active streams.
    #[arg(long, help_heading = "CUDA")]
    pub cuda_graphs: bool,
    /// Overlap attention and Mamba. Enables graph replay.
    #[arg(long, help_heading = "CUDA")]
    pub cuda_parallel: bool,
    /// Use FP16 Tensor Core projections with FP32 accumulation (SM 8.0+).
    #[arg(long, help_heading = "CUDA", conflicts_with = "cuda_async")]
    pub cuda_fp16: bool,
    /// Double-buffer weight loads on Tensor Cores (SM 8.0+, at least 16 slots).
    /// Experimental, slower on RTX 4060 Ti.
    #[arg(long, help_heading = "CUDA")]
    pub cuda_async: bool,
    /// Experimental: e4m3 projections with power-of-two block scales (compute
    /// capability 12.0 only). Changes the output; see --cuda-mxfp8-int8.
    #[arg(long, hide = true, conflicts_with_all = ["cuda_fp16", "cuda_async"])]
    pub cuda_mxfp8: bool,
    /// Projections --cuda-mxfp8 leaves in INT8: proj,attn_out,ssm_out,up,down,head.
    #[arg(long, hide = true, requires = "cuda_mxfp8", value_name = "LIST")]
    pub cuda_mxfp8_int8: Option<String>,
    /// Text to generate from. One prompt uses one slot.
    pub prompt: Vec<String>,
}

impl Args {
    pub fn int8_kv(&self, small_ada: bool) -> bool {
        match self.kv_cache_format {
            Some(format) => format == Format::Int8,
            None => self.turbo && small_ada,
        }
    }

    pub fn select(&self) -> Result<Option<usize>, String> {
        use Runtime::*;
        let runtime = if self.cpu { Some(Cpu) } else { self.runtime };
        let cuda_flags = self.gpu_series.is_some()
            || self.turbo
            || self.cuda_fast
            || self.cuda_i8
            || self.cuda_i4_state
            || self.cuda_graphs
            || self.cuda_parallel
            || self.cuda_async
            || self.cuda_fp16
            || self.cuda_mxfp8;
        let require_cuda = cuda_flags || self.benchmark || runtime == Some(Cuda);
        if require_cuda && runtime == Some(Cpu) {
            return Err("CUDA options and --benchmark cannot be used with CPU".into());
        }
        if let Some(series) = self.gpu_series {
            return cuda::select_series(series, self.device).map(Some);
        }
        let devices = if runtime == Some(Cpu) {
            vec![]
        } else {
            cuda::devices()
        };
        if self.device_list {
            if !require_cuda {
                println!("cpu 0: Rust CPU");
            }
            for (i, name) in devices.iter().enumerate() {
                println!("cuda {i}: {name}");
            }
            if devices.is_empty() && runtime != Some(Cpu) {
                println!("cuda: no devices found");
            }
            return Ok(None);
        }
        let index = self.device.unwrap_or(0);
        if require_cuda || !devices.is_empty() {
            return devices
                .get(index)
                .map(|_| Some(index))
                .ok_or_else(|| format!("No CUDA device {index}; try --device-list"));
        }
        if index != 0 {
            return Err("Only CPU device 0 is available".into());
        }
        if self.batch_size as usize > BATCH {
            return Err("CPU supports at most 64 slots".into());
        }
        Ok(None)
    }
    /// First position of the 64 timed benchmark steps after a `prompt`-token prompt:
    /// --benchmark-position, or right after the prompt.
    pub fn benchmark_start(&self, prompt: usize) -> Result<usize, String> {
        let (name, position) = match self.benchmark_position {
            Some(position) => ("--benchmark-position", position as usize),
            None => ("The benchmark's start position", prompt),
        };
        let context = self.context_length as usize;
        if position < prompt || position.saturating_add(64) > context {
            return Err(format!(
                "{name} {position} is out of range: 64 steps after a {prompt}-token \
                 prompt need {prompt} <= P <= context length - 64 (context length {context})"
            ));
        }
        Ok(position)
    }
    pub fn port(&self) -> Result<u16, String> {
        match (&self.prompt[..], self.server_port) {
            ([], port) => Ok(port.unwrap_or(8080)),
            ([port], None) => port
                .parse::<u16>()
                .ok()
                .filter(|p| *p != 0)
                .ok_or("Expected a valid server port".into()),
            _ => Err("Unexpected prompt or duplicate port with --server".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn options_and_legacy_port() {
        let args = Args::try_parse_from([
            "falconrs",
            "--server",
            "--runtime",
            "CPU",
            "--device",
            "0",
            "--kv-cache-format",
            "INT8",
            "--batch-size",
            "5",
            "--context-length",
            "37",
            "--server-port",
            "9000",
        ])
        .unwrap();
        assert!(args.select().unwrap().is_none());
        let large = Args::try_parse_from(["falconrs", "--cpu", "--batch-size", "1024"]).unwrap();
        assert!(large.select().is_err());
        assert_eq!(args.kv_cache_format, Some(Format::Int8));
        assert_eq!(
            (args.batch_size, args.context_length, args.port().unwrap()),
            (5, 37, 9000)
        );
        assert_eq!(
            Args::try_parse_from(["falconrs", "--server", "--cpu", "9001"])
                .unwrap()
                .port()
                .unwrap(),
            9001
        );
    }
    #[test]
    fn benchmark_position() {
        let parse = |extra: &[&str]| {
            Args::try_parse_from(
                ["falconrs", "--benchmark", "--context-length", "2048"]
                    .iter()
                    .chain(extra),
            )
            .unwrap()
        };
        assert_eq!(parse(&[]).benchmark_start(20), Ok(20));
        for position in [20, 1960, 1984] {
            let args = parse(&["--benchmark-position", &position.to_string()]);
            assert_eq!(args.benchmark_start(20), Ok(position));
        }
        for position in ["19", "1985", "4294967295"] {
            let args = parse(&["--benchmark-position", position]);
            assert!(args.benchmark_start(20).is_err());
        }
        assert!(Args::try_parse_from(["falconrs", "--benchmark-position", "100"]).is_err());
        // The default position has the same limits.
        let short = |context: &str| {
            Args::try_parse_from(["falconrs", "--benchmark", "--context-length", context])
                .unwrap()
                .benchmark_start(20)
        };
        assert_eq!(short("84"), Ok(20));
        assert_eq!(
            short("83").unwrap_err(),
            "The benchmark's start position 20 is out of range: 64 steps after a 20-token \
             prompt need 20 <= P <= context length - 64 (context length 83)"
        );
    }
    #[test]
    fn int4_state_is_opt_in() {
        let turbo = Args::try_parse_from(["falconrs", "--turbo"]).unwrap();
        assert!(!turbo.cuda_i4_state);
        let args = Args::try_parse_from(["falconrs", "--turbo", "--cuda-i4-state"]).unwrap();
        assert!(args.cuda_i4_state);
        assert!(Args::try_parse_from(["falconrs", "--cuda-i8", "--cuda-i4-state"]).is_err());
        assert!(
            Args::try_parse_from(["falconrs", "--cpu", "--cuda-i4-state"])
                .unwrap()
                .select()
                .is_err()
        );
    }

    #[test]
    fn cuda_kv_defaults_and_overrides() {
        let turbo = Args::try_parse_from(["falconrs", "--turbo"]).unwrap();
        assert!(turbo.int8_kv(true));
        assert!(!turbo.int8_kv(false));
        assert!(!Args::try_parse_from(["falconrs"]).unwrap().int8_kv(true));
        for (format, expected) in [("fp16", false), ("int8", true)] {
            let args =
                Args::try_parse_from(["falconrs", "--turbo", "--kv-cache-format", format]).unwrap();
            assert_eq!(args.int8_kv(true), expected);
            assert_eq!(args.int8_kv(false), expected);
        }
    }

    #[test]
    fn gpu_series() {
        for (name, capability) in [("40xx", (8, 9)), ("50xx", (12, 0))] {
            let args = Args::try_parse_from(["falconrs", "--gpu-series", name, "--cpu"]).unwrap();
            assert_eq!(args.gpu_series.unwrap().capability(), capability);
            assert!(args.select().is_err());
        }
    }
    #[test]
    fn invalid_options() {
        for (flag, value) in [
            ("--gpu-series", "30xx"),
            ("--batch-size", "0"),
            ("--batch-size", "1025"),
            ("--context-length", "0"),
            ("--context-length", "8193"),
            ("--server-port", "65536"),
            ("--server-ip", "localhost"),
            ("--kv-cache-format", "int4"),
        ] {
            assert!(Args::try_parse_from(["falconrs", flag, value]).is_err());
        }
        assert!(
            Args::try_parse_from(["falconrs", "--cpu", "--device", "1"])
                .unwrap()
                .select()
                .is_err()
        );
    }
}
