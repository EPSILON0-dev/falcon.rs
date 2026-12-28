use crate::{BATCH, CONTEXT, opencl};
use clap::{Parser, ValueEnum};

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Runtime {
    Cpu,
    Cl,
    Cuda,
}

#[derive(Clone, Copy, PartialEq, ValueEnum, Debug)]
pub enum Format {
    Fp16,
    Int8,
}

#[derive(Parser)]
#[command(
    version,
    about = "Falcon H1 Tiny inference",
    after_help = "Example: falconrs --runtime cl --device 0 --server --batch-size 8 --kv-cache-format int8"
)]
pub struct Args {
    /// Prefer OpenCL when omitted. CUDA is reserved, not implemented.
    #[arg(long, value_enum, ignore_case = true)]
    runtime: Option<Runtime>,
    #[arg(long, hide = true, conflicts_with = "runtime")]
    cpu: bool,
    /// Zero-based index from --device-list within the runtime.
    #[arg(long)]
    device: Option<usize>,
    /// List devices and exit without loading weights.
    #[arg(long)]
    pub device_list: bool,
    /// Token budget per stream, including the prompt.
    #[arg(long, default_value_t=CONTEXT as u32, value_parser=clap::value_parser!(u32).range(1..=8192))]
    pub context_length: u32,
    /// Cache storage (default: FP16 on CL, reference FP32 on CPU).
    #[arg(long, value_enum, ignore_case = true)]
    pub kv_cache_format: Option<Format>,
    /// Serve HTTP instead of generating one response.
    #[arg(long)]
    pub server: bool,
    #[arg(long, default_value="127.0.0.1", value_parser=["127.0.0.1","0.0.0.0"])]
    pub server_ip: String,
    #[arg(long, value_parser=clap::value_parser!(u16).range(1..), help="HTTP port [default: 8080]")]
    server_port: Option<u16>,
    /// Maximum simultaneous server streams.
    #[arg(long, default_value_t=BATCH as u8, value_parser=clap::value_parser!(u8).range(1..=64))]
    pub batch_size: u8,
    pub prompt: Vec<String>,
}

impl Args {
    pub fn select(&self) -> Result<Option<opencl::Target>, String> {
        use Runtime::*;
        let runtime = if self.cpu { Some(Cpu) } else { self.runtime };
        if runtime == Some(Cuda) {
            return Err("CUDA is not implemented yet".into());
        }
        let devices = if runtime == Some(Cpu) {
            vec![]
        } else {
            opencl::devices()
        };
        if self.device_list {
            if runtime != Some(Cl) {
                println!("cpu 0: Rust CPU");
            }
            if devices.is_empty() && runtime != Some(Cpu) {
                println!("cl: no devices found");
            }
            for (i, (p, d)) in devices.iter().enumerate() {
                println!(
                    "cl {i}: {} ({})",
                    d.name().unwrap_or_default(),
                    p.name().unwrap_or_default()
                );
            }
            return Ok(None);
        }
        let index = self.device.unwrap_or(0);
        if runtime == Some(Cpu)
            || (runtime.is_none() && devices.is_empty() && self.device.is_none())
        {
            if index != 0 {
                return Err("Only CPU device 0 is available".into());
            }
            return Ok(None);
        }
        devices
            .get(index)
            .copied()
            .map(Some)
            .ok_or_else(|| format!("No OpenCL device {index}; try --device-list"))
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
    fn invalid_options() {
        for (flag, value) in [
            ("--batch-size", "0"),
            ("--batch-size", "65"),
            ("--context-length", "0"),
            ("--context-length", "8193"),
            ("--server-port", "65536"),
            ("--server-ip", "localhost"),
            ("--kv-cache-format", "int4"),
        ] {
            assert!(Args::try_parse_from(["falconrs", flag, value]).is_err());
        }
        assert!(
            Args::try_parse_from(["falconrs", "--runtime", "cuda"])
                .unwrap()
                .select()
                .is_err()
        );
        assert!(
            Args::try_parse_from(["falconrs", "--cpu", "--device", "1"])
                .unwrap()
                .select()
                .is_err()
        );
    }
}
