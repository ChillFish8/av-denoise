use std::fmt;
use std::str::FromStr;

/// Which physical device inside a backend runs the compute.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    /// Backend-chosen default device.
    #[default]
    Default,
    /// Discrete GPU at ordinal `index`.
    Discrete { index: usize },
    /// Integrated GPU at ordinal `index`.
    Integrated { index: usize },
    /// Virtual GPU at ordinal `index`.
    Virtual { index: usize },
    /// Software CPU device.
    Cpu,
}

impl FromStr for Device {
    type Err = String;

    /// Parses a device selector such as `default`, `discrete:1`, `integrated:0`, `virtual:0`, or `cpu`.
    fn from_str(selector: &str) -> Result<Self, Self::Err> {
        let (kind, suffix) = match selector.split_once(':') {
            Some((kind, index_text)) => (kind, Some(index_text)),
            None => (selector, None),
        };

        if matches!(kind, "default" | "cpu") && suffix.is_some() {
            let message = format!(
                "device kind '{kind}' takes no index, got '{selector}'. Only discrete, integrated, \
                 and virtual take an index"
            );
            return Err(message);
        }

        let index_text = suffix.unwrap_or("0");
        let parse_index = || -> Result<usize, String> {
            index_text
                .parse()
                .map_err(|_| format!("invalid device index '{index_text}' in '{selector}'"))
        };

        match kind {
            "default" => Ok(Device::Default),
            "cpu" => Ok(Device::Cpu),
            "discrete" => {
                let index = parse_index()?;
                Ok(Device::Discrete { index })
            },
            "integrated" => {
                let index = parse_index()?;
                Ok(Device::Integrated { index })
            },
            "virtual" => {
                let index = parse_index()?;
                Ok(Device::Virtual { index })
            },
            other => {
                let message = format!(
                    "unknown device kind '{other}', expected default, discrete[:N], integrated[:N], \
                     virtual[:N], or cpu"
                );
                Err(message)
            },
        }
    }
}

impl fmt::Display for Device {
    /// Writes the selector spelling [FromStr] accepts, such as `discrete:1`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Device::Default => formatter.write_str("default"),
            Device::Discrete { index } => write!(formatter, "discrete:{index}"),
            Device::Integrated { index } => write!(formatter, "integrated:{index}"),
            Device::Virtual { index } => write!(formatter, "virtual:{index}"),
            Device::Cpu => formatter.write_str("cpu"),
        }
    }
}

/// A physical GPU discovered on a backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumeratedDevice {
    pub selector: Device,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub is_discrete: bool,
    /// The device's working memory size in bytes, or zero when unknown.
    pub device_memory_bytes: u64,
}
