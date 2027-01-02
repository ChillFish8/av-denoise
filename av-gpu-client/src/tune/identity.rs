#[cfg(all(feature = "metal", test))]
use crate::tune::DeviceIdentity;

/// The file macOS keeps its own version in.
#[cfg(feature = "metal")]
const SYSTEM_VERSION_PLIST: &str = "/System/Library/CoreServices/SystemVersion.plist";

/// The macOS `ProductVersion` read from `SystemVersion.plist`, when available.
#[cfg(feature = "metal")]
pub(crate) fn macos_product_version() -> Option<String> {
    let plist = std::fs::read_to_string(SYSTEM_VERSION_PLIST).ok()?;
    product_version(&plist)
}

/// The identity of a Metal GPU from its name and the macOS version.
///
/// The Metal shader compiler ships with macOS, so the OS version takes the driver's place.
#[cfg(all(feature = "metal", test))]
pub(crate) fn metal_identity(name: &str, os_version: &str) -> DeviceIdentity {
    DeviceIdentity {
        backend: "metal".to_string(),
        adapter: name.to_string(),
        vendor_id: 0,
        device_id: 0,
        driver: os_version.to_string(),
        os: std::env::consts::OS.to_string(),
        subgroup_size: 32,
        compute_capability: None,
    }
}

/// The `ProductVersion` string in the text of a `SystemVersion.plist`, such as `15.1`.
#[cfg(feature = "metal")]
pub(crate) fn product_version(plist: &str) -> Option<String> {
    let (_, after_key) = plist.split_once("<key>ProductVersion</key>")?;
    let (_, after_open) = after_key.split_once("<string>")?;
    let (version, _) = after_open.split_once("</string>")?;
    Some(version.trim().to_string())
}
