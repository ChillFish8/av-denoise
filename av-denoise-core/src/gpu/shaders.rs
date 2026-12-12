use std::sync::OnceLock;

use zstd::bulk::Decompressor;
use zstd::dict::DecoderDictionary;

use crate::gpu::{GpuError, shader_index};

/// A packed kernel and the layout facts needed to dispatch it.
pub struct KernelEntry {
    pub(crate) name: &'static str,
    #[cfg(feature = "vulkan")]
    pub(crate) entry: &'static str,
    #[cfg(feature = "vulkan")]
    pub(crate) spirv: &'static [u8],
    #[cfg(feature = "metal")]
    pub(crate) msl_entry: &'static str,
    #[cfg(feature = "metal")]
    pub(crate) msl: &'static [u8],
    pub(crate) spec_ids: &'static [u32],
    /// The binding numbers the kernel reads, in ascending order.
    ///
    /// A binding the compiled kernel never reads is stripped, so the numbers may have gaps.
    pub(crate) bindings: &'static [u32],
    /// Bitmask of storage buffer bindings without `NonWritable` decoration.
    #[cfg_attr(
        not(feature = "vulkan"),
        expect(dead_code, reason = "used by Vulkan hazard tracking")
    )]
    pub(crate) writable_bindings: u32,
    pub(crate) push_bytes: u32,
    pub(crate) workgroup: [u32; 3],
    /// The subgroup size the pipeline requires, when the device can pin it.
    #[cfg(feature = "vulkan")]
    pub(crate) subgroup_size: Option<u32>,
    /// Whether the kernel uses 16-bit floats, so its pipeline needs a device with f16 support.
    pub(crate) needs_f16: bool,
    pub(crate) source_hash: u64,
}

impl KernelEntry {
    /// The buffers a launch passes, one per number up to the highest binding the kernel reads.
    ///
    /// A stripped binding below that number still takes a buffer the kernel never reads. A
    /// stripped binding above it takes none.
    pub(crate) const fn binding_slots(&self) -> u32 {
        match self.bindings.last() {
            Some(highest) => *highest + 1,
            None => 0,
        }
    }

    /// Whether the kernel reads every binding between 0 and `count - 1`, and no other.
    pub(crate) const fn binds_densely(&self, count: u32) -> bool {
        self.bindings.len() as u32 == count && self.binding_slots() == count
    }

    /// Whether storage buffer `binding` may be written by the kernel.
    #[cfg(feature = "vulkan")]
    pub(crate) const fn is_writable_binding(&self, binding: u32) -> bool {
        binding < 32 && (self.writable_bindings & (1_u32 << binding)) != 0
    }
}

/// Decompresses one packed kernel with its format's dictionary.
fn decompress(
    name: &'static str,
    packed: &[u8],
    dictionary: &DecoderDictionary<'static>,
) -> Result<Vec<u8>, GpuError> {
    let shader_error = |reason: String| GpuError::Shader { name, reason };

    let content_size = zstd::zstd_safe::get_frame_content_size(packed);
    let content_size = content_size.map_err(|error| {
        let reason = error.to_string();
        shader_error(reason)
    })?;
    let no_size = shader_error("the frame has no content size".to_string());
    let content_size = content_size.ok_or(no_size)?;

    let capacity = usize::try_from(content_size);
    let capacity = capacity.map_err(|error| {
        let reason = error.to_string();
        shader_error(reason)
    })?;

    let decompressor = Decompressor::with_prepared_dictionary(dictionary);
    let mut decompressor = decompressor.map_err(|error| {
        let reason = error.to_string();
        shader_error(reason)
    })?;
    decompressor
        .decompress(packed, capacity)
        .map_err(|error| shader_error(error.to_string()))
}

/// Decompresses a kernel into the words of its SPIR-V module.
#[cfg(feature = "vulkan")]
pub(crate) fn spirv_words(entry: &KernelEntry) -> Result<Vec<u32>, GpuError> {
    static DICTIONARY: OnceLock<DecoderDictionary<'static>> = OnceLock::new();

    let dictionary = DICTIONARY.get_or_init(|| DecoderDictionary::copy(shader_index::SPIRV_DICTIONARY));
    let bytes = decompress(entry.name, entry.spirv, dictionary)?;

    words_from_bytes(entry.name, &bytes)
}

/// Reinterprets SPIR-V bytes as words, rejecting a length that is not a whole number of words.
#[cfg(feature = "vulkan")]
pub(crate) fn words_from_bytes(name: &'static str, bytes: &[u8]) -> Result<Vec<u32>, GpuError> {
    if !bytes.len().is_multiple_of(4) {
        let reason = format!("the module is {} bytes, not a whole number of words", bytes.len());
        return Err(GpuError::Shader { name, reason });
    }

    Ok(bytemuck::pod_collect_to_vec(bytes))
}

/// Decompresses a kernel into MSL source with its specialisation values defined.
///
/// One `#define AVD_SPEC_<id> <value>u` line is added per spec id, in order.
#[cfg(feature = "metal")]
pub(crate) fn msl_source(entry: &KernelEntry, spec: &[u32]) -> Result<String, GpuError> {
    static DICTIONARY: OnceLock<DecoderDictionary<'static>> = OnceLock::new();

    let dictionary = DICTIONARY.get_or_init(|| DecoderDictionary::copy(shader_index::MSL_DICTIONARY));
    let bytes = decompress(entry.name, entry.msl, dictionary)?;
    let source = String::from_utf8(bytes).map_err(|error| GpuError::Shader {
        name: entry.name,
        reason: error.to_string(),
    })?;

    prefix_spec_defines(entry.name, &source, entry.spec_ids, spec)
}

/// Prepends one `#define AVD_SPEC_<id> <value>u` line per spec id to `source`.
#[cfg_attr(
    not(any(test, feature = "metal")),
    expect(dead_code, reason = "used by Metal shader compilation and tests")
)]
pub(crate) fn prefix_spec_defines(
    name: &'static str,
    source: &str,
    spec_ids: &[u32],
    values: &[u32],
) -> Result<String, GpuError> {
    if spec_ids.len() != values.len() {
        return Err(GpuError::SpecMismatch {
            name,
            expected: spec_ids.len(),
            got: values.len(),
        });
    }

    let mut prefixed = String::new();
    for (id, value) in spec_ids.iter().zip(values) {
        let define = format!("#define AVD_SPEC_{id} {value}u\n");
        prefixed.push_str(&define);
    }
    prefixed.push_str(source);

    Ok(prefixed)
}
