use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use zstd::bulk::Decompressor;
use zstd::dict::DecoderDictionary;

use crate::GpuError;

/// A packed or raw kernel and the layout facts needed to dispatch it.
pub struct KernelEntry {
    pub name: &'static str,
    #[cfg(feature = "vulkan")]
    pub entry: &'static str,
    #[cfg(feature = "vulkan")]
    pub spirv: &'static [u8],
    /// Optional zstd dictionary for decompressing `spirv`.
    ///
    /// - `None`: `spirv` holds raw uncompressed SPIR-V bytes.
    /// - `Some(&[])`: `spirv` is zstd-compressed without a dictionary.
    /// - `Some(dict)` (non-empty): `spirv` is zstd-compressed with `dict`.
    #[cfg(feature = "vulkan")]
    pub spirv_dict: Option<&'static [u8]>,
    #[cfg(feature = "metal")]
    pub msl_entry: &'static str,
    #[cfg(feature = "metal")]
    pub msl: &'static [u8],
    /// Optional zstd dictionary for decompressing `msl`.
    ///
    /// - `None`: `msl` holds raw uncompressed UTF-8 MSL source bytes.
    /// - `Some(&[])`: `msl` is zstd-compressed without a dictionary.
    /// - `Some(dict)` (non-empty): `msl` is zstd-compressed with `dict`.
    #[cfg(feature = "metal")]
    pub msl_dict: Option<&'static [u8]>,
    pub spec_ids: &'static [u32],
    /// The binding numbers the kernel reads, in ascending order.
    ///
    /// A binding the compiled kernel never reads is stripped, so the numbers may have gaps.
    pub bindings: &'static [u32],
    /// Bitmask of storage buffer bindings without `NonWritable` decoration.
    pub writable_bindings: u32,
    pub push_bytes: u32,
    pub workgroup: [u32; 3],
    /// The subgroup size the pipeline requires, when the device can pin it.
    #[cfg(feature = "vulkan")]
    pub subgroup_size: Option<u32>,
    /// Whether the kernel uses 16-bit floats, so its pipeline needs a device with f16 support.
    pub needs_f16: bool,
    pub source_hash: u64,
}

impl KernelEntry {
    /// The buffers a launch passes, one per number up to the highest binding the kernel reads.
    ///
    /// A stripped binding below that number still takes a buffer the kernel never reads. A
    /// stripped binding above it takes none.
    pub const fn binding_slots(&self) -> u32 {
        match self.bindings.last() {
            Some(highest) => *highest + 1,
            None => 0,
        }
    }

    /// Whether the kernel reads every binding between 0 and `count - 1`, and no other.
    pub const fn binds_densely(&self, count: u32) -> bool {
        self.bindings.len() as u32 == count && self.binding_slots() == count
    }

    /// Whether storage buffer `binding` may be written by the kernel.
    #[cfg(feature = "vulkan")]
    pub const fn is_writable_binding(&self, binding: u32) -> bool {
        binding < 32 && (self.writable_bindings & (1_u32 << binding)) != 0
    }
}

/// Returns a cached prepared zstd decoder dictionary for `dict`.
fn prepared_dictionary(dict: &'static [u8]) -> Arc<DecoderDictionary<'static>> {
    type CacheEntry = ((usize, usize), Arc<DecoderDictionary<'static>>);
    static CACHE: OnceLock<Mutex<Vec<CacheEntry>>> = OnceLock::new();

    let key = (dict.as_ptr() as usize, dict.len());
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut entries = cache.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, prepared)) = entries.iter().find(|(cached_key, _)| *cached_key == key) {
        return Arc::clone(prepared);
    }

    let prepared = Arc::new(DecoderDictionary::copy(dict));
    entries.push((key, Arc::clone(&prepared)));
    prepared
}

/// Decompresses one packed kernel, optionally using a prepared zstd dictionary.
fn decompress(
    name: &'static str,
    packed: &[u8],
    dictionary: Option<&DecoderDictionary<'static>>,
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

    let decompressor = match dictionary {
        Some(dictionary) => Decompressor::with_prepared_dictionary(dictionary),
        None => Decompressor::new(),
    };
    let mut decompressor = decompressor.map_err(|error| {
        let reason = error.to_string();
        shader_error(reason)
    })?;
    decompressor
        .decompress(packed, capacity)
        .map_err(|error| shader_error(error.to_string()))
}

/// Decompresses (when `spirv_dict` is `Some`) or decodes a kernel into SPIR-V words.
#[cfg(feature = "vulkan")]
pub fn spirv_words(entry: &KernelEntry) -> Result<Vec<u32>, GpuError> {
    match entry.spirv_dict {
        Some([]) => {
            let bytes = decompress(entry.name, entry.spirv, None)?;
            words_from_bytes(entry.name, &bytes)
        },
        Some(dict) => {
            let dictionary = prepared_dictionary(dict);
            let bytes = decompress(entry.name, entry.spirv, Some(&dictionary))?;
            words_from_bytes(entry.name, &bytes)
        },
        None => words_from_bytes(entry.name, entry.spirv),
    }
}

/// Reinterprets SPIR-V bytes as words, rejecting a length that is not a whole number of words.
#[cfg(feature = "vulkan")]
pub fn words_from_bytes(name: &'static str, bytes: &[u8]) -> Result<Vec<u32>, GpuError> {
    if !bytes.len().is_multiple_of(4) {
        let reason = format!("the module is {} bytes, not a whole number of words", bytes.len());
        return Err(GpuError::Shader { name, reason });
    }

    Ok(bytemuck::pod_collect_to_vec(bytes))
}

/// Decompresses (when `msl_dict` is `Some`) or decodes a kernel into MSL source with its
/// specialisation values defined.
///
/// One `#define AVD_SPEC_<id> <value>u` line is added per spec id, in order.
#[cfg(feature = "metal")]
pub fn msl_source(entry: &KernelEntry, spec: &[u32]) -> Result<String, GpuError> {
    let owned: String;
    let source = match entry.msl_dict {
        Some([]) => {
            let bytes = decompress(entry.name, entry.msl, None)?;
            owned = String::from_utf8(bytes).map_err(|error| GpuError::Shader {
                name: entry.name,
                reason: error.to_string(),
            })?;
            owned.as_str()
        },
        Some(dict) => {
            let dictionary = prepared_dictionary(dict);
            let bytes = decompress(entry.name, entry.msl, Some(&dictionary))?;
            owned = String::from_utf8(bytes).map_err(|error| GpuError::Shader {
                name: entry.name,
                reason: error.to_string(),
            })?;
            owned.as_str()
        },
        None => std::str::from_utf8(entry.msl).map_err(|error| GpuError::Shader {
            name: entry.name,
            reason: error.to_string(),
        })?,
    };

    prefix_spec_defines(entry.name, source, entry.spec_ids, spec)
}

/// Prepends one `#define AVD_SPEC_<id> <value>u` line per spec id to `source`.
pub fn prefix_spec_defines(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "vulkan")]
    #[test]
    fn spirv_words_decodes_raw_uncompressed_bytes() {
        let expected: [u32; 4] = [0x0723_0203, 0x0001_0500, 0x0000_0000, 0x0000_0010];
        let raw: &'static [u8] = Box::leak(bytemuck::cast_slice(&expected).to_vec().into_boxed_slice());

        let entry = KernelEntry {
            name: "raw_spirv_test",
            entry: "main",
            spirv: raw,
            spirv_dict: None,
            #[cfg(feature = "metal")]
            msl_entry: "",
            #[cfg(feature = "metal")]
            msl: &[],
            #[cfg(feature = "metal")]
            msl_dict: None,
            spec_ids: &[],
            bindings: &[],
            writable_bindings: 0,
            push_bytes: 0,
            workgroup: [1, 1, 1],
            subgroup_size: None,
            needs_f16: false,
            source_hash: 0,
        };

        let decoded = spirv_words(&entry).unwrap();
        assert_eq!(decoded, expected);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn spirv_words_decompresses_with_dictionary() {
        let expected: [u32; 8] = [
            0x0723_0203,
            0x0001_0500,
            0x0000_0000,
            0x0000_0010,
            0x0002_0011,
            0x0000_0001,
            0x0003_000e,
            0x0000_0000,
        ];
        let raw_bytes: &[u8] = bytemuck::cast_slice(&expected);
        let dict_bytes: &'static [u8] = Box::leak(raw_bytes.to_vec().into_boxed_slice());
        let mut compressor = zstd::bulk::Compressor::with_dictionary(3, dict_bytes).unwrap();
        let compressed = compressor.compress(raw_bytes).unwrap();
        let packed: &'static [u8] = Box::leak(compressed.into_boxed_slice());

        let entry = KernelEntry {
            name: "dict_spirv_test",
            entry: "main",
            spirv: packed,
            spirv_dict: Some(dict_bytes),
            #[cfg(feature = "metal")]
            msl_entry: "",
            #[cfg(feature = "metal")]
            msl: &[],
            #[cfg(feature = "metal")]
            msl_dict: None,
            spec_ids: &[],
            bindings: &[],
            writable_bindings: 0,
            push_bytes: 0,
            workgroup: [1, 1, 1],
            subgroup_size: None,
            needs_f16: false,
            source_hash: 0,
        };

        let first = spirv_words(&entry).unwrap();
        let second = spirv_words(&entry).unwrap();
        assert_eq!(first, expected);
        assert_eq!(second, expected);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn msl_source_decodes_raw_and_dictionary_compressed() {
        let raw = b"#include <metal_stdlib>\nkernel void noop() {}\n";
        let raw_entry = KernelEntry {
            name: "raw_msl_test",
            #[cfg(feature = "vulkan")]
            entry: "",
            #[cfg(feature = "vulkan")]
            spirv: &[],
            #[cfg(feature = "vulkan")]
            spirv_dict: None,
            msl_entry: "noop",
            msl: raw,
            msl_dict: None,
            spec_ids: &[1],
            bindings: &[],
            writable_bindings: 0,
            push_bytes: 0,
            workgroup: [1, 1, 1],
            #[cfg(feature = "vulkan")]
            subgroup_size: None,
            needs_f16: false,
            source_hash: 0,
        };

        let decoded_raw = msl_source(&raw_entry, &[42]).unwrap();
        assert!(decoded_raw.starts_with("#define AVD_SPEC_1 42u\n"));
        assert!(decoded_raw.ends_with("kernel void noop() {}\n"));

        let dict_bytes: &'static [u8] = Box::leak(raw.to_vec().into_boxed_slice());
        let mut compressor = zstd::bulk::Compressor::with_dictionary(3, dict_bytes).unwrap();
        let compressed = compressor.compress(raw).unwrap();
        let packed: &'static [u8] = Box::leak(compressed.into_boxed_slice());

        let dict_entry = KernelEntry {
            name: "dict_msl_test",
            #[cfg(feature = "vulkan")]
            entry: "",
            #[cfg(feature = "vulkan")]
            spirv: &[],
            #[cfg(feature = "vulkan")]
            spirv_dict: None,
            msl_entry: "noop",
            msl: packed,
            msl_dict: Some(dict_bytes),
            spec_ids: &[1],
            bindings: &[],
            writable_bindings: 0,
            push_bytes: 0,
            workgroup: [1, 1, 1],
            #[cfg(feature = "vulkan")]
            subgroup_size: None,
            needs_f16: false,
            source_hash: 0,
        };

        let decoded_dict = msl_source(&dict_entry, &[42]).unwrap();
        assert_eq!(decoded_dict, decoded_raw);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn spirv_words_decompresses_dictionaryless_zstd() {
        let expected: [u32; 8] = [
            0x0723_0203,
            0x0001_0500,
            0x0000_0000,
            0x0000_0010,
            0x0002_0011,
            0x0000_0001,
            0x0003_000e,
            0x0000_0000,
        ];
        let raw_bytes: &[u8] = bytemuck::cast_slice(&expected);
        let mut compressor = zstd::bulk::Compressor::new(3).expect("create compressor");
        let compressed = compressor.compress(raw_bytes).expect("compress spirv");
        let packed: &'static [u8] = Box::leak(compressed.into_boxed_slice());

        let entry = KernelEntry {
            name: "dictless_spirv_test",
            entry: "main",
            spirv: packed,
            spirv_dict: Some(&[]),
            #[cfg(feature = "metal")]
            msl_entry: "",
            #[cfg(feature = "metal")]
            msl: &[],
            #[cfg(feature = "metal")]
            msl_dict: None,
            spec_ids: &[],
            bindings: &[],
            writable_bindings: 0,
            push_bytes: 0,
            workgroup: [1, 1, 1],
            subgroup_size: None,
            needs_f16: false,
            source_hash: 0,
        };

        let decoded = spirv_words(&entry).expect("decompress dictionary-less spirv");
        assert_eq!(decoded, expected);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn spirv_words_rejects_dictionary_compressed_frame_without_dict() {
        let raw: Vec<u32> = (0_u32..32).map(|i| i.wrapping_mul(0x9e37_79b9)).collect();
        let raw_bytes: &[u8] = bytemuck::cast_slice(&raw);
        let dict_bytes: &'static [u8] = Box::leak(raw_bytes.to_vec().into_boxed_slice());
        let mut compressor =
            zstd::bulk::Compressor::with_dictionary(3, dict_bytes).expect("create dict compressor");
        let compressed = compressor.compress(raw_bytes).expect("compress with dict");
        let packed: &'static [u8] = Box::leak(compressed.into_boxed_slice());

        let entry = KernelEntry {
            name: "missing_dict_test",
            entry: "main",
            spirv: packed,
            spirv_dict: Some(&[]),
            #[cfg(feature = "metal")]
            msl_entry: "",
            #[cfg(feature = "metal")]
            msl: &[],
            #[cfg(feature = "metal")]
            msl_dict: None,
            spec_ids: &[],
            bindings: &[],
            writable_bindings: 0,
            push_bytes: 0,
            workgroup: [1, 1, 1],
            subgroup_size: None,
            needs_f16: false,
            source_hash: 0,
        };

        let error = spirv_words(&entry).expect_err("dict-compressed frame must fail without dict");
        assert!(matches!(
            error,
            GpuError::Shader {
                name: "missing_dict_test",
                ..
            }
        ));
    }

    #[cfg(feature = "metal")]
    #[test]
    fn msl_source_decompresses_dictionaryless_zstd() {
        let raw = b"#include <metal_stdlib>\nkernel void noop() {}\n";
        let mut compressor = zstd::bulk::Compressor::new(3).expect("create compressor");
        let compressed = compressor.compress(raw).expect("compress msl");
        let packed: &'static [u8] = Box::leak(compressed.into_boxed_slice());

        let entry = KernelEntry {
            name: "dictless_msl_test",
            #[cfg(feature = "vulkan")]
            entry: "",
            #[cfg(feature = "vulkan")]
            spirv: &[],
            #[cfg(feature = "vulkan")]
            spirv_dict: None,
            msl_entry: "noop",
            msl: packed,
            msl_dict: Some(&[]),
            spec_ids: &[1],
            bindings: &[],
            writable_bindings: 0,
            push_bytes: 0,
            workgroup: [1, 1, 1],
            #[cfg(feature = "vulkan")]
            subgroup_size: None,
            needs_f16: false,
            source_hash: 0,
        };

        let decoded = msl_source(&entry, &[42]).expect("decompress dictionary-less msl");
        assert_eq!(
            decoded,
            "#define AVD_SPEC_1 42u\n#include <metal_stdlib>\nkernel void noop() {}\n"
        );
    }
}
