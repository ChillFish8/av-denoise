#[cfg(feature = "metal")]
use crate::gpu::msl_source;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index;
use crate::gpu::{GpuError, prefix_spec_defines};
#[cfg(feature = "vulkan")]
use crate::gpu::{spirv_words, words_from_bytes};

#[cfg(feature = "vulkan")]
const SPIRV_MAGIC: u32 = 0x0723_0203;

#[cfg(feature = "vulkan")]
#[test]
fn every_entry_decompresses_to_spirv() {
    for entry in shader_index::ALL {
        let words = spirv_words(entry).unwrap();

        assert_eq!(words[0], SPIRV_MAGIC, "{}", entry.name);
    }
}

#[cfg(feature = "metal")]
#[test]
fn every_entry_decompresses_to_msl() {
    for entry in shader_index::ALL {
        let spec = vec![1_u32; entry.spec_ids.len()];
        let source = msl_source(entry, &spec).expect("decompress MSL entry");

        assert!(source.contains(entry.msl_entry), "{}", entry.name);
    }
}

#[test]
fn spec_defines_come_before_the_source() {
    let source = prefix_spec_defines("copy_words", "void main() {}", &[0, 2], &[7, 9]).unwrap();

    assert_eq!(
        source,
        "#define AVD_SPEC_0 7u\n#define AVD_SPEC_2 9u\nvoid main() {}"
    );
}

#[test]
fn spec_defines_reject_wrong_spec_count() {
    let error = prefix_spec_defines("copy_words", "", &[0, 2], &[7]).unwrap_err();

    assert!(matches!(
        error,
        GpuError::SpecMismatch {
            expected: 2,
            got: 1,
            ..
        }
    ));
}

#[cfg(feature = "vulkan")]
#[test]
fn words_from_bytes_rejects_partial_words() {
    let error = words_from_bytes("copy_words", &[1, 2, 3, 4, 5]).unwrap_err();

    assert!(matches!(error, GpuError::Shader { .. }));
}
