use super::kernels::{dispatch_copy_words, hashed_words};
#[cfg(feature = "vulkan")]
use crate::gpu::shader_index;
use crate::gpu::{GpuClient, GpuError, OpenOptions};
use crate::nlmeans::cast::cast_slot_f16;
use crate::testing::test_gpu_client_with;

/// The SPIR-V words before the first instruction.
#[cfg(feature = "vulkan")]
const SPIRV_HEADER_WORDS: usize = 5;

#[cfg(feature = "vulkan")]
const OP_CAPABILITY: u32 = 17;

#[cfg(feature = "vulkan")]
const FLOAT16_CAPABILITY: u32 = 9;

/// The entries whose modules use 16-bit floats.
#[cfg(feature = "vulkan")]
const F16_ENTRIES: [&str; 49] = [
    "collab_fma_f16_probe",
    "collab_fused_g16_c1_f16_r16",
    "collab_fused_g16_c1_f16_r9",
    "collab_fused_g16_c2_f16",
    "collab_fused_g4_c1_f16_r16",
    "collab_fused_g4_c1_f16_r9",
    "collab_fused_g4_c2_f16",
    "collab_fused_g8_c1_f16_r16",
    "collab_fused_g8_c1_f16_r9",
    "collab_fused_g8_c2_f16",
    "collab_fused_tiled_g16_c1_f16_r16",
    "collab_fused_tiled_g16_c1_f16_r9",
    "collab_fused_tiled_g16_c2_f16_r16",
    "collab_fused_tiled_g16_c2_f16_r9",
    "collab_fused_tiled_g4_c1_f16_r16",
    "collab_fused_tiled_g4_c1_f16_r9",
    "collab_fused_tiled_g4_c2_f16_r16",
    "collab_fused_tiled_g4_c2_f16_r9",
    "collab_fused_tiled_g8_c1_f16_r16",
    "collab_fused_tiled_g8_c1_f16_r9",
    "collab_fused_tiled_g8_c2_f16_r16",
    "collab_fused_tiled_g8_c2_f16_r9",
    "collab_search_box_c1_f16",
    "collab_search_box_c2_f16",
    "collab_search_box_tiled_c1_f16_r9",
    "collab_search_box_tiled_c2_f16_r9",
    "collab_search_box_wide_c1_f16_r9",
    "collab_search_box_wide_c2_f16_r9",
    "collab_search_c1_f16_r16",
    "collab_search_c1_f16_r9",
    "collab_search_c2_f16",
    "collab_search_strip_c1_f16",
    "collab_search_strip_c2_f16",
    "collab_search_tiled_c1_f16_r16",
    "collab_search_tiled_c1_f16_r9",
    "collab_search_tiled_c2_f16_r16",
    "collab_search_tiled_c2_f16_r9",
    "helper_probe",
    "nlm_cast_f16",
    "pass_level_search_coarse_step_w32_h2_g10_256",
    "pass_level_search_coarse_step_w32_h2_g5_128",
    "pass_level_search_coarse_step_w32_h2_g5_256",
    "pass_level_search_coarse_w32_h2_g10_256",
    "pass_level_search_coarse_w32_h2_g5_128",
    "pass_level_search_coarse_w32_h2_g5_256",
    "pass_level_search_level1_f16",
    "pass_level_search_level1_seeded_f16",
    "pass_level_search_level1_w32_f16_256",
    "pass_level_search_level1_w32_f16_256_seeded",
];

/// Values in each buffer of the cast the missing-feature test tries.
const CAST_VALUES: u32 = 1024;

fn client_without_f16() -> GpuClient {
    let options = OpenOptions {
        disable_f16: true,
        ..OpenOptions::default()
    };
    test_gpu_client_with(options)
}

/// Whether the SPIR-V module `words` declares the Float16 capability.
#[cfg(feature = "vulkan")]
fn declares_float16(words: &[u32]) -> bool {
    let mut at = SPIRV_HEADER_WORDS;
    while at < words.len() {
        let instruction = words[at];
        let word_count = (instruction >> 16) as usize;
        let opcode = instruction & 0xffff;
        let operand = words.get(at + 1).copied();
        if opcode == OP_CAPABILITY && operand == Some(FLOAT16_CAPABILITY) {
            return true;
        }

        at += word_count.max(1);
    }

    false
}

#[cfg(feature = "vulkan")]
#[test]
fn only_f16_modules_declare_float16() {
    for entry in shader_index::ALL {
        let words = crate::gpu::spirv_words(entry).unwrap();
        let declares = declares_float16(&words);
        let listed = F16_ENTRIES.contains(&entry.name);

        assert_eq!(declares, listed, "{} Float16 capability", entry.name);
        assert_eq!(entry.needs_f16, listed, "{} needs_f16", entry.name);
    }
}

#[test]
fn device_opens_without_f16() {
    let client = client_without_f16();
    let words = hashed_words(4096);
    let source = client.upload(&words).unwrap();
    let target = client.alloc(source.bytes()).unwrap();

    dispatch_copy_words(&client, &source, &target, 4).unwrap();

    let copied = client.read::<u32>(&target).unwrap();
    assert!(!client.properties().supports_f16);
    assert_eq!(copied, words);
}

#[test]
fn f16_entry_without_f16_is_missing_feature() {
    let client = client_without_f16();
    let values = vec![0.5_f32; CAST_VALUES as usize];
    let source = client.upload(&values).unwrap();
    let target_bytes = u64::from(CAST_VALUES) * size_of::<half::f16>() as u64;
    let target = client.alloc(target_bytes).unwrap();
    let builds_before = client.pipeline_builds();

    let result = cast_slot_f16(&client, &source, &target, 0, CAST_VALUES);

    let error = result.expect_err("the device has no f16");
    assert!(
        matches!(error, GpuError::MissingFeature { feature: "f16", .. }),
        "{error:?}"
    );
    assert_eq!(client.pipeline_builds(), builds_before);
}
