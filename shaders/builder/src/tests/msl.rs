use std::path::Path;

use spirv_tools::TargetEnv;
use spirv_tools::assembler::{Assembler, AssemblerOptions};

use crate::msl::{rewrite_spec_constants, spec_ids, translate};
use crate::pack::MslUnpacker;

#[test]
fn spec_constants_become_defines() {
    let source = "\
constant uint width_tmp [[function_constant(0)]];
constant uint width = is_function_constant_defined(width_tmp) ? width_tmp : 1920u;

kernel void main0() {}
";

    let rewritten = rewrite_spec_constants(source);

    assert!(
        rewritten.contains("constant uint width = AVD_SPEC_0;"),
        "{rewritten}"
    );
    assert!(!rewritten.contains("function_constant"), "{rewritten}");
    assert!(rewritten.contains("kernel void main0() {}"), "{rewritten}");
}

#[test]
fn shared_spec_ids_reuse_one_define() {
    let source = "\
constant uint width_tmp [[function_constant(3)]];
constant uint width = is_function_constant_defined(width_tmp) ? width_tmp : 1920u;
constant int signed_width = is_function_constant_defined(width_tmp) ? as_type<int>(width_tmp) : 1920;
";

    let rewritten = rewrite_spec_constants(source);

    assert!(
        rewritten.contains("constant uint width = AVD_SPEC_3;"),
        "{rewritten}"
    );
    assert!(
        rewritten.contains("constant int signed_width = AVD_SPEC_3;"),
        "{rewritten}"
    );
    assert!(!rewritten.contains("is_function_constant_defined"), "{rewritten}");
}

#[test]
fn macro_fallback_reads_the_define() {
    let source = "\
#ifndef SPIRV_CROSS_CONSTANT_ID_2
#define SPIRV_CROSS_CONSTANT_ID_2 64u
#endif
constant uint length = SPIRV_CROSS_CONSTANT_ID_2;
";

    let rewritten = rewrite_spec_constants(source);

    assert!(
        rewritten.contains("#define SPIRV_CROSS_CONSTANT_ID_2 AVD_SPEC_2\n"),
        "{rewritten}"
    );
    assert!(!rewritten.contains("64u"), "{rewritten}");
}

#[test]
fn spec_ids_are_read_from_the_defines() {
    let source = "\
constant uint width = AVD_SPEC_4;
constant uint height = AVD_SPEC_1;
#define SPIRV_CROSS_CONSTANT_ID_4 AVD_SPEC_4
";

    let found = spec_ids(source);

    assert_eq!(found, vec![1, 4]);
}

/// A compute entry point with spec constants 0 and 2 that writes their sum.
const SPEC_PROBE: &str = r#"
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "engine::probe::spec_probe" %gid
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %width SpecId 0
OpDecorate %height SpecId 2
OpDecorate %runtime ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
OpDecorate %buffer DescriptorSet 0
OpDecorate %buffer Binding 0
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%uint3 = OpTypeVector %uint 3
%input_uint3 = OpTypePointer Input %uint3
%gid = OpVariable %input_uint3 Input
%width = OpSpecConstant %uint 1920
%height = OpSpecConstant %uint 1080
%runtime = OpTypeRuntimeArray %uint
%block = OpTypeStruct %runtime
%storage_block = OpTypePointer StorageBuffer %block
%buffer = OpVariable %storage_block StorageBuffer
%storage_uint = OpTypePointer StorageBuffer %uint
%zero = OpConstant %uint 0
%main = OpFunction %void None %function
%label = OpLabel
%id = OpLoad %uint3 %gid
%x = OpCompositeExtract %uint %id 0
%sum = OpIAdd %uint %width %height
%pointer = OpAccessChain %storage_uint %buffer %zero %x
OpStore %pointer %sum
OpReturn
OpFunctionEnd
"#;

/// The same entry point storing the buffer length, which needs a buffer of buffer sizes in MSL.
const LENGTH_PROBE: &str = r#"
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "length_probe" %gid
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %runtime ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
OpDecorate %buffer DescriptorSet 0
OpDecorate %buffer Binding 0
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%uint3 = OpTypeVector %uint 3
%input_uint3 = OpTypePointer Input %uint3
%gid = OpVariable %input_uint3 Input
%runtime = OpTypeRuntimeArray %uint
%block = OpTypeStruct %runtime
%storage_block = OpTypePointer StorageBuffer %block
%buffer = OpVariable %storage_block StorageBuffer
%storage_uint = OpTypePointer StorageBuffer %uint
%zero = OpConstant %uint 0
%main = OpFunction %void None %function
%label = OpLabel
%id = OpLoad %uint3 %gid
%x = OpCompositeExtract %uint %id 0
%length = OpArrayLength %uint %buffer 0
%pointer = OpAccessChain %storage_uint %buffer %zero %x
OpStore %pointer %length
OpReturn
OpFunctionEnd
"#;

/// A compute entry point with storage buffers at bindings 0 and 2 and a push constant block.
pub(super) const GAP_PROBE: &str = r#"
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "gap_probe" %gid %inputs %outputs %params
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %runtime ArrayStride 4
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
OpMemberDecorate %push_block 0 Offset 0
OpDecorate %push_block Block
OpDecorate %inputs DescriptorSet 0
OpDecorate %inputs Binding 0
OpDecorate %outputs DescriptorSet 0
OpDecorate %outputs Binding 2
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%uint3 = OpTypeVector %uint 3
%input_uint3 = OpTypePointer Input %uint3
%gid = OpVariable %input_uint3 Input
%runtime = OpTypeRuntimeArray %uint
%block = OpTypeStruct %runtime
%storage_block = OpTypePointer StorageBuffer %block
%inputs = OpVariable %storage_block StorageBuffer
%outputs = OpVariable %storage_block StorageBuffer
%push_block = OpTypeStruct %uint
%push_pointer = OpTypePointer PushConstant %push_block
%params = OpVariable %push_pointer PushConstant
%push_uint = OpTypePointer PushConstant %uint
%storage_uint = OpTypePointer StorageBuffer %uint
%zero = OpConstant %uint 0
%main = OpFunction %void None %function
%label = OpLabel
%id = OpLoad %uint3 %gid
%x = OpCompositeExtract %uint %id 0
%count_pointer = OpAccessChain %push_uint %params %zero
%count = OpLoad %uint %count_pointer
%input_pointer = OpAccessChain %storage_uint %inputs %zero %x
%input = OpLoad %uint %input_pointer
%sum = OpIAdd %uint %input %count
%output_pointer = OpAccessChain %storage_uint %outputs %zero %x
OpStore %output_pointer %sum
OpReturn
OpFunctionEnd
"#;

pub(super) fn assemble(source: &str) -> Vec<u32> {
    let assembler = spirv_tools::assembler::create(Some(TargetEnv::Vulkan_1_3));
    let options = AssemblerOptions::default();
    let binary = assembler.assemble(source, options).unwrap();
    binary.as_words().to_vec()
}

#[test]
fn translate_reads_spec_constants_from_defines() {
    let words = assemble(SPEC_PROBE);

    let translation = translate(&words, "engine::probe::spec_probe").unwrap();

    let source = &translation.source;
    assert!(source.contains("= AVD_SPEC_0;"), "{source}");
    assert!(source.contains("= AVD_SPEC_2;"), "{source}");
    assert!(!source.contains("function_constant"), "{source}");
    assert_eq!(spec_ids(source), vec![0, 2]);

    let kernel = format!("kernel void {}(", translation.entry);
    assert!(source.contains(&kernel), "{source}");
}

#[test]
fn translate_rejects_buffer_length_reads() {
    let words = assemble(LENGTH_PROBE);

    let result = translate(&words, "length_probe");

    let error = result.err().expect("translation should fail").to_string();
    assert!(error.contains("spvBufferSizeConstants"), "{error}");
}

#[test]
fn cast_f16_msl_uses_a_half_conversion() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let packed = manifest.join("../../av-denoise-core/shaders");
    let mut unpacker = MslUnpacker::open(&packed).unwrap();

    let source = unpacker.source("nlm_cast_f16").unwrap();

    let stores_half = source
        .lines()
        .any(|line| line.contains("] = half(") && !line.contains("=="));
    assert!(stores_half, "{source}");
    assert!(!source.contains("as_type<half>"), "{source}");
}

#[test]
fn translate_puts_push_constants_after_the_highest_binding() {
    let words = assemble(GAP_PROBE);

    let translation = translate(&words, "gap_probe").unwrap();

    let source = &translation.source;
    assert!(source.contains("[[buffer(0)]]"), "{source}");
    assert!(source.contains("[[buffer(2)]]"), "{source}");
    assert!(source.contains("[[buffer(3)]]"), "{source}");
    assert!(!source.contains("[[buffer(1)]]"), "{source}");
}
