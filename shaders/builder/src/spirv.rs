use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, bail};
use spirv_builder::{Capability, SpirvBuilder, SpirvMetadata};
use spirv_cross2::reflect::{AllResources, DecorationValue, ExecutionModeArguments};
use spirv_cross2::spirv::{Decoration, ExecutionMode};
use spirv_cross2::targets::None as Reflection;
use spirv_cross2::{Compiler, Module};

/// Capabilities every shader module may use.
const CAPABILITIES: &[Capability] = &[
    Capability::GroupNonUniform,
    Capability::GroupNonUniformShuffle,
    Capability::GroupNonUniformShuffleRelative,
    Capability::GroupNonUniformVote,
    Capability::GroupNonUniformBallot,
    Capability::GroupNonUniformArithmetic,
    Capability::VulkanMemoryModelDeviceScope,
    Capability::Float16,
    Capability::StorageBuffer16BitAccess,
];

/// The dispatch layout of one entry point.
#[derive(Debug, Clone)]
pub struct Layout {
    /// Spec constant ids in ascending order.
    pub spec_ids: Vec<u32>,
    /// The binding numbers of the storage buffers in set 0, in ascending order.
    ///
    /// A binding the compiled entry never reads is stripped, so the numbers may have gaps.
    pub bindings: Vec<u32>,
    pub push_bytes: u32,
    pub workgroup: [u32; 3],
    /// FNV-1a hash of the uncompressed SPIR-V.
    pub source_hash: u64,
}

/// One compiled entry point and its SPIR-V words.
pub struct CompiledEntry {
    /// The function name, used for file and const names.
    pub name: String,
    /// The SPIR-V entry point name, which is the function's full module path.
    pub entry: String,
    pub layout: Layout,
    pub words: Vec<u32>,
}

/// Compiles the shader crate into one SPIR-V module per entry point.
pub fn build(shader_crate: &Path) -> anyhow::Result<Vec<CompiledEntry>> {
    let mut builder = SpirvBuilder::new(shader_crate, "spirv-unknown-vulkan1.3")
        .release(true)
        .multimodule(true)
        .spirv_metadata(SpirvMetadata::None);
    for capability in CAPABILITIES {
        builder = builder.capability(*capability);
    }

    let result = builder
        .build()
        .context("rust-gpu failed to build the shader crate")?;
    let modules = result.module.unwrap_multi();

    let entry_names: Vec<&str> = modules.keys().map(String::as_str).collect();
    let names = short_names(&entry_names)?;

    let mut entries = Vec::with_capacity(modules.len());
    for ((entry, path), name) in modules.iter().zip(names) {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let words = words_from_bytes(&bytes)?;
        let layout = reflect(&words).with_context(|| format!("reflecting {entry}"))?;

        entries.push(CompiledEntry {
            name,
            entry: entry.clone(),
            layout,
            words,
        });
    }

    Ok(entries)
}

/// Gives each entry point the last segment of its module path.
///
/// Two entry points with the same function name in different modules are an error.
pub fn short_names(entries: &[&str]) -> anyhow::Result<Vec<String>> {
    let mut seen: BTreeMap<&str, &str> = BTreeMap::new();
    let mut names = Vec::with_capacity(entries.len());

    for entry in entries {
        let name = entry.rsplit("::").next().unwrap_or(entry);
        if let Some(previous) = seen.insert(name, entry) {
            bail!("entry points `{previous}` and `{entry}` share the name `{name}`");
        }
        names.push(name.to_string());
    }

    Ok(names)
}

/// Reads the dispatch layout of one entry point.
///
/// Only storage buffers in set 0 with distinct binding numbers and at most one push constant block
/// are accepted, which is the layout the host binds.
pub fn reflect(words: &[u32]) -> anyhow::Result<Layout> {
    let module = Module::from_words(words);
    let compiler = Compiler::<Reflection>::new(module)?;
    let resources = compiler.shader_resources()?;
    let all = resources.all_resources()?;

    reject_unbound_resources(&all)?;

    let mut buffer_bindings = Vec::new();
    for buffer in &all.storage_buffers {
        let set = compiler.decoration(buffer.id, Decoration::DescriptorSet)?;
        if set != Some(DecorationValue::Literal(0)) {
            bail!("storage buffer `{}` is not in descriptor set 0", buffer.name);
        }

        let binding = compiler.decoration(buffer.id, Decoration::Binding)?;
        let Some(DecorationValue::Literal(binding)) = binding else {
            bail!("storage buffer `{}` has no binding", buffer.name);
        };
        buffer_bindings.push(binding);
    }

    buffer_bindings.sort_unstable();
    let shared = buffer_bindings.windows(2).any(|pair| pair[0] == pair[1]);
    if shared {
        bail!("storage buffer bindings {buffer_bindings:?} share a binding number");
    }

    let push_bytes = match all.push_constant_buffers.as_slice() {
        [] => 0,
        [block] => {
            let block_type = compiler.type_description(block.base_type_id)?;
            block_type.size_hint.declared() as u32
        },
        _ => bail!("more than one push constant block"),
    };

    let workgroup = workgroup_size(&compiler)?;

    let mut spec_ids: Vec<u32> = compiler
        .specialization_constants()?
        .map(|constant| constant.constant_id)
        .collect();
    spec_ids.sort_unstable();
    spec_ids.dedup();

    let source_hash = fnv1a(words);

    Ok(Layout {
        spec_ids,
        bindings: buffer_bindings,
        push_bytes,
        workgroup,
        source_hash,
    })
}

/// Fails on any resource other than storage buffers and push constants.
fn reject_unbound_resources(all: &AllResources) -> anyhow::Result<()> {
    let other_resources = [
        ("uniform buffers", all.uniform_buffers.len()),
        ("stage inputs", all.stage_inputs.len()),
        ("stage outputs", all.stage_outputs.len()),
        ("subpass inputs", all.subpass_inputs.len()),
        ("storage images", all.storage_images.len()),
        ("sampled images", all.sampled_images.len()),
        ("atomic counters", all.atomic_counters.len()),
        ("acceleration structures", all.acceleration_structures.len()),
        ("plain uniforms", all.gl_plain_uniforms.len()),
        ("shader record buffers", all.shader_record_buffers.len()),
        ("separate images", all.separate_images.len()),
        ("separate samplers", all.separate_samplers.len()),
    ];

    for (kind, count) in other_resources {
        if count > 0 {
            bail!("entry point uses {count} {kind}, only storage buffers and push constants are bound");
        }
    }

    Ok(())
}

fn workgroup_size(compiler: &Compiler<Reflection>) -> anyhow::Result<[u32; 3]> {
    let arguments = compiler.execution_mode_arguments(ExecutionMode::LocalSize)?;
    let Some(ExecutionModeArguments::LocalSize { x, y, z }) = arguments else {
        bail!("entry point has no fixed workgroup size");
    };

    Ok([x, y, z])
}

fn words_from_bytes(bytes: &[u8]) -> anyhow::Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        bail!("SPIR-V length {} is not a whole number of words", bytes.len());
    }

    let (chunks, _) = bytes.as_chunks::<4>();
    let words = chunks.iter().map(|chunk| u32::from_le_bytes(*chunk)).collect();
    Ok(words)
}

/// Hashes SPIR-V words with 64-bit FNV-1a over their little-endian bytes.
///
/// The hash is written into the committed index, so it must not change between Rust releases.
pub fn fnv1a(words: &[u32]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = OFFSET_BASIS;
    for word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
    }

    hash
}

/// Packs SPIR-V words into their little-endian bytes.
pub fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}
