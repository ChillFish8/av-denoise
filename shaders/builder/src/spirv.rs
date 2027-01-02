use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, bail};
use spirv_builder::{Capability, SpirvBuilder, SpirvMetadata};
use spirv_cross2::handle::{Handle, VariableId};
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

/// The SPIR-V words before the first instruction.
const HEADER_WORDS: usize = 5;

const OP_EXTENSION: u32 = 10;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_FLOAT: u32 = 22;

/// The capabilities a module keeps only when it declares a 16-bit float type.
const F16_CAPABILITIES: [u32; 2] = [
    Capability::Float16 as u32,
    Capability::StorageBuffer16BitAccess as u32,
];

/// The extension a module keeps only when it declares a 16-bit float type.
const F16_EXTENSION: &[u8] = b"SPV_KHR_16bit_storage";

/// A module after [strip_unused_f16].
#[derive(Debug)]
pub struct StrippedModule {
    pub words: Vec<u32>,
    /// Whether the module declares a 16-bit float type, so its pipeline needs f16 support.
    pub needs_f16: bool,
}

/// The dispatch layout of one entry point.
#[derive(Debug, Clone)]
pub struct Layout {
    /// Spec constant ids in ascending order.
    pub spec_ids: Vec<u32>,
    /// The binding numbers of the storage buffers in set 0, in ascending order.
    ///
    /// A binding the compiled entry never reads is stripped, so the numbers may have gaps.
    pub bindings: Vec<u32>,
    /// Bitmask of storage buffer bindings without `NonWritable` decoration.
    pub writable_bindings: u32,
    pub push_bytes: u32,
    pub workgroup: [u32; 3],
    /// FNV-1a hash of the uncompressed SPIR-V.
    pub source_hash: u64,
}

/// One compiled entry point and its SPIR-V words.
pub struct CompiledEntry {
    /// The function name, used for file and const names.
    pub name: String,
    /// Dictionary group derived via [group_of].
    pub group: String,
    /// The SPIR-V entry point name, which is the function's full module path.
    pub entry: String,
    pub layout: Layout,
    pub words: Vec<u32>,
    /// Whether the module uses 16-bit floats, so its pipeline needs f16 support.
    pub needs_f16: bool,
}

/// Cargo feature slices compiled in separate `rustc_codegen_spirv` invocations.
///
/// Building every entry point in one invocation monomorphizes and links all kernels in a single
/// compiler process, which spikes host RAM. Each slice must emit a disjoint, non-empty set of
/// entry points.
pub const SHADER_SLICES: &[&str] = &[
    "core-motion",
    "core-noise",
    "core-nlmeans",
    "core-collab",
    "core-misc",
    "nlmeans-window-single",
    "nlmeans-window-pair",
    "collab-fused-f32",
    "collab-fused-f16",
];

/// Compiles the shader crate in feature batches into one SPIR-V module per entry point.
pub fn build(shader_crate: &Path) -> anyhow::Result<Vec<CompiledEntry>> {
    build_slices(shader_crate, SHADER_SLICES)
}

/// Compiles each Cargo feature slice in its own `SpirvBuilder` invocation and merges the outputs.
pub fn build_slices(shader_crate: &Path, slices: &[&str]) -> anyhow::Result<Vec<CompiledEntry>> {
    let mut batches = Vec::with_capacity(slices.len());
    for slice in slices {
        let modules = build_slice(shader_crate, slice)?;
        batches.push((*slice, modules));
    }

    let modules = merge_batches(batches)?;
    compile_entries(modules)
}

/// Compiles one Cargo feature slice of `shader_crate` and reads its emitted SPIR-V modules.
fn build_slice(shader_crate: &Path, slice: &str) -> anyhow::Result<Vec<(String, Vec<u8>)>> {
    let mut builder = SpirvBuilder::new(shader_crate, "spirv-unknown-vulkan1.3")
        .release(true)
        .multimodule(true)
        .spirv_metadata(SpirvMetadata::None)
        .shader_crate_default_features(false)
        .shader_crate_features([slice.to_string()]);
    for capability in CAPABILITIES {
        builder = builder.capability(*capability);
    }

    let result = builder
        .build()
        .with_context(|| format!("rust-gpu failed to build shader slice `{slice}`"))?;
    let modules = result.module.unwrap_multi();

    let mut outputs = Vec::with_capacity(modules.len());
    for (entry, path) in modules {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        outputs.push((entry.clone(), bytes));
    }

    Ok(outputs)
}

/// Merges per-slice entry points in deterministic entry-name order, rejecting empty or overlapping
/// slices.
pub fn merge_batches<'a, T>(
    batches: impl IntoIterator<Item = (&'a str, Vec<(String, T)>)>,
) -> anyhow::Result<BTreeMap<String, T>> {
    let mut seen_slice: BTreeMap<String, &'a str> = BTreeMap::new();
    let mut merged: BTreeMap<String, T> = BTreeMap::new();

    for (slice, items) in batches {
        if items.is_empty() {
            bail!("shader slice `{slice}` produced no entry points");
        }

        for (entry, value) in items {
            if let Some(previous) = seen_slice.insert(entry.clone(), slice) {
                bail!("entry point `{entry}` was emitted by both `{previous}` and `{slice}`");
            }
            merged.insert(entry, value);
        }
    }

    Ok(merged)
}

/// Strips unused f16 declarations and reflects the dispatch layout of every merged module.
fn compile_entries(modules: BTreeMap<String, Vec<u8>>) -> anyhow::Result<Vec<CompiledEntry>> {
    let entry_names: Vec<&str> = modules.keys().map(String::as_str).collect();
    let names = short_names(&entry_names)?;

    let mut entries = Vec::with_capacity(modules.len());
    for ((entry, bytes), name) in modules.into_iter().zip(names) {
        let group = group_of(&entry)?;
        let linked = words_from_bytes(&bytes)?;
        let stripped = strip_unused_f16(&linked).with_context(|| format!("stripping {entry}"))?;
        let layout = reflect(&stripped.words).with_context(|| format!("reflecting {entry}"))?;

        entries.push(CompiledEntry {
            name,
            group,
            entry,
            layout,
            words: stripped.words,
            needs_f16: stripped.needs_f16,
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

/// Validates that `group` is a lowercase ASCII identifier safe for directory and constant names.
pub(crate) fn validate_group_name(group: &str) -> anyhow::Result<()> {
    let bytes = group.as_bytes();
    let starts_lower = bytes.first().is_some_and(u8::is_ascii_lowercase);
    let valid_chars = bytes
        .iter()
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'_');
    if !starts_lower || !valid_chars {
        bail!("invalid shader group `{group}`: expected `[a-z][a-z0-9_]*`");
    }

    Ok(())
}

/// Derives the dictionary group from a fully qualified SPIR-V entry path.
pub fn group_of(entry: &str) -> anyhow::Result<String> {
    let Some((top, rest)) = entry.split_once("::") else {
        bail!("entry point `{entry}` has no top-level module prefix");
    };

    validate_group_name(top)?;

    let sub = rest.split_once("::");
    let group = match (top, sub) {
        ("motion", Some(("flow", _))) => "motion_flow",
        ("nlmeans", Some(("bilateral" | "separable" | "cast" | "zero", _))) => "nlmeans_prefilter",
        ("nlmeans", Some(("window", after_window))) => nlmeans_window_group(after_window),
        ("nlmeans", _) => "nlmeans_core",
        ("collab", Some(("fused", _))) => "collab_fused",
        (
            "collab",
            Some((
                "split_search" | "sliding_box_exact" | "sliding_box_wide" | "search" | "sliding"
                | "sliding_box" | "sliding_box_tiled" | "batched",
                _,
            )),
        ) => "collab_search",
        ("collab", Some(("probe", _))) => "collab_probe",
        ("collab", _) => "collab_filter",
        _ => top,
    };

    validate_group_name(group)?;

    Ok(group.to_string())
}

/// Splits `nlmeans::window::{single,pair}` entries by mode and channel count so each group stays
/// near 50 entries (~100 files).
fn nlmeans_window_group(after_window: &str) -> &'static str {
    let Some((kind, tail)) = after_window.split_once("::") else {
        return "nlmeans_window";
    };

    let leaf = tail.rsplit("::").next().unwrap_or(tail);

    match kind {
        "single" if leaf.contains("_c1_") => "nlmeans_window_single_c1",
        "single" if leaf.contains("_c2_") => "nlmeans_window_single_c2",
        "single" => "nlmeans_window_single",
        "pair" if leaf.contains("_c1_") => "nlmeans_window_pair_c1",
        "pair" if leaf.contains("_c2_") => "nlmeans_window_pair_c2",
        "pair" => "nlmeans_window_pair",
        _ => "nlmeans_window",
    }
}

/// Drops the f16 capabilities and extension from a module that declares no 16-bit float type.
///
/// Every module is built with f16 enabled, so without this pass each pipeline would need f16
/// support from the device. A module that declares a 16-bit float type keeps every word.
pub fn strip_unused_f16(words: &[u32]) -> anyhow::Result<StrippedModule> {
    let instructions = instructions(words)?;
    let needs_f16 = instructions.iter().any(|instruction| is_f16_type(instruction));
    if needs_f16 {
        return Ok(StrippedModule {
            words: words.to_vec(),
            needs_f16,
        });
    }

    let mut stripped = words[..HEADER_WORDS].to_vec();
    for instruction in instructions {
        if !declares_f16_support(instruction) {
            stripped.extend_from_slice(instruction);
        }
    }

    Ok(StrippedModule {
        words: stripped,
        needs_f16,
    })
}

/// Splits the words after a module's header into one slice per instruction.
fn instructions(words: &[u32]) -> anyhow::Result<Vec<&[u32]>> {
    if words.len() < HEADER_WORDS {
        bail!("the module is {} words, shorter than its header", words.len());
    }

    let mut instructions = Vec::new();
    let mut rest = &words[HEADER_WORDS..];
    while let Some(first) = rest.first() {
        let word_count = (first >> 16) as usize;
        if word_count == 0 {
            bail!("an instruction has a word count of zero");
        }

        if word_count > rest.len() {
            bail!("an instruction of {word_count} words runs past the end of the module");
        }

        let (instruction, next) = rest.split_at(word_count);
        instructions.push(instruction);
        rest = next;
    }

    Ok(instructions)
}

fn opcode(instruction: &[u32]) -> u32 {
    instruction[0] & 0xffff
}

/// Whether `instruction` declares a 16-bit float type.
fn is_f16_type(instruction: &[u32]) -> bool {
    let width = instruction.get(2);
    opcode(instruction) == OP_TYPE_FLOAT && width == Some(&16)
}

/// Whether `instruction` declares an f16 capability or the 16-bit storage extension.
fn declares_f16_support(instruction: &[u32]) -> bool {
    match opcode(instruction) {
        OP_CAPABILITY => {
            let capability = instruction.get(1);
            capability.is_some_and(|capability| F16_CAPABILITIES.contains(capability))
        },
        OP_EXTENSION => {
            let name = extension_name(instruction);
            name == F16_EXTENSION
        },
        _ => false,
    }
}

/// The name an `OpExtension` declares, without its nul terminator.
fn extension_name(instruction: &[u32]) -> Vec<u8> {
    let mut bytes = words_to_bytes(&instruction[1..]);
    let end = bytes.iter().position(|byte| *byte == 0);
    if let Some(end) = end {
        bytes.truncate(end);
    }

    bytes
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
    let mut writable_bindings = 0_u32;
    for buffer in &all.storage_buffers {
        let set = compiler.decoration(buffer.id, Decoration::DescriptorSet)?;
        if set != Some(DecorationValue::Literal(0)) {
            bail!("storage buffer `{}` is not in descriptor set 0", buffer.name);
        }

        let binding = compiler.decoration(buffer.id, Decoration::Binding)?;
        let Some(DecorationValue::Literal(binding)) = binding else {
            bail!("storage buffer `{}` has no binding", buffer.name);
        };
        if binding >= 32 {
            bail!("storage buffer `{}` binding {binding} exceeds 31", buffer.name);
        }

        buffer_bindings.push(binding);

        let non_writable = is_non_writable(&compiler, buffer.id)?;
        if !non_writable {
            writable_bindings |= 1_u32 << binding;
        }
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
        writable_bindings,
        push_bytes,
        workgroup,
        source_hash,
    })
}

/// Whether storage buffer variable `id` carries `NonWritable` directly or on its block members.
fn is_non_writable(compiler: &Compiler<Reflection>, id: Handle<VariableId>) -> anyhow::Result<bool> {
    let direct = compiler.decoration(id, Decoration::NonWritable)?;
    if direct.is_some() {
        return Ok(true);
    }

    let block = compiler.buffer_block_decorations(id)?;
    let block_non_writable = block.is_some_and(|decorations| decorations.contains(&Decoration::NonWritable));
    Ok(block_non_writable)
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
