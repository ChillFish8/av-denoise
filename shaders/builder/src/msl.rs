use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, bail};
use spirv_cross2::compile::CompilableTarget;
use spirv_cross2::compile::msl::{BindTarget, MslVersion, ResourceBinding};
use spirv_cross2::reflect::{DecorationValue, ResourceType};
use spirv_cross2::spirv::{Decoration, ExecutionModel};
use spirv_cross2::targets::Msl;
use spirv_cross2::{Compiler, Module};

/// Prefix of the macro that carries the value of each spec constant.
const SPEC_MACRO: &str = "AVD_SPEC_";

/// Prefix SPIRV-Cross uses for spec constants it can not turn into function constants.
const FALLBACK_MACRO: &str = "#define SPIRV_CROSS_CONSTANT_ID_";

/// Markers that only appear when a spec constant or a buffer length escaped the rewrite.
const FORBIDDEN_MARKERS: &[&str] = &[
    "function_constant",
    "is_function_constant_defined",
    "spvBufferSizeConstants",
];

/// One entry point translated to MSL.
pub struct Translation {
    pub source: String,
    /// The kernel function name in `source`, which SPIRV-Cross may rename.
    pub entry: String,
}

/// Translates the SPIR-V entry point `entry` into MSL 3.0 source.
///
/// Storage buffer `N` in set 0 becomes `[[buffer(N)]]` and the push constants sit in the slot after
/// the highest binding number. Spec constants are read from `AVD_SPEC_N` macros, and read-only
/// storage buffer parameters are marked `const device`.
pub fn translate(
    spirv: &[u32],
    entry: &str,
    bindings: &[u32],
    writable_bindings: u32,
) -> anyhow::Result<Translation> {
    let module = Module::from_words(spirv);
    let mut compiler = Compiler::<Msl>::new(module)?;

    let resources = compiler.shader_resources()?;
    let storage_buffers: Vec<_> = resources
        .resources_for_type(ResourceType::StorageBuffer)?
        .map(|resource| resource.id)
        .collect();

    let mut push_slot = 0;
    for buffer in storage_buffers {
        let binding = compiler.decoration(buffer, Decoration::Binding)?;
        let Some(DecorationValue::Literal(binding)) = binding else {
            bail!("storage buffer without a binding");
        };

        let resource = ResourceBinding::from_qualified(0, binding);
        let target = BindTarget {
            buffer: binding,
            texture: 0,
            sampler: 0,
            count: None,
        };
        compiler.add_resource_binding(ExecutionModel::GLCompute, resource, &target)?;
        push_slot = push_slot.max(binding + 1);
    }

    let push_target = BindTarget {
        buffer: push_slot,
        texture: 0,
        sampler: 0,
        count: None,
    };
    compiler.add_resource_binding(
        ExecutionModel::GLCompute,
        ResourceBinding::PushConstantBuffer,
        &push_target,
    )?;

    let mut options = Msl::options();
    options.version = MslVersion::new(3, 0, 0);
    options.common.relax_nan_checks = true;

    let artifact = compiler
        .compile(&options)
        .context("SPIRV-Cross failed to translate to MSL")?;
    let cleansed = artifact.cleansed_entry_point_name(entry, ExecutionModel::GLCompute)?;
    let Some(msl_entry) = cleansed else {
        bail!("SPIRV-Cross has no entry point named `{entry}`");
    };

    let compiled = artifact.to_string();
    let rewritten = rewrite_spec_constants(&compiled);
    for marker in FORBIDDEN_MARKERS {
        if rewritten.contains(marker) {
            bail!("MSL for `{entry}` still contains `{marker}`");
        }
    }

    let msl_entry = msl_entry.to_string();
    let source = constify_readonly_buffers(&rewritten, &msl_entry, bindings, writable_bindings)?;

    Ok(Translation {
        source,
        entry: msl_entry,
    })
}

/// Marks read-only kernel storage buffer parameters as `const device`.
///
/// Fails if any non-kernel helper declares a `device` parameter or if any expected storage buffer
/// binding cannot be matched and classified against `writable_bindings`.
pub fn constify_readonly_buffers(
    msl: &str,
    msl_entry: &str,
    bindings: &[u32],
    writable_bindings: u32,
) -> anyhow::Result<String> {
    let all_bindings_mask = bindings_mask(bindings)?;
    reject_non_kernel_device_usage(msl, msl_entry)?;

    let kernel_prefix = format!("kernel void {msl_entry}(");
    let mut found_kernel = false;
    let mut seen_buffers = 0_u32;
    let mut constified_buffers = 0_u32;
    let mut output = String::with_capacity(msl.len() + bindings.len() * 6);

    for line in msl.lines() {
        if line.starts_with(&kernel_prefix) {
            if found_kernel {
                bail!("MSL for `{msl_entry}` contains duplicate kernel signatures");
            }

            found_kernel = true;
            let rewritten = rewrite_kernel_signature(
                line,
                &kernel_prefix,
                msl_entry,
                all_bindings_mask,
                writable_bindings,
                &mut seen_buffers,
                &mut constified_buffers,
            )?;
            output.push_str(&rewritten);
            output.push('\n');
            continue;
        }

        output.push_str(line);
        output.push('\n');
    }

    if !found_kernel {
        bail!("MSL for `{msl_entry}` has no kernel signature");
    }

    if seen_buffers != all_bindings_mask {
        bail!(
            "MSL for `{msl_entry}` matched storage buffer mask {seen_buffers:#x}, \
             expected {all_bindings_mask:#x} (bindings {bindings:?})"
        );
    }

    let expected_const = all_bindings_mask & !writable_bindings;
    if constified_buffers != expected_const {
        bail!(
            "MSL for `{msl_entry}` constified buffer mask {constified_buffers:#x}, \
             expected {expected_const:#x} (bindings {bindings:?}, writable {writable_bindings:#x})"
        );
    }

    Ok(output)
}

fn bindings_mask(bindings: &[u32]) -> anyhow::Result<u32> {
    let mut mask = 0_u32;
    for &binding in bindings {
        if binding >= 32 {
            bail!("storage buffer binding {binding} exceeds 31");
        }

        mask |= 1_u32 << binding;
    }

    Ok(mask)
}

/// Rejects any non-kernel `device ` occurrence outside `spvUnsafeArray` subscripts and atomic casts.
fn reject_non_kernel_device_usage(msl: &str, msl_entry: &str) -> anyhow::Result<()> {
    for line in msl.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("kernel void ") || trimmed.contains("operator []") {
            continue;
        }

        if has_forbidden_device_usage(trimmed) {
            bail!("MSL for `{msl_entry}` has non-kernel `device` usage: {trimmed}");
        }
    }

    Ok(())
}

fn has_forbidden_device_usage(line: &str) -> bool {
    let bytes = line.as_bytes();
    for (offset, _) in line.match_indices("device ") {
        let is_word_start =
            offset == 0 || (!bytes[offset - 1].is_ascii_alphanumeric() && bytes[offset - 1] != b'_');
        if !is_word_start {
            continue;
        }

        let is_atomic_cast = line[..offset].ends_with('(') && line[offset..].starts_with("device atomic_");
        if !is_atomic_cast {
            return true;
        }
    }

    false
}

fn rewrite_kernel_signature(
    line: &str,
    kernel_prefix: &str,
    msl_entry: &str,
    all_bindings_mask: u32,
    writable_bindings: u32,
    seen_buffers: &mut u32,
    constified_buffers: &mut u32,
) -> anyhow::Result<String> {
    let rest = &line[kernel_prefix.len()..];
    let Some((params_str, suffix)) = rest.rsplit_once(')') else {
        bail!("kernel signature for `{msl_entry}` is missing closing `)`");
    };

    if params_str.trim().is_empty() {
        return Ok(line.to_string());
    }

    let mut rewritten_params = Vec::new();
    for raw_param in params_str.split(',') {
        let rewritten = rewrite_kernel_param(
            raw_param.trim(),
            msl_entry,
            all_bindings_mask,
            writable_bindings,
            seen_buffers,
            constified_buffers,
        )?;
        rewritten_params.push(rewritten);
    }

    Ok(format!(
        "{kernel_prefix}{}){suffix}",
        rewritten_params.join(", ")
    ))
}

fn rewrite_kernel_param(
    param: &str,
    msl_entry: &str,
    all_bindings_mask: u32,
    writable_bindings: u32,
    seen_buffers: &mut u32,
    constified_buffers: &mut u32,
) -> anyhow::Result<String> {
    let Some(slot) = parse_buffer_binding(param, msl_entry)? else {
        return Ok(param.to_string());
    };

    let bit = 1_u32 << slot;
    if param.starts_with("constant ") {
        if (all_bindings_mask & bit) != 0 {
            bail!("push constant buffer({slot}) in `{msl_entry}` collides with storage binding");
        }

        return Ok(param.to_string());
    }

    if (all_bindings_mask & bit) == 0 {
        bail!("unexpected storage buffer({slot}) in `{msl_entry}` outside expected bindings");
    }

    if (*seen_buffers & bit) != 0 {
        bail!("duplicate storage buffer({slot}) in `{msl_entry}`");
    }

    *seen_buffers |= bit;
    let is_writable = (writable_bindings & bit) != 0;

    if param.starts_with("const device ") {
        if is_writable {
            bail!("writable storage buffer({slot}) in `{msl_entry}` is already `const device`");
        }

        *constified_buffers |= bit;
        return Ok(param.to_string());
    }

    let Some(after_device) = param.strip_prefix("device ") else {
        bail!("storage buffer({slot}) in `{msl_entry}` has unexpected syntax: `{param}`");
    };

    if is_writable {
        return Ok(param.to_string());
    }

    *constified_buffers |= bit;
    Ok(format!("const device {after_device}"))
}

fn parse_buffer_binding(param: &str, msl_entry: &str) -> anyhow::Result<Option<u32>> {
    let Some((_, tail)) = param.split_once("[[buffer(") else {
        return Ok(None);
    };

    let Some((digits, _)) = tail.split_once(")]]") else {
        bail!("unterminated `[[buffer(` attribute in `{msl_entry}`: `{param}`");
    };

    let slot: u32 = digits
        .parse()
        .with_context(|| format!("invalid buffer slot `{digits}` in `{msl_entry}`"))?;
    if slot >= 32 {
        bail!("buffer slot {slot} in `{msl_entry}` exceeds 31");
    }

    Ok(Some(slot))
}

/// Replaces every function constant with an `AVD_SPEC_N` macro.
///
/// The `_tmp` declarations are dropped and each selection between the function constant and its
/// default reads the macro instead. Constants SPIRV-Cross already emits as macros are pointed at
/// the same `AVD_SPEC_N` name.
pub fn rewrite_spec_constants(msl: &str) -> String {
    let mut temporaries = BTreeMap::new();
    let mut rewritten = String::with_capacity(msl.len());

    for line in msl.lines() {
        if let Some((name, spec_id)) = parse_function_constant(line) {
            temporaries.insert(name, spec_id);
            continue;
        }

        let selection = parse_selection(line, &temporaries);
        if let Some((declaration, spec_id)) = selection {
            let constant = format!("{declaration} = {SPEC_MACRO}{spec_id};\n");
            rewritten.push_str(&constant);
            continue;
        }

        if let Some(spec_id) = parse_fallback_define(line) {
            let define = format!("{FALLBACK_MACRO}{spec_id} {SPEC_MACRO}{spec_id}\n");
            rewritten.push_str(&define);
            continue;
        }

        rewritten.push_str(line);
        rewritten.push('\n');
    }

    rewritten
}

/// Lists the spec ids an MSL source reads, in ascending order.
pub fn spec_ids(msl: &str) -> Vec<u32> {
    let mut spec_ids = BTreeSet::new();

    for (start, _) in msl.match_indices(SPEC_MACRO) {
        let rest = &msl[start + SPEC_MACRO.len()..];
        let digits = rest
            .find(|character: char| !character.is_ascii_digit())
            .unwrap_or(rest.len());
        if let Ok(spec_id) = rest[..digits].parse() {
            spec_ids.insert(spec_id);
        }
    }

    spec_ids.into_iter().collect()
}

/// Reads `constant T name [[function_constant(N)]];` into `(name, N)`.
fn parse_function_constant(line: &str) -> Option<(String, u32)> {
    let declaration = line.trim().strip_prefix("constant ")?;
    let (head, attribute) = declaration.split_once(" [[function_constant(")?;
    let spec_id = attribute.strip_suffix(")]];")?.parse().ok()?;
    let (_, name) = head.rsplit_once(' ')?;

    Some((name.to_string(), spec_id))
}

/// Reads `constant T name = is_function_constant_defined(tmp) ? ... ;` into its declaration and id.
fn parse_selection<'line>(
    line: &'line str,
    temporaries: &BTreeMap<String, u32>,
) -> Option<(&'line str, u32)> {
    let trimmed = line.trim();
    if !trimmed.starts_with("constant ") {
        return None;
    }

    let (declaration, value) = trimmed.split_once(" = is_function_constant_defined(")?;
    let (temporary, _) = value.split_once(')')?;
    let spec_id = temporaries.get(temporary)?;

    Some((declaration, *spec_id))
}

/// Reads `#define SPIRV_CROSS_CONSTANT_ID_N default` into `N`.
fn parse_fallback_define(line: &str) -> Option<u32> {
    let rest = line.trim().strip_prefix(FALLBACK_MACRO)?;
    let (spec_id, _) = rest.split_once(' ')?;

    spec_id.parse().ok()
}
