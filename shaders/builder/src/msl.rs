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
/// the highest binding number. Spec constants are read from `AVD_SPEC_N` macros.
pub fn translate(spirv: &[u32], entry: &str) -> anyhow::Result<Translation> {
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

    let artifact = compiler
        .compile(&options)
        .context("SPIRV-Cross failed to translate to MSL")?;
    let cleansed = artifact.cleansed_entry_point_name(entry, ExecutionModel::GLCompute)?;
    let Some(msl_entry) = cleansed else {
        bail!("SPIRV-Cross has no entry point named `{entry}`");
    };

    let compiled = artifact.to_string();
    let source = rewrite_spec_constants(&compiled);
    for marker in FORBIDDEN_MARKERS {
        if source.contains(marker) {
            bail!("MSL for `{entry}` still contains `{marker}`");
        }
    }

    Ok(Translation {
        source,
        entry: msl_entry.to_string(),
    })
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
