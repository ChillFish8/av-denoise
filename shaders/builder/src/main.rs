mod index;
mod msl;
mod pack;
mod spirv;
#[cfg(test)]
mod tests;

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::bail;

use crate::index::EntryInfo;
use crate::pack::{FormatOutputs, Output};

const USAGE: &str = "usage: av-denoise-shader-builder [--dump-msl <dir>]";

fn main() -> anyhow::Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let repository = repository_root()?;
    let packed = repository.join("av-denoise-core/shaders");

    match arguments.as_slice() {
        [] => build(&repository, &packed),
        [flag, target] if flag == "--dump-msl" => pack::dump_msl(&packed, Path::new(target)),
        _ => bail!(USAGE),
    }
}

/// Compiles every entry point, packs SPIR-V and MSL, and writes the index.
fn build(repository: &Path, packed: &Path) -> anyhow::Result<()> {
    let shader_crate = repository.join("shaders/av-denoise-shaders");
    let entries = spirv::build(&shader_crate)?;

    let names: Vec<&str> = entries.iter().map(|entry| entry.name.as_str()).collect();
    let subgroup_sizes = index::subgroup_sizes(&names, av_denoise_shaders::ENTRY_SUBGROUP_SIZES)?;

    let mut spirv_outputs = Vec::with_capacity(entries.len());
    let mut msl_outputs = Vec::with_capacity(entries.len());
    let mut infos = Vec::with_capacity(entries.len());
    for (entry, subgroup_size) in entries.into_iter().zip(subgroup_sizes) {
        let name = &entry.name;
        let translation = msl::translate(&entry.words, &entry.entry)?;
        let spirv_bytes = spirv::words_to_bytes(&entry.words);

        spirv_outputs.push(Output {
            file_name: format!("{name}.spv"),
            bytes: spirv_bytes,
        });
        msl_outputs.push(Output {
            file_name: format!("{name}.msl"),
            bytes: translation.source.into_bytes(),
        });
        infos.push(EntryInfo {
            name: entry.name,
            entry: entry.entry,
            msl_entry: translation.entry,
            layout: entry.layout,
            subgroup_size,
            needs_f16: entry.needs_f16,
        });
    }

    let formats = [
        FormatOutputs {
            dictionary_file: pack::SPIRV_DICTIONARY_FILE,
            outputs: spirv_outputs,
        },
        FormatOutputs {
            dictionary_file: pack::MSL_DICTIONARY_FILE,
            outputs: msl_outputs,
        },
    ];
    pack::write(packed, &formats)?;

    let index = index::render(&infos);
    let index_path = repository.join("av-denoise-core/src/gpu/shader_index.rs");
    let index_directory = repository.join("av-denoise-core/src/gpu");
    fs::create_dir_all(&index_directory)?;
    fs::write(&index_path, index)?;

    println!("packed {} entry points into {}", infos.len(), packed.display());
    Ok(())
}

fn repository_root() -> anyhow::Result<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.join("../..");
    Ok(fs::canonicalize(root)?)
}
