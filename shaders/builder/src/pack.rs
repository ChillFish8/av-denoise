use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};

use crate::msl;

/// Target size of each zstd dictionary.
const DICTIONARY_BYTES: usize = 112 * 1024;

/// zstd level for every packed output.
const COMPRESSION_LEVEL: i32 = 19;

/// Fewest outputs zstd can train a dictionary from.
const MIN_TRAINING_SAMPLES: usize = 7;

/// Dictionary shared by every packed SPIR-V module.
pub const SPIRV_DICTIONARY_FILE: &str = "spirv.dict";

/// Dictionary shared by every packed MSL source.
pub const MSL_DICTIONARY_FILE: &str = "msl.dict";

/// One uncompressed output and the file name it is packed under.
pub struct Output {
    /// The file name before the `.zst` suffix, such as `copy_words.spv`.
    pub file_name: String,
    /// The uncompressed contents.
    pub bytes: Vec<u8>,
}

/// Outputs of one format, packed with their own dictionary.
pub struct FormatOutputs {
    /// The file the format's dictionary is written to.
    pub dictionary_file: &'static str,
    /// Every output of the format, one per entry point.
    pub outputs: Vec<Output>,
}

/// Compresses each format's outputs with that format's dictionary and writes them into `directory`.
///
/// Every other file in `directory` is removed, so outputs of deleted entry points do not linger.
/// Subdirectories are left alone.
pub fn write(directory: &Path, formats: &[FormatOutputs]) -> anyhow::Result<()> {
    fs::create_dir_all(directory)?;

    let mut written = BTreeSet::new();
    for format in formats {
        let dictionary = train_dictionary(&format.outputs)?;
        let dictionary_path = directory.join(format.dictionary_file);
        fs::write(&dictionary_path, &dictionary)?;
        written.insert(format.dictionary_file.to_string());

        let mut compressor = zstd::bulk::Compressor::with_dictionary(COMPRESSION_LEVEL, &dictionary)?;
        for output in &format.outputs {
            let packed_name = format!("{}.zst", output.file_name);
            let compressed = compressor.compress(&output.bytes)?;
            let packed_path = directory.join(&packed_name);
            fs::write(&packed_path, compressed)?;
            written.insert(packed_name);
        }
    }

    for existing in fs::read_dir(directory)? {
        let existing = existing?;
        let file_type = existing.file_type()?;
        if !file_type.is_file() {
            continue;
        }

        let file_name = existing.file_name();
        let file_name = file_name.to_string_lossy();
        if !written.contains(file_name.as_ref()) {
            let stale_path = directory.join(file_name.as_ref());
            fs::remove_file(&stale_path)?;
        }
    }

    Ok(())
}

/// Trains one dictionary over every output of a format.
///
/// zstd trains on 75% of the samples and needs at least 5 of them, so with fewer outputs than
/// [MIN_TRAINING_SAMPLES] the dictionary is their raw bytes, which zstd also accepts.
fn train_dictionary(outputs: &[Output]) -> anyhow::Result<Vec<u8>> {
    let samples: Vec<&[u8]> = outputs.iter().map(|output| output.bytes.as_slice()).collect();
    if samples.is_empty() {
        bail!("no shader outputs to build a dictionary from");
    }

    if samples.len() >= MIN_TRAINING_SAMPLES {
        let dictionary = zstd::dict::from_samples(&samples, DICTIONARY_BYTES)
            .context("zstd failed to train the shader dictionary")?;
        return Ok(dictionary);
    }

    let mut raw: Vec<u8> = samples.concat();
    raw.truncate(DICTIONARY_BYTES);
    Ok(raw)
}

/// Writes every packed MSL file in `packed` to `target` as a `.metal` file ready to compile.
///
/// Each file starts with `#define AVD_SPEC_N 1` for every spec id it reads.
pub fn dump_msl(packed: &Path, target: &Path) -> anyhow::Result<()> {
    fs::create_dir_all(target)?;

    let mut unpacker = MslUnpacker::open(packed)?;

    let mut names = BTreeSet::new();
    for existing in fs::read_dir(packed)? {
        let file_name = existing?.file_name();
        let file_name = file_name.to_string_lossy();
        if let Some(entry) = file_name.strip_suffix(".msl.zst") {
            names.insert(entry.to_string());
        }
    }

    for name in names {
        let source = unpacker.source(&name)?;

        let mut metal = String::new();
        for spec_id in msl::spec_ids(&source) {
            let define = format!("#define AVD_SPEC_{spec_id} 1\n");
            metal.push_str(&define);
        }
        metal.push_str(&source);

        let metal_name = format!("{name}.metal");
        let metal_path = target.join(&metal_name);
        fs::write(&metal_path, metal)?;
    }

    Ok(())
}

/// Reads packed MSL sources back out of a packed directory.
pub struct MslUnpacker {
    /// The directory the packed files are in.
    packed: PathBuf,
    /// A decompressor holding the MSL dictionary.
    decompressor: zstd::bulk::Decompressor<'static>,
}

impl MslUnpacker {
    /// Loads the MSL dictionary of `packed`.
    pub fn open(packed: &Path) -> anyhow::Result<MslUnpacker> {
        let dictionary_path = packed.join(MSL_DICTIONARY_FILE);
        let dictionary =
            fs::read(&dictionary_path).with_context(|| format!("reading {}", dictionary_path.display()))?;
        let decompressor = zstd::bulk::Decompressor::with_dictionary(&dictionary)?;

        Ok(MslUnpacker {
            packed: packed.to_path_buf(),
            decompressor,
        })
    }

    /// The MSL source of the entry point `name`.
    pub fn source(&mut self, name: &str) -> anyhow::Result<String> {
        let packed_name = format!("{name}.msl.zst");
        let packed_path = self.packed.join(&packed_name);
        let compressed =
            fs::read(&packed_path).with_context(|| format!("reading {}", packed_path.display()))?;
        let capacity =
            zstd::bulk::Decompressor::upper_bound(&compressed).context("packed MSL has no content size")?;
        let bytes = self.decompressor.decompress(&compressed, capacity)?;
        let source = String::from_utf8(bytes)?;

        Ok(source)
    }
}
