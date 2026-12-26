use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};

use crate::{msl, spirv};

/// zstd level for every packed output.
const COMPRESSION_LEVEL: i32 = 19;

/// Fewest outputs zstd can train a dictionary from (trains on 75% of samples, needs >= 5).
const MIN_TRAINING_SAMPLES: usize = 7;

/// Fewest total uncompressed bytes in a `(group, format)` batch for a dictionary to pay off.
const MIN_DICTIONARY_INPUT_BYTES: usize = 256 * 1024;

/// Dictionary filename inside a group directory for packed SPIR-V modules.
pub const SPIRV_DICTIONARY_FILE: &str = "spirv.dict";

/// Dictionary filename inside a group directory for packed MSL sources.
pub const MSL_DICTIONARY_FILE: &str = "msl.dict";

/// One uncompressed output and the file name it is packed under.
pub struct Output {
    /// The file name before the `.zst` suffix, such as `copy_words.spv`.
    pub file_name: String,
    /// The uncompressed contents.
    pub bytes: Vec<u8>,
}

/// Uncompressed outputs for one shader module group.
#[derive(Default)]
pub struct GroupOutputs {
    /// Every SPIR-V output in this group, one per entry point.
    pub spirv: Vec<Output>,
    /// Every MSL output in this group, one per entry point.
    pub msl: Vec<Output>,
}

/// Which formats in a packed group emitted a trained dictionary file.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GroupDictionaries {
    /// Whether `spirv.dict` was written for this group.
    pub spirv: bool,
    /// Whether `msl.dict` was written for this group.
    pub msl: bool,
}

/// Computes the target zstd dictionary size for a `(group, format)` batch, or `None` when
/// standalone dictionary-less zstd should be used.
pub(crate) fn dictionary_bytes(sample_count: usize, total_bytes: usize) -> Option<usize> {
    if sample_count < MIN_TRAINING_SAMPLES || total_bytes < MIN_DICTIONARY_INPUT_BYTES {
        return None;
    }
    if sample_count >= 128 && total_bytes >= 1024 * 1024 {
        return Some(112 * 1024);
    }
    if total_bytes >= 4 * 1024 * 1024 {
        return Some(64 * 1024);
    }
    if total_bytes >= 1024 * 1024 {
        return Some(8 * 1024);
    }
    Some(4 * 1024)
}

/// Compresses each group's SPIR-V and MSL outputs into `directory/<group>/` and removes stale
/// files, dictionaries, subdirectories, and legacy root-level files.
pub fn write(
    directory: &Path,
    groups: &BTreeMap<String, GroupOutputs>,
) -> anyhow::Result<BTreeMap<String, GroupDictionaries>> {
    if groups.is_empty() {
        bail!("no shader groups to pack");
    }

    for (group, outputs) in groups {
        spirv::validate_group_name(group)?;
        if outputs.spirv.is_empty() {
            bail!("shader group `{group}` has no SPIR-V outputs");
        }
        if outputs.msl.is_empty() {
            bail!("shader group `{group}` has no MSL outputs");
        }
    }

    fs::create_dir_all(directory)?;

    let mut dictionaries = BTreeMap::new();
    for (group, outputs) in groups {
        let group_dir = directory.join(group);
        fs::create_dir_all(&group_dir)?;

        let mut written = BTreeSet::new();
        let spirv_dict = pack_format(
            group,
            &group_dir,
            SPIRV_DICTIONARY_FILE,
            &outputs.spirv,
            &mut written,
        )?;
        let msl_dict = pack_format(group, &group_dir, MSL_DICTIONARY_FILE, &outputs.msl, &mut written)?;

        remove_stale_entries(&group_dir, |name, _is_dir| written.contains(name))?;
        dictionaries.insert(
            group.clone(),
            GroupDictionaries {
                spirv: spirv_dict,
                msl: msl_dict,
            },
        );
    }

    remove_stale_entries(directory, |name, is_dir| is_dir && groups.contains_key(name))?;

    Ok(dictionaries)
}

/// Packs one format of one group in deterministic `file_name` order, returning whether a trained
/// dictionary file was written.
fn pack_format(
    group: &str,
    group_dir: &Path,
    dictionary_file: &str,
    outputs: &[Output],
    written: &mut BTreeSet<String>,
) -> anyhow::Result<bool> {
    let mut sorted: Vec<&Output> = outputs.iter().collect();
    sorted.sort_by(|left, right| left.file_name.cmp(&right.file_name));

    let total_bytes: usize = sorted.iter().map(|output| output.bytes.len()).sum();
    let (mut compressor, has_dictionary) =
        if let Some(target_bytes) = dictionary_bytes(sorted.len(), total_bytes) {
            let samples: Vec<&[u8]> = sorted.iter().map(|output| output.bytes.as_slice()).collect();
            let dictionary = zstd::dict::from_samples(&samples, target_bytes).with_context(|| {
                format!("zstd failed to train `{dictionary_file}` for shader group `{group}`")
            })?;
            let dictionary_path = group_dir.join(dictionary_file);
            fs::write(&dictionary_path, &dictionary)?;
            written.insert(dictionary_file.to_string());

            let compressor = zstd::bulk::Compressor::with_dictionary(COMPRESSION_LEVEL, &dictionary)?;
            (compressor, true)
        } else {
            let compressor = zstd::bulk::Compressor::new(COMPRESSION_LEVEL)?;
            (compressor, false)
        };

    for output in sorted {
        let packed_name = format!("{}.zst", output.file_name);
        let compressed = compressor.compress(&output.bytes)?;
        let packed_path = group_dir.join(&packed_name);
        fs::write(&packed_path, compressed)?;
        written.insert(packed_name);
    }

    Ok(has_dictionary)
}

/// Removes entries in `directory` for which `keep(name, is_dir)` returns `false`.
///
/// Uses `DirEntry::file_type`, which does not follow symlinks, so symlinks are always unlinked
/// with `fs::remove_file` and never traversed with `fs::remove_dir_all`.
fn remove_stale_entries(directory: &Path, mut keep: impl FnMut(&str, bool) -> bool) -> anyhow::Result<()> {
    for existing in fs::read_dir(directory)? {
        let existing = existing?;
        let file_type = existing.file_type()?;
        let is_dir = file_type.is_dir();
        let file_name = existing.file_name();
        let should_keep = file_name.to_str().is_some_and(|name| keep(name, is_dir));
        if should_keep {
            continue;
        }

        let path = existing.path();
        if is_dir {
            fs::remove_dir_all(&path)?;
        } else {
            fs::remove_file(&path)?;
        }
    }

    Ok(())
}

/// Writes every packed MSL file in `packed` to `target` as a flat `.metal` file ready to compile.
///
/// Each file starts with `#define AVD_SPEC_N 1` for every spec id it reads.
pub fn dump_msl(packed: &Path, target: &Path) -> anyhow::Result<()> {
    fs::create_dir_all(target)?;

    let mut unpacker = MslUnpacker::open(packed)?;
    let names: Vec<String> = unpacker.names().map(str::to_owned).collect();
    if names.is_empty() {
        bail!("no packed MSL files found in {}", packed.display());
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

/// Reads packed MSL sources back out of a per-group packed directory.
pub struct MslUnpacker {
    /// One decompressor per group subdirectory (`with_dictionary` if `msl.dict` exists, else `new`).
    decompressors: BTreeMap<String, zstd::bulk::Decompressor<'static>>,
    /// Entry short name -> `(group, path to .msl.zst)`.
    entries: BTreeMap<String, (String, PathBuf)>,
}

impl MslUnpacker {
    /// Opens every group subdirectory under `packed` and prepares its MSL decompressor.
    pub fn open(packed: &Path) -> anyhow::Result<MslUnpacker> {
        let mut group_dirs = BTreeMap::new();
        for existing in fs::read_dir(packed).with_context(|| format!("reading {}", packed.display()))? {
            let existing = existing?;
            if !existing.file_type()?.is_dir() {
                continue;
            }
            let group = existing.file_name().to_string_lossy().into_owned();
            group_dirs.insert(group, existing.path());
        }

        let mut decompressors = BTreeMap::new();
        let mut entries: BTreeMap<String, (String, PathBuf)> = BTreeMap::new();
        for (group, group_dir) in group_dirs {
            let dictionary_path = group_dir.join(MSL_DICTIONARY_FILE);
            let decompressor = if dictionary_path.is_file() {
                let dictionary = fs::read(&dictionary_path)
                    .with_context(|| format!("reading {}", dictionary_path.display()))?;
                zstd::bulk::Decompressor::with_dictionary(&dictionary)?
            } else {
                zstd::bulk::Decompressor::new()?
            };
            decompressors.insert(group.clone(), decompressor);

            for existing in
                fs::read_dir(&group_dir).with_context(|| format!("reading {}", group_dir.display()))?
            {
                let existing = existing?;
                if !existing.file_type()?.is_file() {
                    continue;
                }
                let file_name = existing.file_name();
                let file_name = file_name.to_string_lossy();
                let Some(name) = file_name.strip_suffix(".msl.zst") else {
                    continue;
                };
                if let Some((prev_group, _)) =
                    entries.insert(name.to_string(), (group.clone(), existing.path()))
                {
                    bail!("duplicate packed MSL entry `{name}` in groups `{prev_group}` and `{group}`");
                }
            }
        }

        Ok(MslUnpacker {
            decompressors,
            entries,
        })
    }

    /// Yields all discovered entry names in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// The MSL source of the entry point `name`.
    pub fn source(&mut self, name: &str) -> anyhow::Result<String> {
        let Some((group, packed_path)) = self.entries.get(name) else {
            bail!("unknown packed MSL entry `{name}`");
        };
        let compressed =
            fs::read(packed_path).with_context(|| format!("reading {}", packed_path.display()))?;
        let capacity =
            zstd::bulk::Decompressor::upper_bound(&compressed).context("packed MSL has no content size")?;
        let decompressor = self
            .decompressors
            .get_mut(group)
            .with_context(|| format!("missing decompressor for group `{group}`"))?;
        let bytes = decompressor.decompress(&compressed, capacity)?;
        let source = String::from_utf8(bytes)?;

        Ok(source)
    }
}
