use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Error, anyhow, bail};
use av_denoise::avds::{AvdsFrame, AvdsMeta, AvdsWriter, PlanesMeasured, rows_from_scenes};
use av_denoise::{GrainChunk, IndexedGrainChunk, IndexedGrainChunks, SceneGrain};
use tempfile::TempPath;

/// Configuration for exporting grain measurements to an `.avds` file.
#[derive(Debug, Clone)]
pub struct AvdsConfig {
    pub path: PathBuf,
    pub meta: AvdsMeta,
}

/// Validates an `.avds` destination path and returns `(target_path, parent_dir)`.
pub fn validate_avds_path(path: &Path) -> Result<(PathBuf, PathBuf), Error> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.is_empty() {
        bail!("avds path must not be empty");
    }

    if bytes.contains(&0) {
        bail!("avds path must not contain NUL bytes");
    }

    let ends_with_sep = bytes.ends_with(b"/") || (cfg!(windows) && bytes.ends_with(b"\\"));
    let ends_with_dot = bytes.ends_with(b"/.") || (cfg!(windows) && bytes.ends_with(b"\\."));
    if ends_with_sep || ends_with_dot || path.file_name().is_none() || path.is_dir() {
        bail!(
            "avds path '{}' must be a file path, not a directory",
            path.display()
        );
    }

    let parent_dir = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };

    Ok((path.to_path_buf(), parent_dir))
}

struct ActiveExport {
    /// Declared before `temp_path` so the `File` handle closes before `TempPath` unlinks
    /// (required on Windows to avoid sharing-violation unlink failures).
    writer: AvdsWriter<File>,
    temp_path: TempPath,
    target_path: PathBuf,
    /// Out-of-order rows with `frame >= next_frame`, keyed by clip frame index.
    held: BTreeMap<usize, AvdsFrame>,
    /// Next contiguous clip frame index to flush to `writer`.
    next_frame: usize,
    /// Which clip frames `0..total_frames` have been served to the caller.
    served: Vec<bool>,
    served_count: usize,
    total_frames: usize,
    expect_chroma: bool,
}

enum CollectorState {
    Active(Box<ActiveExport>),
    Finalized,
    Aborted,
}

/// Streams deduplicated, frame-ordered grain measurements to a temporary `.avds` file and
/// atomically persists it once every frame has been measured and served.
pub struct AvdsCollector {
    state: CollectorState,
}

impl AvdsCollector {
    /// Validates `path`, creates a temporary `.avds` file in its parent directory, and starts the
    /// Parquet writer.
    pub fn new(path: &Path, meta: &AvdsMeta, total_frames: usize) -> Result<Self, Error> {
        if total_frames == 0 {
            bail!("avds export requires at least one frame");
        }

        let (target_path, parent_dir) = validate_avds_path(path)?;
        let named = tempfile::Builder::new()
            .prefix(".avds-")
            .suffix(".tmp")
            .tempfile_in(&parent_dir)
            .with_context(|| {
                format!(
                    "unable to create temporary grain data file for {}",
                    target_path.display()
                )
            })?;
        let (file, temp_path) = named.into_parts();
        let writer = AvdsWriter::new(file, meta)?;
        let expect_chroma = meta.planes_measured == PlanesMeasured::LumaChroma;

        let active = ActiveExport {
            writer,
            temp_path,
            target_path,
            held: BTreeMap::new(),
            next_frame: 0,
            served: vec![false; total_frames],
            served_count: 0,
            total_frames,
            expect_chroma,
        };

        Ok(Self {
            state: CollectorState::Active(Box::new(active)),
        })
    }

    /// Whether the collector is still accepting measurements and waiting to persist.
    pub fn is_active(&self) -> bool {
        matches!(self.state, CollectorState::Active(_))
    }

    /// Whether every clip frame has been served to the caller.
    pub fn all_served(&self) -> bool {
        match &self.state {
            CollectorState::Active(active) => active.served_count == active.total_frames,
            CollectorState::Finalized => true,
            CollectorState::Aborted => false,
        }
    }

    /// Whether every clip frame has been measured and flushed to the Parquet writer.
    pub fn all_measured(&self) -> bool {
        match &self.state {
            CollectorState::Active(active) => active.next_frame == active.total_frames,
            CollectorState::Finalized => true,
            CollectorState::Aborted => false,
        }
    }

    /// Whether both completion conditions are met and [Self::finalize] can persist the file.
    pub fn is_ready_to_finalize(&self) -> bool {
        match &self.state {
            CollectorState::Active(active) => {
                active.served_count == active.total_frames && active.next_frame == active.total_frames
            },
            CollectorState::Finalized | CollectorState::Aborted => false,
        }
    }

    /// Marks clip frame `frame` as served to the caller.
    pub fn mark_served(&mut self, frame: usize) {
        let CollectorState::Active(active) = &mut self.state else {
            return;
        };

        if frame < active.total_frames && !active.served[frame] {
            active.served[frame] = true;
            active.served_count += 1;
        }
    }

    /// Aborts export and deletes the temporary file immediately.
    pub fn abort(&mut self) {
        if matches!(self.state, CollectorState::Active(_)) {
            self.state = CollectorState::Aborted;
        }
    }

    /// Records drained grain chunks from a stream starting at `stream_origin`, discarding warmup
    /// frames before `stream_valid_from`, and flushes any newly contiguous prefix to disk.
    pub fn record_chunks(
        &mut self,
        stream_origin: usize,
        stream_valid_from: usize,
        chunks: IndexedGrainChunks,
    ) -> Result<(), Error> {
        let CollectorState::Active(active) = &mut self.state else {
            return Ok(());
        };

        let result = record_chunks_active(active, stream_origin, stream_valid_from, chunks);
        if result.is_err() {
            self.state = CollectorState::Aborted;
        }

        result
    }

    /// Finalizes the Parquet footer, syncs the file, closes its handle, and atomically persists
    /// it to the target path.
    pub fn finalize(&mut self) -> Result<(), Error> {
        let previous = std::mem::replace(&mut self.state, CollectorState::Aborted);
        let CollectorState::Active(active) = previous else {
            self.state = previous;
            return Ok(());
        };

        if active.served_count != active.total_frames || active.next_frame != active.total_frames {
            bail!(
                "cannot finalize avds export: served {}/{} and measured {}/{} frames",
                active.served_count,
                active.total_frames,
                active.next_frame,
                active.total_frames
            );
        }

        let file = active.writer.finish()?;
        file.sync_all()
            .with_context(|| format!("unable to sync grain data file {}", active.target_path.display()))?;
        drop(file);

        active
            .temp_path
            .persist(&active.target_path)
            .map_err(|err| err.error)
            .with_context(|| {
                format!(
                    "unable to persist grain data file to {}",
                    active.target_path.display()
                )
            })?;

        self.state = CollectorState::Finalized;
        Ok(())
    }
}

fn validate_contiguous(chunks: &[IndexedGrainChunk], label: &str) -> Result<(u32, u32), Error> {
    let first_start = chunks[0].first_stream_frame;
    let mut expected = first_start;
    let mut total_frames = 0u32;

    for indexed in chunks {
        if indexed.first_stream_frame != expected {
            bail!(
                "{label} grain chunks are not contiguous: expected stream frame {expected}, got {}",
                indexed.first_stream_frame
            );
        }

        expected = expected
            .checked_add(indexed.chunk.frames)
            .ok_or_else(|| anyhow!("{label} grain chunk stream frame overflow"))?;
        total_frames = total_frames
            .checked_add(indexed.chunk.frames)
            .ok_or_else(|| anyhow!("{label} grain chunk frame count overflow"))?;
    }

    Ok((first_start, total_frames))
}

fn record_chunks_active(
    active: &mut ActiveExport,
    stream_origin: usize,
    stream_valid_from: usize,
    chunks: IndexedGrainChunks,
) -> Result<(), Error> {
    if chunks.luma.is_empty() {
        if !chunks.chroma.is_empty() {
            bail!("chroma grain chunks arrived without luma grain chunks");
        }

        return Ok(());
    }

    let (luma_start, luma_frames) = validate_contiguous(&chunks.luma, "luma")?;

    if active.expect_chroma && chunks.chroma.is_empty() {
        bail!("expected chroma grain chunks for luma+chroma avds export");
    }

    if !active.expect_chroma && !chunks.chroma.is_empty() {
        bail!("unexpected chroma grain chunks for luma-only avds export");
    }

    if !chunks.chroma.is_empty() {
        let (chroma_start, chroma_frames) = validate_contiguous(&chunks.chroma, "chroma")?;
        if chroma_start != luma_start || chroma_frames != luma_frames {
            bail!(
                "chroma grain chunks ({chroma_start}..+{chroma_frames}) do not match luma ({luma_start}..+{luma_frames})"
            );
        }
    }

    let first_clip_frame = (stream_origin as u64)
        .checked_add(u64::from(luma_start))
        .ok_or_else(|| anyhow!("grain chunk clip frame index overflow"))?;
    let luma_chunks: Vec<GrainChunk> = chunks.luma.into_iter().map(|entry| entry.chunk).collect();
    let chroma_chunks: Vec<GrainChunk> = chunks.chroma.into_iter().map(|entry| entry.chunk).collect();
    let scene = SceneGrain {
        first_frame: first_clip_frame,
        chunks: luma_chunks,
        chroma_chunks,
    };

    let valid_from = stream_valid_from as u64;
    let rows = rows_from_scenes(&[scene]);
    for mut row in rows {
        row.scene = 0;
        row.first_of_scene = row.frame == 0;

        if row.frame < valid_from {
            continue;
        }

        let Ok(frame) = usize::try_from(row.frame) else {
            continue;
        };

        if frame >= active.total_frames || frame < active.next_frame {
            continue;
        }

        active.held.insert(frame, row);
    }

    let mut batch = Vec::new();
    let mut cursor = active.next_frame;
    while let Some(row) = active.held.remove(&cursor) {
        batch.push(row);
        cursor += 1;
    }

    if !batch.is_empty() {
        active.writer.write_rows(&batch)?;
        active.next_frame = cursor;
    }

    Ok(())
}
