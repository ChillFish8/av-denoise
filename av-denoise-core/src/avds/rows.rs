use super::AvdsFrame;
use super::schema::AvdsGroup;
use crate::grain::consts::{
    CHROMA_PLANES,
    CHROMA_RECORD_LEN,
    CHROMA_SIGMA_LEN,
    CHUNK_FRAMES,
    FRAME_RECORD_LEN,
    FRAME_TABLE_LEN,
    LUMA_SIGMA_LEN,
};
use crate::{GrainChunk, SceneGrain};

/// The rows of every scene, in frame order.
pub fn rows_from_scenes(scenes: &[SceneGrain]) -> Vec<AvdsFrame> {
    let mut ordered: Vec<&SceneGrain> = scenes.iter().collect();
    ordered.sort_by_key(|scene| scene.first_frame);

    let mut rows = Vec::new();
    for (scene_index, scene) in ordered.into_iter().enumerate() {
        let scene_rows = scene_rows(scene, scene_index as u64);
        rows.extend(scene_rows);
    }

    rows
}

/// The rows of one scene, which is the `scene_index`th scene in frame order.
///
/// A scene has one row per frame its luma chunks cover. Chroma values fill the same rows in turn.
///
/// Panics when a chunk field does not hold every frame of its chunk, or when the chroma chunks
/// cover a different number of frames than the luma chunks.
pub(super) fn scene_rows(scene: &SceneGrain, scene_index: u64) -> Vec<AvdsFrame> {
    let luma_frames: u32 = scene.chunks.iter().map(|chunk| chunk.frames).sum();
    let chroma_frames: u32 = scene.chroma_chunks.iter().map(|chunk| chunk.frames).sum();
    if !scene.chroma_chunks.is_empty() {
        let first_frame = scene.first_frame;
        if chroma_frames != luma_frames {
            panic!("scene at frame {first_frame} has {chroma_frames} chroma and {luma_frames} luma frames");
        }
    }

    for chunk in &scene.chunks {
        check_field("frame_tables", &chunk.frame_tables, chunk.frames, FRAME_TABLE_LEN);
        check_field(
            "frame_records",
            &chunk.frame_records,
            chunk.frames,
            FRAME_RECORD_LEN,
        );
        check_field("frame_sigma", &chunk.frame_sigma, chunk.frames, LUMA_SIGMA_LEN);
    }

    let chroma_table_len = CHROMA_PLANES * FRAME_TABLE_LEN;
    for chunk in &scene.chroma_chunks {
        check_field(
            "chroma frame_tables",
            &chunk.frame_tables,
            chunk.frames,
            chroma_table_len,
        );
        check_field(
            "chroma frame_records",
            &chunk.frame_records,
            chunk.frames,
            CHROMA_RECORD_LEN,
        );
        check_field(
            "chroma frame_sigma",
            &chunk.frame_sigma,
            chunk.frames,
            CHROMA_SIGMA_LEN,
        );
    }

    let mut rows = Vec::with_capacity(luma_frames as usize);
    for chunk in &scene.chunks {
        for slot in 0..chunk.frames as usize {
            let frame = scene.first_frame + rows.len() as u64;
            let first_of_scene = rows.is_empty();
            let table = frame_values(&chunk.frame_tables, slot, FRAME_TABLE_LEN);
            let persistence = frame_values(&chunk.frame_records, slot, FRAME_RECORD_LEN);
            let frame_sigma = frame_values(&chunk.frame_sigma, slot, LUMA_SIGMA_LEN);

            let row = AvdsFrame {
                frame,
                scene: scene_index,
                first_of_scene,
                table,
                chroma_table: None,
                persistence,
                chroma_persistence: None,
                frame_sigma,
                chroma_sigma: None,
            };
            rows.push(row);
        }
    }

    let chroma_slots = scene
        .chroma_chunks
        .iter()
        .flat_map(|chunk| (0..chunk.frames as usize).map(move |slot| (chunk, slot)));
    for (row, (chunk, slot)) in rows.iter_mut().zip(chroma_slots) {
        row.chroma_table = frame_values(&chunk.frame_tables, slot, chroma_table_len);
        row.chroma_persistence = frame_values(&chunk.frame_records, slot, CHROMA_RECORD_LEN);
        row.chroma_sigma = frame_values(&chunk.frame_sigma, slot, CHROMA_SIGMA_LEN);
    }

    rows
}

/// Panics unless the chunk field `name` is empty or holds `frames` frames of `frame_len` values.
fn check_field<T>(name: &str, values: &[T], frames: u32, frame_len: usize) {
    if values.is_empty() {
        return;
    }

    let expected = frames as usize * frame_len;
    let len = values.len();
    if len != expected {
        panic!("chunk field {name} holds {len} values, {frames} frames need {expected}");
    }
}

/// Slot `slot` of a chunk field with `frame_len` values per frame, `None` when the field is empty.
fn frame_values<T: Copy>(values: &[T], slot: usize, frame_len: usize) -> Option<Vec<T>> {
    if values.is_empty() {
        return None;
    }

    let start = slot * frame_len;
    let frame_values = &values[start..start + frame_len];

    Some(frame_values.to_vec())
}

/// The scenes the rows describe, chunked as the export chunks them.
///
/// A scene starts at each row marked as the first of its scene. Each scene is cut into chunks of
/// up to 24 frames from its first frame. A chunk keeps a group when any of its rows has it, and
/// rows without it hold zeros there.
///
/// Each scene's rows are dropped once its chunks are built.
pub fn scenes_from_rows(rows: Vec<AvdsFrame>) -> Vec<SceneGrain> {
    let mut scenes = Vec::new();
    let mut scene_rows = Vec::new();
    for row in rows {
        if row.first_of_scene && !scene_rows.is_empty() {
            let scene = scene_of(&scene_rows);
            scenes.push(scene);
            scene_rows.clear();
        }

        scene_rows.push(row);
    }

    if !scene_rows.is_empty() {
        let scene = scene_of(&scene_rows);
        scenes.push(scene);
    }

    scenes
}

fn scene_of(rows: &[AvdsFrame]) -> SceneGrain {
    let has_chroma = rows.iter().any(|row| {
        row.chroma_table.is_some() || row.chroma_persistence.is_some() || row.chroma_sigma.is_some()
    });

    let mut chunks = Vec::new();
    let mut chroma_chunks = Vec::new();
    for chunk_rows in rows.chunks(CHUNK_FRAMES as usize) {
        let chunk = luma_chunk(chunk_rows);
        chunks.push(chunk);

        if has_chroma {
            let chroma_chunk = chroma_chunk(chunk_rows);
            chroma_chunks.push(chroma_chunk);
        }
    }

    SceneGrain {
        first_frame: rows[0].frame,
        chunks,
        chroma_chunks,
    }
}

fn luma_chunk(rows: &[AvdsFrame]) -> GrainChunk {
    let frame_tables = joined(rows, AvdsGroup::Table, AvdsFrame::floats);
    let frame_records = joined(rows, AvdsGroup::Persistence, AvdsFrame::doubles);
    let frame_sigma = joined(rows, AvdsGroup::FrameSigma, AvdsFrame::floats);

    GrainChunk {
        frames: rows.len() as u32,
        frame_tables,
        frame_records,
        frame_sigma,
    }
}

fn chroma_chunk(rows: &[AvdsFrame]) -> GrainChunk {
    let frame_tables = joined(rows, AvdsGroup::ChromaTable, AvdsFrame::floats);
    let frame_records = joined(rows, AvdsGroup::ChromaPersistence, AvdsFrame::doubles);
    let frame_sigma = joined(rows, AvdsGroup::ChromaSigma, AvdsFrame::floats);

    GrainChunk {
        frames: rows.len() as u32,
        frame_tables,
        frame_records,
        frame_sigma,
    }
}

/// Every row's values of `group` in turn, empty when no row has the group.
fn joined<T: Copy + Default>(
    rows: &[AvdsFrame],
    group: AvdsGroup,
    values_of: impl Fn(&AvdsFrame, AvdsGroup) -> Option<&[T]>,
) -> Vec<T> {
    let Some(frame_len) = rows.iter().find_map(|row| values_of(row, group).map(<[T]>::len)) else {
        return Vec::new();
    };

    let mut joined = Vec::with_capacity(rows.len() * frame_len);
    for row in rows {
        match values_of(row, group) {
            Some(values) => joined.extend_from_slice(values),
            None => joined.resize(joined.len() + frame_len, T::default()),
        }
    }

    joined
}
