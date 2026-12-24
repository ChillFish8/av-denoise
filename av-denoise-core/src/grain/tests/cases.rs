#![cfg(any(feature = "vulkan", feature = "metal"))]

use super::synthetic::gaussian_field;
use crate::grain::consts::{
    AUTOCOV_LEN,
    CELL,
    GROUPED_AUTOCOV_LEN,
    HISTORY_ENTRY_LEN,
    HISTORY_FRAMES,
    PARTIAL_LEN,
    STRENGTH_GROUPS,
};

pub(crate) const PLAIN: Shape = Shape {
    width: 96,
    height: 64,
    step: 8,
};
/// The flat level of the channel a two-channel scene does not measure.
const OTHER_LEVEL: f32 = 0.8;
/// The std of a scene's fresh grain.
pub(crate) const SIGMA: f32 = 2.0 / 255.0;
/// Frame slots a measure or reduce writes into, the kernel's frame landing in the last one.
pub(crate) const MEASURED_SLOTS: usize = 2;

/// Measures a scene's frame, giving every strength group's summed record.
pub(crate) type MeasureRunner = fn(&Scene, bool) -> Vec<f64>;

/// Copies one neighbour's vectors into a saved entry.
pub(crate) type SaveRunner = fn(&SaveCase) -> SavedVectors;

/// Adds every cell's partial into a chunk, giving the chunk after the add.
pub(crate) type ReduceRunner = fn(&ReduceCase) -> Vec<f32>;

/// Projects every frame of a case in turn, giving the history after the last.
pub(crate) type ProjectRunner = fn(&ProjectCase) -> Vec<f32>;

/// Sums a case's lags and adds them into its record, giving the block partials and the record.
pub(crate) type PersistRunner = fn(&PersistCase) -> PersistOutput;

/// One neighbour's vectors and the saved ring entry they go to.
pub(crate) struct SaveCase {
    /// The motion blocks of one field.
    pub(crate) blocks: u32,
    /// The neighbours the fields hold.
    pub(crate) neighbours: u32,
    /// The entries of the saved ring.
    pub(crate) entries: u32,
    /// The neighbour whose vectors are copied.
    pub(crate) neighbour: u32,
    /// The saved entry they go to.
    pub(crate) entry: u32,
    /// Every neighbour's vectors, two words per block.
    pub(crate) mv: Vec<f32>,
    /// Every neighbour's confidence, one word per block.
    pub(crate) conf: Vec<f32>,
}

impl SaveCase {
    /// Counting vectors and confidence over `blocks` blocks of four neighbours, copied from
    /// neighbour 2 into entry 1 of three.
    pub(crate) fn counting(blocks: u32) -> SaveCase {
        let neighbours = 4u32;
        let mv = (0..neighbours * blocks * 2)
            .map(|i| (i as f32 - 50.0) * 0.25)
            .collect();
        let conf = (0..neighbours * blocks).map(|i| i as f32 * 0.01).collect();

        SaveCase {
            blocks,
            neighbours,
            entries: 3,
            neighbour: 2,
            entry: 1,
            mv,
            conf,
        }
    }

    pub(crate) fn saved_mv_len(&self) -> usize {
        (self.entries * self.blocks * 2) as usize
    }

    pub(crate) fn saved_conf_len(&self) -> usize {
        (self.entries * self.blocks) as usize
    }
}

/// The saved ring after a copy.
pub(crate) struct SavedVectors {
    /// Every entry's vectors.
    pub(crate) saved_mv: Vec<f32>,
    /// Every entry's confidence.
    pub(crate) saved_conf: Vec<f32>,
}

/// A frame size and the step of its motion grid.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    /// The frame width in pixels.
    pub(crate) width: u32,
    /// The frame height in pixels.
    pub(crate) height: u32,
    /// The motion grid's step in pixels.
    pub(crate) step: u32,
}

impl Shape {
    pub(crate) fn blocks_x(&self) -> u32 {
        self.width.div_ceil(self.step)
    }

    pub(crate) fn blocks_y(&self) -> u32 {
        self.height.div_ceil(self.step)
    }

    pub(crate) fn blocks(&self) -> usize {
        (self.blocks_x() * self.blocks_y()) as usize
    }

    pub(crate) fn pixels(&self) -> usize {
        (self.width * self.height) as usize
    }

    pub(crate) fn cells_x(&self) -> u32 {
        self.width / 8
    }

    pub(crate) fn cells(&self) -> usize {
        (self.cells_x() * (self.height / 8)) as usize
    }

    pub(crate) fn block_at(&self, block_x: u32, block_y: u32) -> usize {
        (block_y * self.blocks_x() + block_x) as usize
    }
}

/// One frame pair, its denoised output and its saved vectors.
pub(crate) struct Scene {
    /// The frame size and motion grid.
    pub(crate) shape: Shape,
    /// Interleaved samples per pixel.
    pub(crate) channels: u32,
    /// The channel the measurement reads.
    pub(crate) channel: u32,
    /// Whether a cell's mean must sit inside the luma band to count.
    pub(crate) luma_band: bool,
    /// The source frame `t`.
    pub(crate) source_t: Vec<f32>,
    /// The source frame `t + 1`.
    pub(crate) source_next: Vec<f32>,
    /// The denoised frame `t`.
    pub(crate) out_t: Vec<f32>,
    /// `(dx, dy)` per motion block for `t` to `t + 1`.
    pub(crate) source_mv: Vec<(f32, f32)>,
    /// The confidence of each motion block.
    pub(crate) source_conf: Vec<f32>,
}

impl Scene {
    /// The two-slot ring of `t` and `t + 1`.
    pub(crate) fn ring(&self) -> Vec<f32> {
        let mut ring = self.source_t.clone();
        ring.extend_from_slice(&self.source_next);

        ring
    }

    /// The saved vectors, two words per block.
    pub(crate) fn saved_mv(&self) -> Vec<f32> {
        self.source_mv.iter().flat_map(|&(dx, dy)| [dx, dy]).collect()
    }
}

/// Moves `values` by `shift` whole pixels, repeating the frame edge.
fn shifted(values: &[f32], shape: Shape, shift: (i32, i32)) -> Vec<f32> {
    let width = shape.width as i32;
    let height = shape.height as i32;
    let mut moved = vec![0.0f32; values.len()];

    for y in 0..height {
        for x in 0..width {
            let from_x = (x - shift.0).clamp(0, width - 1);
            let from_y = (y - shift.1).clamp(0, height - 1);
            let index = (y * width + x) as usize;
            moved[index] = values[(from_y * width + from_x) as usize];
        }
    }

    moved
}

fn add_noise(values: &[f32], sigma: f32, seed: u64, shape: Shape) -> Vec<f32> {
    let noise = gaussian_field(shape.width as usize, shape.height as usize, seed);
    values
        .iter()
        .zip(noise.iter())
        .map(|(&value, &sample)| value + sigma * sample as f32)
        .collect()
}

/// Fresh grain each frame over a flat 0.5 base, or 32x32 tiles of 0.4 and 0.6 when `tiled`.
///
/// `shift` moves the next frame's content by whole pixels, and the saved vectors follow it. The
/// output is the clean base.
pub(crate) fn scene_with(
    shape: Shape,
    shift: (i32, i32),
    tiled: bool,
    textured_cells: &[(u32, u32)],
) -> Scene {
    let width = shape.width;
    let mut base = vec![0.5f32; shape.pixels()];

    if tiled {
        for y in 0..shape.height {
            for x in 0..width {
                let odd = (x / 32 + y / 32) % 2 == 1;
                base[(y * width + x) as usize] = if odd { 0.6 } else { 0.4 };
            }
        }
    }

    for &(cell_x, cell_y) in textured_cells {
        for y in cell_y * 8..cell_y * 8 + 8 {
            for x in cell_x * 8..cell_x * 8 + 8 {
                base[(y * width + x) as usize] = if (x + y) % 2 == 0 { 0.3 } else { 0.7 };
            }
        }
    }

    let source_t = add_noise(&base, SIGMA, 1, shape);
    let moved_base = shifted(&base, shape, shift);
    let source_next = add_noise(&moved_base, SIGMA, 2, shape);
    let blocks = shape.blocks();

    Scene {
        shape,
        channels: 1,
        channel: 0,
        luma_band: true,
        source_t,
        source_next,
        out_t: base,
        source_mv: vec![(shift.0 as f32, shift.1 as f32); blocks],
        source_conf: vec![1.0; blocks],
    }
}

/// Analytic sub-pixel panning scene over `base_fn` with explicit `grain_t` and `grain_next`.
///
/// `source_t(x, y) = base_fn(x, y) + grain_t`, `source_next(x, y) = base_fn(x - shift.0, y - shift.1) + grain_next`,
/// and `out_t(x, y) = base_fn(x, y)`.
pub(crate) fn subpixel_shaded_scene(
    shape: Shape,
    shift: (f32, f32),
    base_fn: impl Fn(f32, f32) -> f32,
    grain_t: &[f32],
    grain_next: &[f32],
) -> Scene {
    let pixels = shape.pixels();
    let mut source_t = Vec::with_capacity(pixels);
    let mut source_next = Vec::with_capacity(pixels);
    let mut out_t = Vec::with_capacity(pixels);

    for y in 0..shape.height {
        for x in 0..shape.width {
            let idx = (y * shape.width + x) as usize;
            let xf = x as f32;
            let yf = y as f32;
            let base = base_fn(xf, yf);
            let shifted_base = base_fn(xf - shift.0, yf - shift.1);
            out_t.push(base);
            source_t.push(base + grain_t[idx]);
            source_next.push(shifted_base + grain_next[idx]);
        }
    }

    let blocks = shape.blocks();
    Scene {
        shape,
        channels: 1,
        channel: 0,
        luma_band: true,
        source_t,
        source_next,
        out_t,
        source_mv: vec![shift; blocks],
        source_conf: vec![1.0; blocks],
    }
}

pub(crate) fn flat_scene(shift: (i32, i32), textured_cells: &[(u32, u32)]) -> Scene {
    scene_with(PLAIN, shift, false, textured_cells)
}

/// Fresh grain over a flat base whose next frame moves by `(1, -1)`.
pub(crate) fn moving_scene(shape: Shape) -> Scene {
    scene_with(shape, (1, -1), false, &[])
}

/// Places each of `samples` on `channel` of a two-channel pixel, the other channel at [OTHER_LEVEL].
fn interleaved(samples: &[f32], channel: u32) -> Vec<f32> {
    let mut pixels = Vec::with_capacity(2 * samples.len());
    for &sample in samples {
        let mut pixel = [OTHER_LEVEL; 2];
        pixel[channel as usize] = sample;
        pixels.extend_from_slice(&pixel);
    }

    pixels
}

/// Moves a one-channel `scene` onto `channel` of a two-channel scene and measures that channel.
///
/// The other channel is flat [OTHER_LEVEL] without grain in every frame.
pub(crate) fn on_channel(scene: Scene, channel: u32, luma_band: bool) -> Scene {
    let source_t = interleaved(&scene.source_t, channel);
    let source_next = interleaved(&scene.source_next, channel);
    let out_t = interleaved(&scene.out_t, channel);

    Scene {
        channels: 2,
        channel,
        luma_band,
        source_t,
        source_next,
        out_t,
        ..scene
    }
}

/// Moves every sample of a one-channel `scene` so its flat base sits at `level`.
pub(crate) fn lowered(mut scene: Scene, level: f32) -> Scene {
    let offset = level - 0.5;
    let samples = scene
        .source_t
        .iter_mut()
        .chain(scene.source_next.iter_mut())
        .chain(scene.out_t.iter_mut());
    for sample in samples {
        *sample += offset;
    }

    scene
}

/// Every cell's partial after one measure.
pub(crate) struct MeasureOutput {
    /// Every cell's partial.
    pub(crate) partials: Vec<f32>,
}

/// Every cell's partial and the chunk the reduce adds them into.
pub(crate) struct ReduceCase {
    /// Every cell's partial.
    pub(crate) partials: Vec<f32>,
    /// The chunk before the add, [MEASURED_SLOTS] slots of grouped records.
    pub(crate) chunk_start: Vec<f32>,
    /// The first value of the slot the add goes to.
    pub(crate) record_offset: u32,
    /// The cells whose partials are added.
    pub(crate) cells: u32,
}

impl ReduceCase {
    /// Partials of `cells` cells spread over the top `groups_used` strength groups, added into the
    /// last of a counting chunk's slots.
    ///
    /// Every lane is a multiple of 0.25, so every sum is exact.
    pub(crate) fn spread(cells: usize, groups_used: usize) -> ReduceCase {
        let lane_value = |cell: usize, lane: usize| ((cell + lane) % 17) as f32 * 0.25;

        ReduceCase::with_lanes(cells, groups_used, lane_value)
    }

    fn with_lanes(cells: usize, groups_used: usize, lane_value: impl Fn(usize, usize) -> f32) -> ReduceCase {
        let mut partials = Vec::with_capacity(cells * PARTIAL_LEN);
        for cell in 0..cells {
            for lane in 0..AUTOCOV_LEN {
                let value = lane_value(cell, lane);
                partials.push(value);
            }

            let group = (cell * 7) % groups_used + (STRENGTH_GROUPS - groups_used);
            partials.push(group as f32);
        }

        let chunk_len = MEASURED_SLOTS * GROUPED_AUTOCOV_LEN;
        let chunk_start = (0..chunk_len).map(|lane| lane as f32).collect();

        ReduceCase {
            partials,
            chunk_start,
            record_offset: GROUPED_AUTOCOV_LEN as u32,
            cells: cells as u32,
        }
    }
}

/// The size of one measured plane.
#[derive(Clone, Copy)]
pub(crate) struct Plane {
    /// The plane width in pixels.
    pub(crate) width: u32,
    /// The plane height in pixels.
    pub(crate) height: u32,
}

impl Plane {
    pub(crate) fn pixels(&self) -> usize {
        (self.width * self.height) as usize
    }

    pub(crate) fn cells_x(&self) -> u32 {
        self.width / CELL
    }

    pub(crate) fn cells(&self) -> usize {
        (self.cells_x() * (self.height / CELL)) as usize
    }

    pub(crate) fn history_len(&self) -> usize {
        HISTORY_FRAMES as usize * self.cells() * HISTORY_ENTRY_LEN
    }
}

/// One frame projected into a history slot.
pub(crate) struct ProjectFrame {
    /// The source frame.
    pub(crate) source: Vec<f32>,
    /// The denoised frame.
    pub(crate) denoised: Vec<f32>,
    /// The history slot the projections go to.
    pub(crate) slot: u32,
}

/// Frames projected in turn into one zeroed history.
pub(crate) struct ProjectCase {
    /// The size of the projected plane.
    pub(crate) plane: Plane,
    /// Interleaved samples per pixel.
    pub(crate) channels: u32,
    /// The channel the projection reads.
    pub(crate) channel: u32,
    /// Whether a flat cell's mean must sit inside the luma band.
    pub(crate) luma_band: bool,
    /// The frames, projected in order.
    pub(crate) frames: Vec<ProjectFrame>,
}

impl ProjectCase {
    /// One luma frame projected into `slot`.
    pub(crate) fn luma(plane: Plane, source: &[f32], denoised: &[f32], slot: u32) -> ProjectCase {
        let frame = ProjectFrame {
            source: source.to_vec(),
            denoised: denoised.to_vec(),
            slot,
        };

        ProjectCase {
            plane,
            channels: 1,
            channel: 0,
            luma_band: true,
            frames: vec![frame],
        }
    }
}

/// The persistence sums of one history slot at every luma lag, added into a zeroed record.
pub(crate) struct PersistCase {
    /// The size of the plane the history covers.
    pub(crate) plane: Plane,
    /// Every history slot's entries.
    pub(crate) history: Vec<f32>,
    /// The history slot of the newest frame.
    pub(crate) now_slot: u32,
    /// The lags summed, from lag 1.
    pub(crate) lags: u32,
    /// The frame's first value in the record.
    pub(crate) record_offset: u32,
    /// Values in the whole record.
    pub(crate) record_len: usize,
}

/// The block partials and the record after a persist and its reduce.
pub(crate) struct PersistOutput {
    /// Each lag's sums per block of cells.
    #[expect(dead_code, reason = "populated by persist runner")]
    pub(crate) partials: Vec<f32>,
    /// The record after the add.
    pub(crate) record: Vec<f32>,
}
