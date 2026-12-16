use std::f64::consts::PI;

use crate::collab::geometry::CELL_SIZE;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::noise::scene::cells::cell_fields::{
    CB,
    CR,
    DETAIL,
    FIELDS,
    GRADIENT,
    LAG1,
    LAG2,
    LEVEL,
    LOOKS,
    LUMA,
    LUMA_MAX,
    LUMA_MIN,
    MOTION,
};

/// Pixels either side of a cell on its shift tile.
const SHIFT_MARGIN: i32 = 8;

/// The side of the shift tile, odd so the phase shift keeps the samples real.
const SHIFT_TILE: usize = CELL_SIZE as usize + 2 * SHIFT_MARGIN as usize + 1;

/// The expected repeat residual as a share of `2 * level`.
const REPEAT_FLOOR: f64 = 0.1;

/// The largest 8-bit code, the scale of every reading.
const CODE_SCALE: f64 = 255.0;

/// The Cb and Cr every reading holds.
const CHROMA_NEUTRAL: f64 = 128.0;

const CELL: usize = CELL_SIZE as usize;
const CELL_PIXELS: usize = CELL * CELL;

/// One member of a host stack, with its lag's field on the fine grid.
#[derive(Debug, Clone)]
pub(super) struct HostMember {
    pub lag: i32,
    pub plane: Vec<f32>,
    pub vectors: Vec<[i32; 2]>,
    pub offsets: Vec<[f32; 2]>,
    pub cut: bool,
}

/// A centre frame and its members, each plane between 0 and 1.
#[derive(Debug, Clone)]
pub(super) struct HostStack {
    pub width: u32,
    pub height: u32,
    pub centre: Vec<f32>,
    pub members: Vec<HostMember>,
}

/// Subsampling and interleaved channel layout for host cell reference readings.
#[derive(Debug, Clone, Copy)]
pub(super) struct HostSampling {
    pub vector_width: u32,
    pub vector_height: u32,
    pub shift_x: u32,
    pub shift_y: u32,
    pub channel_stride: u32,
    pub channel_offset: u32,
}

impl HostStack {
    pub(super) fn grid(&self) -> PassGrid {
        PassGrid::for_level(self.width, self.height, &FINE)
    }

    fn sample_channel(&self, plane: &[f32], x: i32, y: i32, stride: u32, offset: u32) -> f64 {
        let clamped_x = x.clamp(0, self.width as i32 - 1) as usize;
        let clamped_y = y.clamp(0, self.height as i32 - 1) as usize;
        let pixel = clamped_y * self.width as usize + clamped_x;
        let index = pixel * stride as usize + offset as usize;

        f64::from(plane[index]) * CODE_SCALE
    }
}

/// The signed DFT frequency of bin `bin` on a tile of `size`, as numpy's `fftfreq`.
fn frequency(bin: usize, size: usize) -> f64 {
    let signed = if bin <= size / 2 {
        bin as f64
    } else {
        bin as f64 - size as f64
    };

    signed / size as f64
}

/// Moves a row of samples by `shift` through a DFT phase shift, keeping the real part.
fn shift_row(row: &[f64], shift: f64) -> Vec<f64> {
    let size = row.len();
    let mut spectrum = vec![(0.0, 0.0); size];
    for (bin, value) in spectrum.iter_mut().enumerate() {
        let mut real = 0.0;
        let mut imaginary = 0.0;
        for (position, sample) in row.iter().enumerate() {
            let angle = -2.0 * PI * (bin * position) as f64 / size as f64;
            real += sample * angle.cos();
            imaginary += sample * angle.sin();
        }

        let phase = 2.0 * PI * frequency(bin, size) * shift;
        let (phase_sin, phase_cos) = phase.sin_cos();
        *value = (
            real * phase_cos - imaginary * phase_sin,
            real * phase_sin + imaginary * phase_cos,
        );
    }

    (0..size)
        .map(|position| {
            let mut total = 0.0;
            for (bin, (real, imaginary)) in spectrum.iter().enumerate() {
                let angle = 2.0 * PI * (bin * position) as f64 / size as f64;
                total += real * angle.cos() - imaginary * angle.sin();
            }

            total / size as f64
        })
        .collect()
}

/// The cell at `(origin_x, origin_y)` of `plane`, moved by `vector` and phase shifted by `offset`.
///
/// It is a port of `shifted_blocks` in the blur-stack probes, on one tile.
fn shifted_cell(
    stack: &HostStack,
    plane: &[f32],
    stride: u32,
    channel_offset: u32,
    origin: [i32; 2],
    vector: [i32; 2],
    offset: [f32; 2],
) -> Vec<f64> {
    let tile_x = origin[0] + vector[0] - SHIFT_MARGIN;
    let tile_y = origin[1] + vector[1] - SHIFT_MARGIN;
    let mut tile = vec![0.0; SHIFT_TILE * SHIFT_TILE];
    for row in 0..SHIFT_TILE {
        for column in 0..SHIFT_TILE {
            let x = tile_x + column as i32;
            let y = tile_y + row as i32;
            tile[row * SHIFT_TILE + column] = stack.sample_channel(plane, x, y, stride, channel_offset);
        }
    }

    let shift_x = f64::from(offset[0]);
    let shift_y = f64::from(offset[1]);
    for row in 0..SHIFT_TILE {
        let span = row * SHIFT_TILE..(row + 1) * SHIFT_TILE;
        let samples = &tile[span.clone()];
        let moved = shift_row(samples, shift_x);
        tile[span].copy_from_slice(&moved);
    }

    for column in 0..SHIFT_TILE {
        let samples: Vec<f64> = (0..SHIFT_TILE)
            .map(|row| tile[row * SHIFT_TILE + column])
            .collect();
        let moved = shift_row(&samples, shift_y);
        for (row, value) in moved.into_iter().enumerate() {
            tile[row * SHIFT_TILE + column] = value;
        }
    }

    let margin = SHIFT_MARGIN as usize;
    let mut cell = Vec::with_capacity(CELL_PIXELS);
    for row in 0..CELL {
        let start = (row + margin) * SHIFT_TILE + margin;
        cell.extend_from_slice(&tile[start..start + CELL]);
    }

    cell
}

/// The median of `values`, NaN when there are none.
fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }

    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let half = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        return sorted[half];
    }

    (sorted[half - 1] + sorted[half]) / 2.0
}

fn demeaned_samples(samples: &[f64]) -> Vec<f64> {
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    samples.iter().map(|sample| sample - mean).collect()
}

fn mean_squared_difference(first: &[f64], second: &[f64]) -> f64 {
    let total: f64 = first
        .iter()
        .zip(second)
        .map(|(left, right)| (left - right).powi(2))
        .sum();

    total / (first.len() - 1) as f64
}

/// One live frame of a cell stack.
struct Frame {
    lag: i32,
    samples: Vec<f64>,
}

/// The index of the live frame next to `frames[index]` towards the centre, which is frame 0.
fn towards_centre(frames: &[Frame], index: usize) -> usize {
    let lag = frames[index].lag;
    let mut best = 0;
    let mut best_distance = 0;
    for (other, frame) in frames.iter().enumerate() {
        let same_side = frame.lag * lag > 0;
        let distance = frame.lag.unsigned_abs();
        if same_side && distance < lag.unsigned_abs() && distance > best_distance {
            best = other;
            best_distance = distance;
        }
    }

    best
}

/// Half the mean squared difference of the frames `gap` apart, NaN with no such pair.
fn lag_energy(frames: &[Frame], gap: u32) -> f64 {
    let mut total = 0.0;
    let mut pairs = 0;
    for (index, first) in frames.iter().enumerate() {
        for second in &frames[index + 1..] {
            if first.lag.abs_diff(second.lag) == gap {
                total += mean_squared_difference(&first.samples, &second.samples) / 2.0;
                pairs += 1;
            }
        }
    }

    if pairs == 0 {
        return f64::NAN;
    }

    total / f64::from(pairs)
}

/// The group of each frame, merging a repeat into the frame it repeats, and the group count.
fn merge_repeats(frames: &[Frame]) -> (Vec<usize>, usize) {
    let centre = &frames[0].samples;
    let centre_differences: Vec<f64> = frames[1..]
        .iter()
        .map(|frame| mean_squared_difference(&frame.samples, centre))
        .collect();
    let level = median(&centre_differences) / 2.0;
    let share = REPEAT_FLOOR * (1.0 / REPEAT_FLOOR).ln() / (1.0 - REPEAT_FLOOR);
    let threshold = 2.0 * level * share;

    let mut order: Vec<usize> = (1..frames.len()).collect();
    order.sort_by_key(|index| frames[*index].lag.unsigned_abs());

    let mut groups = vec![0; frames.len()];
    let mut count = 1;
    for index in order {
        let neighbour = towards_centre(frames, index);
        let difference = mean_squared_difference(&frames[index].samples, &frames[neighbour].samples);
        if difference <= threshold {
            groups[index] = groups[neighbour];
            continue;
        }

        groups[index] = count;
        count += 1;
    }

    (groups, count)
}

/// The per-pixel variance of the group means, `ddof = 1`, averaged over the cell.
fn group_level(frames: &[Frame], groups: &[usize], count: usize) -> f64 {
    if count < 2 {
        return f64::NAN;
    }

    let mut total = 0.0;
    for pixel in 0..CELL_PIXELS {
        let mut sums = vec![0.0; count];
        let mut members = vec![0.0; count];
        for (frame, group) in frames.iter().zip(groups) {
            sums[*group] += frame.samples[pixel];
            members[*group] += 1.0;
        }

        let means: Vec<f64> = sums.iter().zip(&members).map(|(sum, size)| sum / size).collect();
        let average = means.iter().sum::<f64>() / count as f64;
        let spread: f64 = means.iter().map(|mean| (mean - average).powi(2)).sum();
        total += spread / (count - 1) as f64;
    }

    total / (CELL_PIXELS - 1) as f64
}

/// The gradient of `samples` along one axis at `position`, as numpy's `gradient`.
fn axis_gradient(at: impl Fn(usize) -> f64, position: usize) -> f64 {
    if position == 0 {
        return at(1) - at(0);
    }

    if position == CELL - 1 {
        return at(CELL - 1) - at(CELL - 2);
    }

    (at(position + 1) - at(position - 1)) / 2.0
}

/// The mean squared gradient and the mean squared high pass of a cell's centre frame.
fn texture(pixels: &[f64]) -> (f64, f64) {
    let at = |x: i64, y: i64| {
        let clamped_x = x.clamp(0, CELL as i64 - 1) as usize;
        let clamped_y = y.clamp(0, CELL as i64 - 1) as usize;
        pixels[clamped_y * CELL + clamped_x]
    };

    let mut gradient = 0.0;
    let mut detail = 0.0;
    for y in 0..CELL {
        for x in 0..CELL {
            let along_x = axis_gradient(|column| pixels[y * CELL + column], x);
            let along_y = axis_gradient(|row| pixels[row * CELL + x], y);
            gradient += along_x * along_x + along_y * along_y;

            let mut box_total = 0.0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    box_total += at(x as i64 + dx, y as i64 + dy);
                }
            }

            let high_pass = pixels[y * CELL + x] - box_total / 9.0;
            detail += high_pass * high_pass;
        }
    }

    (gradient / CELL_PIXELS as f64, detail / CELL_PIXELS as f64)
}

/// Reads one cell with `sampling`, [FIELDS] values.
fn read_cell_sampled(
    stack: &HostStack,
    sampling: HostSampling,
    cell_x: u32,
    cell_y: u32,
) -> [f32; FIELDS as usize] {
    let grid = PassGrid::for_level(sampling.vector_width, sampling.vector_height, &FINE);
    let step_x = 2_u32 << sampling.shift_x;
    let step_y = 2_u32 << sampling.shift_y;
    let block_x = (cell_x * step_x).min(grid.blocks_x - 1);
    let block_y = (cell_y * step_y).min(grid.blocks_y - 1);
    let block = (block_y * grid.blocks_x + block_x) as usize;
    let origin = [(cell_x * CELL_SIZE) as i32, (cell_y * CELL_SIZE) as i32];
    let scale_x = f64::from(1_u32 << sampling.shift_x);
    let scale_y = f64::from(1_u32 << sampling.shift_y);

    let centre = shifted_cell(
        stack,
        &stack.centre,
        sampling.channel_stride,
        sampling.channel_offset,
        origin,
        [0, 0],
        [0.0, 0.0],
    );
    let mut frames = vec![Frame {
        lag: 0,
        samples: centre,
    }];
    let mut speeds = Vec::new();
    for member in stack.members.iter().filter(|member| !member.cut) {
        let vector = member.vectors[block];
        let offset = member.offsets[block];
        let moved_x = (f64::from(vector[0]) + f64::from(offset[0])) / scale_x;
        let moved_y = (f64::from(vector[1]) + f64::from(offset[1])) / scale_y;
        let whole_x = moved_x.round_ties_even() as i32;
        let whole_y = moved_y.round_ties_even() as i32;
        let frac_x = (moved_x - f64::from(whole_x)) as f32;
        let frac_y = (moved_y - f64::from(whole_y)) as f32;
        let samples = shifted_cell(
            stack,
            &member.plane,
            sampling.channel_stride,
            sampling.channel_offset,
            origin,
            [whole_x, whole_y],
            [frac_x, frac_y],
        );
        frames.push(Frame {
            lag: member.lag,
            samples,
        });

        let distance = f64::from(member.lag.unsigned_abs());
        let speed = moved_x.hypot(moved_y) / distance;
        speeds.push(speed);
    }

    let demeaned_frames: Vec<Frame> = frames
        .iter()
        .map(|frame| Frame {
            lag: frame.lag,
            samples: demeaned_samples(&frame.samples),
        })
        .collect();

    let (groups, looks) = merge_repeats(&demeaned_frames);
    let level = group_level(&demeaned_frames, &groups, looks);
    let mean: Vec<f64> = (0..CELL_PIXELS)
        .map(|pixel| {
            let total: f64 = frames.iter().map(|frame| frame.samples[pixel]).sum();
            total / frames.len() as f64
        })
        .collect();
    let (gradient, detail) = texture(&frames[0].samples);

    let mut reading = [0.0f32; FIELDS as usize];
    reading[LEVEL as usize] = level as f32;
    reading[GRADIENT as usize] = gradient as f32;
    reading[DETAIL as usize] = detail as f32;
    reading[MOTION as usize] = median(&speeds) as f32;
    reading[LAG1 as usize] = lag_energy(&demeaned_frames, 1) as f32;
    reading[LAG2 as usize] = lag_energy(&demeaned_frames, 2) as f32;
    reading[LUMA as usize] = (mean.iter().sum::<f64>() / CELL_PIXELS as f64) as f32;
    reading[LUMA_MIN as usize] = mean.iter().copied().fold(f64::INFINITY, f64::min) as f32;
    reading[LUMA_MAX as usize] = mean.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
    reading[CB as usize] = CHROMA_NEUTRAL as f32;
    reading[CR as usize] = CHROMA_NEUTRAL as f32;
    reading[LOOKS as usize] = looks as f32;

    reading
}

/// Every cell's reading in row order, a port of `real_cells.py` on given fields.
pub(super) fn host_cell_readings(stack: &HostStack) -> Vec<[f32; FIELDS as usize]> {
    let sampling = HostSampling {
        vector_width: stack.width,
        vector_height: stack.height,
        shift_x: 0,
        shift_y: 0,
        channel_stride: 1,
        channel_offset: 0,
    };

    host_cell_readings_sampled(stack, sampling)
}

/// Every cell's reading in row order using subsampled vectors and an interleaved channel stride.
pub(super) fn host_cell_readings_sampled(
    stack: &HostStack,
    sampling: HostSampling,
) -> Vec<[f32; FIELDS as usize]> {
    let cells_x = stack.width.div_ceil(CELL_SIZE);
    let cells_y = stack.height.div_ceil(CELL_SIZE);
    let mut readings = Vec::with_capacity((cells_x * cells_y) as usize);
    for cell_y in 0..cells_y {
        for cell_x in 0..cells_x {
            let reading = read_cell_sampled(stack, sampling, cell_x, cell_y);
            readings.push(reading);
        }
    }

    readings
}
