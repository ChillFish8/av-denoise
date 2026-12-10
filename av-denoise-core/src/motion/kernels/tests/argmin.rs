use crate::motion::kernels::coarse_match_threads;
use crate::motion::tests::runner::{
    COARSE_PROFILES,
    CoarseJob,
    CoarseProfile,
    CoarseShape,
    CubeclRunner,
    FineJob,
    FineShape,
    MatchRunner,
};
use crate::tune::tests::fixtures::hashed_unit;

/// A cube that fills no plane, so the kernels take their serial scan.
///
/// Production takes that scan on a device whose planes are wider than its cube.
const SERIAL_SCAN_THREADS: u32 = 16;

const WIDTH: u32 = 70;
const HEIGHT: u32 = 45;

/// The block size, block spacing and search radius of one fine block match.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shape {
    /// The side of one block in pixels.
    pub blksize: u32,
    /// The pixels between blocks.
    pub step: u32,
    /// How far the search reaches either side of its seed.
    pub search_radius: u32,
    /// Whether the search writes its SADs, as production does at this shape.
    pub write_sad: bool,
}

/// The fine shapes production launches.
///
/// The camera producer matches 16-pixel blocks at radius 4 and writes their SADs. The motion
/// refine matches 8-pixel blocks at radius 1, with fewer candidates than the cube has threads.
pub(crate) const FINE_SHAPES: [Shape; 2] = [PRODUCER_SHAPE, REFINE_SHAPE];

/// The camera producer's fine shape.
pub(crate) const PRODUCER_SHAPE: Shape = Shape {
    blksize: 16,
    step: 8,
    search_radius: 4,
    write_sad: true,
};

/// The motion refine's fine shape.
const REFINE_SHAPE: Shape = Shape {
    blksize: 8,
    step: 4,
    search_radius: 1,
    write_sad: false,
};

/// Neighbours each argmin launch covers on z, each matching its own frame.
const NEIGHBOURS: usize = 3;

/// The frame slot each neighbour's frame sits in, out of order so a wrong slot lookup shows.
const NEIGHBOUR_SLOTS: [u32; NEIGHBOURS] = [2, 0, 3];

/// The frame slot the centre frame sits in.
const CENTRE_SLOT: u32 = 1;

/// Frame slots in the buffer, the centre's included.
const SLOT_COUNT: usize = NEIGHBOURS + 1;

/// How far each periodic neighbour is shifted. None is a multiple of the 4x4 tile.
const PERIODIC_SHIFTS: [(i32, i32); NEIGHBOURS] = [(2, 1), (1, 3), (3, 2)];

/// How far each textured neighbour is shifted.
const TEXTURED_SHIFTS: [(i32, i32); NEIGHBOURS] = [(3, -2), (-2, 3), (1, 1)];

/// The content the frames of a case hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Content {
    /// Every frame flat at its own level, so every SAD of a block ties.
    Flat,
    /// A 4x4 tile repeated, with each neighbour shifted by its [PERIODIC_SHIFTS] entry, so several
    /// offsets share the lowest SAD and the zero offset is not among them.
    Periodic,
    /// Distinct values, with each neighbour shifted by its [TEXTURED_SHIFTS] entry and lightly
    /// perturbed.
    Textured,
}

/// The centre frame and one frame per neighbour.
fn frames(content: Content) -> (Vec<f32>, Vec<Vec<f32>>) {
    let pixels = WIDTH * HEIGHT;

    match content {
        Content::Flat => {
            let centre = vec![0.25f32; pixels as usize];
            let neighbours = (0..NEIGHBOURS)
                .map(|neighbour| {
                    let level = 0.3 + 0.05 * neighbour as f32;
                    vec![level; pixels as usize]
                })
                .collect();
            (centre, neighbours)
        },
        Content::Periodic => {
            let tile: Vec<f32> = (0..16).map(|index| hashed_unit(index, 21)).collect();
            let sample = |x: i32, y: i32| {
                let tile_x = x.rem_euclid(4) as usize;
                let tile_y = y.rem_euclid(4) as usize;
                tile[tile_y * 4 + tile_x]
            };
            let shifted = |shift: (i32, i32)| -> Vec<f32> {
                (0..pixels)
                    .map(|index| {
                        let x = (index % WIDTH) as i32;
                        let y = (index / WIDTH) as i32;
                        sample(x - shift.0, y - shift.1)
                    })
                    .collect()
            };
            let centre = shifted((0, 0));
            let neighbours = PERIODIC_SHIFTS.into_iter().map(shifted).collect();
            (centre, neighbours)
        },
        Content::Textured => {
            let centre: Vec<f32> = (0..pixels).map(|index| hashed_unit(index, 22)).collect();
            let shifted = |(neighbour, shift): (usize, (i32, i32))| -> Vec<f32> {
                let perturbation_seed = 23 + neighbour as u32;

                (0..pixels)
                    .map(|index| {
                        let x = (index % WIDTH) as i32;
                        let y = (index / WIDTH) as i32;
                        let source_x = (x - shift.0).clamp(0, WIDTH as i32 - 1) as u32;
                        let source_y = (y - shift.1).clamp(0, HEIGHT as i32 - 1) as u32;
                        let source = centre[(source_y * WIDTH + source_x) as usize];
                        let perturbation = (hashed_unit(index, perturbation_seed) - 0.5) * 0.02;
                        source + perturbation
                    })
                    .collect()
            };
            let neighbours = TEXTURED_SHIFTS.into_iter().enumerate().map(shifted).collect();
            (centre, neighbours)
        },
    }
}

/// The block size, spacing and search radius of a search, as the SAD scan reads them.
#[derive(Debug, Clone, Copy)]
struct Window {
    /// The side of one block in pixels.
    blksize: u32,
    /// The pixels between blocks.
    step: u32,
    /// How far the search reaches either side of its centre.
    search_radius: u32,
}

impl From<Shape> for Window {
    fn from(shape: Shape) -> Window {
        Window {
            blksize: shape.blksize,
            step: shape.step,
            search_radius: shape.search_radius,
        }
    }
}

impl From<CoarseProfile> for Window {
    fn from(profile: CoarseProfile) -> Window {
        Window {
            blksize: profile.blksize,
            step: profile.step,
            search_radius: profile.search_radius,
        }
    }
}

fn blocks_x(window: Window) -> u32 {
    WIDTH.div_ceil(window.step)
}

fn blocks_y(window: Window) -> u32 {
    HEIGHT.div_ceil(window.step)
}

/// Seeds between -6 and 6 that vary by block.
fn seeds(window: Window) -> Vec<i32> {
    let blocks = blocks_x(window) * blocks_y(window);
    (0..2 * blocks).map(|index| (index % 13) as i32 - 6).collect()
}

/// Clamps a coordinate into the frame, as the kernels clamp their reads.
fn clamp_coord(value: i32, limit: u32) -> u32 {
    value.clamp(0, limit as i32 - 1) as u32
}

/// Every candidate's SAD for one block, row-major over the window.
///
/// Each SAD sums its pixels one block row at a time, the order the kernels use, so every sum rounds
/// the same way and matches the GPU bit for bit.
fn block_sads(
    centre: &[f32],
    neighbour: &[f32],
    origin: (i32, i32),
    window_origin: (i32, i32),
    window: Window,
) -> Vec<f32> {
    let side = 2 * window.search_radius + 1;
    let mut sads = Vec::with_capacity((side * side) as usize);

    for dy in 0..side {
        for dx in 0..side {
            let mut sad = 0.0f32;

            for iy in 0..window.blksize {
                for ix in 0..window.blksize {
                    let centre_x = clamp_coord(origin.0 + ix as i32, WIDTH);
                    let centre_y = clamp_coord(origin.1 + iy as i32, HEIGHT);
                    let neighbour_x = clamp_coord(window_origin.0 + (dx + ix) as i32, WIDTH);
                    let neighbour_y = clamp_coord(window_origin.1 + (dy + iy) as i32, HEIGHT);
                    let centre_value = centre[(centre_y * WIDTH + centre_x) as usize];
                    let neighbour_value = neighbour[(neighbour_y * WIDTH + neighbour_x) as usize];
                    let difference = centre_value - neighbour_value;
                    sad += difference.abs();
                }
            }

            sads.push(sad);
        }
    }

    sads
}

/// A row-major scan that keeps the first strictly lower SAD, starting from `1.0e30`.
fn serial_argmin(sads: &[f32]) -> Option<usize> {
    let mut best_sad = 1.0e30f32;
    let mut best = None;

    for (index, &sad) in sads.iter().enumerate() {
        if sad < best_sad {
            best_sad = sad;
            best = Some(index);
        }
    }

    best
}

/// The vector the serial scan picks, offset from `seed`, and its SAD.
///
/// A tie at the window centre goes back to `seed`.
fn expected_vector(sads: &[f32], seed: (i32, i32), search_radius: u32) -> ((i32, i32), f32) {
    let side = (2 * search_radius + 1) as usize;
    let radius = search_radius as i32;
    let centre_sad = sads[search_radius as usize * side + search_radius as usize];
    let winner = serial_argmin(sads);
    let mut best = seed;
    let mut best_sad = 1.0e30f32;

    if let Some(index) = winner {
        best_sad = sads[index];
        let offset_x = (index % side) as i32 - radius;
        let offset_y = (index / side) as i32 - radius;
        best = (seed.0 + offset_x, seed.1 + offset_y);
    }

    if centre_sad <= best_sad {
        best = seed;
        best_sad = centre_sad;
    }

    (best, best_sad)
}

/// The values in the buffer between one frame slot's last pixel and the next slot.
const SLOT_PADDING: u32 = 7;

/// The values before the coarse level in its buffer.
const LEVEL_OFFSET: u32 = 1000;

/// Fills every value outside a frame, so a read that strays from its frame shows in the SADs.
const POISON: f32 = 1.0e6;

/// The values between frame slots.
const SLOT_PIXELS: u32 = WIDTH * HEIGHT + SLOT_PADDING;

/// Lays out `centre` at [CENTRE_SLOT] and each neighbour at its [NEIGHBOUR_SLOTS] entry.
///
/// The slots start after `level_offset` values, and every value outside a frame holds [POISON].
fn slot_frames(centre: &[f32], neighbours: &[Vec<f32>], level_offset: u32) -> Vec<f32> {
    let pixels = centre.len();
    let slot_pixels = SLOT_PIXELS as usize;
    let level_offset = level_offset as usize;
    let mut frames = vec![POISON; level_offset + slot_pixels * SLOT_COUNT];
    let centre_start = level_offset + CENTRE_SLOT as usize * slot_pixels;
    frames[centre_start..centre_start + pixels].copy_from_slice(centre);

    for (neighbour, &slot) in neighbours.iter().zip(NEIGHBOUR_SLOTS.iter()) {
        let start = level_offset + slot as usize * slot_pixels;
        frames[start..start + pixels].copy_from_slice(neighbour);
    }

    frames
}

/// Each neighbour's field and, when the search writes them, its winning SADs.
#[derive(Debug, Default)]
struct FineFields {
    /// Each neighbour's motion field.
    vectors: Vec<Vec<i32>>,
    /// Each neighbour's winning SAD per block, or nothing when the search writes no SADs.
    sads: Vec<Vec<f32>>,
}

/// Runs the fine search of `shape` over [NEIGHBOURS] neighbours and reads back what it writes.
fn run_fine(runner: &dyn MatchRunner, content: Content, shape: Shape) -> FineFields {
    let window = Window::from(shape);
    let (centre, neighbours) = frames(content);
    let frames = slot_frames(&centre, &neighbours, 0);
    let seeds = seeds(window);
    let mv_stride = seeds.len();
    let field = seeds.repeat(NEIGHBOURS);
    let blocks = blocks_x(window) * blocks_y(window);
    let sad = vec![f32::NAN; 2 * NEIGHBOURS * blocks as usize];

    let job = FineJob {
        shape: FineShape {
            width: WIDTH,
            height: HEIGHT,
            blksize: shape.blksize,
            step: shape.step,
            search_radius: shape.search_radius,
        },
        frames: &frames,
        slot_pixels: SLOT_PIXELS,
        centre_slot: CENTRE_SLOT,
        neighbour_slots: &NEIGHBOUR_SLOTS,
        mv_stride: mv_stride as u32,
        conf_stride: blocks,
        field: &field,
        use_seed: true,
        predictions: None,
        write_sad: shape.write_sad,
        sad: shape.write_sad.then_some(sad.as_slice()),
    };

    let output = runner.fine(&job);
    let vectors = output.vectors.chunks(mv_stride).map(<[i32]>::to_vec).collect();
    let winning_sads = &output.sad[..output.sad.len() / 2];
    let sads = winning_sads
        .chunks(blocks as usize)
        .map(<[f32]>::to_vec)
        .collect();

    FineFields { vectors, sads }
}

/// Each neighbour's field and winning SADs from the serial scan against its own frame.
fn expected_fine(content: Content, shape: Shape) -> FineFields {
    let (centre, neighbours) = frames(content);
    let mut fields = FineFields::default();

    for neighbour in &neighbours {
        let (vectors, sads) = expected_fine_field(&centre, neighbour, shape);
        fields.vectors.push(vectors);

        if shape.write_sad {
            fields.sads.push(sads);
        }
    }

    fields
}

/// One neighbour's field and the winning SAD of each block.
fn expected_fine_field(centre: &[f32], neighbour: &[f32], shape: Shape) -> (Vec<i32>, Vec<f32>) {
    let window = Window::from(shape);
    let seeds = seeds(window);
    let columns = blocks_x(window);
    let rows = blocks_y(window);
    let radius = shape.search_radius as i32;
    let mut field = Vec::with_capacity(seeds.len());
    let mut winning_sads = Vec::with_capacity(seeds.len() / 2);

    for block_row in 0..rows {
        for block_col in 0..columns {
            let block = (block_row * columns + block_col) as usize;
            let seed = (seeds[2 * block], seeds[2 * block + 1]);
            let origin = ((block_col * shape.step) as i32, (block_row * shape.step) as i32);
            let window_origin = (origin.0 + seed.0 - radius, origin.1 + seed.1 - radius);
            let sads = block_sads(centre, neighbour, origin, window_origin, window);
            let ((vector_x, vector_y), winning_sad) = expected_vector(&sads, seed, shape.search_radius);
            field.push(vector_x);
            field.push(vector_y);
            winning_sads.push(winning_sad);
        }
    }

    (field, winning_sads)
}

/// Runs the coarse search of `profile` over [NEIGHBOURS] neighbours and returns each neighbour's
/// field.
///
/// The level is the frame and the fine grid sits `scale` times further apart, so each coarse block
/// seeds only the fine block at its own position.
fn run_coarse(runner: &dyn MatchRunner, content: Content, profile: CoarseProfile) -> Vec<Vec<i32>> {
    let window = Window::from(profile);
    let (centre, neighbours) = frames(content);
    let frames = slot_frames(&centre, &neighbours, LEVEL_OFFSET);
    let columns = blocks_x(window);
    let rows = blocks_y(window);
    let mv_stride = (2 * columns * rows) as usize;
    let field = vec![0i32; mv_stride * NEIGHBOURS];
    let predictions = profile.identity_predictions(NEIGHBOURS);

    let job = CoarseJob {
        shape: CoarseShape {
            level_width: WIDTH,
            level_height: HEIGHT,
            blksize: profile.blksize,
            step: profile.step,
            search_radius: profile.search_radius,
            scale: profile.scale,
            fine_blocks_x: columns,
            fine_blocks_y: rows,
            fine_step: profile.step * profile.scale,
        },
        frames: &frames,
        level_offset: LEVEL_OFFSET,
        slot_pixels: SLOT_PIXELS,
        centre_slot: CENTRE_SLOT,
        neighbour_slots: &NEIGHBOUR_SLOTS,
        mv_stride: mv_stride as u32,
        field: &field,
        predictions: predictions.as_deref(),
    };

    let output = runner.coarse(&job);
    output.chunks(mv_stride).map(<[i32]>::to_vec).collect()
}

/// Each neighbour's field from the serial scan against that neighbour's own frame.
fn expected_coarse(content: Content, profile: CoarseProfile) -> Vec<Vec<i32>> {
    let (centre, neighbours) = frames(content);

    neighbours
        .iter()
        .map(|neighbour| expected_coarse_field(&centre, neighbour, profile))
        .collect()
}

fn expected_coarse_field(centre: &[f32], neighbour: &[f32], profile: CoarseProfile) -> Vec<i32> {
    let window = Window::from(profile);
    let radius = profile.search_radius as i32;
    let scale = profile.scale as i32;
    let mut field = Vec::new();

    for block_row in 0..blocks_y(window) {
        for block_col in 0..blocks_x(window) {
            let origin = (
                (block_col * profile.step) as i32,
                (block_row * profile.step) as i32,
            );
            let window_origin = (origin.0 - radius, origin.1 - radius);
            let sads = block_sads(centre, neighbour, origin, window_origin, window);
            let ((vector_x, vector_y), _) = expected_vector(&sads, (0, 0), profile.search_radius);
            field.push(vector_x * scale);
            field.push(vector_y * scale);
        }
    }

    field
}

fn assert_fields_match(label: &str, fields: &[Vec<i32>], expected: &[Vec<i32>]) {
    assert_eq!(fields.len(), expected.len());

    let pairs = fields.iter().zip(expected.iter()).enumerate();
    for (neighbour, (got, want)) in pairs {
        assert_eq!(got, want, "{label}, neighbour {neighbour}");
    }
}

/// Checks every shape of `shapes` on `runner` against the serial scan.
pub(crate) fn check_fine_matches_the_serial_scan(
    runner: &dyn MatchRunner,
    content: Content,
    shapes: &[Shape],
) {
    for &shape in shapes {
        let expected = expected_fine(content, shape);
        let fields = run_fine(runner, content, shape);

        let label = format!("{content:?} {shape:?}");
        assert_fields_match(&label, &fields.vectors, &expected.vectors);
        assert_eq!(fields.sads.len(), expected.sads.len(), "{label}: SAD neighbours");

        let pairs = fields.sads.iter().zip(expected.sads.iter()).enumerate();
        for (neighbour, (got, want)) in pairs {
            let sad_label = format!("{label}, neighbour {neighbour} winning SADs");
            runner.assert_sad_parity(&sad_label, want, got);
        }
    }
}

/// Checks every coarse search of `profiles` on `runner` against the serial scan.
pub(crate) fn check_coarse_matches_the_serial_scan(
    runner: &dyn MatchRunner,
    content: Content,
    profiles: &[CoarseProfile],
) {
    for &profile in profiles {
        let expected = expected_coarse(content, profile);
        let fields = run_coarse(runner, content, profile);

        let label = format!("{content:?} {profile:?}");
        assert_fields_match(&label, &fields, &expected);
    }
}

#[test]
fn a_wider_coarse_window_gets_more_threads() {
    let narrow = coarse_match_threads(4);
    let wide = coarse_match_threads(12);

    assert_eq!(narrow, 32);
    assert_eq!(wide, 128);
}

#[test]
fn periodic_content_has_blocks_with_several_lowest_sads() {
    let (centre, neighbours) = frames(Content::Periodic);
    let origin = (24, 16);
    let window_origin = (20, 12);
    let window = Window::from(PRODUCER_SHAPE);

    for (index, neighbour) in neighbours.iter().enumerate() {
        let sads = block_sads(&centre, neighbour, origin, window_origin, window);
        let lowest = sads.iter().copied().fold(f32::INFINITY, f32::min);
        let tied = sads.iter().filter(|&&sad| sad == lowest).count();

        assert!(tied > 1, "neighbour {index} must force ties, found {tied}");
    }
}

#[test]
fn every_neighbour_expects_a_different_field() {
    for content in [Content::Periodic, Content::Textured] {
        let fine = expected_fine(content, PRODUCER_SHAPE);

        for profile in COARSE_PROFILES {
            let coarse = expected_coarse(content, profile);

            for first in 0..NEIGHBOURS {
                for second in first + 1..NEIGHBOURS {
                    assert_ne!(
                        fine.vectors[first], fine.vectors[second],
                        "{content:?} fine neighbours {first} and {second}"
                    );
                    assert_ne!(
                        coarse[first], coarse[second],
                        "{content:?} {profile:?} neighbours {first} and {second}"
                    );
                }
            }
        }
    }
}

#[test]
fn fine_argmin_matches_the_serial_scan_on_flat_frames() {
    let runner = CubeclRunner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Flat, &FINE_SHAPES);
}

#[test]
fn fine_argmin_matches_the_serial_scan_on_periodic_frames() {
    let runner = CubeclRunner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Periodic, &FINE_SHAPES);
}

#[test]
fn fine_argmin_matches_the_serial_scan_on_textured_frames() {
    let runner = CubeclRunner::new();
    check_fine_matches_the_serial_scan(&runner, Content::Textured, &FINE_SHAPES);
}

#[test]
fn coarse_argmin_matches_the_serial_scan_on_flat_frames() {
    let runner = CubeclRunner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Flat, &COARSE_PROFILES);
}

#[test]
fn coarse_argmin_matches_the_serial_scan_on_periodic_frames() {
    let runner = CubeclRunner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Periodic, &COARSE_PROFILES);
}

#[test]
fn coarse_argmin_matches_the_serial_scan_on_textured_frames() {
    let runner = CubeclRunner::new();
    check_coarse_matches_the_serial_scan(&runner, Content::Textured, &COARSE_PROFILES);
}

#[test]
fn fine_serial_scan_matches_on_periodic_frames() {
    let runner = CubeclRunner::with_threads(SERIAL_SCAN_THREADS);
    check_fine_matches_the_serial_scan(&runner, Content::Periodic, &FINE_SHAPES);
}

#[test]
fn coarse_serial_scan_matches_on_periodic_frames() {
    let runner = CubeclRunner::with_threads(SERIAL_SCAN_THREADS);
    check_coarse_matches_the_serial_scan(&runner, Content::Periodic, &COARSE_PROFILES);
}
