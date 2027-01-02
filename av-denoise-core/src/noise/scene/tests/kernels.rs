use super::cells::{
    check_a_fully_held_stack_reads_nan,
    check_cells_match_host_reference,
    check_clean_panning_stack_reports_multiple_looks_and_zero_level,
    check_faint_grain_on_a_bright_plate_matches_host_reference,
    check_fractional_pan_keeps_the_level,
    check_held_frames_on_twos_read_the_true_level,
    check_level_reads_injected_white_grain,
    check_spatial_dct_bands_separate_white_and_coarse_grain,
    check_spatial_mad_rejects_moving_edge_outliers_in_cell,
    check_uniform_brightness_fade_reads_near_zero_and_keeps_grain,
};
use super::colour::{HEIGHT as COLOUR_HEIGHT, WIDTH as COLOUR_WIDTH, assert_cell_colours, hashed_means};
use super::predict::{GROUP_SETS, assert_map_matches, hashed_beta, sized_frame_readings};
use super::runner::rust_gpu_cell_readings;
use crate::collab::geometry::cell_map_len;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::RingLayout;
use crate::noise::FrameGeometry;
use crate::noise::scene::cells::{cell_fields, cell_readings_len};
use crate::noise::scene::fit::{ColourGroups, SceneFit};
use crate::noise::scene::kernels::{
    CellStack,
    PassRing,
    StackMember,
    run_cell_colour,
    run_map_predict,
    run_scene_cells,
};
use crate::noise::scene::map::coefficient_words;
use crate::noise::tests::device_align;
use crate::testing::test_gpu_client;

/// The value every reading field holds before the colour is written.
const READING_FILL: f32 = 7.0;

/// The side of the frames the refusal test binds.
const REFUSAL_SIDE: u32 = 64;

/// The ring reach the refusal test binds, 4 slices of a 5 slice period.
const REFUSAL_REACH: u32 = 2;

/// The size of the frame the predict test reads.
const PREDICT_WIDTH: u32 = 512;
const PREDICT_HEIGHT: u32 = 384;

/// A log level past the largest finite `f32` level.
const OVERFLOW_ETA: f32 = 100.0;

/// Every fit the predict test runs.
fn test_fits() -> Vec<SceneFit> {
    let mut fits = Vec::with_capacity(GROUP_SETS.len() + 4);

    for (index, (luma, saturation, hue)) in GROUP_SETS.into_iter().enumerate() {
        let groups = ColourGroups {
            luma,
            saturation,
            hue,
        };
        let luma_columns = if luma { 3 } else { 1 };
        let columns = luma_columns + 2 * usize::from(saturation) + 2 * usize::from(hue);
        let beta = hashed_beta(columns, index as u64);
        let fit = SceneFit::with_groups(groups, beta);
        fits.push(fit);
    }

    for sigma in [3.0, 0.0, f32::INFINITY] {
        let flat = SceneFit::flat(sigma);
        fits.push(flat);
    }

    let luma_only = ColourGroups {
        luma: true,
        saturation: false,
        hue: false,
    };
    let overflow_beta = vec![OVERFLOW_ETA; 3];
    let overflow = SceneFit::with_groups(luma_only, overflow_beta);
    fits.push(overflow);
    fits
}

fn rust_gpu_cell_colour(client: &GpuClient, means: &[f32], frame: FrameGeometry) -> Vec<f32> {
    let readings_len = cell_readings_len(frame.width, frame.height);
    let readings = vec![READING_FILL; readings_len];
    let means_buffer = client.upload(means).expect("upload the means");
    let readings_buffer = client.upload(&readings).expect("upload the readings");

    let queued = run_cell_colour(client, &means_buffer, &readings_buffer, frame);
    queued.expect("the colour queues");

    client.read(&readings_buffer).expect("read the readings")
}

fn rust_gpu_map(client: &GpuClient, readings: &[f32], fit: &SceneFit, frame: FrameGeometry) -> Vec<f32> {
    let readings_buffer = client.upload(readings).expect("upload the readings");
    let words = coefficient_words(fit);
    let coefficients = client.upload(&words).expect("upload the coefficients");
    let cells = cell_map_len(frame.width, frame.height);
    let map_fill = vec![f32::NAN; cells];
    let map = client.upload(&map_fill).expect("upload the map");

    let queued = run_map_predict(client, &readings_buffer, &coefficients, &map, frame);
    queued.expect("the map queues");

    client.read(&map).expect("read the map")
}

#[test]
fn cell_colour_reads_the_block_means_on_rust_gpu() {
    let gpu = test_gpu_client();
    let means = hashed_means(COLOUR_WIDTH, COLOUR_HEIGHT);
    let frame = FrameGeometry {
        width: COLOUR_WIDTH,
        height: COLOUR_HEIGHT,
    };

    let got = rust_gpu_cell_colour(&gpu, &means, frame);
    assert_cell_colours(&got, &means, COLOUR_WIDTH, COLOUR_HEIGHT, READING_FILL);
}

#[test]
fn map_matches_the_fit_prediction_on_rust_gpu() {
    let gpu = test_gpu_client();
    let readings = sized_frame_readings(PREDICT_WIDTH, PREDICT_HEIGHT, 0);
    let frame = FrameGeometry {
        width: PREDICT_WIDTH,
        height: PREDICT_HEIGHT,
    };
    let fits = test_fits();
    let (group_fits, flat_fits) = fits.split_at(GROUP_SETS.len());

    for fit in group_fits {
        let map = rust_gpu_map(&gpu, &readings, fit, frame);
        let case = format!("groups {:?}", fit.groups);
        assert_map_matches(&map, &readings, fit, &case);
    }

    let flat_map = rust_gpu_map(&gpu, &readings, &flat_fits[0], frame);
    assert!(
        flat_map.iter().all(|&value| value == 3.0),
        "a flat fit maps {flat_map:?}"
    );

    let empty_map = rust_gpu_map(&gpu, &readings, &flat_fits[1], frame);
    assert!(
        empty_map.iter().all(|&value| value == 0.0),
        "an empty fit maps a level"
    );

    for fit in &flat_fits[2..] {
        let overflow_map = rust_gpu_map(&gpu, &readings, fit, frame);
        assert!(
            overflow_map.iter().all(|&value| value == 0.0),
            "an infinite level maps {overflow_map:?}"
        );
    }
}

#[test]
fn an_empty_frame_writes_no_cell() {
    let gpu = test_gpu_client();
    let words = [READING_FILL; 16];
    let means = gpu.upload(&words).expect("upload the means");
    let readings = gpu.upload(&words).expect("upload the readings");
    let coefficients = gpu.upload(&words).expect("upload the coefficients");
    let map = gpu.upload(&words).expect("upload the map");
    let frame = FrameGeometry { width: 0, height: 64 };

    let coloured = run_cell_colour(&gpu, &means, &readings, frame);
    coloured.expect("an empty frame queues");
    let predicted = run_map_predict(&gpu, &readings, &coefficients, &map, frame);
    predicted.expect("an empty frame queues");

    let kept_readings: Vec<f32> = gpu.read(&readings).expect("read the readings");
    let kept_map: Vec<f32> = gpu.read(&map).expect("read the map");
    assert_eq!(kept_readings, words);
    assert_eq!(kept_map, words);
}

#[test]
fn short_readings_are_refused() {
    let gpu = test_gpu_client();
    let frame = FrameGeometry {
        width: COLOUR_WIDTH,
        height: COLOUR_HEIGHT,
    };
    let means_words = hashed_means(COLOUR_WIDTH, COLOUR_HEIGHT);
    let means = gpu.upload(&means_words).expect("upload the means");
    let short_words = [READING_FILL; 16];
    let short = gpu.upload(&short_words).expect("upload the readings");
    let cells = cell_map_len(COLOUR_WIDTH, COLOUR_HEIGHT);
    let map_words = vec![0.0_f32; cells];
    let map = gpu.upload(&map_words).expect("upload the map");
    let coefficients = gpu.upload(&map_words).expect("upload the coefficients");

    let colour = run_cell_colour(&gpu, &means, &short, frame);
    let predict = run_map_predict(&gpu, &short, &coefficients, &map, frame);
    assert!(
        matches!(colour, Err(GpuError::BindingRange { .. })),
        "short readings gave {colour:?} for the colour"
    );
    assert!(
        matches!(predict, Err(GpuError::BindingRange { .. })),
        "short readings gave {predict:?} for the map"
    );
}

#[test]
fn level_reads_injected_white_grain_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_level_reads_injected_white_grain(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn fractional_pan_keeps_the_level_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_fractional_pan_keeps_the_level(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn held_frames_on_twos_read_the_true_level_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_held_frames_on_twos_read_the_true_level(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn a_fully_held_stack_reads_nan_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_a_fully_held_stack_reads_nan(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn cells_match_host_reference_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_cells_match_host_reference(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn faint_grain_on_a_bright_plate_matches_host_reference_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_faint_grain_on_a_bright_plate_matches_host_reference(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn uniform_brightness_fade_reads_near_zero_and_keeps_grain_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_uniform_brightness_fade_reads_near_zero_and_keeps_grain(|stack| {
        rust_gpu_cell_readings(&gpu, stack)
    });
}

#[test]
fn spatial_mad_rejects_moving_edge_outliers_in_cell_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_spatial_mad_rejects_moving_edge_outliers_in_cell(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn spatial_dct_bands_separate_white_and_coarse_grain_on_rust_gpu() {
    let gpu = test_gpu_client();
    check_spatial_dct_bands_separate_white_and_coarse_grain(|stack| rust_gpu_cell_readings(&gpu, stack));
}

#[test]
fn clean_panning_stack_reports_multiple_looks_and_zero_level() {
    let gpu = test_gpu_client();
    check_clean_panning_stack_reports_multiple_looks_and_zero_level(|stack| {
        rust_gpu_cell_readings(&gpu, stack)
    });
}

/// A zeroed pass ring, a flat plane and a readings buffer for the launch checks.
struct LaunchRig {
    layout: RingLayout,
    vectors: GpuBuffer,
    offsets: GpuBuffer,
    confidence: GpuBuffer,
    stats: GpuBuffer,
    plane: GpuBuffer,
    out: GpuBuffer,
}

impl LaunchRig {
    fn new(gpu: &GpuClient) -> Self {
        let grid = PassGrid::for_level(REFUSAL_SIDE, REFUSAL_SIDE, &FINE);
        let align = device_align(gpu);
        let layout = RingLayout::new(&grid, REFUSAL_REACH, 1, align);
        let vector_bytes = layout.vector_bytes();
        let confidence_words = (layout.confidence_bytes() / WORD_BYTES) as usize;
        let stats_bytes = layout.stats_bytes();
        let vectors = gpu.alloc(vector_bytes).expect("allocate the vectors");
        let offsets = gpu.alloc(vector_bytes).expect("allocate the offsets");
        let confidence = gpu
            .upload(&vec![1.0_f32; confidence_words])
            .expect("upload the confidence");
        let stats = gpu.alloc(stats_bytes).expect("allocate the stats");

        let pixels = (REFUSAL_SIDE * REFUSAL_SIDE) as usize;
        let samples = vec![0.5_f32; pixels];
        let plane = gpu.upload(&samples).expect("upload the plane");
        let out_len = cell_readings_len(REFUSAL_SIDE, REFUSAL_SIDE);
        let out_fill = vec![READING_FILL; out_len];
        let out = gpu.upload(&out_fill).expect("upload the readings");

        Self {
            layout,
            vectors,
            offsets,
            confidence,
            stats,
            plane,
            out,
        }
    }

    fn ring(&self) -> PassRing<'_> {
        PassRing {
            vectors: &self.vectors,
            offsets: &self.offsets,
            confidence: &self.confidence,
            stats: &self.stats,
            layout: &self.layout,
        }
    }

    /// Reads a stack of `lags` around the rig's plane on a `frame` sized frame.
    fn run(&self, gpu: &GpuClient, lags: &[i32], frame: FrameGeometry) -> Result<(), GpuError> {
        let members: Vec<StackMember> = lags
            .iter()
            .map(|lag| StackMember {
                lag: *lag,
                plane: self.plane.whole(),
            })
            .collect();
        let stack = CellStack {
            frame,
            centre: self.plane.whole(),
            members: &members,
        };
        let ring = self.ring();

        run_scene_cells(gpu, &ring, 0, &stack, &self.out)
    }
}

#[test]
fn lags_the_ring_cannot_hold_are_refused_on_rust_gpu() {
    let gpu = test_gpu_client();
    let rig = LaunchRig::new(&gpu);
    let frame = FrameGeometry {
        width: REFUSAL_SIDE,
        height: REFUSAL_SIDE,
    };

    // Lag 5 is past the span of 4, lags -2 and 3 share a slice of the 5 slice period, and lag 0 is
    // the centre.
    let cases: [&[i32]; 3] = [&[5], &[-2, 3], &[0]];
    for lags in cases {
        let result = rig.run(&gpu, lags, frame);
        assert!(
            matches!(result, Err(GpuError::StackLag { .. })),
            "lags {lags:?} gave {result:?}"
        );
    }

    let crowded = rig.run(&gpu, &[-2, -1, 1, 2, 3], frame);
    assert!(
        matches!(crowded, Err(GpuError::LaunchMismatch { .. })),
        "five members gave {crowded:?}"
    );
}

#[test]
fn an_empty_frame_reads_no_cell_on_rust_gpu() {
    let gpu = test_gpu_client();
    let rig = LaunchRig::new(&gpu);
    let frame = FrameGeometry {
        width: 0,
        height: REFUSAL_SIDE,
    };

    let queued = rig.run(&gpu, &[-1, 1], frame);
    queued.expect("an empty frame queues");

    let kept: Vec<f32> = gpu.read(&rig.out).expect("read the readings");
    assert!(
        kept.iter().all(|&value| value == READING_FILL),
        "an empty frame wrote a cell"
    );
}

#[test]
fn scene_cell_readings_excludes_low_conf_fb_members_and_keeps_high_grain_confident_members() {
    let gpu = test_gpu_client();
    let side = 32u32;
    let grid = PassGrid::for_level(side, side, &FINE);
    let align = device_align(&gpu);
    let layout = RingLayout::new(&grid, 2, 1, align);
    let word = WORD_BYTES as usize;

    let vectors = gpu
        .upload_read_only(&vec![0_i32; layout.vector_bytes() as usize / word])
        .expect("vectors");
    let offsets = gpu
        .upload_read_only(&vec![0.0_f32; layout.vector_bytes() as usize / word])
        .expect("offsets");
    let stats = gpu
        .upload_read_only(&vec![0_u32; layout.stats_bytes() as usize / word])
        .expect("stats");

    // Set lag -1 confidence below CONF_SCENE_MIN and lag +1 confidence above it.
    let low_conf = 0.10_f32;
    let high_conf = 0.80_f32;
    assert!(
        low_conf < crate::noise::scene::constants::CONF_SCENE_MIN
            && high_conf > crate::noise::scene::constants::CONF_SCENE_MIN,
        "test confidences must straddle CONF_SCENE_MIN"
    );
    let mut conf = vec![high_conf; layout.confidence_bytes() as usize / word];
    let neg1_start = layout.confidence_offset(0, -1) / word;
    let conf_stride = layout.confidence_stride() as usize;
    for val in &mut conf[neg1_start..neg1_start + conf_stride] {
        *val = low_conf;
    }
    let confidence = gpu.upload_read_only(&conf).expect("confidence");

    let ring = PassRing {
        vectors: &vectors,
        offsets: &offsets,
        confidence: &confidence,
        stats: &stats,
        layout: &layout,
    };

    let pixels = (side * side) as usize;
    let make_grain = |seed: u32| -> Vec<f32> {
        (0..pixels as u32)
            .map(|i| {
                let h = i
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(seed.wrapping_mul(1_013_904_223));
                let n = ((h >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * (32.0 / 255.0);
                (0.5 + n).clamp(0.0, 1.0)
            })
            .collect()
    };
    let centre_buf = gpu.upload_read_only(&make_grain(1)).expect("centre");
    let good_buf = gpu.upload_read_only(&make_grain(2)).expect("good");
    let bad_buf = gpu.upload_read_only(&vec![0.0_f32; pixels]).expect("bad");
    let out = gpu
        .alloc((cell_readings_len(side, side) * word) as u64)
        .expect("out");

    let members = [
        StackMember {
            lag: -1,
            plane: bad_buf.whole(),
        },
        StackMember {
            lag: 1,
            plane: good_buf.whole(),
        },
    ];
    let stack = CellStack {
        frame: FrameGeometry {
            width: side,
            height: side,
        },
        centre: centre_buf.whole(),
        members: &members,
    };
    run_scene_cells(&gpu, &ring, 0, &stack, &out).expect("run scene cells");

    let readings: Vec<f32> = gpu.read(&out).expect("read readings");
    let looks = readings[cell_fields::LOOKS as usize];
    let level = readings[cell_fields::LEVEL as usize];
    let conf_mean = readings[cell_fields::CONF_MEAN as usize];
    assert_eq!(looks, 2.0, "low-conf member must be excluded from looks");
    assert!(
        (conf_mean - 0.45).abs() < 1.0e-5,
        "conf_mean across present uncut members should be 0.45, got {conf_mean}"
    );
    assert!(
        level.is_finite() && level > 50.0 && level < 150.0,
        "confident high-grain member must produce finite reasonable variance, got {level}"
    );
}

#[test]
fn fused_c2_scene_cells_and_colour_match_two_single_channel_dispatches_bit_exact() {
    use crate::noise::colour::COLOUR_MEAN_FIELDS;
    use crate::noise::scene::kernels::{
        CellSampling,
        run_cell_colour_with_luma,
        run_cell_colour_with_luma_c2,
        run_scene_cells_sampled,
        run_scene_cells_sampled_c2,
    };
    use crate::noise::temporal_stats_blocks;

    let gpu = test_gpu_client();
    let luma_width = 64_u32;
    let luma_height = 48_u32;
    let chroma_width = luma_width / 2;
    let chroma_height = luma_height / 2;
    let grid = PassGrid::for_level(luma_width, luma_height, &FINE);
    let align = device_align(&gpu);
    let layout = RingLayout::new(&grid, 2, 1, align);
    let word = WORD_BYTES as usize;

    // Non-zero integer + fractional sub-pixel offsets to exercise both zero-offset and 25x25
    // periodic-sinc phase shift paths in scene_cell_readings_c2.
    let mut vecs = vec![0_i32; layout.vector_bytes() as usize / word];
    let mut offs = vec![0.0_f32; layout.vector_bytes() as usize / word];
    let blocks = (grid.blocks_x * grid.blocks_y) as usize;
    for lag in [-2_i32, -1, 1, 2] {
        let base = layout.vector_offset(0, lag) / word;
        for block in 0..blocks {
            if lag == -1 {
                vecs[base + block * 2] = 0;
                vecs[base + block * 2 + 1] = 0;
                offs[base + block * 2] = 0.0;
                offs[base + block * 2 + 1] = 0.0;
            } else {
                vecs[base + block * 2] = lag * 2;
                vecs[base + block * 2 + 1] = -lag;
                offs[base + block * 2] = 0.35 * lag as f32;
                offs[base + block * 2 + 1] = -0.25 * lag as f32;
            }
        }
    }

    let vectors = gpu.upload_read_only(&vecs).expect("vectors");
    let offsets = gpu.upload_read_only(&offs).expect("offsets");
    let stats = gpu
        .upload_read_only(&vec![0_u32; layout.stats_bytes() as usize / word])
        .expect("stats");
    let confidence = gpu
        .upload_read_only(&vec![0.85_f32; layout.confidence_bytes() as usize / word])
        .expect("confidence");
    let ring = PassRing {
        vectors: &vectors,
        offsets: &offsets,
        confidence: &confidence,
        stats: &stats,
        layout: &layout,
    };

    let pixels = (chroma_width * chroma_height) as usize;
    let make_interleaved = |seed: u32| -> Vec<f32> {
        let mut buf = Vec::with_capacity(pixels * 2);
        for idx in 0..pixels as u32 {
            let h_cb = idx
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(1_013_904_223));
            let h_cr = idx
                .wrapping_mul(1_597_334_677)
                .wrapping_add((seed + 17).wrapping_mul(2_246_822_519));
            let cb = (0.48 + ((h_cb >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.08).clamp(0.0, 1.0);
            let cr = (0.53 + ((h_cr >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.14).clamp(0.0, 1.0);
            buf.push(cb);
            buf.push(cr);
        }
        buf
    };

    let centre_buf = gpu.upload_read_only(&make_interleaved(10)).expect("centre");
    let m_neg2 = gpu.upload_read_only(&make_interleaved(20)).expect("m-2");
    let m_neg1 = gpu.upload_read_only(&make_interleaved(30)).expect("m-1");
    let m_pos1 = gpu.upload_read_only(&make_interleaved(40)).expect("m+1");
    let m_pos2 = gpu.upload_read_only(&make_interleaved(50)).expect("m+2");

    let members = [
        StackMember {
            lag: -2,
            plane: m_neg2.whole(),
        },
        StackMember {
            lag: -1,
            plane: m_neg1.whole(),
        },
        StackMember {
            lag: 1,
            plane: m_pos1.whole(),
        },
        StackMember {
            lag: 2,
            plane: m_pos2.whole(),
        },
    ];
    let frame = FrameGeometry {
        width: chroma_width,
        height: chroma_height,
    };
    let stack = CellStack {
        frame,
        centre: centre_buf.whole(),
        members: &members,
    };

    let (means_bx, means_by) = temporal_stats_blocks(chroma_width, chroma_height);
    let means_data: Vec<f32> = (0..(means_bx * means_by) as usize)
        .flat_map(|idx| {
            [
                64.0 + (idx as f32) * 3.5,
                -12.0 + (idx as f32) * 1.25,
                9.5 - (idx as f32) * 0.75,
            ]
        })
        .collect();
    assert_eq!(
        means_data.len(),
        (means_bx * means_by * COLOUR_MEAN_FIELDS) as usize
    );
    let means = gpu.upload_read_only(&means_data).expect("means");

    let out_bytes = (cell_readings_len(chroma_width, chroma_height) * word) as u64;
    let ref_cb = gpu.alloc(out_bytes).expect("ref_cb");
    let ref_cr = gpu.alloc(out_bytes).expect("ref_cr");
    let fused_cb = gpu.alloc(out_bytes).expect("fused_cb");
    let fused_cr = gpu.alloc(out_bytes).expect("fused_cr");

    let sampling_cb = CellSampling {
        shift_x: 1,
        shift_y: 1,
        channel_stride: 2,
        channel_offset: 0,
    };
    let sampling_cr = CellSampling {
        shift_x: 1,
        shift_y: 1,
        channel_stride: 2,
        channel_offset: 1,
    };

    run_scene_cells_sampled(&gpu, &ring, 0, &stack, &grid, sampling_cb, &ref_cb).expect("ref cb");
    run_cell_colour_with_luma(&gpu, &means, &ref_cb, frame, true).expect("ref colour cb");
    run_scene_cells_sampled(&gpu, &ring, 0, &stack, &grid, sampling_cr, &ref_cr).expect("ref cr");
    run_cell_colour_with_luma(&gpu, &means, &ref_cr, frame, true).expect("ref colour cr");

    run_scene_cells_sampled_c2(&gpu, &ring, 0, &stack, &grid, sampling_cb, &fused_cb, &fused_cr)
        .expect("fused c2 cells");
    run_cell_colour_with_luma_c2(&gpu, &means, &fused_cb, &fused_cr, frame, true).expect("fused c2 colour");

    let exp_cb: Vec<f32> = gpu.read(&ref_cb).expect("read ref cb");
    let exp_cr: Vec<f32> = gpu.read(&ref_cr).expect("read ref cr");
    let act_cb: Vec<f32> = gpu.read(&fused_cb).expect("read fused cb");
    let act_cr: Vec<f32> = gpu.read(&fused_cr).expect("read fused cr");

    for (idx, (a, b)) in act_cb.iter().zip(&exp_cb).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Cb reading mismatch at word {idx}: {a} vs {b}"
        );
    }
    for (idx, (a, b)) in act_cr.iter().zip(&exp_cr).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Cr reading mismatch at word {idx}: {a} vs {b}"
        );
    }
}
