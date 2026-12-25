use crate::engine::align::StorageAlign;
use crate::motion::flow::constants::{PAIR_FLAG_CUT, PAIR_FLAG_REPEAT};
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::ring::BackwardFlow;
use crate::motion::flow::run::FlowPass;
use crate::motion::pass::constants::STATS_CUT;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::harness::Still;
use crate::testing::test_gpu_client;

fn rich_still(width: u32, height: u32) -> Still {
    let hash2 = |gx: i32, gy: i32, seed: u32| -> f32 {
        let mut state = (gx as u32)
            .wrapping_mul(374_761_393)
            .wrapping_add((gy as u32).wrapping_mul(668_265_263))
            .wrapping_add(seed.wrapping_mul(1_442_695_041));
        state = (state ^ (state >> 13)).wrapping_mul(1_274_126_177);
        state ^= state >> 16;
        (state & 0xFFFF) as f32 / 65535.0
    };
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let sample_octave = |x: f32, y: f32, cell: f32, seed: u32| -> f32 {
        let fx = x / cell;
        let fy = y / cell;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = smooth(fx - x0 as f32);
        let ty = smooth(fy - y0 as f32);
        let v00 = hash2(x0, y0, seed);
        let v10 = hash2(x0 + 1, y0, seed);
        let v01 = hash2(x0, y0 + 1, seed);
        let v11 = hash2(x0 + 1, y0 + 1, seed);
        let top = v00 + (v10 - v00) * tx;
        let bot = v01 + (v11 - v01) * tx;
        top + (bot - top) * ty
    };

    let mut luma = vec![0.0_f32; (width * height) as usize];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for y in 0..height {
        for x in 0..width {
            let val = 0.40 * sample_octave(x as f32, y as f32, 32.0, 1)
                + 0.30 * sample_octave(x as f32, y as f32, 16.0, 2)
                + 0.20 * sample_octave(x as f32, y as f32, 8.0, 3)
                + 0.10 * sample_octave(x as f32, y as f32, 4.0, 4);
            min_v = min_v.min(val);
            max_v = max_v.max(val);
            luma[(y * width + x) as usize] = val;
        }
    }
    let span = (max_v - min_v).max(1e-6);
    for sample in &mut luma {
        *sample = ((*sample - min_v) / span).clamp(0.0, 1.0);
    }

    Still { width, height, luma }
}

fn bilinear_shift(still: &Still, dx: f32, dy: f32) -> Vec<f32> {
    let (width, height) = (still.width, still.height);
    let mut out = vec![0.0_f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let sx = (x as f32 - dx).clamp(0.0, (width - 1) as f32);
            let sy = (y as f32 - dy).clamp(0.0, (height - 1) as f32);
            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let x1 = (x0 + 1).min(width - 1);
            let y1 = (y0 + 1).min(height - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let v00 = still.luma[(y0 * width + x0) as usize];
            let v10 = still.luma[(y0 * width + x1) as usize];
            let v01 = still.luma[(y1 * width + x0) as usize];
            let v11 = still.luma[(y1 * width + x1) as usize];
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            out[(y * width + x) as usize] = top + (bot - top) * fy;
        }
    }
    out
}

#[test]
fn flow_pass_tracks_pan_dark_and_anime_3s_end_to_end() {
    let client = test_gpu_client();
    let (width, height) = (192u32, 128u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let grid = fine_motion_ctx(width, height, 2, align);
    let still = rich_still(width, height);

    // Non-multiple-of-4 integer pan `[6, -3]` with `subpixel = false`.
    let mut pass_int = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
    pass_int.set_subpixel(false);
    for f in 0..3u64 {
        let data = bilinear_shift(&still, 6.0 * f as f32, -3.0 * f as f32);
        let buf = client.upload(&data).expect("upload");
        pass_int.add_frame(&client, f, &buf).expect("add frame");
    }

    let out_v = client
        .alloc(2 * grid.mv_field_bytes_per_neighbour())
        .expect("out_v");
    let out_c = client
        .alloc(2 * grid.confidence_bytes_per_neighbour())
        .expect("out_c");
    pass_int
        .compose_window(&client, 1, &[0, 2], &grid, &out_v, &out_c, None)
        .expect("compose int");

    let vecs: Vec<i32> = client.read(&out_v).expect("read vecs");
    let confs: Vec<f32> = client.read(&out_c).expect("read confs");
    let mv_stride = grid.mv_stride() as usize;
    let conf_stride = grid.conf_stride() as usize;
    let mut errors = Vec::new();
    for by in 4..(grid.blocks_y - 4) {
        for bx in 6..(grid.blocks_x - 6) {
            let b = (by * grid.blocks_x + bx) as usize;
            let vx = vecs[mv_stride + b * 2] as f32;
            let vy = vecs[mv_stride + b * 2 + 1] as f32;
            errors.push(((vx - 6.0).powi(2) + (vy - -3.0).powi(2)).sqrt());
            assert!(
                confs[conf_stride + b] > 0.5,
                "consistent pan must have high conf_fb"
            );
        }
    }
    errors.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    assert!(
        errors[errors.len() / 2] < 0.25,
        "integer pan median EPE {} >= 0.25",
        errors[errors.len() / 2]
    );

    // Fractional pan `[2.5, 0.25]` with `subpixel = true`.
    let mut pass_sub = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
    pass_sub.set_subpixel(true);
    for f in 0..3u64 {
        let data = bilinear_shift(&still, 2.5 * f as f32, 0.25 * f as f32);
        let buf = client.upload(&data).expect("upload");
        pass_sub.add_frame(&client, f, &buf).expect("add frame");
    }

    let out_sub = client
        .alloc(2 * grid.mv_field_bytes_per_neighbour())
        .expect("out_sub");
    pass_sub
        .compose_window(&client, 1, &[0, 2], &grid, &out_v, &out_c, Some(&out_sub))
        .expect("compose sub");

    let sub_vecs: Vec<f32> = client.read(&out_sub).expect("read subpixel total");
    let mut sub_errors = Vec::new();
    for by in 4..(grid.blocks_y - 4) {
        for bx in 4..(grid.blocks_x - 4) {
            let b = (by * grid.blocks_x + bx) as usize;
            let vx = sub_vecs[mv_stride + b * 2];
            let vy = sub_vecs[mv_stride + b * 2 + 1];
            sub_errors.push(((vx - 2.5).powi(2) + (vy - 0.25).powi(2)).sqrt());
        }
    }
    sub_errors.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    assert!(
        sub_errors[sub_errors.len() / 2] < 0.20,
        "fractional pan median EPE {} >= 0.20",
        sub_errors[sub_errors.len() / 2]
    );

    // 3s held frames + 32 px cel jump -> PAIR_FLAG_REPEAT on held pairs, zero false cuts.
    let cel = Still::anime_cel(width, height);
    let pose0 = client.upload(&cel.luma).expect("pose0");
    let pose1 = client.upload(&bilinear_shift(&cel, 32.0, 0.0)).expect("pose1");
    let mut pass_3s = FlowPass::new(&client, width, height, 2, 10, FlowParams::default()).expect("new");
    pass_3s.set_subpixel(false);
    // Frames 0, 1, 2 = pose0; frames 3, 4, 5 = pose1.
    for f in 0..6u64 {
        let buf = if f < 3 { &pose0 } else { &pose1 };
        pass_3s.add_frame(&client, f, buf).expect("add 3s");
    }

    let flags: Vec<u32> = client.read(pass_3s.pair_ring().flags).expect("read flags");
    let flag_stride = pass_3s.pair_ring().layout.flags_stride_words() as usize;
    let slot_hold1 = pass_3s.pair_slot(1).expect("pair 1") as usize;
    let slot_jump = pass_3s.pair_slot(3).expect("pair 3") as usize;
    assert_eq!(
        flags[slot_hold1 * flag_stride] & PAIR_FLAG_REPEAT,
        PAIR_FLAG_REPEAT
    );
    assert_eq!(
        flags[slot_jump * flag_stride] & PAIR_FLAG_CUT,
        0,
        "32 px cel jump must not false-cut"
    );
}

#[test]
fn flow_pass_detects_dark_scene_cut_and_resets_cleanly() {
    let client = test_gpu_client();
    let (width, height) = (128u32, 96u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let grid = fine_motion_ctx(width, height, 2, align);
    let still_a = rich_still(width, height);
    let dark_a: Vec<f32> = still_a
        .luma
        .iter()
        .map(|&v| (18.0 + v * 17.0).round().clamp(18.0, 35.0) / 255.0)
        .collect();
    let mut dark_b = vec![0.0_f32; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let fx = (width - 1 - x) as f32 * 0.43 + 1.1;
            let fy = (height - 1 - y) as f32 * 0.37 + 0.5;
            let v = 0.5 + 0.45 * (fx.cos() * fy.sin());
            dark_b[(y * width + x) as usize] = (18.0 + v * 17.0).round().clamp(18.0, 35.0) / 255.0;
        }
    }

    let mut pass = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("new");
    let buf_a = client.upload(&dark_a).expect("a");
    let buf_b = client.upload(&dark_b).expect("b");
    pass.add_frame(&client, 0, &buf_a).expect("f0");
    pass.add_frame(&client, 1, &buf_b).expect("f1 cut");

    let scene_lags = pass.alloc_scene_lags(&client).expect("alloc scene lags");
    pass.compose_scene_lags(&client, 0, &[1], &scene_lags)
        .expect("compose cut");
    let stats: Vec<u32> = client.read(&scene_lags.stats).expect("read stats");
    assert_eq!(
        stats[STATS_CUT as usize], 1,
        "dark scene cut must set STATS_CUT = 1"
    );

    // Frame 0 BackwardFlow carries PAIR_FLAG_CUT.
    let bwd = BackwardFlow::allocate(&client, &grid).expect("alloc bwd");
    pass.copy_backward_flow(&client, 0, true, &bwd)
        .expect("copy frame 0 bwd");
    let bwd_flags: Vec<u32> = client.read(&bwd.pair_flags).expect("read bwd flags");
    assert_eq!(bwd_flags[0] & PAIR_FLAG_CUT, PAIR_FLAG_CUT);

    // Reset must produce bit-identical output to a freshly constructed FlowPass.
    pass.reset(&client).expect("reset");
    let mut fresh = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("fresh");
    let moved = client
        .upload(&bilinear_shift(&still_a, 4.0, -2.0))
        .expect("moved");
    let base = client.upload(&still_a.luma).expect("base");
    pass.add_frame(&client, 0, &base).expect("p0");
    pass.add_frame(&client, 1, &moved).expect("p1");
    fresh.add_frame(&client, 0, &base).expect("f0");
    fresh.add_frame(&client, 1, &moved).expect("f1");

    let reset_fwd: Vec<f32> = client.read(pass.pair_ring().flow_fwd).expect("read reset");
    let fresh_fwd: Vec<f32> = client.read(fresh.pair_ring().flow_fwd).expect("read fresh");
    let slot = pass.pair_slot(1).expect("slot 1") as usize;
    let stride = pass.pair_ring().layout.flow_stride_words() as usize;
    let to_bits = |slice: &[f32]| -> Vec<u32> { slice.iter().map(|v| v.to_bits()).collect() };
    assert_eq!(
        to_bits(&reset_fwd[slot * stride..(slot + 1) * stride]),
        to_bits(&fresh_fwd[slot * stride..(slot + 1) * stride]),
        "reset FlowPass must be bit-identical to a freshly constructed one"
    );
}

#[test]
fn flow_pass_handles_odd_dimensions_and_4k_l4_layout() {
    let client = test_gpu_client();
    for &(width, height) in &[(33u32, 17u32), (70, 45)] {
        let mut pass = FlowPass::new(&client, width, height, 2, 6, FlowParams::default()).expect("odd");
        let f0: Vec<f32> = (0..(width * height))
            .map(|i| ((i * 29) % 251) as f32 / 255.0)
            .collect();
        let f1: Vec<f32> = (0..(width * height))
            .map(|i| (((i + 3) * 29) % 251) as f32 / 255.0)
            .collect();
        let b0 = client.upload(&f0).expect("b0");
        let b1 = client.upload(&f1).expect("b1");
        pass.add_frame(&client, 0, &b0).expect("add 0");
        pass.add_frame(&client, 1, &b1).expect("add 1");

        let fwd: Vec<f32> = client.read(pass.pair_ring().flow_fwd).expect("read fwd");
        let conf: Vec<f32> = client.read(pass.pair_ring().conf_fwd).expect("read conf");
        assert!(fwd.iter().all(|v| v.is_finite()));
        assert!(conf.iter().all(|v| v.is_finite()));
    }

    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let mem_1080p_r8 = FlowPass::memory_bytes(1920, 1080, 2 * 8 + 8 + 4, align);
    assert!(
        mem_1080p_r8 < 220 * 1024 * 1024,
        "1080p R=8 FlowPass VRAM {} bytes must be < 220 MB",
        mem_1080p_r8
    );

    let pass_4k = FlowPass::new(&client, 3840, 2160, 2, 4, FlowParams::default()).expect("4k");
    assert!(pass_4k.guide_layout().has_l4());
}

#[test]
fn flow_pass_static_flat_high_grain_does_not_false_cut() {
    use crate::testing::signals::noisy_field_over;

    let client = test_gpu_client();
    let (width, height) = (160u32, 160u32);
    let flat_clean = vec![0.5f32; (width * height) as usize];
    let mut pass = FlowPass::new(&client, width, height, 2, 8, FlowParams::default()).expect("flat");
    for frame in 0..3u64 {
        let noisy = noisy_field_over(&flat_clean, width, height, 0.06, 100 + frame as u32);
        let buf = client.upload(&noisy).expect("upload flat");
        pass.add_frame(&client, frame, &buf).expect("add flat");
    }

    let slot = pass.pair_slot(1).expect("slot 1") as usize;
    let flags: Vec<u32> = client.read(pass.pair_ring().flags).expect("flags flat");
    let flag_stride = pass.pair_ring().layout.flags_stride_words() as usize;
    let conf: Vec<f32> = client.read(pass.pair_ring().conf_fwd).expect("conf flat");
    let conf_stride = pass.pair_ring().layout.conf_stride_words() as usize;
    let conf_slice = &conf[slot * conf_stride..(slot + 1) * conf_stride];
    let pos_share = conf_slice.iter().filter(|&&c| c > 0.25).count() as f32 / conf_slice.len() as f32;

    assert_eq!(
        flags[slot * flag_stride] & PAIR_FLAG_CUT,
        0,
        "static flat high-grain clip must not false-cut"
    );
    assert!(
        pos_share > 0.50,
        "static flat high-grain clip must keep high confident share, got {pos_share}"
    );
}
