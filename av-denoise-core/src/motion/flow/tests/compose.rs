use crate::engine::align::StorageAlign;
use crate::gpu::WORD_BYTES;
use crate::motion::flow::compose::{ComposeLagEntry, ComposeScratch, OffsetMode, compose_lags};
use crate::motion::flow::constants::{PAIR_FLAG_CUT, PAIR_FLAG_REPEAT, STATS_PAIR_FLAGS};
use crate::motion::flow::ring::{FlowRing, FlowRingLayout};
use crate::motion::pass::constants::STATS_CUT;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::motion::pass::ring::PAIR_STATS_WORDS;
use crate::testing::test_gpu_client;

#[test]
fn compose_chains_multi_lag_skips_repeats_and_stops_at_cut() {
    let client = test_gpu_client();
    let (width, height) = (64u32, 64u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 5, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let blocks = (ring_layout.blocks_x * ring_layout.blocks_y) as usize;
    let flow_stride = ring_layout.flow_stride_words() as usize;
    let conf_stride = ring_layout.conf_stride_words() as usize;
    let flag_stride = ring_layout.flags_stride_words() as usize;

    // 5 pair slots:
    // slot 0: fwd = (+2.25, -1.0), bwd = (-2.25, +1.0), conf = 0.9, flags = 0
    // slot 1: REPEAT (should be skipped!)
    // slot 2: fwd = (+3.5, +0.25), bwd = (-3.5, -0.25), conf = 0.8, flags = 0
    // slot 3: CUT (lag +4 crossing slot 3 must stop with mv=0, conf=-1, cut=1)
    let mut fwd = vec![0.0_f32; flow_stride * 5];
    let mut bwd = vec![0.0_f32; flow_stride * 5];
    let mut conf_f = vec![1.0_f32; conf_stride * 5];
    let mut conf_b = vec![1.0_f32; conf_stride * 5];
    let mut flags = vec![0_u32; flag_stride * 5];

    for b in 0..blocks {
        fwd[b * 2] = 2.25;
        fwd[b * 2 + 1] = -1.0;
        bwd[b * 2] = -2.25;
        bwd[b * 2 + 1] = 1.0;
        conf_f[b] = 0.9;
        conf_b[b] = 0.9;

        let s2 = 2 * flow_stride;
        fwd[s2 + b * 2] = 3.5;
        fwd[s2 + b * 2 + 1] = 0.25;
        bwd[s2 + b * 2] = -3.5;
        bwd[s2 + b * 2 + 1] = -0.25;
        conf_f[2 * conf_stride + b] = 0.8;
        conf_b[2 * conf_stride + b] = 0.8;
    }
    flags[flag_stride] = PAIR_FLAG_REPEAT;
    flags[3 * flag_stride] = PAIR_FLAG_CUT;

    client.upload_into(&ring.flow_fwd, &fwd).expect("upload fwd");
    client.upload_into(&ring.flow_bwd, &bwd).expect("upload bwd");
    client.upload_into(&ring.conf_fwd, &conf_f).expect("upload cf");
    client.upload_into(&ring.conf_bwd, &conf_b).expect("upload cb");
    client.upload_into(&ring.flags, &flags).expect("upload flags");

    let vec_stride_words = grid.mv_stride();
    let conf_out_stride_words = grid.conf_stride();
    let stats_stride_words = (align.pad_bytes(PAIR_STATS_WORDS * WORD_BYTES) / WORD_BYTES) as u32;

    let out_vectors = client
        .alloc(2 * grid.mv_field_bytes_per_neighbour())
        .expect("out_v");
    let out_offsets = client
        .alloc(2 * grid.mv_field_bytes_per_neighbour())
        .expect("out_o");
    let out_conf = client
        .alloc(2 * grid.confidence_bytes_per_neighbour())
        .expect("out_c");
    let out_stats = client
        .alloc(2 * u64::from(stats_stride_words) * WORD_BYTES)
        .expect("out_s");
    let scratch = ComposeScratch::new(&client, 4).expect("compose scratch");

    let entries = [
        ComposeLagEntry::present(3, &[0, 1, 2], 0, 0, 0),
        ComposeLagEntry::present(
            4,
            &[0, 1, 2, 3],
            vec_stride_words,
            conf_out_stride_words,
            stats_stride_words,
        ),
    ];

    compose_lags(
        &client,
        ring.buffers(),
        &entries,
        &scratch,
        &out_vectors,
        Some(&out_offsets),
        &out_conf,
        Some(&out_stats),
        OffsetMode::Fractional,
    )
    .expect("compose lags");

    let vecs: Vec<i32> = client.read(&out_vectors).expect("read vecs");
    let offs: Vec<f32> = client.read(&out_offsets).expect("read offs");
    let confs: Vec<f32> = client.read(&out_conf).expect("read confs");
    let stats: Vec<u32> = client.read(&out_stats).expect("read stats");

    // Lag +3 = (2.25 + 3.5, -1.0 + 0.25) = (5.75, -0.75) -> round (6, -1), frac (-0.25, +0.25).
    let center = (8 * ring_layout.blocks_x + 8) as usize;
    assert_eq!(vecs[center * 2], 6);
    assert_eq!(vecs[center * 2 + 1], -1);
    assert!((offs[center * 2] - -0.25).abs() < 1e-4);
    assert!((offs[center * 2 + 1] - 0.25).abs() < 1e-4);
    assert!((confs[center] - 0.8).abs() < 1e-4);
    assert_eq!(stats[STATS_PAIR_FLAGS as usize], PAIR_FLAG_REPEAT);
    assert_eq!(stats[STATS_CUT as usize], 0);

    // Lag +4 hits PAIR_FLAG_CUT at slot 3 -> mv = (0, 0), conf = -1.0, STATS_CUT = 1.
    let v1 = vec_stride_words as usize + center * 2;
    let c1 = conf_out_stride_words as usize + center;
    let s1 = stats_stride_words as usize;
    assert_eq!(vecs[v1], 0);
    assert_eq!(vecs[v1 + 1], 0);
    assert_eq!(confs[c1], -1.0);
    assert_eq!(stats[s1 + STATS_CUT as usize], 1);
}

#[test]
fn compose_multi_step_fb_check_detects_long_window_occlusion() {
    let client = test_gpu_client();
    let (width, height) = (64u32, 64u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 4, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let blocks = (ring_layout.blocks_x * ring_layout.blocks_y) as usize;
    let flow_stride = ring_layout.flow_stride_words() as usize;
    let conf_stride = ring_layout.conf_stride_words() as usize;

    let mut fwd = vec![0.0_f32; flow_stride * 4];
    let mut bwd = vec![0.0_f32; flow_stride * 4];
    let conf_f = vec![0.95_f32; conf_stride * 4];
    let conf_b = vec![0.95_f32; conf_stride * 4];
    let flags = vec![0_u32; ring_layout.flags_stride_words() as usize * 4];

    // 4 hops each shifting +2 px forward, but hop 3's backward flow diverges by 4 px!
    for hop in 0..4usize {
        for b in 0..blocks {
            fwd[hop * flow_stride + b * 2] = 2.0;
            bwd[hop * flow_stride + b * 2] = if hop == 3 { 2.0 } else { -2.0 };
        }
    }
    client.upload_into(&ring.flow_fwd, &fwd).expect("fwd");
    client.upload_into(&ring.flow_bwd, &bwd).expect("bwd");
    client.upload_into(&ring.conf_fwd, &conf_f).expect("cf");
    client.upload_into(&ring.conf_bwd, &conf_b).expect("cb");
    client.upload_into(&ring.flags, &flags).expect("flags");

    let out_vectors = client.alloc(grid.mv_field_bytes_per_neighbour()).expect("out_v");
    let out_conf = client
        .alloc(grid.confidence_bytes_per_neighbour())
        .expect("out_c");
    let scratch = ComposeScratch::new(&client, 4).expect("compose scratch");

    let entries = [ComposeLagEntry::present(4, &[0, 1, 2, 3], 0, 0, 0)];
    compose_lags(
        &client,
        ring.buffers(),
        &entries,
        &scratch,
        &out_vectors,
        None,
        &out_conf,
        None,
        OffsetMode::None,
    )
    .expect("compose 4 hops");

    let confs: Vec<f32> = client.read(&out_conf).expect("read conf");
    let center = (8 * ring_layout.blocks_x + 8) as usize;
    assert!(
        confs[center] < 0.0,
        "4-hop forward/backward divergence of 4 px must yield conf < 0.0, got {}",
        confs[center]
    );
}

#[test]
fn compose_reports_cut_even_when_block_zero_exits_frame_before_cut_hop() {
    let client = test_gpu_client();
    let (width, height) = (64u32, 64u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 4, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let scratch = ComposeScratch::new(&client, 4).expect("compose scratch");

    let flow_words = (ring_layout.flow_stride_bytes / WORD_BYTES) as usize;
    let conf_words = (ring_layout.conf_stride_bytes / WORD_BYTES) as usize;
    let flag_words = (ring_layout.flags_stride_bytes / WORD_BYTES) as usize;
    let blocks = (ring_layout.blocks_x * ring_layout.blocks_y) as usize;

    let mut fwd = vec![0.0_f32; 4 * flow_words];
    let mut bwd = vec![0.0_f32; 4 * flow_words];
    let conf = vec![1.0_f32; 4 * conf_words];
    let mut flags = vec![0u32; 4 * flag_words];

    // Hop 0 pans left by -8 px (pushing block 0 OOB), hop 1 pans left, hop 2 is a scene cut.
    for slot in 0..2 {
        for b in 0..blocks {
            fwd[slot * flow_words + b * 2] = -8.0;
            bwd[slot * flow_words + b * 2] = 8.0;
        }
    }
    flags[2 * flag_words] = PAIR_FLAG_CUT;

    client.upload_into(&ring.flow_fwd, &fwd).expect("fwd");
    client.upload_into(&ring.flow_bwd, &bwd).expect("bwd");
    client.upload_into(&ring.conf_fwd, &conf).expect("conf_fwd");
    client.upload_into(&ring.conf_bwd, &conf).expect("conf_bwd");
    client.upload_into(&ring.flags, &flags).expect("flags");

    let out_vectors = client.alloc(grid.mv_field_bytes_per_neighbour()).expect("out_v");
    let out_offsets = client.alloc(grid.mv_field_bytes_per_neighbour()).expect("out_o");
    let out_conf = client
        .alloc(grid.confidence_bytes_per_neighbour())
        .expect("out_c");
    let out_stats = client
        .alloc(crate::motion::pass::ring::PAIR_STATS_WORDS * WORD_BYTES)
        .expect("out_s");

    let entries = [ComposeLagEntry::present(3, &[0, 1, 2], 0, 0, 0)];
    compose_lags(
        &client,
        ring.buffers(),
        &entries,
        &scratch,
        &out_vectors,
        Some(&out_offsets),
        &out_conf,
        Some(&out_stats),
        OffsetMode::Fractional,
    )
    .expect("compose oob then cut");

    let vecs: Vec<i32> = client.read(&out_vectors).expect("read vecs");
    let confs: Vec<f32> = client.read(&out_conf).expect("read conf");
    let stats: Vec<u32> = client.read(&out_stats).expect("read stats");

    assert_eq!(
        stats[crate::motion::pass::constants::STATS_CUT as usize],
        1,
        "STATS_CUT must be 1 even when block 0 exits bounds before the cut hop"
    );
    assert_eq!(
        stats[crate::motion::flow::constants::STATS_PAIR_FLAGS as usize] & PAIR_FLAG_CUT,
        PAIR_FLAG_CUT,
        "STATS_PAIR_FLAGS must include PAIR_FLAG_CUT"
    );
    assert_eq!((vecs[0], vecs[1]), (0, 0), "block 0 must emit zero mv on cut");
    assert_eq!(confs[0], -1.0, "block 0 must emit conf -1.0 on cut");
}

#[test]
fn compose_leading_repeat_hops_preserve_integer_origin_bit_exact() {
    let client = test_gpu_client();
    let (width, height) = (64u32, 64u32);
    let align = StorageAlign::new(client.properties().storage_offset_alignment);
    let grid = fine_motion_ctx(width, height, 2, align);
    let ring_layout = FlowRingLayout::new(&grid, 4, align);
    let ring = FlowRing::new(&client, ring_layout.clone()).expect("flow ring");
    let blocks_x = ring_layout.blocks_x as usize;
    let blocks_y = ring_layout.blocks_y as usize;
    let flow_stride = ring_layout.flow_stride_words() as usize;
    let conf_stride = ring_layout.conf_stride_words() as usize;
    let flag_stride = ring_layout.flags_stride_words() as usize;

    // Slots 0 and 1 are REPEAT; slot 2 has spatially varying flow; slot 3 has constant flow.
    // A chain [0, 1, 2, 3] must produce bit-exact results identical to [2, 3].
    let mut fwd = vec![0.0_f32; flow_stride * 4];
    let mut bwd = vec![0.0_f32; flow_stride * 4];
    let mut conf_f = vec![1.0_f32; conf_stride * 4];
    let mut conf_b = vec![1.0_f32; conf_stride * 4];
    let mut flags = vec![0_u32; flag_stride * 4];
    flags[0] = PAIR_FLAG_REPEAT;
    flags[flag_stride] = PAIR_FLAG_REPEAT;

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let block = by * blocks_x + bx;
            let vx2 = ((bx % 5) as f32 - 2.0) * 1.25;
            let vy2 = ((by % 3) as f32 - 1.0) * 0.75;
            let cf2 = 0.65 + 0.02 * (bx % 7) as f32;
            let cb2 = 0.70 + 0.015 * (by % 5) as f32;

            fwd[2 * flow_stride + block * 2] = vx2;
            fwd[2 * flow_stride + block * 2 + 1] = vy2;
            bwd[2 * flow_stride + block * 2] = -vx2;
            bwd[2 * flow_stride + block * 2 + 1] = -vy2;
            conf_f[2 * conf_stride + block] = cf2;
            conf_b[2 * conf_stride + block] = cb2;

            fwd[3 * flow_stride + block * 2] = 1.5;
            fwd[3 * flow_stride + block * 2 + 1] = -0.5;
            bwd[3 * flow_stride + block * 2] = -1.5;
            bwd[3 * flow_stride + block * 2 + 1] = 0.5;
            conf_f[3 * conf_stride + block] = 0.85;
            conf_b[3 * conf_stride + block] = 0.80;
        }
    }

    client.upload_into(&ring.flow_fwd, &fwd).expect("upload fwd");
    client.upload_into(&ring.flow_bwd, &bwd).expect("upload bwd");
    client.upload_into(&ring.conf_fwd, &conf_f).expect("upload cf");
    client.upload_into(&ring.conf_bwd, &conf_b).expect("upload cb");
    client.upload_into(&ring.flags, &flags).expect("upload flags");

    let vec_stride = grid.mv_stride();
    let conf_out_stride = grid.conf_stride();
    let out_vectors = client
        .alloc(4 * grid.mv_field_bytes_per_neighbour())
        .expect("out_v");
    let out_offsets = client
        .alloc(4 * grid.mv_field_bytes_per_neighbour())
        .expect("out_o");
    let out_conf = client
        .alloc(4 * grid.confidence_bytes_per_neighbour())
        .expect("out_c");
    let scratch = ComposeScratch::new(&client, 4).expect("compose scratch");

    // Pair A (steps < 3): leading repeat + [2] vs direct [2].
    // Pair B (steps >= 3): 2 leading repeats + [2, 3] vs [2, 3] + 2 trailing repeats (both run FB check).
    let entries = [
        ComposeLagEntry::present(2, &[0, 2], 0, 0, 0),
        ComposeLagEntry::present(1, &[2], vec_stride, conf_out_stride, 0),
        ComposeLagEntry::present(4, &[0, 1, 2, 3], 2 * vec_stride, 2 * conf_out_stride, 0),
        ComposeLagEntry::present(4, &[2, 3, 0, 1], 3 * vec_stride, 3 * conf_out_stride, 0),
    ];

    compose_lags(
        &client,
        ring.buffers(),
        &entries,
        &scratch,
        &out_vectors,
        Some(&out_offsets),
        &out_conf,
        None,
        OffsetMode::Total,
    )
    .expect("compose leading repeats");

    let vecs: Vec<i32> = client.read(&out_vectors).expect("read vecs");
    let offs: Vec<f32> = client.read(&out_offsets).expect("read offs");
    let confs: Vec<f32> = client.read(&out_conf).expect("read confs");

    let total_blocks = blocks_x * blocks_y;
    for (pair_idx, (entry_a, entry_b)) in [(0_usize, 1_usize), (2_usize, 3_usize)].into_iter().enumerate() {
        for block in 0..total_blocks {
            let base_a = entry_a * vec_stride as usize + block * 2;
            let base_b = entry_b * vec_stride as usize + block * 2;
            assert_eq!(
                vecs[base_a], vecs[base_b],
                "pair {pair_idx} mv_x mismatch at block {block}"
            );
            assert_eq!(
                vecs[base_a + 1],
                vecs[base_b + 1],
                "pair {pair_idx} mv_y mismatch at block {block}"
            );
            assert_eq!(
                offs[base_a].to_bits(),
                offs[base_b].to_bits(),
                "pair {pair_idx} subpixel_x mismatch at block {block}"
            );
            assert_eq!(
                offs[base_a + 1].to_bits(),
                offs[base_b + 1].to_bits(),
                "pair {pair_idx} subpixel_y mismatch at block {block}"
            );
            assert_eq!(
                confs[entry_a * conf_out_stride as usize + block].to_bits(),
                confs[entry_b * conf_out_stride as usize + block].to_bits(),
                "pair {pair_idx} conf mismatch at block {block}"
            );
        }
    }
}
