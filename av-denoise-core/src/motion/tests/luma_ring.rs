use crate::engine::align::StorageAlign;
use crate::motion::Subsampling;
use crate::motion::luma_ring::LumaMotionRing;
use crate::motion::pass::gather::{GatherShape, GatherSubpixel, launch_gather_subpixel};
use crate::motion::pass::grid::fine_motion_ctx;
use crate::testing::test_gpu_client;

const RADIUS: u32 = 2;
const FRAME: u32 = 3;
const SLOTS: u32 = 2 * RADIUS + 1;
const READING_SLOTS: u32 = 4;

fn ring() -> LumaMotionRing {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let chroma = fine_motion_ctx(64, 48, 0, align);
    let subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };

    let ring = LumaMotionRing::new(&client, &chroma, RADIUS, subsampling, READING_SLOTS, false, false);
    ring.expect("luma motion ring allocates")
}

#[test]
fn a_written_frame_reads_back() {
    let ring = ring();
    ring.window_slot(FRAME);

    assert!(ring.read_window(FRAME).is_some());
}

#[test]
fn a_frame_sharing_the_slot_reads_nothing() {
    let ring = ring();
    ring.window_slot(FRAME);

    assert!(ring.read_window(FRAME + SLOTS).is_none());
}

#[test]
fn clear_empties_every_slot() {
    let ring = ring();
    ring.window_slot(FRAME);
    ring.clear();

    assert!(ring.read_window(FRAME).is_none());
}

#[test]
fn a_reading_reads_back_only_for_its_frame() {
    let ring = ring();
    ring.reading_slot(FRAME);
    let own = ring.read_reading(FRAME);
    let sharing = ring.read_reading(FRAME + READING_SLOTS);

    assert!(own.is_some());
    assert!(sharing.is_none());
}

#[test]
fn clear_empties_the_reading_slots() {
    let ring = ring();
    ring.reading_slot(FRAME);
    ring.clear();

    assert!(ring.read_reading(FRAME).is_none());
}

#[test]
fn subpixel_disabled_allocates_no_subpixel_slot() {
    let ring = ring();

    assert!(ring.subpixel_slot(FRAME).is_none());
}

#[test]
fn pass_gather_subpixel_combines_vectors_and_offsets_and_zeros_inactive_lags() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let grid = fine_motion_ctx(64, 48, 0, align);
    let shape = GatherShape::of_grid(&grid);
    let blocks = shape.blocks as usize;
    let stride = shape.vector_stride as usize;

    // Two source slices in the pass ring, each `stride` words.
    let mut vectors = vec![0_i32; 2 * stride];
    let mut offsets = vec![0.0_f32; 2 * stride];
    for block in 0..blocks {
        let base_0 = block * 2;
        vectors[base_0] = 2;
        vectors[base_0 + 1] = -3;
        offsets[base_0] = 0.25;
        offsets[base_0 + 1] = -0.5;

        let base_1 = stride + block * 2;
        vectors[base_1] = -1;
        vectors[base_1 + 1] = 4;
        offsets[base_1] = 0.75;
        offsets[base_1 + 1] = 0.125;
    }

    // 3 rows: row 0 live at slice 0, row 1 inactive, row 2 live at slice 1.
    let rows = 3_u32;
    let table: [u32; 12] = [0, 0, 0, 1, 0, 0, 0, 0, shape.vector_stride, 0, 0, 1];

    let gpu_vectors = client.upload_read_only(&vectors).expect("upload vectors");
    let gpu_offsets = client.upload_read_only(&offsets).expect("upload offsets");
    let gpu_table = client.upload_read_only(&table).expect("upload table");
    let out_words = rows as usize * stride;
    let initial = vec![99.0_f32; out_words];
    let gpu_out = client.upload(&initial).expect("upload output");

    let gather = GatherSubpixel {
        vectors: &gpu_vectors,
        offsets: &gpu_offsets,
        table: &gpu_table,
        rows,
        out_subpixel: &gpu_out,
    };
    launch_gather_subpixel(&client, &gather, shape).expect("launch pass_gather_subpixel");

    let result: Vec<f32> = client.read(&gpu_out).expect("read subpixel output");
    for block in 0..blocks {
        let row0 = block * 2;
        assert_eq!(result[row0], 2.25);
        assert_eq!(result[row0 + 1], -3.5);

        let row1 = stride + block * 2;
        assert_eq!(result[row1], 0.0);
        assert_eq!(result[row1 + 1], 0.0);

        let row2 = 2 * stride + block * 2;
        assert_eq!(result[row2], -0.25);
        assert_eq!(result[row2 + 1], 4.125);
    }
}

#[test]
fn subpixel_luma_ring_maps_uniform_yuv420_without_truncation() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let luma_grid = fine_motion_ctx(128, 96, 0, align);
    let chroma_grid = fine_motion_ctx(64, 48, 0, align);
    let subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };
    let neighbours = 2 * RADIUS;

    let ring = LumaMotionRing::new(
        &client,
        &chroma_grid,
        RADIUS,
        subsampling,
        READING_SLOTS,
        true,
        false,
    )
    .expect("subpixel luma motion ring allocates");

    let luma_blocks = (luma_grid.blocks_x * luma_grid.blocks_y) as usize;
    let luma_stride = luma_grid.mv_stride() as usize;
    let luma_conf_stride = luma_grid.conf_stride() as usize;
    let luma_vectors = vec![1_i32; neighbours as usize * luma_stride];
    let luma_conf = vec![1.0_f32; neighbours as usize * luma_conf_stride];
    let mut luma_subpixel = vec![0.0_f32; neighbours as usize * luma_stride];
    for field in 0..neighbours as usize {
        for block in 0..luma_blocks {
            let index = field * luma_stride + block * 2;
            luma_subpixel[index] = 1.0;
            luma_subpixel[index + 1] = 0.5;
        }
    }

    let gpu_vectors = client.upload_read_only(&luma_vectors).expect("upload vectors");
    let gpu_conf = client.upload_read_only(&luma_conf).expect("upload confidence");
    let gpu_subpixel = client.upload_read_only(&luma_subpixel).expect("upload subpixel");

    ring.share_window(
        &client,
        &gpu_vectors,
        &gpu_conf,
        Some(&gpu_subpixel),
        &luma_grid,
        FRAME,
        neighbours,
    )
    .expect("share_window maps subpixel fields");

    let chroma_subpixel_buf = ring.subpixel_slot(FRAME).expect("subpixel slot allocated");
    let chroma_subpixel: Vec<f32> = client.read(&chroma_subpixel_buf).expect("read chroma subpixel");
    let chroma_blocks = (chroma_grid.blocks_x * chroma_grid.blocks_y) as usize;
    let chroma_stride = chroma_grid.mv_stride() as usize;

    for field in 0..neighbours as usize {
        for block in 0..chroma_blocks {
            let index = field * chroma_stride + block * 2;
            assert_eq!(chroma_subpixel[index], 0.5);
            assert_eq!(chroma_subpixel[index + 1], 0.25);
        }
    }
}

#[test]
fn luma_motion_ring_maps_backward_flow_and_pair_flags_to_chroma_420_422_444() {
    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let luma_grid = fine_motion_ctx(128, 96, 0, align);

    for subsampling in [
        Subsampling {
            shift_x: 1,
            shift_y: 1,
        },
        Subsampling {
            shift_x: 1,
            shift_y: 0,
        },
        Subsampling {
            shift_x: 0,
            shift_y: 0,
        },
    ] {
        let chroma_w = 128 >> subsampling.shift_x;
        let chroma_h = 96 >> subsampling.shift_y;
        let chroma_grid = fine_motion_ctx(chroma_w, chroma_h, 0, align);
        let ring = LumaMotionRing::new(
            &client,
            &chroma_grid,
            RADIUS,
            subsampling,
            READING_SLOTS,
            false,
            true,
        )
        .expect("backward-flow ring allocates");
        assert!(ring.has_backward_flow());
        assert!(!ring.has_subpixel());

        let luma_bwd =
            crate::motion::flow::ring::BackwardFlow::allocate(&client, &luma_grid).expect("alloc luma bwd");
        let luma_blocks = (luma_grid.blocks_x * luma_grid.blocks_y) as usize;
        let mut flow_data = vec![0.0_f32; luma_grid.mv_stride() as usize];
        for b in 0..luma_blocks {
            flow_data[b * 2] = 4.0;
            flow_data[b * 2 + 1] = -2.0;
        }
        let conf_data = vec![0.75_f32; luma_grid.conf_stride() as usize];
        client
            .upload_into(&luma_bwd.flow, &flow_data)
            .expect("upload flow");
        client
            .upload_into(&luma_bwd.confidence, &conf_data)
            .expect("upload conf");
        client
            .write_small(
                &luma_bwd.pair_flags,
                &[crate::motion::flow::constants::PAIR_FLAG_REPEAT],
            )
            .expect("upload flags");

        ring.share_backward_flow(&client, &luma_bwd, &luma_grid, FRAME)
            .expect("share backward flow");
        let chroma_bwd = ring.read_backward_flow(FRAME).expect("read chroma backward flow");

        let chroma_flow: Vec<f32> = client.read(&chroma_bwd.flow).expect("read chroma flow");
        let chroma_conf: Vec<f32> = client.read(&chroma_bwd.confidence).expect("read chroma conf");
        let chroma_flags: Vec<u32> = client.read(&chroma_bwd.pair_flags).expect("read chroma flags");
        let expected_x = 4.0 / (1u32 << subsampling.shift_x) as f32;
        let expected_y = -2.0 / (1u32 << subsampling.shift_y) as f32;
        assert!((chroma_flow[0] - expected_x).abs() < 1e-5);
        assert!((chroma_flow[1] - expected_y).abs() < 1e-5);
        assert!((chroma_conf[0] - 0.75).abs() < 1e-5);
        assert_eq!(chroma_flags[0], crate::motion::flow::constants::PAIR_FLAG_REPEAT);
    }
}
