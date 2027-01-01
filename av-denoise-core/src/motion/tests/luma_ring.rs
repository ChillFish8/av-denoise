use crate::engine::align::StorageAlign;
use crate::motion::Subsampling;
use crate::motion::luma_ring::LumaMotionRing;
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

    let ring = LumaMotionRing::new(&client, &chroma, RADIUS, subsampling, SLOTS, READING_SLOTS, false);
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
        SLOTS,
        READING_SLOTS,
        true,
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
fn window_slots_for_scales_with_lockstep_post_stages() {
    assert_eq!(LumaMotionRing::window_slots_for(2, 0), 5);
    assert_eq!(LumaMotionRing::window_slots_for(2, 1), 5);
    assert_eq!(LumaMotionRing::window_slots_for(2, 2), 7);
    assert_eq!(LumaMotionRing::window_slots_for(1, 0), 3);
    assert_eq!(LumaMotionRing::window_slots_for(1, 1), 3);
    assert_eq!(LumaMotionRing::window_slots_for(1, 2), 4);

    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let chroma = fine_motion_ctx(64, 48, 0, align);
    let subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };
    let slots = LumaMotionRing::window_slots_for(RADIUS, 2);
    let ring = LumaMotionRing::new(&client, &chroma, RADIUS, subsampling, slots, READING_SLOTS, false)
        .expect("luma motion ring allocates");
    assert_eq!(ring.window_slots(), slots as usize);

    for frame in 0..slots {
        ring.window_slot(frame);
    }
    for frame in 0..slots {
        assert!(
            ring.read_window(frame).is_some(),
            "frame {frame} must still be present across {slots} slots"
        );
    }
}

#[test]
fn shared_composed_scene_lags_respect_lockstep_post_stage_slot_count() {
    use crate::motion::pass::grid::PassGrid;
    use crate::motion::pass::params::FINE;

    let client = test_gpu_client();
    let align = StorageAlign::from_gpu_client(&client);
    let chroma = fine_motion_ctx(64, 48, 0, align);
    let luma_grid = PassGrid::for_level(128, 96, &FINE);
    let subsampling = Subsampling {
        shift_x: 1,
        shift_y: 1,
    };
    let slots = LumaMotionRing::window_slots_for(RADIUS, 2);
    assert!(
        slots > READING_SLOTS,
        "test exercises window_slots > reading_slots"
    );

    let ring = LumaMotionRing::new(&client, &chroma, RADIUS, subsampling, slots, READING_SLOTS, false)
        .expect("luma motion ring allocates");

    for frame in 0..u64::from(slots) {
        let held = vec![-1, 1];
        ring.acquire_scene_lags_slot(&client, luma_grid, frame)
            .expect("acquire scene lag slot");
        ring.publish_scene_lags(frame, luma_grid, held);
    }

    for frame in 0..u64::from(slots) {
        let shared = ring
            .composed_scene_lags(frame)
            .expect("shared scene lags must not be overwritten across lockstep post-stage slots");
        assert_eq!(shared.held, vec![-1, 1]);
    }

    ring.clear_readings();
    assert!(ring.composed_scene_lags(0).is_none());
}
