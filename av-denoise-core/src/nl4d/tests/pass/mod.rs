mod fixture;
mod grain;
mod twin;

use std::sync::Arc;

use self::fixture::{CONTINUATION_FRAME, CUT_FRAME, PassFixture};
use self::twin::CollabPass;
use crate::gpu::tests::stream::StreamTwin;
use crate::testing::test_gpu_client;

#[test]
fn collab_pass_stream_runs_on_rust_gpu() {
    let gpu = test_gpu_client();
    let supports_f16 = gpu.properties().supports_f16;
    let cases = [
        (1u32, 1u32, false, false),
        (3u32, 1u32, supports_f16, true),
        (1u32, 2u32, false, true),
    ];

    for (temporal_radius, channels, f16_search, split_search) in cases {
        let fixture = PassFixture::synthetic_for_validation(temporal_radius, channels);
        let config = fixture.config_with(f16_search, split_search);
        let schedule = Arc::clone(&fixture.schedule);
        let client = test_gpu_client();
        let mut pass = CollabPass::new(client, config, schedule).expect("create pass twin");

        for (push, frame) in fixture.frames.iter().enumerate() {
            if push == CUT_FRAME {
                pass.reset();
            }

            if push == CONTINUATION_FRAME {
                pass.reset();
                pass.mark_continuation();
            }

            pass.push(frame).expect("rust-gpu push succeeds");
            let words = pass.read();
            assert!(!words.is_empty(), "StreamTwin::read returns words");
        }
    }
}

#[test]
fn stream_start_zeroes_every_region_on_rust_gpu() {
    let sentinel = 0x55AA_1234_i32;

    for &temporal_radius in &[1u32, 3u32] {
        let fixture = PassFixture::synthetic_for_validation(temporal_radius, 1);
        let config = fixture.config_with(false, false);
        let schedule = Arc::clone(&fixture.schedule);
        let client = test_gpu_client();
        let mut pass = CollabPass::new(client, config, schedule).expect("create pass twin");

        pass.fill_accum_sentinel(sentinel).expect("fill sentinel");
        pass.zero_whole_ring().expect("zero whole ring");

        let (accum, wsum) = pass.read_accum_and_wsum().expect("read accum and wsum");
        assert!(accum.iter().all(|&word| word == 0));
        assert!(wsum.iter().all(|&word| word == 0));
    }
}
