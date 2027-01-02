use crate::gpu::{GpuBuffer, GpuClient, WORD_BYTES};
use crate::motion::chroma_map::Subsampling;
use crate::noise::scene::SceneShape;
use crate::noise::scene::state::SceneReading;
use crate::testing::test_gpu_client;

const WIDTH: u32 = 256;
const HEIGHT: u32 = 192;
const REACH: u32 = 2;
const DELAY: u32 = 12;

fn test_shape() -> SceneShape {
    SceneShape {
        width: WIDTH,
        height: HEIGHT,
        channels: 1,
        subsampling: Subsampling {
            shift_x: 0,
            shift_y: 0,
        },
        reach: REACH,
        delay: DELAY,
        bit_depth: 8,
        full_range: true,
    }
}

fn alloc_ring(gpu: &GpuClient, frames: u32, words_per_frame: u32) -> GpuBuffer {
    let bytes = u64::from(frames) * u64::from(words_per_frame) * WORD_BYTES;

    gpu.alloc(bytes).expect("allocate look-ahead plane ring")
}

#[test]
fn lookahead_planes_are_shared_only_while_the_ring_can_retain_them() {
    let gpu = test_gpu_client();
    let mut scene = SceneReading::new(&gpu, test_shape()).expect("scene");
    let words = WIDTH * HEIGHT;
    let depth = 2 * REACH + 2;

    let short = alloc_ring(&gpu, depth - 1, words);
    scene.store_plane(&gpu, &short, 0, 0).expect("copy short ring");
    let copied = scene.plane(0).expect("stored plane");
    assert_ne!(copied.buffer.id(), short.id(), "short ring must be copied");
    assert_eq!(copied.offset, 0, "copied plane starts at byte 0");

    // Use different periods for the source and scene rings. Frame 0 is evicted by the scene before
    // the source advances back to byte zero.
    let full = alloc_ring(&gpu, depth + 1, words);
    for frame in 0..=depth + 1 {
        let offset = (frame % (depth + 1)) * words;
        scene
            .store_plane(&gpu, &full, offset, u64::from(frame))
            .expect("retain plane");
        let view = scene.plane(u64::from(frame)).expect("retained plane");
        assert_eq!(view.buffer.id(), full.id(), "full ring plane should be shared");
        assert_eq!(view.offset, u64::from(offset) * WORD_BYTES);
        assert_eq!(view.bytes, u64::from(words) * WORD_BYTES);

        if frame >= depth {
            assert!(
                scene.plane(u64::from(frame - depth)).is_none(),
                "evicted frame must no longer be visible"
            );
        }
    }

    let next = u64::from(depth + 2);
    scene
        .store_plane(&gpu, &full, 0, next)
        .expect("copy displaced plane");
    let displaced = scene.plane(next).expect("displaced plane");
    assert_ne!(
        displaced.buffer.id(),
        full.id(),
        "misaligned ring phase must fall back to copy"
    );

    let odd = SceneShape {
        width: WIDTH - 1,
        height: HEIGHT - 1,
        ..test_shape()
    };
    let mut odd_scene = SceneReading::new(&gpu, odd).expect("odd scene");
    let odd_words = odd.width * odd.height;
    let odd_ring = alloc_ring(&gpu, depth, odd_words);
    let alignment = gpu.properties().storage_offset_alignment;
    let aligned = (u64::from(odd_words) * WORD_BYTES).is_multiple_of(alignment);

    for frame in 0..2 {
        odd_scene
            .store_plane(&gpu, &odd_ring, odd_words * frame, u64::from(frame))
            .expect("odd plane");
        let view = odd_scene.plane(u64::from(frame)).expect("odd plane view");
        assert_eq!(
            view.buffer.id() == odd_ring.id(),
            aligned,
            "odd-sized plane sharing must match storage offset alignment"
        );
    }
}
