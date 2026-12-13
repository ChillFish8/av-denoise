use av_denoise::{ChromaSiting, Depth, FrameLayout, Subsampling};

use crate::pipeline::{
    DEFAULT_FRAME_BUDGET_BYTES,
    LOW_MEMORY_FRAME_BUDGET_BYTES,
    resolve_frame_budget,
    resolve_workers,
};

const GIB: u64 = 1 << 30;

fn layout_for(width: u32, height: u32) -> FrameLayout {
    FrameLayout {
        width,
        height,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Unknown,
        full_range: false,
    }
}

#[test]
fn resolve_workers_scales_with_memory_for_1080p() {
    let hd = layout_for(1920, 1080);

    assert_eq!(resolve_workers(hd, Some(16 * GIB), None), 2);
    assert_eq!(resolve_workers(hd, Some(8 * GIB), None), 2);
    assert_eq!(resolve_workers(hd, Some(4 * GIB), None), 1);
    assert_eq!(resolve_workers(hd, Some(2 * GIB), None), 1);
    assert_eq!(resolve_workers(hd, None, None), 2);
    assert_eq!(resolve_workers(hd, Some(0), None), 2);
}

#[test]
fn resolve_workers_uses_one_worker_for_4k_inputs() {
    let thirty_two_gib = Some(32 * GIB);
    let layouts = [
        layout_for(3840, 2160),
        layout_for(4096, 2160),
        layout_for(3840, 1600),
        layout_for(2160, 3840),
    ];

    for layout in layouts {
        assert_eq!(resolve_workers(layout, thirty_two_gib, None), 1);
    }
}

#[test]
fn resolve_workers_honours_explicit_override() {
    let uhd = layout_for(3840, 2160);

    assert_eq!(resolve_workers(uhd, Some(32 * GIB), Some(3)), 3);
    assert_eq!(resolve_workers(uhd, Some(2 * GIB), Some(4)), 4);
}

#[test]
fn resolve_frame_budget_scales_with_memory() {
    assert_eq!(
        resolve_frame_budget(Some(16 * GIB), None),
        DEFAULT_FRAME_BUDGET_BYTES,
    );
    assert_eq!(
        resolve_frame_budget(Some(8 * GIB), None),
        LOW_MEMORY_FRAME_BUDGET_BYTES,
    );
    assert_eq!(
        resolve_frame_budget(Some(4 * GIB), None),
        LOW_MEMORY_FRAME_BUDGET_BYTES,
    );
    assert_eq!(resolve_frame_budget(None, None), DEFAULT_FRAME_BUDGET_BYTES);
    assert_eq!(resolve_frame_budget(Some(0), None), DEFAULT_FRAME_BUDGET_BYTES);
}

#[test]
fn resolve_frame_budget_honours_explicit_override() {
    let explicit = 512 << 20;

    assert_eq!(resolve_frame_budget(Some(4 * GIB), Some(explicit)), explicit);
}
