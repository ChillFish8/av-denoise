use super::reseed::{layout, nl4d_pinned_plane_options, ramp_clip};
use crate::{Algorithm, IndexedGrainChunk, Nl4dOptions, PlanarDenoiser, ReseedWindow, StabilizeStrength};

fn grain_nl4d_options(stabilize: Option<StabilizeStrength>) -> crate::PlaneOptions {
    let mut options = nl4d_pinned_plane_options(2);
    let Algorithm::Nl4d(mut nl4d) = options.algorithm else {
        panic!("expected Nl4d options");
    };
    nl4d.grain_data = true;
    nl4d.stabilize = stabilize;
    options.algorithm = Algorithm::Nl4d(nl4d);

    options
}

fn assert_contiguous_stream_frames(chunks: &[IndexedGrainChunk], expected_start: u32, expected_end: u32) {
    assert!(!chunks.is_empty(), "expected at least one grain chunk");

    let mut next_frame = expected_start;
    for indexed in chunks {
        assert_eq!(
            indexed.first_stream_frame, next_frame,
            "chunk first_stream_frame should advance contiguously"
        );
        assert!(indexed.chunk.frames > 0, "empty chunks should be skipped");
        next_frame += indexed.chunk.frames;
    }

    assert_eq!(
        next_frame, expected_end,
        "chunks should cover {expected_start}..{expected_end}"
    );
}

#[test]
fn drain_indexed_tracks_mid_stream_drains_across_chunk_boundary() {
    let frame_layout = layout();
    let options = grain_nl4d_options(None);
    let frames = ramp_clip(&frame_layout, 30);
    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).expect("denoiser creation");

    let mut luma_chunks = Vec::new();
    let mut chroma_chunks = Vec::new();

    for (index, frame) in frames.iter().enumerate() {
        denoiser.push(frame).expect("push");
        let _ = denoiser.recv().expect("recv");

        if (index + 1) % 10 == 0 {
            let drained = denoiser.drain_indexed_grain_chunks().expect("mid-stream drain");
            luma_chunks.extend(drained.luma);
            chroma_chunks.extend(drained.chroma);
        }
    }

    denoiser.flush(|_| {}).expect("flush");
    let tail = denoiser.drain_indexed_grain_chunks().expect("tail drain");
    luma_chunks.extend(tail.luma);
    chroma_chunks.extend(tail.chroma);

    assert_contiguous_stream_frames(&luma_chunks, 0, 30);
    assert_contiguous_stream_frames(&chroma_chunks, 0, 30);
}

#[test]
fn drain_indexed_attributes_mid_clip_reseed_window_for_plain_and_stabilised() {
    let frame_layout = layout();

    for stabilize in [None, Some(StabilizeStrength::MEDIUM)] {
        let options = grain_nl4d_options(stabilize);
        let mut denoiser = PlanarDenoiser::create(&options, frame_layout).expect("denoiser creation");
        let span = denoiser.window_span();
        let clip_len = span.frame_count() + 12;
        let frames = ramp_clip(&frame_layout, clip_len);

        let target = span.behind + 3;
        let first = target - span.behind;
        let last = target + span.ahead;
        let window = frames[first..=last].to_vec();
        let request = ReseedWindow {
            frames: &window,
            target: target - first,
            at_clip_start: false,
            at_clip_end: false,
        };

        let outputs = denoiser.reseed_window(request).expect("reseed_window");
        assert_eq!(outputs.len(), 1, "mid-clip reseed returns only target");

        let drained = denoiser.drain_indexed_grain_chunks().expect("drain after reseed");
        assert!(
            !drained.luma.is_empty(),
            "expected luma grain chunks after reseed"
        );
        assert!(
            !drained.chroma.is_empty(),
            "expected chroma grain chunks after reseed"
        );

        let luma_start = drained.luma[0].first_stream_frame;
        let luma_end = drained
            .luma
            .last()
            .map(|indexed| indexed.first_stream_frame + indexed.chunk.frames)
            .expect("non-empty luma chunks");
        let chroma_start = drained.chroma[0].first_stream_frame;
        let chroma_end = drained
            .chroma
            .last()
            .map(|indexed| indexed.first_stream_frame + indexed.chunk.frames)
            .expect("non-empty chroma chunks");

        assert_contiguous_stream_frames(&drained.luma, luma_start, luma_end);
        assert_contiguous_stream_frames(&drained.chroma, chroma_start, chroma_end);
        assert_eq!(
            luma_start, chroma_start,
            "luma and chroma start frames must match"
        );
        assert_eq!(luma_end, chroma_end, "luma and chroma end frames must match");

        let target_in_stream = (target - first) as u32;
        assert!(
            luma_start < target_in_stream,
            "mid-clip reseed measures warmup frames before target ({luma_start} < {target_in_stream})"
        );

        let expected_min_end = if stabilize.is_some() {
            target_in_stream + 1 + denoiser.temporal_radius()
        } else {
            target_in_stream + 1
        };
        assert_eq!(
            luma_end, expected_min_end,
            "measured stream frames should reach target (plus radius when stabilised)"
        );
    }
}

#[test]
fn discard_grain_chunks_clears_pending_chunks_even_when_poisoned() {
    let frame_layout = layout();
    let mut options = nl4d_pinned_plane_options(2);
    options.algorithm = Algorithm::Nl4d(Nl4dOptions {
        sigma: Some(3.0 / 255.0),
        grain_data: true,
        ..Nl4dOptions::default()
    });
    let frames = ramp_clip(&frame_layout, 20);
    let mut denoiser = PlanarDenoiser::create(&options, frame_layout).expect("denoiser creation");

    for frame in &frames[..18] {
        denoiser.push(frame).expect("push");
        let _ = denoiser.recv().expect("recv");
    }

    denoiser.host_mut().expect("live host").poison_for_test();
    denoiser.discard_grain_chunks();

    let poisoned_drain = denoiser.drain_indexed_grain_chunks();
    assert!(
        poisoned_drain.is_err(),
        "drain_indexed_grain_chunks must still fail while poisoned"
    );

    let span = denoiser.window_span();
    let short_frames = ramp_clip(&frame_layout, 4);
    let request = ReseedWindow {
        frames: &short_frames,
        target: 0,
        at_clip_start: true,
        at_clip_end: true,
    };
    assert!(short_frames.len() < span.frame_count());

    let outputs = denoiser.reseed_window(request).expect("reseed clears poison");
    assert_eq!(outputs.len(), 4);

    let drained = denoiser
        .drain_indexed_grain_chunks()
        .expect("drain after fresh reseed");
    assert_contiguous_stream_frames(&drained.luma, 0, 4);
    assert_contiguous_stream_frames(&drained.chroma, 0, 4);
}
