mod chroma_dims;
// Gated on `vulkan` because the planar denoiser it builds names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod chroma_flow_reseed;
// Gated on `vulkan` because the planar denoiser it builds names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod chroma_guide;
mod cli_options;
// Gated on `vulkan` because the planar denoiser it builds names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod grain_index;
mod layout;
// Gated on `vulkan` because `luma_chroma_options` names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod lockstep;
// Gated on `vulkan` because `chroma_only_options` names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod passthrough_retry;
// Gated on `vulkan` because the planar denoiser it builds names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod measured_reseed;
// Gated on `vulkan` because the planar denoiser it builds names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod nl4d_reseed;
// Gated on `vulkan` because the planar denoiser it builds names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod nlmeans_reseed;
// Gated on `vulkan` because the planar denoiser it builds names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod pan_reseed;
// Gated on `vulkan` because the planar denoiser it builds names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod profile_keys;
mod push_retry;
// Gated on `vulkan` because the planar denoiser it builds names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod stabilise;
// Gated on `vulkan` because the planar denoiser it builds names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod timing;
// Gated on `vulkan` because only the Vulkan runtime opens an own device.
#[cfg(feature = "vulkan")]
mod tune_placement;
// Gated on `vulkan` because the planar denoiser it builds names the `Vulkan` accelerator variant.
#[cfg(feature = "vulkan")]
mod wiener;

use super::*;

// The tests name the `Vulkan` accelerator, which only exists with the `vulkan` feature.
#[cfg(feature = "vulkan")]
mod reseed {
    use std::collections::BTreeMap;

    use super::*;
    use crate::{EdgePadding, HqParams, Nl4dOptions, NlmeansHqOptions, NlmeansOptions};

    pub(super) fn layout() -> FrameLayout {
        FrameLayout {
            width: 64,
            height: 64,
            subsampling: Subsampling::Yuv420,
            depth: Depth::Eight,
            chroma_siting: ChromaSiting::Unknown,
            full_range: false,
        }
    }

    /// Temporal nlmeans at `radius`, denoising both planes independently.
    pub(super) fn test_plane_options(radius: u32) -> PlaneOptions {
        PlaneOptions {
            accelerators: vec![crate::testing::test_accelerator()],
            device: crate::testing::test_device(),
            intent: ChannelIntent::LumaChroma,
            mode: DenoisingMode::Temporal { radius },
            algorithm: Algorithm::default(),
            luma_strength: None,
            chroma_strength: None,
            luma_lambda_ht: None,
            chroma_lambda_ht: None,
            luma_sigma_scale: None,
            chroma_sigma_scale: None,
            luma_lambda_ht_scale: None,
            chroma_lambda_ht_scale: None,
            luma_wiener: None,
            chroma_wiener: None,
            luma_stabilize: None,
            chroma_stabilize: None,
            luma_stabilize_smoothing: None,
            chroma_stabilize_smoothing: None,
            tuning: TuningMode::Off,
            deterministic: false,
        }
    }

    pub(super) fn test_plane_options_with_intent(radius: u32, intent: ChannelIntent) -> PlaneOptions {
        PlaneOptions {
            intent,
            ..test_plane_options(radius)
        }
    }

    /// A small xorshift generator, so the test data is the same on every run.
    pub(super) fn pseudo_random(mut state: u64) -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    }

    /// One plane's bytes for frame `frame_index`.
    ///
    /// A spatial ramp, a per-frame offset and a deterministic dither are summed and clamped, so a
    /// temporal filter has real signal and real noise to work with.
    pub(super) fn ramp_plane(pixels: usize, width: u32, frame_index: usize, plane_seed: u64) -> Vec<u8> {
        let width = width.max(1) as usize;

        (0..pixels)
            .map(|i| {
                let x = (i % width) as u32;
                let y = (i / width) as u32;
                let spatial = x.wrapping_add(y) % 120;
                let frame_offset = (frame_index as u32 * 7) % 60;
                let seed = (i as u64) ^ (frame_index as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ plane_seed;
                let dither = (pseudo_random(seed) % 16) as u32;
                let value = 20 + spatial + frame_offset + dither;
                value.min(235) as u8
            })
            .collect()
    }

    /// `count` frames whose bytes vary per frame and per pixel, so a temporal filter sees a
    /// non-degenerate signal.
    pub(super) fn ramp_clip(layout: &FrameLayout, count: usize) -> Vec<Planes> {
        let (chroma_width, _) = layout.chroma_dims();

        (0..count)
            .map(|frame_index| {
                let y_plane = ramp_plane(layout.luma_pixels(), layout.width, frame_index, 1);
                let u_plane = ramp_plane(layout.chroma_pixels(), chroma_width, frame_index, 2);
                let v_plane = ramp_plane(layout.chroma_pixels(), chroma_width, frame_index, 3);

                Planes {
                    y: y_plane,
                    u: u_plane,
                    v: v_plane,
                }
            })
            .collect()
    }

    /// Renders every frame through the streaming path.
    pub(super) fn stream_all(options: &PlaneOptions, frames: &[Planes]) -> Vec<Planes> {
        let frame_layout = layout();
        let mut denoiser = PlanarDenoiser::create(options, frame_layout).unwrap();
        let mut outputs = Vec::new();
        for frame in frames {
            denoiser.push(frame).unwrap();
            if let Some(planes) = denoiser.recv().unwrap() {
                outputs.push(planes);
            }
        }

        denoiser.flush(|planes| outputs.push(planes)).unwrap();
        outputs
    }

    pub(super) fn window_of(frames: &[Planes], target: usize, radius: usize) -> Vec<Planes> {
        (0..(2 * radius + 1))
            .map(|i| {
                let index = (target + i).saturating_sub(radius).min(frames.len() - 1);
                frames[index].clone()
            })
            .collect()
    }

    /// The bad reseed must be rejected, so the output matches a denoiser that never saw it.
    pub(super) fn next_frame_after_a_rejected_reseed(
        options: &PlaneOptions,
        frames: &[Planes],
        good_target: usize,
        bad_target: usize,
    ) -> (Planes, Planes) {
        let frame_layout = layout();
        let mut control = PlanarDenoiser::create(options, frame_layout).unwrap();
        let mut tested = PlanarDenoiser::create(options, frame_layout).unwrap();
        let span = control.window_span();

        let good_window = window_of_span(frames, good_target, span);
        let mut bad_window = window_of_span(frames, bad_target, span);
        let middle = bad_window.len() / 2;
        bad_window[middle].u.pop();

        control.reseed(&good_window).unwrap();
        tested.reseed(&good_window).unwrap();

        let rejected = tested.reseed(&bad_window);
        assert!(
            rejected.is_err(),
            "a window with a short U plane should be rejected"
        );

        let next_frame = &frames[good_target + 1 + span.ahead];
        control.push(next_frame).unwrap();
        tested.push(next_frame).unwrap();

        let expected = control.recv().unwrap().expect("control frame");
        let got = tested.recv().unwrap().expect("tested frame");
        (expected, got)
    }

    /// Pinning it keeps these tests on what the window shape and pass sequence decide.
    pub(super) fn nl4d_plane_options(radius: u32) -> PlaneOptions {
        let nl4d_options = Nl4dOptions {
            sigma: Some(0.03),
            ..Nl4dOptions::default()
        };

        PlaneOptions {
            algorithm: Algorithm::Nl4d(nl4d_options),
            ..test_plane_options(radius)
        }
    }

    /// The window `span` needs for frame `target`, clamped at both clip ends like `window_of`.
    ///
    /// A shifted span never repeats a clip's end frames, so its window must lie strictly inside the
    /// clip. Use [reseed_clipped] for a target nearer the ends, as a stream does for every span.
    pub(super) fn window_of_span(frames: &[Planes], target: usize, span: WindowSpan) -> Vec<Planes> {
        if span.edges == EdgePadding::Shifted {
            let touches_start = target <= span.behind;
            let touches_end = target + span.ahead >= frames.len() - 1;
            assert!(
                !touches_start && !touches_end,
                "a shifted window for frame {target} of {} reaches a clip end, use reseed_clipped",
                frames.len()
            );
        }

        (0..span.frame_count())
            .map(|i| {
                let index = (target + i).saturating_sub(span.behind).min(frames.len() - 1);
                frames[index].clone()
            })
            .collect()
    }

    /// The window around frame `target` that stops at the clip's ends.
    ///
    /// It never repeats an end frame, and returns the target's index in it.
    fn clipped_window_of(
        frames: &[Planes],
        target: usize,
        span: WindowSpan,
    ) -> (Vec<Planes>, ReseedWindowFlags) {
        let first = target.saturating_sub(span.behind);
        let last = (target + span.ahead).min(frames.len() - 1);
        let window = frames[first..=last].to_vec();
        let flags = ReseedWindowFlags {
            target: target - first,
            at_clip_start: first == 0,
            at_clip_end: last == frames.len() - 1,
        };

        (window, flags)
    }

    struct ReseedWindowFlags {
        target: usize,
        at_clip_start: bool,
        at_clip_end: bool,
    }

    pub(super) fn reseed_clipped(
        denoiser: &mut PlanarDenoiser,
        frames: &[Planes],
        target: usize,
    ) -> Vec<Planes> {
        let span = denoiser.window_span();
        let (window, flags) = clipped_window_of(frames, target, span);
        let request = ReseedWindow {
            frames: &window,
            target: flags.target,
            at_clip_start: flags.at_clip_start,
            at_clip_end: flags.at_clip_end,
        };

        denoiser.reseed_window(request).unwrap()
    }

    /// How many outputs a clipped reseed at `target` returns.
    ///
    /// That is the target alone mid-clip, or the target through the clip's end.
    pub(super) fn clipped_output_count(denoiser: &PlanarDenoiser, clip_len: usize, target: usize) -> usize {
        let span = denoiser.window_span();
        if target + span.ahead >= clip_len - 1 {
            clip_len - target
        } else {
            1
        }
    }

    pub(super) fn nl4d_plane_options_with_intent(radius: u32, intent: ChannelIntent) -> PlaneOptions {
        PlaneOptions {
            intent,
            ..nl4d_plane_options(radius)
        }
    }

    /// Pinning leaves no history for `reseed` to miss, so it must agree with streaming.
    pub(super) fn nl4d_pinned_plane_options(radius: u32) -> PlaneOptions {
        let nl4d_options = Nl4dOptions {
            sigma: Some(3.0 / 255.0),
            ..Nl4dOptions::default()
        };

        PlaneOptions {
            algorithm: Algorithm::Nl4d(nl4d_options),
            ..test_plane_options(radius)
        }
    }

    /// Temporal nlmeans HQ at `radius` with `sigma` pinned to 3 in 8-bit units.
    pub(super) fn nlmeans_hq_pinned_plane_options(radius: u32) -> PlaneOptions {
        let hq = HqParams {
            sigma_override: Some(3.0 / 255.0),
            ..HqParams::default()
        };
        let hq_options = NlmeansHqOptions {
            nlm: NlmeansOptions::default(),
            hq,
        };

        PlaneOptions {
            algorithm: Algorithm::NlmeansHq(hq_options),
            ..test_plane_options(radius)
        }
    }

    /// Renders `order` with a mix of `push`, `flush` and `reseed`, as the VapourSynth plugin does.
    ///
    /// A frame that directly follows the previous request pushes the frame `span.ahead` past it, or
    /// flushes once that frame is past the clip. Any other frame reseeds, through [reseed_clipped]
    /// when its window reaches a clip end. Outputs a reseed or flush returns past the target are kept
    /// for the requests that follow.
    pub(super) fn render_sequence(
        denoiser: &mut PlanarDenoiser,
        frames: &[Planes],
        span: WindowSpan,
        order: &[usize],
    ) -> Vec<Planes> {
        let last = frames.len() - 1;
        let mut previous_index: Option<usize> = None;
        let mut buffered: BTreeMap<usize, Planes> = BTreeMap::new();
        let mut outputs = Vec::new();

        for &frame_index in order {
            let follows = previous_index.is_some_and(|previous| previous + 1 == frame_index);
            previous_index = Some(frame_index);

            if let Some(planes) = buffered.remove(&frame_index) {
                outputs.push(planes);
                continue;
            }

            let source = frame_index + span.ahead;
            let at_edge = frame_index <= span.behind || source >= last;
            let mut produced = if follows && source <= last {
                denoiser.push(&frames[source]).unwrap();
                let planes = denoiser.recv().unwrap();
                vec![planes.expect("a push after the previous frame emits the next one")]
            } else if follows {
                let mut tail = Vec::new();
                denoiser.flush(|planes| tail.push(planes)).unwrap();
                tail
            } else if at_edge {
                buffered.clear();
                reseed_clipped(denoiser, frames, frame_index)
            } else {
                buffered.clear();
                let window = window_of_span(frames, frame_index, span);
                let planes = denoiser.reseed(&window).unwrap();
                vec![planes]
            };

            let later = produced.split_off(1);
            for (offset, planes) in later.into_iter().enumerate() {
                buffered.insert(frame_index + 1 + offset, planes);
            }

            let target = produced.pop();
            outputs.push(target.expect("every step produces its target"));
        }

        outputs
    }
}
