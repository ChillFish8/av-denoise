use super::pan_reseed::stream;
use super::reseed::{clipped_output_count, reseed_clipped, test_plane_options, window_of_span};
use super::*;
use crate::{HqParams, Nl4dOptions, NlmeansHqOptions, NlmeansOptions};

const WIDTH: u32 = 160;
const HEIGHT: u32 = 96;

fn isoluminant_layout() -> FrameLayout {
    FrameLayout {
        width: WIDTH,
        height: HEIGHT,
        subsampling: Subsampling::Yuv420,
        depth: Depth::Eight,
        chroma_siting: ChromaSiting::Unknown,
        full_range: true,
    }
}

fn grain_offset(x: u32, y: u32, frame: usize, seed: u32) -> i32 {
    let mut hash = x.wrapping_mul(0x8DA6_B343) ^ y.wrapping_mul(0xD816_3841);
    hash ^= (frame as u32).wrapping_mul(0x27D4_EB2F) ^ seed.wrapping_mul(0x9E37_79B9);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2C1B_3C6D);
    hash ^= hash >> 12;

    ((hash % 9) as i32) - 4
}

/// Builds a `Yuv420` clip with flat luma (`128`) and moving isoluminant chroma outlines
/// (`ΔCb = +64, ΔCr = -64`, shifting `8 px/frame`) plus mild `±4` code chroma grain.
fn isoluminant_chroma_clip(frame_count: usize) -> Vec<Planes> {
    let layout = isoluminant_layout();
    let luma_len = (layout.width * layout.height) as usize;
    let (cw, ch) = layout.chroma_dims();

    (0..frame_count)
        .map(|frame| {
            let y = vec![128u8; luma_len];
            let mut u = vec![128u8; (cw * ch) as usize];
            let mut v = vec![128u8; (cw * ch) as usize];

            let shift_chroma = (frame as i32 * 4) % (cw as i32);
            for cy in 0..ch {
                for cx in 0..cw {
                    let idx = (cy * cw + cx) as usize;
                    let rel_x = (cx as i32 - shift_chroma).rem_euclid(cw as i32);
                    let on_outline = ((10..14).contains(&rel_x) && (6..ch - 6).contains(&cy))
                        || ((36..40).contains(&rel_x) && (10..ch - 10).contains(&cy))
                        || ((20..24).contains(&cy) && (10..40).contains(&rel_x));

                    let base_u = if on_outline { 192i32 } else { 128i32 };
                    let base_v = if on_outline { 64i32 } else { 128i32 };
                    u[idx] = (base_u + grain_offset(cx, cy, frame, 1)).clamp(0, 255) as u8;
                    v[idx] = (base_v + grain_offset(cx, cy, frame, 2)).clamp(0, 255) as u8;
                }
            }

            Planes { y, u, v }
        })
        .collect()
}

fn assert_same_planes(got: &Planes, expected: &Planes, label: &str) {
    assert_eq!(got.y, expected.y, "{label}: luma differs from streaming");
    assert_eq!(got.u, expected.u, "{label}: u differs from streaming");
    assert_eq!(got.v, expected.v, "{label}: v differs from streaming");
}

#[test]
fn planar_engine_chroma_and_lumachroma_reseed_bit_identical_on_isoluminant_clip() {
    let layout = isoluminant_layout();
    let long_clip = isoluminant_chroma_clip(20);
    let short_clip = isoluminant_chroma_clip(4);

    let algorithms = [
        (
            "nl4d",
            Algorithm::Nl4d(Nl4dOptions {
                temporal_radius: 1,
                sigma: Some(4.0 / 255.0),
                ..Nl4dOptions::default()
            }),
            false,
        ),
        (
            "nlmeans_hq",
            Algorithm::NlmeansHq(NlmeansHqOptions {
                nlm: NlmeansOptions {
                    mode: DenoisingMode::Temporal { radius: 1 },
                    ..NlmeansOptions::default()
                },
                hq: HqParams::with_sigma(4.0 / 255.0),
            }),
            true,
        ),
    ];

    let intents = [
        ("luma_chroma", ChannelIntent::LumaChroma),
        ("chroma_only", ChannelIntent::Chroma),
    ];

    for (alg_name, algorithm, test_short_clip) in algorithms {
        for (intent_name, intent) in intents {
            let options = PlaneOptions {
                intent,
                algorithm,
                ..test_plane_options(1)
            };

            let clips: Vec<(&str, &[Planes])> = if test_short_clip {
                vec![("long20", &long_clip), ("short4", &short_clip)]
            } else {
                vec![("long20", &long_clip)]
            };

            for (clip_name, frames) in clips {
                let mut denoiser = PlanarDenoiser::create(&options, layout).expect("create denoiser");
                let streamed = stream(&mut denoiser, frames);
                assert_eq!(
                    streamed.len(),
                    frames.len(),
                    "{alg_name} {intent_name} {clip_name}"
                );

                // Verify `reseed` mid-clip when the window fits strictly inside the clip.
                let span = denoiser.window_span();
                let mid = frames.len() / 2;
                if mid >= span.behind && mid + span.ahead < frames.len() {
                    let window = window_of_span(frames, mid, span);
                    let reseeded = denoiser.reseed(&window).expect("reseed mid-clip");
                    let label = format!("{alg_name} {intent_name} {clip_name} reseed k={mid}");
                    assert_same_planes(&reseeded, &streamed[mid], &label);
                }

                // Verify `reseed_window` at clip start, mid-clip, and clip end (including flush).
                for target in [0, mid, frames.len() - 1] {
                    let got = reseed_clipped(&mut denoiser, frames, target);
                    let expected_len = clipped_output_count(&denoiser, frames.len(), target);
                    assert_eq!(
                        got.len(),
                        expected_len,
                        "{alg_name} {intent_name} {clip_name} reseed_window k={target}"
                    );

                    for (offset, planes) in got.iter().enumerate() {
                        let index = target + offset;
                        let label = format!(
                            "{alg_name} {intent_name} {clip_name} reseed_window k={target} frame {index}"
                        );
                        assert_same_planes(planes, &streamed[index], &label);
                    }
                }
            }
        }
    }
}
