use std::fmt::Write;
use std::ops::RangeInclusive;

use super::consts::{AR_COEFFS, CHROMA_PLANES};
use super::modes::{GrainRun, StaticGrain, grain_runs};
use super::repeat::{CpuSeedScorer, SeedScorer};
use super::seeds::SeedSigmas;
use super::segment::{FittedEntry, PlaneEntry, SceneGrain, fit_scenes_with_scorer};

/// Grain table timestamps count 100 ns ticks.
const TICKS_PER_SECOND: u128 = 10_000_000;
/// The scaling line values of a chroma plane without grain.
const ZEROED_SCALING: &str = "2 0 0 255 0";

/// The tick half a frame before `frame`, clamped at 0, for a rate of `numerator / denominator` fps.
pub(crate) fn boundary_ticks(frame: u64, frame_rate: (u64, u64)) -> u64 {
    if frame == 0 {
        return 0;
    }

    let (numerator, denominator) = frame_rate;
    let half_frames = 2 * frame as u128 - 1;
    let scaled = half_frames * denominator as u128 * TICKS_PER_SECOND;
    let divisor = 2 * numerator as u128;

    ((scaled + divisor / 2) / divisor) as u64
}

fn join_values<T: ToString>(values: &[T]) -> String {
    let words: Vec<String> = values.iter().map(ToString::to_string).collect();

    words.join(" ")
}

fn join_points(points: &[(u8, u8)]) -> String {
    let words: Vec<String> = points.iter().map(|(x, y)| format!("{x} {y}")).collect();

    words.join(" ")
}

/// A chroma plane's scaling line values, the point count then the points.
fn plane_scaling(plane: &PlaneEntry) -> String {
    let count = plane.points.len();
    let points = join_points(&plane.points);

    format!("{count} {points}")
}

/// A chroma plane's coefficient line values, the 24 weights then a luma coefficient of 0.
fn plane_coeffs(plane: &PlaneEntry) -> String {
    let mut values = plane.ar_coeffs.to_vec();
    values.push(0);

    join_values(&values)
}

/// Whether a chroma plane entry is an absent-plane sentinel (`2 0 0 255 0` with zero AR coeffs).
fn is_absent_plane(plane: &PlaneEntry) -> bool {
    plane.ar_coeffs == [0; AR_COEFFS] && plane.points.as_slice() == [(0, 0), (255, 0)]
}

/// The Cb and Cr values `line` writes for each plane, or `zeroed` for absent planes.
fn chroma_values(
    chroma: Option<&[PlaneEntry; CHROMA_PLANES]>,
    line: fn(&PlaneEntry) -> String,
    zeroed: &str,
) -> [String; CHROMA_PLANES] {
    match chroma {
        Some(planes) => planes.each_ref().map(|plane| {
            if is_absent_plane(plane) {
                zeroed.to_owned()
            } else {
                line(plane)
            }
        }),
        None => [zeroed.to_owned(), zeroed.to_owned()],
    }
}

/// Formats `entries` into a `filmgrn1` grain table string at `frame_rate` (`numerator / denominator` fps).
pub fn format_table(entries: &[FittedEntry], frame_rate: (u64, u64)) -> String {
    let mut zeroed_values = vec![0i32; AR_COEFFS];
    zeroed_values.push(-128);
    let zeroed_coeffs = join_values(&zeroed_values);

    let mut text = String::from("filmgrn1\n");

    for (index, entry) in entries.iter().enumerate() {
        let start = boundary_ticks(entry.first_frame, frame_rate);
        let own_end = boundary_ticks(entry.last_frame + 1, frame_rate);
        let touches_next = entries
            .get(index + 1)
            .is_some_and(|next| next.first_frame == entry.last_frame + 1);
        let end = if touches_next { own_end - 1 } else { own_end };

        let seed = entry.seed;
        let points = join_points(&entry.points);
        let point_count = entry.points.len();
        let coeffs = join_values(&entry.ar_coeffs);
        // Without chroma the planes scale to zero everywhere, so only luma gets grain.
        let chroma = entry.chroma.as_ref();
        let [cb_scaling, cr_scaling] = chroma_values(chroma, plane_scaling, ZEROED_SCALING);
        let [cb_coeffs, cr_coeffs] = chroma_values(chroma, plane_coeffs, &zeroed_coeffs);

        writeln!(text, "E {start} {end} 1 {seed} 1").expect("writing to a String");
        // Lag 3, the AR, grain scale, and scaling shifts, and overlap on.
        writeln!(
            text,
            "\tp 3 {} {} {} 0 1 128 192 256 128 192 256",
            entry.ar_shift, entry.grain_scale_shift, entry.scaling_shift
        )
        .expect("writing to a String");
        writeln!(text, "\tsY {point_count}  {points}").expect("writing to a String");
        writeln!(text, "\tsCb {cb_scaling}").expect("writing to a String");
        writeln!(text, "\tsCr {cr_scaling}").expect("writing to a String");
        writeln!(text, "\tcY {coeffs}").expect("writing to a String");
        writeln!(text, "\tcCb {cb_coeffs}").expect("writing to a String");
        writeln!(text, "\tcCr {cr_coeffs}").expect("writing to a String");
    }

    text
}

/// The default share of the fine, fresh scan noise moved out of a grain table's texture.
///
/// `0.0` preserves the measured grain texture faithfully by default. Values such as `0.3` to `0.5`
/// strip white scanner noise from coarse film scans while keeping the measured RMS strength.
pub const DEFAULT_FINE_NOISE: f64 = 0.0;

/// The strength that matches the source's grain.
pub const DEFAULT_STRENGTH: f64 = 1.0;

/// The largest strength a grain table is fitted at.
pub const MAX_STRENGTH: f64 = 4.0;

/// How a grain table is fitted.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FitOptions {
    /// The share of the fine, fresh scan noise moved out of the grain's texture, between 0 and 1.
    ///
    /// The grain keeps its measured strength and only the texture shifts towards the textured
    /// grain. [DEFAULT_FINE_NOISE] (`0.0`) preserves the measured texture faithfully. Values such
    /// as `0.3` to `0.5` strip white scanner noise from coarse film scans.
    pub fine_noise: f64,
    /// Whether entries carry Cb and Cr grain as well as luma, off by default.
    ///
    /// With chroma on, one AR shift and one scaling shift fit all three planes, so luma's values
    /// can differ from a luma-only table by rounding.
    pub chroma: bool,
    /// The bit depth the measured video was rounded to, `None` by default.
    ///
    /// The curves that turn each strength reading into a grain std round to its codes. `None`
    /// rounds nothing.
    pub bit_depth: Option<u32>,
    /// A multiple of the source's grain std on every plane, between 0 and [MAX_STRENGTH].
    ///
    /// [DEFAULT_STRENGTH] matches the source and 0 writes no grain. The multiple is applied before
    /// the shared scaling shift is chosen.
    pub strength: f64,
    /// How frozen grain is chosen, detected from the measurements by default.
    pub static_grain: StaticGrain,
    /// Scenes whose grain is frozen, counting scenes in frame order, each range including both ends.
    pub static_scenes: Vec<RangeInclusive<u64>>,
    /// Output frames whose grain is frozen, each range including both ends.
    pub static_frames: Vec<RangeInclusive<u64>>,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            fine_noise: 0.0,
            chroma: false,
            bit_depth: None,
            strength: DEFAULT_STRENGTH,
            static_grain: StaticGrain::Detect,
            static_scenes: Vec::new(),
            static_frames: Vec::new(),
        }
    }
}

impl FitOptions {
    /// The options with `share` of the fine noise moved out of the texture.
    pub fn with_fine_noise(share: f64) -> Self {
        Self {
            fine_noise: share,
            ..Self::default()
        }
    }

    /// The options with chroma grain on or off.
    pub fn with_chroma(self, chroma: bool) -> Self {
        Self { chroma, ..self }
    }

    /// The options with each strength reading calibrated for `bit_depth`-bit video.
    pub fn with_bit_depth(self, bit_depth: u32) -> Self {
        Self {
            bit_depth: Some(bit_depth),
            ..self
        }
    }

    /// The options with the grain at `strength` times the source's.
    pub fn with_strength(self, strength: f64) -> Self {
        Self { strength, ..self }
    }

    /// The options with frozen grain chosen by `static_grain`.
    pub fn with_static_grain(self, static_grain: StaticGrain) -> Self {
        Self { static_grain, ..self }
    }

    /// The options with the grain of `static_scenes` frozen.
    pub fn with_static_scenes(self, static_scenes: Vec<RangeInclusive<u64>>) -> Self {
        Self {
            static_scenes,
            ..self
        }
    }

    /// The options with the grain of `static_frames` frozen.
    pub fn with_static_frames(self, static_frames: Vec<RangeInclusive<u64>>) -> Self {
        Self {
            static_frames,
            ..self
        }
    }

    /// The options with the fine noise share clamped to 0..=1, NaN read as 0, and the strength
    /// clamped to 0..=[MAX_STRENGTH], NaN read as [DEFAULT_STRENGTH].
    ///
    /// A bit depth outside 1..=16 reads as no rounding.
    pub(crate) fn clamped(&self) -> Self {
        let share = self.fine_noise;
        let fine_noise = if share.is_nan() {
            0.0
        } else {
            share.clamp(0.0, 1.0)
        };

        let factor = self.strength;
        let strength = if factor.is_nan() {
            DEFAULT_STRENGTH
        } else {
            factor.clamp(0.0, MAX_STRENGTH)
        };

        let bit_depth = self.bit_depth.filter(|depth| (1..=16).contains(depth));

        Self {
            fine_noise,
            strength,
            bit_depth,
            ..self.clone()
        }
    }
}

/// A fitted grain table and the runs it was written from.
#[derive(Debug, Clone, PartialEq)]
pub struct GrainTable {
    /// The `filmgrn1` text.
    pub text: String,
    /// Every frame's mode, as runs in frame order.
    pub runs: Vec<GrainRun>,
}

/// Fits every scene into a `filmgrn1` table, with its frames split into fresh and frozen runs.
///
/// `frame_rate` is `(numerator, denominator)` frames per second. Entries follow the output's frame
/// timeline from 0. The fine noise share is clamped to 0..=1, and NaN reads as 0. The strength is
/// clamped to 0..=[MAX_STRENGTH], and NaN reads as [DEFAULT_STRENGTH]. A declared static range that
/// ends before it starts or runs past the clip is refused.
pub fn build_table(
    scenes: &[SceneGrain],
    frame_rate: (u64, u64),
    options: &FitOptions,
) -> Result<GrainTable, anyhow::Error> {
    build_table_with_scorer(scenes, frame_rate, options, &mut CpuSeedScorer)
}

/// Fits every scene into a `filmgrn1` table using `scorer` for 512x512 FFT seed vetting.
pub fn build_table_with_scorer(
    scenes: &[SceneGrain],
    frame_rate: (u64, u64),
    options: &FitOptions,
    scorer: &mut dyn SeedScorer,
) -> Result<GrainTable, anyhow::Error> {
    let mut sorted: Vec<&SceneGrain> = scenes.iter().collect();
    sorted.sort_by_key(|scene| scene.first_frame);

    let clamped = options.clamped();
    let runs = grain_runs(scenes, &clamped)?;
    let mut sigmas = SeedSigmas::new();
    let entries = fit_scenes_with_scorer(&sorted, &clamped, &runs, &mut sigmas, scorer)?;
    let text = format_table(&entries, frame_rate);

    Ok(GrainTable { text, runs })
}
