use super::NLM_WINDOW;
use crate::tune::family::{Families, FamilyId, FlatFamily};
use crate::tune::fidelity::Fidelity;
use crate::tune::site::SiteCandidate;

/// The lowest PSNR a separable candidate may show against the baseline on any plane.
pub const SEPARABLE_MIN_PSNR: f64 = 80.0;

/// The largest absolute difference a separable candidate may show against the baseline.
pub const SEPARABLE_MAX_ABS: f32 = 1.0e-3;

/// A cube shape for the windowed NLM kernels, with direct or separable patch sums.
///
/// Each pixel walks the same search window in the same order whatever the cube shape, so the direct
/// shapes are bit identical. Separable sums add the same distances in another order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowCandidate {
    Block32x8,
    Block32x16,
    Separable32x8,
    Separable32x16,
    Separable16x16,
}

impl WindowCandidate {
    /// The cube's width and height in threads.
    pub fn block(self) -> (u32, u32) {
        match self {
            WindowCandidate::Block32x8 | WindowCandidate::Separable32x8 => (32, 8),
            WindowCandidate::Block32x16 | WindowCandidate::Separable32x16 => (32, 16),
            WindowCandidate::Separable16x16 => (16, 16),
        }
    }

    /// Whether each patch sums as rows, then as a column of row sums.
    pub fn separable(self) -> bool {
        matches!(
            self,
            WindowCandidate::Separable32x8
                | WindowCandidate::Separable32x16
                | WindowCandidate::Separable16x16
        )
    }
}

/// The direct block shapes and the separable shapes, each led by its 32x8 shape.
const WINDOW_FAMILIES: &[FlatFamily<WindowCandidate>] = &[
    FlatFamily {
        id: FamilyId("direct"),
        representative: WindowCandidate::Block32x8,
        members: &[WindowCandidate::Block32x8, WindowCandidate::Block32x16],
    },
    FlatFamily {
        id: FamilyId("separable"),
        representative: WindowCandidate::Separable32x8,
        members: &[
            WindowCandidate::Separable32x8,
            WindowCandidate::Separable32x16,
            WindowCandidate::Separable16x16,
        ],
    },
];

impl SiteCandidate for WindowCandidate {
    const SITE: &'static str = NLM_WINDOW;
    const ALL: &'static [Self] = &[
        WindowCandidate::Block32x8,
        WindowCandidate::Block32x16,
        WindowCandidate::Separable32x8,
        WindowCandidate::Separable32x16,
        WindowCandidate::Separable16x16,
    ];

    fn name(self) -> &'static str {
        match self {
            WindowCandidate::Block32x8 => "32x8",
            WindowCandidate::Block32x16 => "32x16",
            WindowCandidate::Separable32x8 => "32x8_separable",
            WindowCandidate::Separable32x16 => "32x16_separable",
            WindowCandidate::Separable16x16 => "16x16_separable",
        }
    }

    fn fidelity(self) -> Fidelity {
        if self.separable() {
            return Fidelity::Rounding {
                min_psnr: SEPARABLE_MIN_PSNR,
                max_abs: SEPARABLE_MAX_ABS,
            };
        }

        Fidelity::Exact
    }

    fn families() -> Families<Self> {
        Families::Flat(WINDOW_FAMILIES)
    }
}

/// Divides each pixel's `channels` sums and largest weight by its weight sum, one plane each.
///
/// A pixel with a zero weight sum reads as zero in every plane.
pub(crate) fn estimate_planes(
    accum: &[f32],
    weight_sum: &[f32],
    max_weight: &[f32],
    channels: u32,
) -> Vec<Vec<f32>> {
    let lanes = channels as usize;
    let pixels = weight_sum.len();
    let mut planes: Vec<Vec<f32>> = (0..=lanes).map(|_| Vec::with_capacity(pixels)).collect();

    for (pixel, &weight) in weight_sum.iter().enumerate() {
        let normalise = |value: f32| if weight == 0.0 { 0.0 } else { value / weight };

        for lane in 0..lanes {
            let sum = accum[pixel * lanes + lane];
            let estimate = normalise(sum);
            planes[lane].push(estimate);
        }

        let largest = normalise(max_weight[pixel]);
        planes[lanes].push(largest);
    }

    planes
}
