use super::NLM_ACCUMULATE;
use crate::tune::family::{Families, FamilyId, FlatFamily};
use crate::tune::fidelity::Fidelity;
use crate::tune::site::SiteCandidate;

/// A cube shape for the per-pixel `nlm_accumulate` kernel, which has no shared-memory tile.
///
/// Every pixel's arithmetic is independent of the cube shape, so every shape is bit identical.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccumulateCandidate {
    /// The baseline.
    ///
    /// On RDNA it runs 10 to 25% faster than 32x8 because the extra threads hide memory latency.
    Thin32x16,
    Thin32x8,
}

impl AccumulateCandidate {
    /// The cube's width and height in threads.
    pub fn block(self) -> (u32, u32) {
        match self {
            AccumulateCandidate::Thin32x16 => (32, 16),
            AccumulateCandidate::Thin32x8 => (32, 8),
        }
    }
}

/// One family per block shape.
const ACCUMULATE_FAMILIES: &[FlatFamily<AccumulateCandidate>] = &[
    FlatFamily {
        id: FamilyId("thin32x16"),
        representative: AccumulateCandidate::Thin32x16,
        members: &[AccumulateCandidate::Thin32x16],
    },
    FlatFamily {
        id: FamilyId("thin32x8"),
        representative: AccumulateCandidate::Thin32x8,
        members: &[AccumulateCandidate::Thin32x8],
    },
];

impl SiteCandidate for AccumulateCandidate {
    const SITE: &'static str = NLM_ACCUMULATE;
    const ALL: &'static [Self] = &[AccumulateCandidate::Thin32x16, AccumulateCandidate::Thin32x8];

    fn name(self) -> &'static str {
        match self {
            AccumulateCandidate::Thin32x16 => "32x16",
            AccumulateCandidate::Thin32x8 => "32x8",
        }
    }

    fn fidelity(self) -> Fidelity {
        Fidelity::Exact
    }

    fn families() -> Families<Self> {
        Families::Flat(ACCUMULATE_FAMILIES)
    }
}
