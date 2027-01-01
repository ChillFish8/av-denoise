use super::family::FamilyId;
use super::plan::PipelineProfile;

/// Where a table entry's order comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    /// Timings taken on a device of the class.
    Measured,
    /// What the class's architecture suggests, with no timings behind it.
    Expected,
}

/// The order one site's families are timed in, and the families left out by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SitePriority {
    pub site: &'static str,
    pub basis: Basis,
    /// The most likely winner first.
    pub order: &'static [FamilyId],
    pub skip: &'static [FamilyId],
}

/// The family and pipeline profile order for one device class on one backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PriorityTable {
    pub sites: &'static [SitePriority],
    /// Where the profile order comes from.
    pub profiles_basis: Basis,
    /// The fastest profile first.
    pub profiles: &'static [PipelineProfile],
}

/// Neutral table that keeps declaration order and skips nothing.
static NEUTRAL: PriorityTable = PriorityTable {
    sites: &[],
    profiles_basis: Basis::Expected,
    profiles: &PipelineProfile::ALL,
};

impl PriorityTable {
    /// The table that keeps declaration order and skips nothing.
    pub const fn neutral() -> &'static PriorityTable {
        &NEUTRAL
    }
}

/// `families` in the order `table` gives `site`.
///
/// Families the table does not list follow in the order `families` holds them.
pub fn family_order(table: &PriorityTable, site: &str, families: &[FamilyId]) -> Vec<FamilyId> {
    let listed = site_priority(table, site).map_or(&[][..], |priority| priority.order);
    let mut ordered: Vec<FamilyId> = listed
        .iter()
        .copied()
        .filter(|family| families.contains(family))
        .collect();

    let unlisted = families.iter().copied().filter(|family| !listed.contains(family));
    ordered.extend(unlisted);

    ordered
}

/// The families `table` leaves out at `site` by default.
pub fn skipped(table: &PriorityTable, site: &str) -> &'static [FamilyId] {
    site_priority(table, site).map_or(&[], |priority| priority.skip)
}

fn site_priority(table: &PriorityTable, site: &str) -> Option<&'static SitePriority> {
    table.sites.iter().find(|priority| priority.site == site)
}
