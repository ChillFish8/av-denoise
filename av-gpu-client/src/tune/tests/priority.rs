use crate::tune::{Basis, FamilyId, PipelineProfile, PriorityTable, SitePriority, family_order, skipped};

const TABLE: PriorityTable = PriorityTable {
    sites: &[SitePriority {
        site: "site_a",
        basis: Basis::Measured,
        order: &[FamilyId("c"), FamilyId("missing"), FamilyId("a")],
        skip: &[FamilyId("d")],
    }],
    profiles_basis: Basis::Expected,
    profiles: &PipelineProfile::ALL,
};

#[test]
fn neutral_table_keeps_declaration_order_and_skips_nothing() {
    let table = PriorityTable::neutral();
    let families = [FamilyId("a"), FamilyId("b"), FamilyId("c")];

    assert!(table.sites.is_empty());
    assert_eq!(table.profiles, PipelineProfile::ALL.as_slice());
    assert_eq!(family_order(table, "site_a", &families), families.to_vec());
    assert!(skipped(table, "site_a").is_empty());
}

#[test]
fn family_order_respects_table_order_ignores_unknown_and_appends_unlisted() {
    let families = [FamilyId("a"), FamilyId("b"), FamilyId("c"), FamilyId("d")];

    let ordered = family_order(&TABLE, "site_a", &families);

    assert_eq!(
        ordered,
        vec![FamilyId("c"), FamilyId("a"), FamilyId("b"), FamilyId("d")]
    );
}

#[test]
fn family_order_returns_declaration_order_for_unlisted_site() {
    let families = [FamilyId("a"), FamilyId("b"), FamilyId("c")];

    let ordered = family_order(&TABLE, "site_b", &families);

    assert_eq!(ordered, families.to_vec());
}

#[test]
fn skipped_returns_site_skips_and_empty_for_unlisted_site() {
    assert_eq!(skipped(&TABLE, "site_a"), &[FamilyId("d")]);
    assert!(skipped(&TABLE, "site_b").is_empty());
}
