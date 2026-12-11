use std::sync::Arc;
use std::time::Duration;

use cubecl::prelude::*;

use super::precompile::{SharedProbe, SharedSite, compile_limits, uncached_client};
use super::probe::{ProbeCandidate, ProbeSite};
use super::runtime::test_client;
use crate::tune::helpers::HelperFactory;
use crate::tune::precompile::precompile;
use crate::tune::{CompileHelpers, SiteCandidate, TuneLedger, VariantSite};

/// A compile allowance no test runs out of.
const NO_CEILING: Duration = Duration::MAX;

/// Two helpers that are the test client itself, which is enough to drive the parallel path.
fn cloned_helpers(client: &Client) -> Vec<Client> {
    vec![client.clone(), client.clone()]
}

#[test]
fn helpers_compile_every_candidate_but_the_baseline_and_the_site_client_loads_each_in_order() {
    let client = test_client();
    let site = ProbeSite::new(&client);
    let helpers = cloned_helpers(&client);
    let allowed = ProbeCandidate::ALL;

    let limits = compile_limits(NO_CEILING, Duration::ZERO);
    let precompiled = precompile(&site, allowed, &[0, 1, 2], &(), &limits, &helpers);

    assert_eq!(precompiled.kept, vec![0, 1, 2]);
    assert!(precompiled.dropped.is_empty());
    assert!(precompiled.skipped.is_empty());
    assert_eq!(precompiled.helpers, 2);
    assert!(!precompiled.helpers_failed);
    assert_eq!(site.copied(), vec![ProbeCandidate::Medium, ProbeCandidate::Wide]);
    assert_eq!(
        site.launches(),
        vec![
            ProbeCandidate::Small,
            ProbeCandidate::Medium,
            ProbeCandidate::Wide
        ]
    );
}

#[test]
fn a_helper_past_the_ceiling_skips_what_it_had_not_started_and_the_rest_still_load() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.copy_delay = Duration::from_millis(100);
    let helpers = vec![client.clone()];
    let allowed = ProbeCandidate::ALL;
    let allowance = Duration::from_millis(150);

    let limits = compile_limits(allowance, Duration::ZERO);
    let precompiled = precompile(&site, allowed, &[0, 1, 2, 3], &(), &limits, &helpers);

    assert_eq!(site.copied(), vec![ProbeCandidate::Medium, ProbeCandidate::Wide]);
    assert_eq!(precompiled.kept, vec![0, 1, 2]);
    assert_eq!(precompiled.skipped, vec![3]);
    assert!(precompiled.dropped.is_empty());
}

#[test]
fn retries_on_the_site_client_stop_at_the_ceiling() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.copy_fails = true;
    site.launch_delay = Duration::from_millis(100);
    let helpers = cloned_helpers(&client);
    let allowed = ProbeCandidate::ALL;
    let allowance = Duration::from_millis(150);

    let limits = compile_limits(allowance, Duration::ZERO);
    let precompiled = precompile(&site, allowed, &[0, 1, 2, 3], &(), &limits, &helpers);

    assert_eq!(precompiled.kept, vec![0, 1]);
    assert_eq!(precompiled.skipped, vec![2, 3]);
    assert!(precompiled.dropped.is_empty());
}

#[test]
fn a_slow_load_past_the_ceiling_skips_the_helper_candidates_after_it() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.launch_delay = Duration::from_millis(1100);
    let helpers = cloned_helpers(&client);
    let allowed = ProbeCandidate::ALL;
    let allowance = Duration::from_millis(50);

    let limits = compile_limits(allowance, Duration::ZERO);
    let precompiled = precompile(&site, allowed, &[0, 1, 2, 3], &(), &limits, &helpers);

    assert_eq!(site.copied().len(), 3);
    assert_eq!(precompiled.kept, vec![0, 1]);
    assert_eq!(precompiled.skipped, vec![2, 3]);
}

#[test]
fn a_candidate_that_fails_everywhere_is_dropped_with_the_site_clients_reason() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.panicking = vec![ProbeCandidate::Medium];
    let helpers = cloned_helpers(&client);
    let allowed = ProbeCandidate::ALL;

    let limits = compile_limits(NO_CEILING, Duration::ZERO);
    let precompiled = precompile(&site, allowed, &[0, 1, 2], &(), &limits, &helpers);
    let reason = precompiled
        .reason_for(1)
        .expect("the panicking candidate was dropped");

    assert_eq!(precompiled.kept, vec![0, 2]);
    assert!(reason.contains("launching medium panicked"), "{reason}");
}

#[test]
fn candidates_failing_helpers_could_not_compile_are_compiled_on_the_site_client() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.copy_fails = true;
    let helpers = cloned_helpers(&client);
    let allowed = ProbeCandidate::ALL;

    let limits = compile_limits(NO_CEILING, Duration::ZERO);
    let precompiled = precompile(&site, allowed, &[0, 1, 2, 3], &(), &limits, &helpers);

    assert_eq!(precompiled.kept, vec![0, 1, 2, 3]);
    assert!(precompiled.dropped.is_empty());
    assert!(precompiled.skipped.is_empty());
    assert!(site.copied().is_empty());
    assert_eq!(site.launches().len(), 4);
    assert!(precompiled.helpers_failed);
}

#[test]
fn helpers_stay_in_use_when_the_site_client_fails_their_candidates_too() {
    let client = test_client();
    let mut site = ProbeSite::new(&client);
    site.panicking = vec![ProbeCandidate::Medium, ProbeCandidate::Wide, ProbeCandidate::Huge];
    let helpers = cloned_helpers(&client);
    let allowed = ProbeCandidate::ALL;

    let limits = compile_limits(NO_CEILING, Duration::ZERO);
    let precompiled = precompile(&site, allowed, &[0, 1, 2, 3], &(), &limits, &helpers);

    assert_eq!(precompiled.kept, vec![0]);
    assert_eq!(precompiled.dropped.len(), 3);
    assert!(!precompiled.helpers_failed);
}

#[test]
fn a_ledger_stops_handing_out_helpers_once_they_failed() {
    let client = test_client();
    let ledger = TuneLedger::new(false);
    let helper_client = client.clone();
    let factory: HelperFactory = Box::new(move || {
        let helpers = CompileHelpers::new(vec![helper_client]);
        Some(Arc::new(helpers))
    });
    ledger.set_compile_helpers(factory);

    let before = ledger.compile_helpers().len();
    ledger.fail_compile_helpers();
    let after = ledger.compile_helpers().len();

    assert_eq!(before, 1);
    assert_eq!(after, 0);
}

#[test]
fn with_the_compilation_cache_off_helpers_are_not_used() {
    let client = uncached_client();
    let site = ProbeSite::new(&client);
    let helpers = cloned_helpers(&client);
    let allowed = ProbeCandidate::ALL;

    let limits = compile_limits(NO_CEILING, Duration::ZERO);
    let precompiled = precompile(&site, allowed, &[0, 1, 2], &(), &limits, &helpers);

    assert_eq!(precompiled.kept, vec![0, 1, 2]);
    assert_eq!(precompiled.helpers, 0);
    assert!(site.copied().is_empty());
}

#[test]
fn a_site_that_cannot_copy_itself_compiles_on_its_own_client_despite_helpers() {
    let client = test_client();
    let site = SharedSite::new(&client);
    let outputs = site.scratch_outputs();
    let helpers = cloned_helpers(&client);

    let limits = compile_limits(NO_CEILING, Duration::ZERO);
    let precompiled = precompile(&site, SharedProbe::ALL, &[0], &outputs, &limits, &helpers);

    assert_eq!(precompiled.kept, vec![0]);
    assert_eq!(precompiled.helpers, 0);
}
