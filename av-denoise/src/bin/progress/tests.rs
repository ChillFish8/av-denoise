use std::io;
use std::sync::{Arc, Mutex};

use av_denoise::tune::TuneProgressEvent;
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle, TermLike};

use super::apply::{
    APPLY_BASE_OVERALL_TEMPLATE,
    APPLY_DETAIL_TEMPLATE,
    APPLY_INIT_TEMPLATE,
    APPLY_OVERALL_TEMPLATE,
};
use super::tune::{TUNE_DETAIL_TEMPLATE, TUNE_OVERALL_TEMPLATE, site_section};
use super::{
    ApplyProgressBar,
    DENOISE_BAR_TEMPLATE,
    DENOISE_UNBOUNDED_TEMPLATE,
    ProgressVisibility,
    SPINNER_TEMPLATE,
    TuneProgressBar,
    denoise_progress_bar,
    denoise_style,
    finish,
    indexing_spinner,
};
use crate::cli::ProgressMode;

#[derive(Debug)]
struct BufferTerm {
    output: Arc<Mutex<String>>,
}

impl BufferTerm {
    fn new() -> (Self, Arc<Mutex<String>>) {
        let output = Arc::new(Mutex::new(String::new()));
        let shared = Arc::clone(&output);
        let term = Self { output };

        (term, shared)
    }
}

impl TermLike for BufferTerm {
    fn width(&self) -> u16 {
        120
    }

    fn move_cursor_up(&self, _lines: usize) -> io::Result<()> {
        Ok(())
    }

    fn move_cursor_down(&self, _lines: usize) -> io::Result<()> {
        Ok(())
    }

    fn move_cursor_right(&self, _columns: usize) -> io::Result<()> {
        Ok(())
    }

    fn move_cursor_left(&self, _columns: usize) -> io::Result<()> {
        Ok(())
    }

    fn write_line(&self, text: &str) -> io::Result<()> {
        let mut buffer = self.output.lock().expect("buffer lock");
        buffer.push_str(text);
        buffer.push('\n');
        Ok(())
    }

    fn write_str(&self, text: &str) -> io::Result<()> {
        let mut buffer = self.output.lock().expect("buffer lock");
        buffer.push_str(text);
        Ok(())
    }

    fn clear_line(&self) -> io::Result<()> {
        let mut buffer = self.output.lock().expect("buffer lock");
        buffer.clear();
        Ok(())
    }

    fn flush(&self) -> io::Result<()> {
        Ok(())
    }
}

fn render_bar(length: Option<u64>, style: ProgressStyle, message: &str, position: u64) -> String {
    let (term, output) = BufferTerm::new();
    let boxed_term = Box::new(term);
    let draw_target = ProgressDrawTarget::term_like(boxed_term);
    let bar = ProgressBar::with_draw_target(length, draw_target);
    bar.set_style(style);
    bar.set_message(message.to_owned());
    if position > 0 {
        bar.set_position(position);
    }

    bar.tick();

    let guard = output.lock().expect("buffer lock");
    guard.clone()
}

#[test]
fn visibility_auto_terminal() {
    let visibility = ProgressVisibility::resolve(ProgressMode::Auto, true);

    assert_eq!(
        visibility,
        ProgressVisibility {
            indexing: true,
            tuning: true,
            denoising: false,
            synthesizing: true,
        }
    );
}

#[test]
fn visibility_on_terminal() {
    let visibility = ProgressVisibility::resolve(ProgressMode::On, true);

    assert_eq!(
        visibility,
        ProgressVisibility {
            indexing: true,
            tuning: true,
            denoising: true,
            synthesizing: true,
        }
    );
}

#[test]
fn visibility_off_terminal() {
    let visibility = ProgressVisibility::resolve(ProgressMode::Off, true);

    assert_eq!(
        visibility,
        ProgressVisibility {
            indexing: false,
            tuning: false,
            denoising: false,
            synthesizing: false,
        }
    );
}

#[test]
fn visibility_auto_non_terminal() {
    let visibility = ProgressVisibility::resolve(ProgressMode::Auto, false);

    assert_eq!(visibility, ProgressVisibility::default());
}

#[test]
fn visibility_on_non_terminal() {
    let visibility = ProgressVisibility::resolve(ProgressMode::On, false);

    assert_eq!(visibility, ProgressVisibility::default());
}

#[test]
fn visibility_off_non_terminal() {
    let visibility = ProgressVisibility::resolve(ProgressMode::Off, false);

    assert_eq!(visibility, ProgressVisibility::default());
}

#[test]
fn templates_parse() {
    assert!(denoise_style(DENOISE_BAR_TEMPLATE).is_ok());
    assert!(denoise_style(DENOISE_UNBOUNDED_TEMPLATE).is_ok());
    assert!(ProgressStyle::with_template(SPINNER_TEMPLATE).is_ok());
    assert!(ProgressStyle::with_template(TUNE_OVERALL_TEMPLATE).is_ok());
    assert!(ProgressStyle::with_template(TUNE_DETAIL_TEMPLATE).is_ok());
}

#[test]
fn templates_render_all_placeholders() {
    let denoise_bar_style = denoise_style(DENOISE_BAR_TEMPLATE).expect("denoise bar template");
    let denoise_bar = render_bar(Some(10), denoise_bar_style, "denoising", 5);
    assert!(denoise_bar.contains("fps"), "rendered: {denoise_bar:?}");
    let (_, denoise_eta) = denoise_bar
        .split_once("eta ")
        .expect("denoise bar should contain eta label");
    assert!(
        !denoise_eta.trim().is_empty(),
        "denoise bar eta was empty: {denoise_bar:?}"
    );

    let unbounded_style = denoise_style(DENOISE_UNBOUNDED_TEMPLATE).expect("denoise unbounded template");
    let unbounded_bar = render_bar(None, unbounded_style, "denoising", 5);
    assert!(unbounded_bar.contains("fps"), "rendered: {unbounded_bar:?}");

    let spinner_style = ProgressStyle::with_template(SPINNER_TEMPLATE).expect("spinner template");
    let spinner = render_bar(None, spinner_style, "indexing input", 0);
    let (spinner_prefix, _) = spinner
        .split_once("indexing input")
        .expect("spinner should contain message");
    assert!(
        !spinner_prefix.trim().is_empty(),
        "spinner prefix was empty: {spinner:?}"
    );
    let (_, spinner_elapsed) = spinner
        .split_once("| ")
        .expect("spinner should contain elapsed separator");
    assert!(
        !spinner_elapsed.trim().is_empty(),
        "spinner elapsed was empty: {spinner:?}"
    );

    let tune_overall_style =
        ProgressStyle::with_template(TUNE_OVERALL_TEMPLATE).expect("tune overall template");
    let tune_overall = render_bar(Some(4), tune_overall_style, "tuning", 1);
    let (_, tune_eta) = tune_overall
        .split_once("eta ")
        .expect("tune overall should contain eta label");
    assert!(
        !tune_eta.trim().is_empty(),
        "tune overall eta was empty: {tune_overall:?}"
    );

    let tune_detail_style = ProgressStyle::with_template(TUNE_DETAIL_TEMPLATE).expect("tune detail template");
    let tune_detail = render_bar(Some(8), tune_detail_style, "motion: motion_search", 2);
    assert!(tune_detail.contains("kernels"), "rendered: {tune_detail:?}");
}

#[test]
fn denoise_bar_hidden_when_not_visible() {
    let progress_bar = denoise_progress_bar(Some(10), false);

    assert!(progress_bar.is_hidden());
}

#[test]
fn denoise_bar_uses_total_as_length() {
    let progress_bar = denoise_progress_bar(Some(10), true);

    assert_eq!(progress_bar.length(), Some(10));
    finish(&progress_bar);
}

#[test]
fn denoise_bar_without_total_has_no_length() {
    let progress_bar = denoise_progress_bar(None, true);

    assert_eq!(progress_bar.length(), None);
    finish(&progress_bar);
}

#[test]
fn finish_marks_the_bar_done() {
    let progress_bar = denoise_progress_bar(Some(10), true);

    finish(&progress_bar);

    assert!(progress_bar.is_finished());
}

#[test]
fn indexing_spinner_hidden_when_not_visible() {
    let spinner = indexing_spinner(false);

    assert!(spinner.is_hidden());
}

#[test]
fn indexing_spinner_sets_message_when_visible() {
    let spinner = indexing_spinner(true);

    assert_eq!(spinner.message(), "indexing input");
    finish(&spinner);
    assert!(spinner.is_finished());
}

#[test]
fn site_section_maps_known_prefixes_and_fallback() {
    assert_eq!(site_section("motion_search"), "motion");
    assert_eq!(site_section("collab_group"), "collab");
    assert_eq!(site_section("nlm_window"), "nlm");
    assert_eq!(site_section("custom_kernel"), "other");
}

#[test]
fn tune_progress_bar_transitions_through_tuning_events() {
    let tune_bar = TuneProgressBar::new(true);
    let callback = tune_bar.callback();

    callback(TuneProgressEvent::WarmUp);
    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.message(), "tuning: warming up GPU");
        assert!(guard.detail.is_hidden());
    }

    callback(TuneProgressEvent::Census);
    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.message(), "tuning: measuring kernels");
    }

    callback(TuneProgressEvent::TuneStart {
        total_candidates: 20,
        total_sites: 3,
    });
    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.message(), "tuning");
        assert_eq!(guard.overall.length(), Some(3));
        assert_eq!(guard.overall.position(), 0);
    }

    callback(TuneProgressEvent::SiteStart {
        site: "motion_search".to_string(),
        site_index: 1,
        total_sites: 3,
        candidates: 8,
    });
    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.position(), 1);
        assert_eq!(guard.detail.message(), "motion: motion_search");
        assert_eq!(guard.detail.length(), Some(8));
        assert_eq!(guard.detail.position(), 0);
    }

    callback(TuneProgressEvent::CandidateDone);
    callback(TuneProgressEvent::CandidateDone);
    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert_eq!(guard.detail.position(), 2);
    }

    callback(TuneProgressEvent::ProfileStart {
        profile: "wide".to_string(),
        index: 0,
        total: 2,
    });
    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.message(), "comparing profile wide (1/2)");
        assert_eq!(guard.overall.position(), 3);
        assert!(guard.detail.is_hidden());
    }

    callback(TuneProgressEvent::TuneStart {
        total_candidates: 10,
        total_sites: 2,
    });
    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.length(), Some(5));
        assert_eq!(guard.overall.position(), 3);
    }

    callback(TuneProgressEvent::SiteStart {
        site: "nlm_window".to_string(),
        site_index: 1,
        total_sites: 2,
        candidates: 5,
    });
    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.position(), 4);
        assert_eq!(guard.detail.message(), "nlm: nlm_window");
        assert_eq!(guard.detail.length(), Some(5));
    }

    callback(TuneProgressEvent::Finished);
    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert!(guard.overall.is_finished());
        assert!(guard.detail.is_finished());
    }
}

#[test]
fn tune_progress_bar_hidden_mode_stays_hidden() {
    let tune_bar = TuneProgressBar::new(false);
    let callback = tune_bar.callback();

    callback(TuneProgressEvent::WarmUp);
    callback(TuneProgressEvent::TuneStart {
        total_candidates: 10,
        total_sites: 2,
    });
    callback(TuneProgressEvent::SiteStart {
        site: "collab_shrink".to_string(),
        site_index: 0,
        total_sites: 2,
        candidates: 4,
    });
    callback(TuneProgressEvent::CandidateDone);

    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert!(guard.overall.is_hidden());
        assert!(guard.detail.is_hidden());
    }

    tune_bar.finish();
}

#[test]
fn tune_progress_bar_stays_hidden_until_first_event() {
    let tune_bar = TuneProgressBar::new(true);

    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert!(guard.overall.is_hidden());
        assert!(!guard.overall_active);
        assert!(guard.detail.is_hidden());
        assert!(!guard.detail_active);
    }

    tune_bar.finish();

    {
        let guard = tune_bar.state.lock().expect("state lock");
        assert!(guard.overall.is_hidden());
        assert!(!guard.overall_active);
        assert!(!guard.overall.is_finished());
    }

    drop(tune_bar);
}

#[test]
fn apply_templates_parse_and_render_all_placeholders() {
    let overall_style = ProgressStyle::with_template(APPLY_OVERALL_TEMPLATE).expect("apply overall template");
    let overall = render_bar(
        Some(3),
        overall_style,
        "applying grain (pass 1/3, 5/10 scenes)",
        1,
    );
    assert!(overall.contains("passes"), "rendered: {overall:?}");
    let (_, overall_eta) = overall
        .split_once("eta ")
        .expect("apply overall should contain eta label");
    assert!(
        !overall_eta.trim().is_empty(),
        "apply overall eta was empty: {overall:?}"
    );

    let detail_style = denoise_style(APPLY_DETAIL_TEMPLATE).expect("apply detail template");
    let detail = render_bar(Some(120), detail_style, "pass 1: scene 2/5", 48);
    assert!(detail.contains("frames"), "rendered: {detail:?}");
    assert!(detail.contains("fps"), "rendered: {detail:?}");

    let base_style = ProgressStyle::with_template(APPLY_BASE_OVERALL_TEMPLATE).expect("apply base template");
    let base_overall = render_bar(Some(10), base_style, "scanning base grain (pass 0, 10 scenes)", 3);
    assert!(base_overall.contains("scenes"), "rendered: {base_overall:?}");
    let (_, base_eta) = base_overall
        .split_once("eta ")
        .expect("apply base overall should contain eta label");
    assert!(
        !base_eta.trim().is_empty(),
        "apply base overall eta was empty: {base_overall:?}"
    );

    let init_style = ProgressStyle::with_template(APPLY_INIT_TEMPLATE).expect("apply init template");
    let init_overall = render_bar(Some(10), init_style, "preparing initial grain", 3);
    assert!(
        init_overall.contains("preparing initial grain"),
        "rendered: {init_overall:?}"
    );
    let (_, init_eta) = init_overall
        .split_once("eta ")
        .expect("apply init overall should contain eta label");
    assert!(
        !init_eta.trim().is_empty(),
        "apply init overall eta was empty: {init_overall:?}"
    );
}

#[test]
fn apply_progress_bar_transitions_through_base_scan_into_passes() {
    let bar = ApplyProgressBar::new(true);

    bar.start_base_scan(4, 96);
    {
        let guard = bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.message(), "scanning base grain (pass 0, 4 scenes)");
        assert_eq!(guard.overall.length(), Some(4));
        assert_eq!(guard.overall.position(), 0);
        assert_eq!(guard.detail.message(), "base scan: scene 0/4");
        assert_eq!(guard.detail.length(), Some(96));
        assert_eq!(guard.detail.position(), 0);
    }

    bar.set_base_scene(2, 4);
    bar.inc_frame();
    {
        let guard = bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.position(), 1);
        assert_eq!(guard.detail.message(), "base scan: scene 2/4");
        assert_eq!(guard.detail.position(), 1);
    }

    bar.finish_base_scan();
    {
        let guard = bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.position(), 4);
        assert!(guard.detail.is_hidden());
        assert!(!guard.detail_active);
    }

    bar.start_passes(3);
    bar.start_pass(1, 3, 3, 4, 72);
    {
        let guard = bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.length(), Some(3));
        assert_eq!(guard.overall.position(), 0);
        assert_eq!(guard.overall.message(), "applying grain (pass 1/3, 3/4 scenes)");
        assert_eq!(guard.detail.length(), Some(72));
        assert_eq!(guard.detail.message(), "pass 1: scene 0/3");
    }

    bar.finish();
}

#[test]
fn apply_progress_bar_transitions_spinner_passes_and_drop_clears() {
    let bar = ApplyProgressBar::new(true);

    bar.set_spinner("scanning input IVF");
    {
        let guard = bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.message(), "scanning input IVF");
        assert!(guard.detail.is_hidden());
    }

    bar.start_passes(3);
    bar.start_pass(1, 3, 10, 20, 240);
    bar.set_scene(3, 10);
    bar.inc_frame();
    bar.finish_pass(1);
    {
        let guard = bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.message(), "applying grain (pass 1/3, 10/20 scenes)");
        assert_eq!(guard.overall.length(), Some(3));
        assert_eq!(guard.overall.position(), 1);
        assert_eq!(guard.detail.message(), "pass 1: scene 3/10");
        assert_eq!(guard.detail.length(), Some(240));
        assert_eq!(guard.detail.position(), 1);
    }

    bar.set_spinner("writing output IVF");
    {
        let guard = bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.message(), "writing output IVF");
        assert!(guard.detail.is_hidden());
        assert!(!guard.detail_active);
    }

    let state = Arc::clone(&bar.state);
    drop(bar);
    {
        let guard = state.lock().expect("state lock");
        assert!(guard.overall.is_finished());
        assert!(!guard.overall_active);
    }
}

#[test]
fn apply_progress_bar_initial_grain_transitions_and_zero_total() {
    let bar = ApplyProgressBar::new(true);

    bar.set_spinner("scanning input IVF");
    bar.update_initial_grain(0, 4);
    {
        let guard = bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.message(), "preparing initial grain");
        assert_eq!(guard.overall.length(), Some(4));
        assert_eq!(guard.overall.position(), 0);
        assert!(guard.detail.is_hidden());
        assert!(!guard.detail_active);
    }

    bar.update_initial_grain(2, 4);
    {
        let guard = bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.message(), "preparing initial grain");
        assert_eq!(guard.overall.length(), Some(4));
        assert_eq!(guard.overall.position(), 2);
    }

    bar.update_initial_grain(6, 4);
    {
        let guard = bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.length(), Some(4));
        assert_eq!(guard.overall.position(), 4);
    }

    bar.update_initial_grain(0, 0);
    {
        let guard = bar.state.lock().expect("state lock");
        assert_eq!(guard.overall.message(), "preparing initial grain");
        assert_eq!(guard.overall.length(), None);
        assert!(guard.detail.is_hidden());
    }

    bar.finish();
}

#[test]
fn apply_progress_bar_hidden_mode_stays_hidden() {
    let bar = ApplyProgressBar::new(false);

    bar.set_spinner("scanning input IVF");
    bar.update_initial_grain(0, 4);
    bar.update_initial_grain(2, 4);
    bar.update_initial_grain(0, 0);
    bar.start_base_scan(4, 96);
    bar.set_base_scene(1, 4);
    bar.inc_frame();
    bar.finish_base_scan();
    bar.start_passes(3);
    bar.start_pass(1, 3, 4, 8, 96);
    bar.set_scene(1, 4);
    bar.inc_frame();
    bar.finish_pass(1);
    {
        let guard = bar.state.lock().expect("state lock");
        assert!(guard.overall.is_hidden());
        assert!(guard.detail.is_hidden());
    }

    bar.finish();
}
