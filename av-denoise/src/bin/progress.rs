use std::fmt::Write;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use av_denoise::tune::{TuneProgressCallback, TuneProgressEvent};
use indicatif::style::TemplateError;
use indicatif::{MultiProgress, ProgressBar, ProgressState, ProgressStyle};
use tracing_indicatif::IndicatifWriter;
use tracing_indicatif::writer::Stderr;

use crate::cli::ProgressMode;

const DENOISE_BAR_TEMPLATE: &str =
    "{msg} [{bar:40.cyan/dim}] {pos} / {len} frames | {fps:.green} | eta {eta:.yellow}";
const DENOISE_UNBOUNDED_TEMPLATE: &str = "{msg} {pos} frames | {fps:.green}";
const SPINNER_TEMPLATE: &str = "{spinner:.cyan} {msg} | {elapsed:.yellow}";
const TUNE_OVERALL_TEMPLATE: &str = "{msg} [{bar:40.cyan/dim}] {pos} / {len} sites | eta {eta:.yellow}";
const TUNE_DETAIL_TEMPLATE: &str = "  {msg} [{bar:30.cyan/dim}] {pos} / {len} kernels";
const APPLY_INIT_TEMPLATE: &str = "{msg} [{bar:40.cyan/dim}] {pos} / {len} | eta {eta:.yellow}";
const APPLY_BASE_OVERALL_TEMPLATE: &str =
    "{msg} [{bar:40.cyan/dim}] {pos} / {len} scenes | eta {eta:.yellow}";
const APPLY_OVERALL_TEMPLATE: &str = "{msg} [{bar:40.cyan/dim}] {pos} / {len} passes | eta {eta:.yellow}";
const APPLY_DETAIL_TEMPLATE: &str = "  {msg} [{bar:30.cyan/dim}] {pos} / {len} frames | {fps:.green}";
const SPINNER_TICK: Duration = Duration::from_millis(100);

static PROGRESS: OnceLock<MultiProgress> = OnceLock::new();

/// The `MultiProgress` every bar is registered on.
///
/// Bars draw through it so tracing output from [tracing_writer] can suspend them while it writes.
/// It reports itself hidden when stderr is not a terminal, so a redirected run emits nothing.
fn multi() -> &'static MultiProgress {
    PROGRESS.get_or_init(MultiProgress::new)
}

/// The writer for the tracing subscriber.
///
/// Each write is wrapped in `MultiProgress::suspend`, so log lines land above an intact bar
/// instead of overwriting it.
pub fn tracing_writer() -> IndicatifWriter<Stderr> {
    let progress = multi().clone();
    IndicatifWriter::new(progress)
}

/// Which progress indicators are visible for the current run.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct ProgressVisibility {
    pub indexing: bool,
    pub tuning: bool,
    pub denoising: bool,
    pub synthesizing: bool,
}

impl ProgressVisibility {
    /// Resolves which progress indicators should be drawn for `mode` and terminal state.
    pub fn resolve(mode: ProgressMode, stream_is_terminal: bool) -> Self {
        if !stream_is_terminal {
            return Self::default();
        }

        match mode {
            ProgressMode::Off => Self::default(),
            ProgressMode::Auto => Self {
                indexing: true,
                tuning: true,
                denoising: false,
                synthesizing: true,
            },
            ProgressMode::On => Self {
                indexing: true,
                tuning: true,
                denoising: true,
                synthesizing: true,
            },
        }
    }
}

fn denoise_style(template: &str) -> Result<ProgressStyle, TemplateError> {
    let style = ProgressStyle::with_template(template)?;
    let formatted = style.with_key("fps", |state: &ProgressState, writer: &mut dyn Write| {
        let _ = write!(writer, "{:.1} fps", state.per_sec());
    });

    Ok(formatted)
}

/// Builds a bar registered on the shared [multi].
///
/// Returns a hidden bar when `visible` is false, so callers can drive it unconditionally.
fn bar(total_frames: Option<usize>, message: &str, visible: bool) -> ProgressBar {
    if !visible {
        return ProgressBar::hidden();
    }

    let (raw_bar, template) = match total_frames {
        Some(total) => (ProgressBar::new(total as u64), DENOISE_BAR_TEMPLATE),
        None => (ProgressBar::no_length(), DENOISE_UNBOUNDED_TEMPLATE),
    };

    let progress_bar = multi().add(raw_bar);

    if let Ok(style) = denoise_style(template) {
        progress_bar.set_style(style);
    }

    progress_bar.set_message(message.to_owned());

    progress_bar
}

/// Builds the denoising progress bar, which tracks frames written to the output.
pub fn denoise_progress_bar(total_frames: Option<usize>, visible: bool) -> ProgressBar {
    bar(total_frames, "denoising", visible)
}

/// Builds a spinner registered on [multi] for indexing an input file.
///
/// Returns a hidden bar when `visible` is false.
pub fn indexing_spinner(visible: bool) -> ProgressBar {
    if !visible {
        return ProgressBar::hidden();
    }

    let raw_spinner = ProgressBar::new_spinner();
    let spinner = multi().add(raw_spinner);

    if let Ok(style) = ProgressStyle::with_template(SPINNER_TEMPLATE) {
        spinner.set_style(style);
    }

    spinner.set_message("indexing input");
    spinner.enable_steady_tick(SPINNER_TICK);

    spinner
}

/// Maps a launch site name to its pipeline section label.
pub fn site_section(site: &str) -> &'static str {
    if site.starts_with("motion_") {
        return "motion";
    }

    if site.starts_with("collab_") {
        return "collab";
    }

    if site.starts_with("nlm_") {
        return "nlm";
    }

    "other"
}

struct TuneBarState {
    overall: ProgressBar,
    detail: ProgressBar,
    visible: bool,
    overall_active: bool,
    detail_active: bool,
    started_sites: bool,
    base_sites: u64,
}

impl TuneBarState {
    fn ensure_overall(&mut self) {
        if self.overall_active {
            return;
        }

        let raw_bar = ProgressBar::new_spinner();
        self.overall = multi().add(raw_bar);
        self.overall_active = true;
    }

    fn apply(&mut self, event: TuneProgressEvent) {
        if !self.visible {
            return;
        }

        match event {
            TuneProgressEvent::WarmUp => {
                self.set_overall_spinner("tuning: warming up GPU");
            },
            TuneProgressEvent::Census => {
                self.set_overall_spinner("tuning: measuring kernels");
            },
            TuneProgressEvent::TuneStart { total_sites, .. } => {
                self.begin_sites(total_sites as u64);
            },
            TuneProgressEvent::SiteStart {
                site,
                site_index,
                candidates,
                ..
            } => {
                self.ensure_overall();
                let position = self.base_sites + site_index as u64;
                self.overall.set_position(position);
                self.start_site_detail(&site, candidates as u64);
            },
            TuneProgressEvent::CandidateDone => {
                self.detail.inc(1);
            },
            TuneProgressEvent::ProfileStart {
                profile,
                index,
                total,
            } => {
                self.ensure_overall();
                let message = format!("comparing profile {profile} ({}/{total})", index + 1);
                self.overall.set_message(message);
                if self.started_sites {
                    let completed = self.overall.length().unwrap_or(0);
                    self.overall.set_position(completed);
                }

                if self.detail_active {
                    finish(&self.detail);
                    self.detail = ProgressBar::hidden();
                    self.detail_active = false;
                }
            },
            TuneProgressEvent::Finished => {
                self.clear();
            },
        }
    }

    fn set_overall_spinner(&mut self, message: &str) {
        self.ensure_overall();
        if let Ok(style) = ProgressStyle::with_template(SPINNER_TEMPLATE) {
            self.overall.set_style(style);
        }

        self.overall.set_message(message.to_owned());
        self.overall.enable_steady_tick(SPINNER_TICK);
    }

    fn begin_sites(&mut self, total_sites: u64) {
        self.ensure_overall();

        if !self.started_sites {
            self.overall.disable_steady_tick();
            if let Ok(style) = ProgressStyle::with_template(TUNE_OVERALL_TEMPLATE) {
                self.overall.set_style(style);
            }

            self.overall.set_message("tuning");
            self.overall.set_length(total_sites);
            self.overall.set_position(0);
            self.overall.reset_eta();
            self.started_sites = true;
            self.base_sites = 0;
            return;
        }

        let previous_len = self.overall.length().unwrap_or(0);
        self.base_sites = previous_len;
        self.overall.set_position(previous_len);
        self.overall.set_length(previous_len + total_sites);
    }

    fn start_site_detail(&mut self, site: &str, candidates: u64) {
        if !self.detail_active {
            let detail_bar = ProgressBar::new(candidates);
            self.detail = multi().insert_after(&self.overall, detail_bar);
            self.detail_active = true;
        }

        if let Ok(style) = ProgressStyle::with_template(TUNE_DETAIL_TEMPLATE) {
            self.detail.set_style(style);
        }

        let section = site_section(site);
        let message = format!("{section}: {site}");
        self.detail.set_length(candidates);
        self.detail.set_position(0);
        self.detail.set_message(message);
    }

    fn clear(&mut self) {
        if self.detail_active {
            finish(&self.detail);
            self.detail_active = false;
        }

        if self.overall_active {
            finish(&self.overall);
            self.overall_active = false;
        }
    }
}

/// Two-line progress display for kernel tuning, tracking sites on top and candidates below.
pub struct TuneProgressBar {
    state: Arc<Mutex<TuneBarState>>,
}

impl TuneProgressBar {
    /// Builds a tuning progress display that activates lazily on [multi] when tuning events arrive.
    pub fn new(visible: bool) -> Self {
        let bar_state = TuneBarState {
            overall: ProgressBar::hidden(),
            detail: ProgressBar::hidden(),
            visible,
            overall_active: false,
            detail_active: false,
            started_sites: false,
            base_sites: 0,
        };
        let state = Arc::new(Mutex::new(bar_state));

        Self { state }
    }

    /// Returns a callback that updates this display as tuning events arrive.
    pub fn callback(&self) -> TuneProgressCallback {
        let state = Arc::clone(&self.state);

        Arc::new(move |event| {
            let Ok(mut guard) = state.lock() else {
                return;
            };

            guard.apply(event);
        })
    }

    /// Clears both progress bars and removes them from [multi].
    pub fn finish(&self) {
        let Ok(mut guard) = self.state.lock() else {
            return;
        };

        guard.clear();
    }
}

impl Drop for TuneProgressBar {
    fn drop(&mut self) {
        self.finish();
    }
}

struct ApplyBarState {
    overall: ProgressBar,
    detail: ProgressBar,
    visible: bool,
    overall_active: bool,
    detail_active: bool,
    initial_grain_active: bool,
    current_pass: u64,
}

impl ApplyBarState {
    fn ensure_overall(&mut self) {
        if self.overall_active {
            return;
        }

        let raw_bar = ProgressBar::new_spinner();
        self.overall = multi().add(raw_bar);
        self.overall_active = true;
    }

    fn clear_detail(&mut self) {
        if self.detail_active {
            finish(&self.detail);
            self.detail = ProgressBar::hidden();
            self.detail_active = false;
        }
    }

    fn set_spinner(&mut self, message: &str) {
        if !self.visible {
            return;
        }

        self.initial_grain_active = false;
        self.clear_detail();
        self.ensure_overall();
        self.overall.unset_length();
        if let Ok(style) = ProgressStyle::with_template(SPINNER_TEMPLATE) {
            self.overall.set_style(style);
        }
        self.overall.set_message(message.to_owned());
        self.overall.enable_steady_tick(SPINNER_TICK);
    }

    fn update_initial_grain(&mut self, done: usize, total: usize) {
        if !self.visible {
            return;
        }

        if total == 0 {
            self.set_spinner("preparing initial grain");
            return;
        }

        if !self.initial_grain_active {
            self.clear_detail();
            self.ensure_overall();
            self.overall.disable_steady_tick();
            if let Ok(style) = ProgressStyle::with_template(APPLY_INIT_TEMPLATE) {
                self.overall.set_style(style);
            }
            self.overall.set_length(total as u64);
            self.overall.set_position(done.min(total) as u64);
            self.overall.reset_eta();
            self.overall.set_message("preparing initial grain");
            self.initial_grain_active = true;
        } else {
            self.overall.set_length(total as u64);
            self.overall.set_position(done.min(total) as u64);
        }
    }

    fn start_base_scan(&mut self, total_scenes: usize, total_frames: u64) {
        if !self.visible {
            return;
        }

        self.initial_grain_active = false;
        self.ensure_overall();
        self.overall.disable_steady_tick();
        if let Ok(style) = ProgressStyle::with_template(APPLY_BASE_OVERALL_TEMPLATE) {
            self.overall.set_style(style);
        }
        self.overall.set_length(total_scenes as u64);
        self.overall.set_position(0);
        self.overall.reset_eta();
        self.overall
            .set_message(format!("scanning base grain (pass 0, {total_scenes} scenes)"));

        if !self.detail_active {
            let detail_bar = ProgressBar::new(total_frames);
            self.detail = multi().insert_after(&self.overall, detail_bar);
            self.detail_active = true;
        }
        if let Ok(style) = denoise_style(APPLY_DETAIL_TEMPLATE) {
            self.detail.set_style(style);
        }
        self.detail.set_length(total_frames);
        self.detail.set_position(0);
        self.detail.reset_elapsed();
        self.detail
            .set_message(format!("base scan: scene 0/{total_scenes}"));
    }

    fn set_base_scene(&mut self, scene_index: usize, total_scenes: usize) {
        if !self.visible {
            return;
        }

        if self.overall_active {
            self.overall.set_position(scene_index.saturating_sub(1) as u64);
        }
        if self.detail_active {
            self.detail
                .set_message(format!("base scan: scene {scene_index}/{total_scenes}"));
        }
    }

    fn finish_base_scan(&mut self) {
        if !self.visible {
            return;
        }

        if self.overall_active {
            let len = self.overall.length().unwrap_or(0);
            self.overall.set_position(len);
        }
        self.clear_detail();
    }

    fn start_passes(&mut self, total_passes: u64) {
        if !self.visible {
            return;
        }

        self.initial_grain_active = false;
        self.ensure_overall();
        self.overall.disable_steady_tick();
        if let Ok(style) = ProgressStyle::with_template(APPLY_OVERALL_TEMPLATE) {
            self.overall.set_style(style);
        }
        self.overall.set_length(total_passes);
        self.overall.set_position(0);
        self.overall.reset_eta();
        self.overall.set_message("applying grain".to_owned());
    }

    fn start_pass(
        &mut self,
        pass: u64,
        total_passes: u64,
        active_scenes: usize,
        total_scenes: usize,
        total_frames: u64,
    ) {
        if !self.visible {
            return;
        }

        self.ensure_overall();
        self.current_pass = pass;
        self.overall.set_message(format!(
            "applying grain (pass {pass}/{total_passes}, {active_scenes}/{total_scenes} scenes)"
        ));

        if !self.detail_active {
            let detail_bar = ProgressBar::new(total_frames);
            self.detail = multi().insert_after(&self.overall, detail_bar);
            self.detail_active = true;
        }
        if let Ok(style) = denoise_style(APPLY_DETAIL_TEMPLATE) {
            self.detail.set_style(style);
        }
        self.detail.set_length(total_frames);
        self.detail.set_position(0);
        self.detail.reset_elapsed();
        self.detail
            .set_message(format!("pass {pass}: scene 0/{active_scenes}"));
    }

    fn set_scene(&mut self, scene_index: usize, active_scenes: usize) {
        if !self.visible || !self.detail_active {
            return;
        }

        let pass = self.current_pass;
        self.detail
            .set_message(format!("pass {pass}: scene {scene_index}/{active_scenes}"));
    }

    fn inc_frame(&mut self) {
        if !self.visible || !self.detail_active {
            return;
        }

        self.detail.inc(1);
    }

    fn finish_pass(&mut self, pass: u64) {
        if !self.visible || !self.overall_active {
            return;
        }

        self.overall.set_position(pass);
    }

    fn clear(&mut self) {
        self.initial_grain_active = false;
        self.clear_detail();
        if self.overall_active {
            finish(&self.overall);
            self.overall_active = false;
        }
    }
}

/// Two-line progress display for `synthesize av1-apply`, tracking passes on top and window frames
/// below.
pub struct ApplyProgressBar {
    state: Arc<Mutex<ApplyBarState>>,
}

impl ApplyProgressBar {
    /// Builds an apply progress display that activates lazily on [multi].
    pub fn new(visible: bool) -> Self {
        let bar_state = ApplyBarState {
            overall: ProgressBar::hidden(),
            detail: ProgressBar::hidden(),
            visible,
            overall_active: false,
            detail_active: false,
            initial_grain_active: false,
            current_pass: 0,
        };

        Self {
            state: Arc::new(Mutex::new(bar_state)),
        }
    }

    /// Switches the overall bar to a spinner with `message` and removes any active detail bar.
    pub fn set_spinner(&self, message: &str) {
        if let Ok(mut guard) = self.state.lock() {
            guard.set_spinner(message);
        }
    }

    /// Updates the bounded progress bar for initial open-loop grain preparation.
    pub fn update_initial_grain(&self, done: usize, total: usize) {
        if let Ok(mut guard) = self.state.lock() {
            guard.update_initial_grain(done, total);
        }
    }

    /// Configures the top and detail bars for the one-time Pass-0 base grain scan.
    pub fn start_base_scan(&self, total_scenes: usize, total_frames: u64) {
        if let Ok(mut guard) = self.state.lock() {
            guard.start_base_scan(total_scenes, total_frames);
        }
    }

    /// Updates the Pass-0 base scan scene counter.
    pub fn set_base_scene(&self, scene_index: usize, total_scenes: usize) {
        if let Ok(mut guard) = self.state.lock() {
            guard.set_base_scene(scene_index, total_scenes);
        }
    }

    /// Completes the Pass-0 base scan bar and clears the detail bar before Passes `1..=N`.
    pub fn finish_base_scan(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.finish_base_scan();
        }
    }

    /// Configures the top bar for `total_passes` refinement passes.
    pub fn start_passes(&self, total_passes: u64) {
        if let Ok(mut guard) = self.state.lock() {
            guard.start_passes(total_passes);
        }
    }

    /// Begins `pass` of `total_passes`, attaching or updating the detail bar for `total_frames`.
    pub fn start_pass(
        &self,
        pass: u64,
        total_passes: u64,
        active_scenes: usize,
        total_scenes: usize,
        total_frames: u64,
    ) {
        if let Ok(mut guard) = self.state.lock() {
            guard.start_pass(pass, total_passes, active_scenes, total_scenes, total_frames);
        }
    }

    /// Updates the detail bar's active scene counter.
    pub fn set_scene(&self, scene_index: usize, active_scenes: usize) {
        if let Ok(mut guard) = self.state.lock() {
            guard.set_scene(scene_index, active_scenes);
        }
    }

    /// Advances the detail bar by one measured frame.
    pub fn inc_frame(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.inc_frame();
        }
    }

    /// Marks `pass` complete on the overall pass bar.
    pub fn finish_pass(&self, pass: u64) {
        if let Ok(mut guard) = self.state.lock() {
            guard.finish_pass(pass);
        }
    }

    /// Clears both progress bars and removes them from [multi].
    pub fn finish(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.clear();
        }
    }
}

impl Drop for ApplyProgressBar {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Clears a finished bar and removes it from [multi] so it leaves no blank line behind.
pub fn finish(progress_bar: &ProgressBar) {
    if progress_bar.is_finished() {
        return;
    }

    progress_bar.disable_steady_tick();
    progress_bar.finish_and_clear();
    multi().remove(progress_bar);
}

#[cfg(test)]
mod tests {
    use std::io;

    use indicatif::{ProgressDrawTarget, TermLike};

    use super::*;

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

        let tune_detail_style =
            ProgressStyle::with_template(TUNE_DETAIL_TEMPLATE).expect("tune detail template");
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
        let overall_style =
            ProgressStyle::with_template(APPLY_OVERALL_TEMPLATE).expect("apply overall template");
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

        let base_style =
            ProgressStyle::with_template(APPLY_BASE_OVERALL_TEMPLATE).expect("apply base template");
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
}
