use std::sync::{Arc, Mutex};

use indicatif::{ProgressBar, ProgressStyle};

use super::{SPINNER_TEMPLATE, SPINNER_TICK, denoise_style, finish, multi};

pub(super) const APPLY_INIT_TEMPLATE: &str = "{msg} [{bar:40.cyan/dim}] {pos} / {len} | eta {eta:.yellow}";
pub(super) const APPLY_BASE_OVERALL_TEMPLATE: &str =
    "{msg} [{bar:40.cyan/dim}] {pos} / {len} scenes | eta {eta:.yellow}";
pub(super) const APPLY_OVERALL_TEMPLATE: &str =
    "{msg} [{bar:40.cyan/dim}] {pos} / {len} passes | eta {eta:.yellow}";
pub(super) const APPLY_DETAIL_TEMPLATE: &str =
    "  {msg} [{bar:30.cyan/dim}] {pos} / {len} frames | {fps:.green}";

pub(super) struct ApplyBarState {
    pub(super) overall: ProgressBar,
    pub(super) detail: ProgressBar,
    visible: bool,
    pub(super) overall_active: bool,
    pub(super) detail_active: bool,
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
    pub(super) state: Arc<Mutex<ApplyBarState>>,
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
