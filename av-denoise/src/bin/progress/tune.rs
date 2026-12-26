use std::sync::{Arc, Mutex};

use av_denoise::tune::{TuneProgressCallback, TuneProgressEvent};
use indicatif::{ProgressBar, ProgressStyle};

use super::{SPINNER_TEMPLATE, SPINNER_TICK, finish, multi};

pub(super) const TUNE_OVERALL_TEMPLATE: &str =
    "{msg} [{bar:40.cyan/dim}] {pos} / {len} sites | eta {eta:.yellow}";
pub(super) const TUNE_DETAIL_TEMPLATE: &str = "  {msg} [{bar:30.cyan/dim}] {pos} / {len} kernels";

/// Maps a launch site name to its pipeline section label.
pub(super) fn site_section(site: &str) -> &'static str {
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

pub(super) struct TuneBarState {
    pub(super) overall: ProgressBar,
    pub(super) detail: ProgressBar,
    visible: bool,
    pub(super) overall_active: bool,
    pub(super) detail_active: bool,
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
    pub(super) state: Arc<Mutex<TuneBarState>>,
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
