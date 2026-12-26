mod apply;
#[cfg(test)]
mod tests;
mod tune;

use std::fmt::Write;
use std::sync::OnceLock;
use std::time::Duration;

use indicatif::style::TemplateError;
use indicatif::{MultiProgress, ProgressBar, ProgressState, ProgressStyle};
use tracing_indicatif::IndicatifWriter;
use tracing_indicatif::writer::Stderr;

pub use self::apply::ApplyProgressBar;
pub use self::tune::TuneProgressBar;
use crate::cli::ProgressMode;

const DENOISE_BAR_TEMPLATE: &str =
    "{msg} [{bar:40.cyan/dim}] {pos} / {len} frames | {fps:.green} | eta {eta:.yellow}";
const DENOISE_UNBOUNDED_TEMPLATE: &str = "{msg} {pos} frames | {fps:.green}";
const SPINNER_TEMPLATE: &str = "{spinner:.cyan} {msg} | {elapsed:.yellow}";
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

/// Clears a finished bar and removes it from [multi] so it leaves no blank line behind.
pub fn finish(progress_bar: &ProgressBar) {
    if progress_bar.is_finished() {
        return;
    }

    progress_bar.disable_steady_tick();
    progress_bar.finish_and_clear();
    multi().remove(progress_bar);
}
