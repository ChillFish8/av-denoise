use std::io::IsTerminal;
use std::path::Path;

use anyhow::Context;
use av1_fgs::{GrainTable, rewrite_ivf, scan_ivf};

use crate::cli::{Args, Av1ApplyArgs};
use crate::pipeline::staged_file::StagedFile;
use crate::progress::{ApplyProgressBar, ProgressVisibility};

/// Applies a pre-built AV1 `filmgrn1` table verbatim to an AV1 IVF bitstream (CPU-only).
pub(super) fn run_av1_apply_table(
    args: &Av1ApplyArgs,
    table_path: &Path,
    globals: &Args,
) -> Result<(), anyhow::Error> {
    let visibility = ProgressVisibility::resolve(globals.progress, std::io::stderr().is_terminal());
    let progress = ApplyProgressBar::new(visibility.synthesizing);

    progress.set_spinner("scanning input IVF");
    let index = scan_ivf(&args.input)?;

    let staged_output = StagedFile::create(&args.output, "AV1 IVF")?;

    let table = GrainTable::from_file(table_path)
        .with_context(|| format!("unable to read grain table at {}", table_path.display()))?;

    if table.is_empty() {
        tracing::warn!("grain table contains no entries; stripping any existing film grain");
    }

    if index.sequence().mono_chrome
        && table.entries().iter().any(|entry| {
            entry
                .params
                .as_ref()
                .is_some_and(|params| params.chroma.is_some())
        })
    {
        tracing::warn!("input AV1 stream is monochrome 4:0:0; ignoring chroma grain parameters from table");
    }

    if index.reused_show_existing() > 0 && table.len() > 1 {
        tracing::warn!(
            reused = index.reused_show_existing(),
            "input AV1 stream displays the same invisible reference frame more than once"
        );
    }

    let grain_map = table.to_frame_grain_map_for_ivf(&index, args.fps)?;
    let frame_count = index.display_frame_count();
    let applied_frames = (0..frame_count)
        .filter(|&frame_idx| {
            grain_map
                .get(frame_idx)
                .is_some_and(|params| !params.is_zero_for_sequence(index.sequence()))
        })
        .count();

    if !table.is_empty() && applied_frames == 0 && frame_count > 0 {
        tracing::warn!(
            frames = frame_count,
            "grain table matched 0 display frames; verify table timestamps or pass --fps"
        );
    }

    progress.set_spinner("writing output IVF");
    let out_file = staged_output.writer()?;
    let (out_file, _) = rewrite_ivf(&args.input, out_file, &index, &grain_map)?;
    staged_output.finish(&out_file)?;

    progress.finish();
    tracing::info!(
        frames = frame_count,
        applied_frames,
        entries = table.len(),
        "av1-apply finished"
    );

    Ok(())
}
