use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use av_denoise::grain::{
    ClosedLoopFitter,
    DiffClipMargins,
    DiffFrameFormat,
    DiffFrameStats,
    DiffScratch,
    DiffUnitMeasurement,
    DiffWindowAccumulator,
    TargetUnitWindow,
    measure_diff_frame_with_scratch,
};
use av_denoise::{FrameLayout, Planes};
use crossbeam_channel::{Receiver, Sender, bounded, unbounded};

use super::measure::{BaseWindowCache, CachedBaseFrame, planes_to_diff_view};
use crate::pipeline::bestsource::BestSourceReader;
use crate::progress::ApplyProgressBar;

enum BaseFrameMsg<'a> {
    Cached(&'a CachedBaseFrame),
    OwnedRecycle(Planes),
    OwnedKeep {
        unit_slot: usize,
        frame_offset: usize,
        frame: CachedBaseFrame,
    },
}

struct DiffFrameJob<'a> {
    unit_slot: usize,
    margins: DiffClipMargins,
    base: BaseFrameMsg<'a>,
    fgs: Planes,
}

struct DiffFrameResult {
    unit_slot: usize,
    stats: Result<DiffFrameStats, anyhow::Error>,
    kept: Option<(usize, usize, CachedBaseFrame)>,
}

struct DiffWorker<'a> {
    job_rx: Receiver<DiffFrameJob<'a>>,
    res_tx: Sender<DiffFrameResult>,
    recycle_tx: Sender<Planes>,
    smooth_px: &'a [[AtomicU64; 3]],
    diff_format: DiffFrameFormat,
}

impl DiffWorker<'_> {
    fn run(self) {
        let mut scratch = DiffScratch::default();
        let min_ar_pixels = DiffWindowAccumulator::min_ar_pixels();
        let keep_chroma = self.diff_format.measure_chroma;

        while let Ok(job) = self.job_rx.recv() {
            let need_nonsmooth = std::array::from_fn(|plane| {
                self.smooth_px[job.unit_slot][plane].load(Ordering::Relaxed) < min_ar_pixels
            });

            let base_view = match &job.base {
                BaseFrameMsg::Cached(frame) => frame.as_view(),
                BaseFrameMsg::OwnedRecycle(planes) => planes_to_diff_view(planes, keep_chroma),
                BaseFrameMsg::OwnedKeep { frame, .. } => frame.as_view(),
            };
            let fgs_view = planes_to_diff_view(&job.fgs, keep_chroma);

            let stats = measure_diff_frame_with_scratch(
                &base_view,
                &fgs_view,
                self.diff_format,
                job.margins,
                need_nonsmooth,
                &mut scratch,
            );
            if let Ok(ref frame_stats) = stats {
                let added = frame_stats.smooth_pixels();
                for (plane, &pixels) in added.iter().enumerate() {
                    if pixels > 0 {
                        self.smooth_px[job.unit_slot][plane].fetch_add(pixels, Ordering::Relaxed);
                    }
                }
            }

            let _ = self.recycle_tx.try_send(job.fgs);
            let kept = match job.base {
                BaseFrameMsg::Cached(_) => None,
                BaseFrameMsg::OwnedRecycle(planes) => {
                    let _ = self.recycle_tx.try_send(planes);
                    None
                },
                BaseFrameMsg::OwnedKeep {
                    unit_slot,
                    frame_offset,
                    frame,
                } => Some((unit_slot, frame_offset, frame)),
            };

            if self
                .res_tx
                .send(DiffFrameResult {
                    unit_slot: job.unit_slot,
                    stats,
                    kept,
                })
                .is_err()
            {
                break;
            }
        }
    }
}

fn empty_planes() -> Planes {
    Planes {
        y: Vec::new(),
        u: Vec::new(),
        v: Vec::new(),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "pipelines direct-diff decoding, worker measurement, and bounded base cache updates"
)]
pub(super) fn measure_diff_pass_pipelined(
    fitter: &ClosedLoopFitter,
    ordered: &[(TargetUnitWindow, RangeInclusive<u64>)],
    base_ranges: &HashMap<usize, RangeInclusive<u64>>,
    base_reader: &mut Option<BestSourceReader>,
    fgs_reader: &mut BestSourceReader,
    ivf_layout: FrameLayout,
    diff_format: DiffFrameFormat,
    base_cache: &mut BaseWindowCache,
    allow_caching: bool,
    progress: &ApplyProgressBar,
) -> Result<Vec<DiffUnitMeasurement>, anyhow::Error> {
    let frame_bytes = BaseWindowCache::frame_byte_len(diff_format);
    let mut remaining_budget = base_cache.remaining_bytes();
    let mut keep_flags = Vec::with_capacity(ordered.len());
    let mut kept_windows: Vec<Option<(usize, Vec<Option<CachedBaseFrame>>)>> =
        Vec::with_capacity(ordered.len());
    let mut accumulators = Vec::with_capacity(ordered.len());
    let mut unit_margins = Vec::with_capacity(ordered.len());

    for (window, _) in ordered {
        let hit = base_cache.contains(window.unit_id);
        base_cache.record_lookup(hit);
        let margins = fitter.diff_margins(window.unit_id);
        unit_margins.push(margins);
        accumulators.push(DiffWindowAccumulator::new(window.unit_id, diff_format, margins));

        if !hit && allow_caching {
            let base_range = &base_ranges[&window.unit_id];
            let window_len = (*base_range.end() - *base_range.start() + 1) as usize;
            let window_bytes = window_len.saturating_mul(frame_bytes);
            if window_bytes <= remaining_budget {
                remaining_budget -= window_bytes;
                keep_flags.push(true);
                kept_windows.push(Some((window.unit_id, (0..window_len).map(|_| None).collect())));
                continue;
            }
        }

        keep_flags.push(false);
        kept_windows.push(None);
    }

    let smooth_px: Vec<[AtomicU64; 3]> = (0..ordered.len())
        .map(|_| std::array::from_fn(|_| AtomicU64::new(0)))
        .collect();
    let num_workers = thread::available_parallelism().map_or(1, usize::from).min(8);
    let queue_cap = num_workers * 2;
    let recycle_cap = queue_cap * 2 + 4;

    let mut first_err: Option<anyhow::Error> = None;

    {
        let cache_ref: &BaseWindowCache = base_cache;
        let smooth_ref: &[[AtomicU64; 3]] = &smooth_px;

        thread::scope(|scope| -> Result<(), anyhow::Error> {
            let (job_tx, job_rx) = bounded::<DiffFrameJob<'_>>(queue_cap);
            let (res_tx, res_rx) = unbounded::<DiffFrameResult>();
            let (recycle_tx, recycle_rx) = bounded::<Planes>(recycle_cap);

            for _ in 0..num_workers {
                let worker = DiffWorker {
                    job_rx: job_rx.clone(),
                    res_tx: res_tx.clone(),
                    recycle_tx: recycle_tx.clone(),
                    smooth_px: smooth_ref,
                    diff_format,
                };
                scope.spawn(move || worker.run());
            }
            drop(res_tx);
            drop(job_rx);
            drop(recycle_tx);

            let produce_result = produce_diff_jobs(
                ordered,
                &unit_margins,
                &keep_flags,
                base_ranges,
                cache_ref,
                base_reader,
                fgs_reader,
                ivf_layout,
                diff_format.measure_chroma,
                &job_tx,
                &recycle_rx,
                progress,
            );

            // Close the job channel so workers finish queued work and exit cleanly.
            drop(job_tx);

            while let Ok(res) = res_rx.recv() {
                match res.stats {
                    Ok(stats) => accumulators[res.unit_slot].push_stats(&stats),
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    },
                }

                if let Some((slot, frame_offset, frame)) = res.kept
                    && let Some((_, frames)) = &mut kept_windows[slot]
                {
                    frames[frame_offset] = Some(frame);
                }
            }

            produce_result
        })?;
    }

    if let Some(err) = first_err {
        return Err(err);
    }

    for entry in kept_windows.into_iter().flatten() {
        let (unit_id, slots) = entry;
        let frames: Vec<CachedBaseFrame> = slots.into_iter().flatten().collect();
        base_cache.insert_if_fits(unit_id, frames);
    }

    Ok(accumulators
        .into_iter()
        .map(DiffWindowAccumulator::finish)
        .collect())
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches decoded base/fgs frame pairs across cached and uncached windows"
)]
fn produce_diff_jobs<'a>(
    ordered: &[(TargetUnitWindow, RangeInclusive<u64>)],
    unit_margins: &[DiffClipMargins],
    keep_flags: &[bool],
    base_ranges: &HashMap<usize, RangeInclusive<u64>>,
    base_cache: &'a BaseWindowCache,
    base_reader: &mut Option<BestSourceReader>,
    fgs_reader: &mut BestSourceReader,
    ivf_layout: FrameLayout,
    keep_chroma: bool,
    job_tx: &Sender<DiffFrameJob<'a>>,
    recycle_rx: &Receiver<Planes>,
    progress: &ApplyProgressBar,
) -> Result<(), anyhow::Error> {
    for (unit_slot, (window, fgs_range)) in ordered.iter().enumerate() {
        progress.set_scene(unit_slot + 1, ordered.len());
        let margins = unit_margins[unit_slot];

        if let Some(cached_frames) = base_cache.entries.get(&window.unit_id) {
            produce_cached_unit(
                unit_slot,
                margins,
                cached_frames,
                fgs_range,
                fgs_reader,
                ivf_layout,
                job_tx,
                recycle_rx,
                progress,
            )?;
            continue;
        }

        let base_range = &base_ranges[&window.unit_id];
        let reader = base_reader
            .as_mut()
            .expect("base reader open for uncached window");
        produce_uncached_unit(
            unit_slot,
            margins,
            base_range,
            fgs_range,
            reader,
            fgs_reader,
            ivf_layout,
            keep_flags[unit_slot],
            keep_chroma,
            job_tx,
            recycle_rx,
            progress,
        )?;
    }

    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "streams one cached window's FGS frames into the diff worker pool"
)]
fn produce_cached_unit<'a>(
    unit_slot: usize,
    margins: DiffClipMargins,
    cached_frames: &'a [CachedBaseFrame],
    fgs_range: &RangeInclusive<u64>,
    fgs_reader: &mut BestSourceReader,
    ivf_layout: FrameLayout,
    job_tx: &Sender<DiffFrameJob<'a>>,
    recycle_rx: &Receiver<Planes>,
    progress: &ApplyProgressBar,
) -> Result<(), anyhow::Error> {
    for (cached, fgs_idx) in cached_frames.iter().zip(*fgs_range.start()..=*fgs_range.end()) {
        let mut fgs = recycle_rx.try_recv().unwrap_or_else(|_| empty_planes());
        fgs_reader.read_planes_into(fgs_idx as i64, ivf_layout, &mut fgs)?;
        job_tx
            .send(DiffFrameJob {
                unit_slot,
                margins,
                base: BaseFrameMsg::Cached(cached),
                fgs,
            })
            .map_err(|_| anyhow::anyhow!("diff worker pool closed unexpectedly"))?;
        progress.inc_frame();
    }

    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "streams one uncached window's base and FGS frames into the diff worker pool"
)]
fn produce_uncached_unit<'a>(
    unit_slot: usize,
    margins: DiffClipMargins,
    base_range: &RangeInclusive<u64>,
    fgs_range: &RangeInclusive<u64>,
    base_reader: &mut BestSourceReader,
    fgs_reader: &mut BestSourceReader,
    ivf_layout: FrameLayout,
    keep_for_cache: bool,
    keep_chroma: bool,
    job_tx: &Sender<DiffFrameJob<'a>>,
    recycle_rx: &Receiver<Planes>,
    progress: &ApplyProgressBar,
) -> Result<(), anyhow::Error> {
    let pairs = (*base_range.start()..=*base_range.end()).zip(*fgs_range.start()..=*fgs_range.end());
    for (frame_offset, (base_idx, fgs_idx)) in pairs.enumerate() {
        let base_msg = if keep_for_cache {
            let mut base_planes = empty_planes();
            base_reader.read_planes_into(base_idx as i64, ivf_layout, &mut base_planes)?;
            let frame = CachedBaseFrame::from_planes(base_planes, keep_chroma);
            BaseFrameMsg::OwnedKeep {
                unit_slot,
                frame_offset,
                frame,
            }
        } else {
            let mut base_planes = recycle_rx.try_recv().unwrap_or_else(|_| empty_planes());
            base_reader.read_planes_into(base_idx as i64, ivf_layout, &mut base_planes)?;
            BaseFrameMsg::OwnedRecycle(base_planes)
        };

        let mut fgs = recycle_rx.try_recv().unwrap_or_else(|_| empty_planes());
        fgs_reader.read_planes_into(fgs_idx as i64, ivf_layout, &mut fgs)?;
        job_tx
            .send(DiffFrameJob {
                unit_slot,
                margins,
                base: base_msg,
                fgs,
            })
            .map_err(|_| anyhow::anyhow!("diff worker pool closed unexpectedly"))?;
        progress.inc_frame();
    }

    Ok(())
}
