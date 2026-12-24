use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::fit::{
    CALM_QUANTILE,
    CellSample,
    ColourGroups,
    EFFECTIVE_CELL_GROUP,
    GroupFit,
    GroupScratch,
    MAX_CURVE_LEVEL_RATIO,
    MAX_LEVEL,
    MIN_COUNT,
    PrepScratch,
    PreparedOutcome,
    RSS_FLOOR,
    SceneCells,
    SceneFit,
    chroma_balance,
    compute_level_and_start_median,
    fit_groups,
    lag_ratio_median,
    ratio_quantile,
};
use super::fit_accum::{PrepStats, finalize_prep};

/// Minimum number of persistent background workers in [FitPool].
const MIN_WORKERS: usize = 4;

/// Maximum number of persistent background workers in [FitPool].
const MAX_WORKERS: usize = 12;

/// Fallback worker count when system parallelism cannot be queried.
const DEFAULT_WORKERS: usize = 7;

/// Number of parallel quantile preparation tasks dispatched per window.
const PREP_TASKS: usize = 3;

/// Maximum number of background colour group subset tasks per window.
const MAX_GROUP_TASKS: usize = ColourGroups::SUBSETS.len() - 1;

/// Thread-local reusable buffers for [fit_scene_pooled] callers.
struct CoordinatorState {
    prep: PrepScratch,
    cells: Option<SceneCells>,
    main_scratch: GroupScratch,
}

impl CoordinatorState {
    fn new() -> Self {
        Self {
            prep: PrepScratch::default(),
            cells: Some(SceneCells::default()),
            main_scratch: GroupScratch::default(),
        }
    }
}

thread_local! {
    static COORDINATOR: RefCell<CoordinatorState> = RefCell::new(CoordinatorState::new());
}

struct PrepBatchState {
    remaining: usize,
    detail: f32,
    lag_ratio: f32,
    level: f32,
    start_median: f64,
}

struct PrepBatch {
    state: Mutex<PrepBatchState>,
    done: Condvar,
}

impl PrepBatch {
    fn new(remaining: usize) -> Self {
        let state = PrepBatchState {
            remaining,
            detail: 0.0,
            lag_ratio: 1.0,
            level: 0.0,
            start_median: 0.0,
        };

        Self {
            state: Mutex::new(state),
            done: Condvar::new(),
        }
    }

    fn finish_detail(&self, detail: f32) {
        let mut state = self.state.lock().expect("scene fit prep batch poisoned");
        state.detail = detail;
        state.remaining -= 1;
        if state.remaining == 0 {
            self.done.notify_one();
        }
    }

    fn finish_lag_ratio(&self, lag_ratio: f32) {
        let mut state = self.state.lock().expect("scene fit prep batch poisoned");
        state.lag_ratio = lag_ratio;
        state.remaining -= 1;
        if state.remaining == 0 {
            self.done.notify_one();
        }
    }

    fn finish_level_and_median(&self, level: f32, start_median: f64) {
        let mut state = self.state.lock().expect("scene fit prep batch poisoned");
        state.level = level;
        state.start_median = start_median;
        state.remaining -= 1;
        if state.remaining == 0 {
            self.done.notify_one();
        }
    }

    fn wait(&self) -> (f32, f32, f32, f64) {
        let mut state = self.state.lock().expect("scene fit prep batch poisoned");
        while state.remaining > 0 {
            state = self.done.wait(state).expect("scene fit prep batch poisoned");
        }

        (state.detail, state.lag_ratio, state.level, state.start_median)
    }
}

struct GroupBatchState {
    remaining: usize,
    results: [Option<GroupFit>; MAX_GROUP_TASKS],
}

struct GroupBatch {
    state: Mutex<GroupBatchState>,
    done: Condvar,
}

impl GroupBatch {
    fn new(remaining: usize) -> Self {
        let state = GroupBatchState {
            remaining,
            results: std::array::from_fn(|_| None),
        };

        Self {
            state: Mutex::new(state),
            done: Condvar::new(),
        }
    }

    fn finish(&self, slot: usize, fitted: GroupFit) {
        let mut state = self.state.lock().expect("scene fit group batch poisoned");
        state.results[slot] = Some(fitted);
        state.remaining -= 1;
        if state.remaining == 0 {
            self.done.notify_one();
        }
    }

    fn wait(&self) -> [Option<GroupFit>; MAX_GROUP_TASKS] {
        let mut state = self.state.lock().expect("scene fit group batch poisoned");
        while state.remaining > 0 {
            state = self.done.wait(state).expect("scene fit group batch poisoned");
        }

        std::array::from_fn(|index| state.results[index].take())
    }
}

enum PoolTask {
    PrepDetail {
        batch: Arc<PrepBatch>,
        cells: Arc<SceneCells>,
    },
    PrepLagRatio {
        batch: Arc<PrepBatch>,
        cells: Arc<SceneCells>,
    },
    PrepLevelAndMedian {
        batch: Arc<PrepBatch>,
        cells: Arc<SceneCells>,
    },
    FitGroup {
        batch: Arc<GroupBatch>,
        slot: usize,
        groups: ColourGroups,
        cells: Arc<SceneCells>,
    },
}

struct WorkQueue {
    tasks: Mutex<VecDeque<PoolTask>>,
    available: Condvar,
}

impl WorkQueue {
    fn new() -> Self {
        Self {
            tasks: Mutex::new(VecDeque::new()),
            available: Condvar::new(),
        }
    }

    fn push_prep(&self, batch: &Arc<PrepBatch>, cells: &Arc<SceneCells>) {
        let mut tasks = self.tasks.lock().expect("scene fit work queue poisoned");
        tasks.push_back(PoolTask::PrepDetail {
            batch: Arc::clone(batch),
            cells: Arc::clone(cells),
        });
        tasks.push_back(PoolTask::PrepLagRatio {
            batch: Arc::clone(batch),
            cells: Arc::clone(cells),
        });
        tasks.push_back(PoolTask::PrepLevelAndMedian {
            batch: Arc::clone(batch),
            cells: Arc::clone(cells),
        });
        self.available.notify_all();
    }

    fn push_groups(&self, batch: &Arc<GroupBatch>, cells: &Arc<SceneCells>, subset_count: usize) {
        let mut tasks = self.tasks.lock().expect("scene fit work queue poisoned");
        for slot in 0..subset_count {
            let groups = ColourGroups::SUBSETS[slot + 1];
            tasks.push_back(PoolTask::FitGroup {
                batch: Arc::clone(batch),
                slot,
                groups,
                cells: Arc::clone(cells),
            });
        }

        if subset_count == 1 {
            self.available.notify_one();
        } else {
            self.available.notify_all();
        }
    }

    fn pop(&self) -> PoolTask {
        let mut tasks = self.tasks.lock().expect("scene fit work queue poisoned");
        loop {
            if let Some(task) = tasks.pop_front() {
                return task;
            }

            tasks = self.available.wait(tasks).expect("scene fit work queue poisoned");
        }
    }
}

/// Persistent multi-caller worker pool for scene fitting.
struct FitPool {
    queue: Arc<WorkQueue>,
}

impl FitPool {
    fn new() -> Self {
        let worker_count = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(DEFAULT_WORKERS)
            .clamp(MIN_WORKERS, MAX_WORKERS);
        let queue = Arc::new(WorkQueue::new());

        for worker_index in 0..worker_count {
            let worker_queue = Arc::clone(&queue);
            let name = format!("scene-fit-{worker_index}");
            let spawn = std::thread::Builder::new()
                .name(name)
                .spawn(move || fit_worker_loop(worker_queue));
            spawn.expect("scene fit worker thread spawns");
        }

        Self { queue }
    }

    fn fit_scene(&self, samples: &[CellSample], limits: (f32, f32)) -> SceneFit {
        COORDINATOR.with(|cell| {
            let mut coordinator = cell.borrow_mut();
            self.fit_scene_with_state(samples, limits, &mut coordinator)
        })
    }

    fn fit_scene_with_state(
        &self,
        samples: &[CellSample],
        limits: (f32, f32),
        coordinator: &mut CoordinatorState,
    ) -> SceneFit {
        let mut cells = coordinator.cells.take().unwrap_or_default();
        let ingested = cells.ingest_samples(samples, limits, &mut coordinator.prep);

        let PreparedOutcome::Ready = ingested else {
            coordinator.cells = Some(cells);
            return match ingested {
                PreparedOutcome::Empty => SceneFit::flat(0.0),
                PreparedOutcome::Flat(level) => SceneFit::flat(level.min(MAX_LEVEL)),
                PreparedOutcome::Ready => unreachable!(),
            };
        };

        let prep_arc = Arc::new(cells);
        let prep_batch = Arc::new(PrepBatch::new(PREP_TASKS));
        self.queue.push_prep(&prep_batch, &prep_arc);

        let grad_per_unit = ratio_quantile(
            &prep_arc.gradients,
            &prep_arc.grain_in_mean,
            CALM_QUANTILE,
            &mut coordinator.prep.scratch_u32,
        );

        let (detail_per_unit, lag_ratio, level, start_median) = prep_batch.wait();
        let mut cells = Arc::try_unwrap(prep_arc)
            .ok()
            .expect("all scene fit prep workers dropped their cells reference");
        let stats = PrepStats {
            grad_per_unit,
            detail_per_unit,
            lag_ratio,
            level,
            start_median,
        };
        let prep = &mut coordinator.prep;
        finalize_prep(
            &mut cells,
            stats,
            &mut prep.scores,
            &mut prep.scratch_u32,
            &mut prep.pairs,
            &mut coordinator.main_scratch,
        );

        let count = (cells.total_base_weight / EFFECTIVE_CELL_GROUP).max(MIN_COUNT);
        let usable = cells.usable;
        let corrected_flat_level = cells.corrected_flat_level;
        let balance = chroma_balance(&cells);
        let allow_chroma = balance.allow_chroma;
        let subset_count = if allow_chroma { MAX_GROUP_TASKS } else { 1 };
        let cells_arc = Arc::new(cells);

        let group_batch = Arc::new(GroupBatch::new(subset_count));
        self.queue.push_groups(&group_batch, &cells_arc, subset_count);

        let first_fit = fit_groups(
            &cells_arc,
            ColourGroups::SUBSETS[0],
            &mut coordinator.main_scratch,
        );

        let mut worker_fits = group_batch.wait();
        let recovered = Arc::try_unwrap(cells_arc)
            .ok()
            .expect("all scene fit workers dropped their cells reference");
        coordinator.cells = Some(recovered);

        let mut best: Option<(f64, ColourGroups, GroupFit)> = None;
        let mut luma_best: Option<(f64, bool, [f64; 5])> = None;
        let active_subsets = &ColourGroups::SUBSETS[..=subset_count];
        let worker_iter = worker_fits
            .iter_mut()
            .take(subset_count)
            .map(|result| result.take().expect("every scene fit worker produced a result"));
        let all_fits = std::iter::once(first_fit).chain(worker_iter);

        for (subset_idx, (&groups, fitted)) in active_subsets.iter().zip(all_fits).enumerate() {
            let parameters = groups.columns() as f64;
            let score = fitted.rss + RSS_FLOOR;
            let bic = count * score.ln() + parameters * count.ln();

            if subset_idx <= 1 && luma_best.as_ref().is_none_or(|(best_bic, ..)| bic < *best_bic) {
                let luma_beta = [
                    fitted.beta[0],
                    fitted.beta[1],
                    fitted.beta[2],
                    fitted.beta[3],
                    fitted.beta[4],
                ];
                luma_best = Some((bic, groups.luma, luma_beta));
            }

            let better = best.as_ref().is_none_or(|(best_bic, ..)| bic < *best_bic);
            if better {
                best = Some((bic, groups, fitted));
            }
        }

        let (_, groups, fitted) = best.expect("at least one group set is fitted");
        let beta = fitted.beta[..fitted.columns]
            .iter()
            .map(|weight| *weight as f32)
            .collect();
        let gamma = fitted.gamma.map(|weight| weight as f32);

        let base_level = corrected_flat_level.max(0.01);
        let capped_ratio = (base_level * MAX_CURVE_LEVEL_RATIO) as f32;
        let max_level = capped_ratio.min(MAX_LEVEL);

        let (_, luma_is_curve, luma_beta) = luma_best.expect("flat and luma-only subsets are always fitted");
        let luma_curve_levels = if luma_is_curve {
            std::array::from_fn(|knot| (f64::from(luma_beta[knot] as f32).exp() as f32).min(max_level))
        } else {
            [(f64::from(luma_beta[0] as f32).exp() as f32).min(max_level); 5]
        };

        tracing::debug!(
            usable,
            level,
            corrected_flat_level,
            sat_mean = balance.sat_mean,
            neutral_mean = balance.neutral_mean,
            allow_chroma,
            ?groups,
            ?beta,
            ?gamma,
            "scene fit complete"
        );

        SceneFit {
            groups,
            beta,
            gamma,
            flat_level: None,
            max_level: Some(max_level),
            luma_curve_levels: Some(luma_curve_levels),
        }
    }
}

pub(super) fn fit_scene_pooled(samples: &[CellSample], limits: (f32, f32)) -> SceneFit {
    let pool = fit_pool();
    pool.fit_scene(samples, limits)
}

fn fit_pool() -> &'static FitPool {
    static POOL: OnceLock<FitPool> = OnceLock::new();
    POOL.get_or_init(FitPool::new)
}

fn fit_worker_loop(queue: Arc<WorkQueue>) {
    let mut scratch = GroupScratch::default();

    loop {
        let task = queue.pop();
        run_pool_task(task, &mut scratch);
    }
}

fn run_pool_task(task: PoolTask, scratch: &mut GroupScratch) {
    match task {
        PoolTask::PrepDetail { batch, cells } => {
            let detail = ratio_quantile(
                &cells.details,
                &cells.grain_in_mean,
                CALM_QUANTILE,
                &mut scratch.median_buf,
            );
            drop(cells);
            batch.finish_detail(detail);
        },
        PoolTask::PrepLagRatio { batch, cells } => {
            let lag_ratio = lag_ratio_median(
                &cells.lag1[..cells.usable],
                &cells.lag2[..cells.usable],
                &mut scratch.median_buf,
            );
            drop(cells);
            batch.finish_lag_ratio(lag_ratio);
        },
        PoolTask::PrepLevelAndMedian { batch, cells } => {
            let (level, start_median) =
                compute_level_and_start_median(&cells.values, &cells.speeds, cells.usable, scratch);
            drop(cells);
            batch.finish_level_and_median(level, start_median);
        },
        PoolTask::FitGroup {
            batch,
            slot,
            groups,
            cells,
        } => {
            let fitted = fit_groups(&cells, groups, scratch);
            drop(cells);
            batch.finish(slot, fitted);
        },
    }
}

#[cfg(test)]
mod tests {
    use crate::noise::scene::fit::{CellSample, SCENE_MIN_CELLS, fit_scene};

    fn make_window_samples(allow_chroma: bool) -> Vec<CellSample> {
        let count = SCENE_MIN_CELLS + 256;
        let mut samples = Vec::with_capacity(count);

        for index in 0..count {
            let luma = 20.0 + (index % 210) as f32;
            let saturated = allow_chroma && index % 3 == 0;
            let (cb, cr) = if saturated { (190.0, 90.0) } else { (128.0, 128.0) };
            let level = 12.0 + 0.05 * luma + if saturated { 4.0 } else { 0.0 };
            let mut sample = CellSample {
                level,
                gradient: 0.5,
                detail: 0.4,
                motion: 0.1,
                lag1: level,
                lag2: level,
                luma,
                luma_min: luma - 2.0,
                luma_max: luma + 2.0,
                saturation: 0.0,
                hue_cos: 0.0,
                hue_sin: 0.0,
            };
            sample.set_chroma(cb, cr);
            samples.push(sample);
        }

        samples
    }

    #[test]
    fn concurrent_fit_scene_calls_match_single_threaded_bit_for_bit() {
        let limits = (16.0, 235.0);
        let chroma_samples = make_window_samples(true);
        let neutral_samples = make_window_samples(false);
        let expected_chroma = fit_scene(&chroma_samples, limits);
        let expected_neutral = fit_scene(&neutral_samples, limits);

        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for thread_index in 0..8 {
                let samples = if thread_index % 2 == 0 {
                    &chroma_samples
                } else {
                    &neutral_samples
                };
                let expected = if thread_index % 2 == 0 {
                    &expected_chroma
                } else {
                    &expected_neutral
                };
                let handle = scope.spawn(move || {
                    for _ in 0..4 {
                        let actual = fit_scene(samples, limits);
                        assert_eq!(actual, *expected);
                    }
                });
                handles.push(handle);
            }

            for handle in handles {
                handle.join().expect("concurrent fit thread panicked");
            }
        });
    }
}
