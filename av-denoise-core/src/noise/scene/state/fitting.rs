use std::sync::Once;

use anyhow::ensure;

#[cfg(any(test, feature = "bench-api"))]
use super::FitTrace;
use super::{FittedCentre, SceneReading, SceneShape};
use crate::collab::geometry::cell_map_len;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, MirroredBuffer, WORD_BYTES};
use crate::noise::scene::calibrate::CalibrationSnapshot;
use crate::noise::scene::cells::{chroma_clip_limits, clip_limits};
use crate::noise::scene::fit::SceneFit;
use crate::noise::scene::kernels::{eb_blocks_len, run_map_eb_refine, run_map_predict_at};
use crate::noise::scene::map::coefficient_words;
use crate::noise::scene::prefetch::{PrefetchedFit, WindowFit, WorkerCmd};
use crate::noise::{FrameGeometry, NOISE_WINDOW_RADIUS};

fn fit_curves(fits: &[SceneFit]) -> [[f32; 5]; 2] {
    let mut curves = [[0.0_f32; 5]; 2];
    for (channel, fit) in fits.iter().enumerate().take(2) {
        curves[channel] = fit.luma_curve_sigmas();
    }

    curves
}

/// Warns, once for `warned`, that a window held no cell with a level to read.
pub(in crate::noise::scene) fn warn_unreadable_window_once(warned: &Once) {
    warned.call_once(|| {
        tracing::warn!(
            "the noise estimator was not able to accurately model the noise correlation in the \
             scene, falling back to a safe uniform level"
        );
    });
}

/// Warns, once per process, that a window held no cell with a level to read.
fn warn_unreadable_window() {
    static WARNED: Once = Once::new();

    warn_unreadable_window_once(&WARNED);
}

impl SceneReading {
    /// Fits the scene of stream frame `centre`, predicts its map and returns its frame sigmas,
    /// normalised so 1 is 255 codes.
    ///
    /// Returns `[sigma_y, 0.0]` for single-channel luma readings and `[sigma_cb, sigma_cr]` for
    /// 2-channel chroma readings. `newest` is the last frame the window may reach. Every frame
    /// within the window's radius up to it must have been queued, so a missing frame only ever
    /// marks the stream's edge. A centre fitted again over the same window keeps its last fit,
    /// sigmas and map.
    pub(crate) fn fit_centre(
        &mut self,
        client: &GpuClient,
        centre: u64,
        newest: u64,
    ) -> Result<[f32; 2], anyhow::Error> {
        let radius = u64::from(NOISE_WINDOW_RADIUS);
        let last = newest.min(centre + radius);
        self.drain_reads_through(last)?;
        self.drain_ready_reads()?;
        self.check_window(centre, last)?;

        let refit = self
            .fitted
            .filter(|fitted| fitted.centre == centre && fitted.last == last);
        if let Some(fitted) = refit {
            self.drain_ready_reads()?;
            let prefetch_newest = self.highest_recorded.unwrap_or(0).min(newest);
            let stream_ended = self.stream_ended_at.is_some();
            self.prefetch(centre + 1, prefetch_newest, stream_ended)?;

            return Ok(fitted.sigmas);
        }

        let fitted = self.resolve_window_fit(centre, last)?;
        let WindowFit {
            fits,
            sigmas,
            persist_sigmas,
            calm_weight,
            readable,
            calibrations,
        } = fitted;
        if !readable {
            warn_unreadable_window();
        }

        let sigma_bytes = bytemuck::cast_slice(&sigmas);
        self.sigma.update(client, sigma_bytes)?;

        let map = if self.writes_map {
            let map = self.predict_map(client, &fits, &calibrations, centre)?;
            Some(map)
        } else {
            None
        };

        #[cfg(any(test, feature = "bench-api"))]
        if let Some(trace) = self.trace.as_mut() {
            let entry = FitTrace {
                centre,
                sigma: sigmas[0],
                #[cfg(test)]
                sigmas,
                map,
            };
            trace.fits.push(entry);
        }
        #[cfg(not(any(test, feature = "bench-api")))]
        let _ = map;

        let curves = fit_curves(&fits);
        self.fitted = Some(FittedCentre {
            centre,
            last,
            sigmas,
            persist_sigmas,
            curves,
            calm_weight,
        });
        self.drain_ready_reads()?;
        let prefetch_newest = self.highest_recorded.unwrap_or(0).min(newest);
        let stream_ended = self.stream_ended_at.is_some();
        self.prefetch(centre + 1, prefetch_newest, stream_ended)?;

        Ok(sigmas)
    }

    fn resolve_window_fit(&mut self, centre: u64, last: u64) -> Result<WindowFit, anyhow::Error> {
        if let Some(prefetched) = self.prefetched.take() {
            if prefetched.centre == centre && prefetched.last == last && !prefetched.stale {
                self.prefetch_hits += 1;
                return self.prefetch_worker.wait(prefetched.centre);
            }

            self.stale_prefetch_discards += 1;
            let _ = self.prefetch_worker.wait(prefetched.centre);
        } else {
            self.prefetch_misses += 1;
        }

        self.prefetch_worker.send(WorkerCmd::FitWindow {
            centre,
            last,
            limits: self.limits,
        });
        self.prefetch_worker.wait(centre)
    }

    /// Checks every frame of the window of `centre` up to `last` has its cell readings.
    fn check_window(&self, centre: u64, last: u64) -> Result<(), anyhow::Error> {
        let radius = u64::from(NOISE_WINDOW_RADIUS);
        let first = centre.saturating_sub(radius);

        for frame in first..=last {
            ensure!(
                self.has_frame(frame),
                "stream frame {frame} has no cell readings for the window of {centre}"
            );
        }

        Ok(())
    }

    /// Whether every frame of the window of `centre` up to `last` has its cell readings.
    fn has_window(&self, centre: u64, last: u64) -> bool {
        let radius = u64::from(NOISE_WINDOW_RADIUS);
        let first = centre.saturating_sub(radius);

        (first..=last).all(|frame| self.has_frame(frame))
    }

    /// Starts a steady-state prefetch for the next centre once its full window is recorded.
    pub(super) fn maybe_prefetch_steady_state(&mut self) {
        if self.prefetched.is_some() {
            return;
        }

        let Some(newest_recorded) = self.highest_recorded else {
            return;
        };

        let candidate = self.fitted.map_or(0, |fitted| fitted.centre + 1);
        let radius = u64::from(NOISE_WINDOW_RADIUS);
        let (needed_last, stream_ended) = if let Some(final_frame) = self.stream_ended_at {
            if candidate > final_frame {
                return;
            }

            (final_frame.min(candidate + radius), true)
        } else {
            (candidate + radius, false)
        };
        if needed_last > newest_recorded {
            return;
        }

        let already_fitted = self
            .fitted
            .is_some_and(|fitted| fitted.centre == candidate && fitted.last == needed_last);
        if already_fitted {
            return;
        }

        if !self.has_window(candidate, needed_last) {
            return;
        }

        let _ = self.prefetch(candidate, newest_recorded, stream_ended);
    }

    /// Starts fitting the window of `centre` on a worker thread, when every frame of its window up
    /// to `newest` is already recorded.
    ///
    /// When `stream_ended` is true, the window upper bound clamps at the stream's final frame so
    /// tail centres prefetch cleanly without missing. A fit of the same window already running is
    /// kept.
    fn prefetch(&mut self, centre: u64, newest: u64, stream_ended: bool) -> Result<(), anyhow::Error> {
        let radius = u64::from(NOISE_WINDOW_RADIUS);
        let last = if stream_ended {
            let final_frame = self.stream_ended_at.unwrap_or(newest);
            if centre > final_frame {
                return Ok(());
            }

            final_frame.min(centre + radius)
        } else {
            centre + radius
        };
        if last > newest || !self.has_window(centre, last) {
            return Ok(());
        }

        let running = self
            .prefetched
            .as_ref()
            .is_some_and(|fit| fit.centre == centre && fit.last == last && !fit.stale);
        if running {
            return Ok(());
        }

        self.check_window(centre, last)?;
        if self.prefetched.is_some() {
            self.stale_prefetch_discards += 1;
            self.join_prefetched();
        }

        self.prefetch_worker.send(WorkerCmd::FitWindow {
            centre,
            last,
            limits: self.limits,
        });

        self.prefetched = Some(PrefetchedFit {
            centre,
            last,
            stale: false,
            #[cfg(test)]
            thread_id: self.prefetch_worker.thread_id,
        });

        Ok(())
    }

    /// Predicts the map of `centre` from `fits`, reusing `self.map` when untraced.
    fn predict_map(
        &mut self,
        client: &GpuClient,
        fits: &[SceneFit],
        calibrations: &[CalibrationSnapshot],
        centre: u64,
    ) -> Result<GpuBuffer, anyhow::Error> {
        let index = self.reading_slot(centre);
        let slot_frame = self.slots[index].frame;
        ensure!(
            slot_frame == Some(centre),
            "the cell readings of stream frame {centre} are no longer on the device"
        );

        let cells = cell_map_len(self.shape.width, self.shape.height) as u32;
        #[cfg(any(test, feature = "bench-api"))]
        let tracing_active = self.trace.is_some();
        #[cfg(not(any(test, feature = "bench-api")))]
        let tracing_active = false;

        let map = if tracing_active {
            let total_cells = u64::from(cells) * u64::from(self.shape.channels);
            let map_bytes = (total_cells * WORD_BYTES).max(WORD_BYTES);
            client.alloc(map_bytes)?
        } else {
            self.map.clone()
        };

        let frame_geometry = FrameGeometry {
            width: self.shape.width,
            height: self.shape.height,
        };

        for (channel, fit) in fits.iter().enumerate() {
            let words = coefficient_words(fit);
            let bytes = bytemuck::cast_slice(&words);
            match self.coefficients[channel].as_mut() {
                Some(coefficients) => coefficients.update(client, bytes)?,
                None => self.coefficients[channel] = Some(MirroredBuffer::new(client, bytes)?),
            }

            let coefficients = self.coefficients[channel]
                .as_ref()
                .expect("the coefficients were just written");
            let readings = &self.slots[index].readings[channel];
            let map_offset = channel as u32 * cells;
            run_map_predict_at(
                client,
                readings,
                coefficients.buffer(),
                &map,
                map_offset,
                frame_geometry,
            )?;

            if self.local_eb_map {
                let scratch = match self.eb_scratch.as_ref() {
                    Some(buffer) => buffer,
                    None => {
                        let bytes = eb_blocks_len(self.shape.width, self.shape.height) as u64 * WORD_BYTES;
                        let buffer = client.alloc(bytes)?;
                        self.eb_scratch.insert(buffer)
                    },
                };
                let alpha_spatial = calibrations
                    .get(channel)
                    .map_or(1.0_f32, |snapshot| snapshot.alpha_spatial as f32);
                run_map_eb_refine(
                    client,
                    readings,
                    scratch,
                    &map,
                    map_offset,
                    frame_geometry,
                    alpha_spatial,
                    self.limits,
                )?;
            }
        }

        if tracing_active {
            self.map = map.clone();
        }

        Ok(map)
    }

    pub(super) fn join_prefetched(&mut self) {
        if let Some(prefetched) = self.prefetched.take() {
            let _ = self.prefetch_worker.wait(prefetched.centre);
        }
    }
}

/// The clip limits of `shape`, using chroma limits for 2-channel readings.
pub(super) fn scene_limits(shape: SceneShape) -> (f32, f32) {
    if shape.channels > 1 {
        chroma_clip_limits(shape.bit_depth, shape.full_range)
    } else {
        clip_limits(shape.bit_depth, shape.full_range)
    }
}

/// A cell map filled with `NaN`, one entry per cell per channel of a `width` by `height` frame.
pub(super) fn nan_cell_map(
    client: &GpuClient,
    width: u32,
    height: u32,
    channels: u32,
) -> Result<GpuBuffer, GpuError> {
    let cells = (cell_map_len(width, height) * channels as usize).max(1);
    let values = vec![f32::NAN; cells];

    client.upload(&values)
}
