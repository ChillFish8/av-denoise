use std::sync::Arc;
use std::time::{Duration, Instant};

use av_gpu_client::tune::{DeviceProfile, PipelineProfile, TuneLedger, TuningConfig};

use super::frame::TuningFrame;
use super::profile_key::{profile_key, spec_profile_keys};
use super::setup::{KernelSetup, device_profile, engine_kernels};
use crate::engine::{Engine, EngineSpec, WindowSpan};
use crate::error::Error;
use crate::gpu::{GpuBuffer, GpuClient};

/// The engines of one group, driven together on one device.
pub(crate) struct EngineSet {
    client: GpuClient,
    profile: DeviceProfile,
    specs: Vec<EngineSpec>,
    engines: Vec<Box<dyn Engine>>,
    scratch: Vec<Vec<GpuBuffer>>,
    ledger: Option<Arc<TuneLedger>>,
}

impl EngineSet {
    /// Builds an engine per spec from the store's picks, wired to `setup`.
    ///
    /// Empty `specs` are an [Error::InvalidOptions].
    pub(crate) fn build(
        client: &GpuClient,
        specs: &[EngineSpec],
        config: &TuningConfig,
        setup: &KernelSetup,
    ) -> Result<Self, Error> {
        if specs.is_empty() {
            let message = "an engine set needs at least one engine".to_string();
            return Err(Error::InvalidOptions(message));
        }

        let profile = device_profile(client);
        let mut engines = Vec::with_capacity(specs.len());
        let mut scratch = Vec::with_capacity(specs.len());

        for spec in specs {
            let engine = spec.build_quiet(client, |pass| {
                let key = profile_key(pass);
                engine_kernels(setup, config, &key, &profile)
            })?;
            engines.push(engine);

            let geometry = spec.geometry();
            let buffers = geometry.empty_planes(client, geometry.output)?;
            scratch.push(buffers);
        }

        Ok(Self {
            client: client.clone(),
            profile,
            specs: specs.to_vec(),
            engines,
            scratch,
            ledger: setup.ledger.clone(),
        })
    }

    /// Pushes `frame` into every engine, emits each ready frame and waits for the device.
    ///
    /// Returns the time that took, or `None` when no engine had a frame ready. The set needs a
    /// [Self::reset] after an error.
    pub(crate) fn timed_frame(&mut self, frame: &TuningFrame) -> Result<Option<Duration>, Error> {
        self.client.sync()?;

        let started = Instant::now();
        let mut ready_counts = Vec::with_capacity(self.engines.len());

        for (index, engine) in self.engines.iter_mut().enumerate() {
            let planes = frame.planes_for(index, &self.specs[index]);
            let ready = engine.push(&planes)?;
            ready_counts.push(ready);
        }

        let ready = ready_counts.first().copied().unwrap_or(0);
        if ready_counts.iter().any(|count| *count != ready) {
            let message = format!("engines are out of step, their ready frame counts are {ready_counts:?}");
            let error = Error::InvalidOptions(message);
            return Err(error);
        }

        if ready == 0 {
            return Ok(None);
        }

        for (index, engine) in self.engines.iter_mut().enumerate() {
            let geometry = self.specs[index].geometry();
            let planes = geometry.device_planes(0, &self.scratch[index]);

            for _ in 0..ready {
                engine.emit_into(&planes)?;
            }
        }

        self.client.sync()?;

        Ok(Some(started.elapsed()))
    }

    /// The widest window any engine of the set reads, with the edges of the engine that reads it.
    pub(crate) fn window_span(&self) -> WindowSpan {
        let spans = self.engines.iter().map(|engine| engine.window_span());
        let widest = spans.max_by_key(WindowSpan::frame_count);

        widest.expect("an engine set holds at least one engine")
    }

    /// Abandons every engine's stream.
    pub(crate) fn reset(&mut self) {
        for engine in &mut self.engines {
            engine.reset();
        }
    }

    /// Drops the grain every engine measured so far.
    pub(crate) fn discard_grain(&mut self) {
        for engine in &mut self.engines {
            if let Err(error) = engine.drain_grain_chunks() {
                tracing::warn!(%error, "cannot drop the grain measured while tuning");
            }
        }
    }

    pub(crate) fn specs(&self) -> &[EngineSpec] {
        &self.specs
    }

    #[cfg(test)]
    pub(crate) fn engines_mut(&mut self) -> &mut [Box<dyn Engine>] {
        &mut self.engines
    }

    pub(crate) fn profile_keys(&self) -> Vec<String> {
        spec_profile_keys(&self.specs)
    }

    pub(crate) fn device(&self) -> &DeviceProfile {
        &self.profile
    }

    pub(crate) fn ledger(&self) -> Option<&Arc<TuneLedger>> {
        self.ledger.as_ref()
    }

    /// Waits for submitted GPU work so retired buffers are freed before new allocations.
    pub(crate) fn sync(&self) -> Result<(), Error> {
        self.client.sync()?;
        Ok(())
    }

    /// Drops every engine and scratch buffer, then syncs the device to reclaim GPU memory.
    pub(crate) fn release_engines(&mut self) -> Result<(), Error> {
        self.engines.clear();
        self.scratch.clear();
        self.client.sync()?;
        Ok(())
    }

    /// The same engines rebuilt on the same ledger, with an optional profile override.
    pub(crate) fn build_profile(
        &self,
        config: &TuningConfig,
        profile: Option<PipelineProfile>,
    ) -> Result<EngineSet, Error> {
        let setup = KernelSetup {
            ledger: self.ledger.clone(),
            profile_override: profile,
        };

        Self::build(&self.client, &self.specs, config, &setup)
    }

    /// The same engines rebuilt on the same ledger, all running `profile`.
    pub(crate) fn alternative(
        &self,
        config: &TuningConfig,
        profile: PipelineProfile,
    ) -> Result<EngineSet, Error> {
        self.build_profile(config, Some(profile))
    }
}
