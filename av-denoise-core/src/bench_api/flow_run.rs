use std::time::Instant;

use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::motion::MotionCtx;
use crate::motion::flow::params::FlowParams;
use crate::motion::flow::run::FlowPass;
use crate::motion::pass::grid::fine_motion_ctx;
use crate::nl4d::MotionSnapshot;
use crate::tune::{
    DeviceClass,
    DeviceIdentity,
    DeviceLimits,
    DeviceProfile,
    EngineKernels,
    KernelPlan,
    KernelSelector,
    Legality,
    PipelineProfile,
    TuneLedger,
    TunePhase,
    key_values,
    priority_for,
    tuning_order,
};

/// Benchmark wrapper around [FlowPass] for `mc_accuracy` and `benches/motion`.
pub struct BenchFlowRun {
    pass: FlowPass,
    kernels: KernelSelector,
    grid: MotionCtx,
    frames: Vec<GpuBuffer>,
    out_vectors: GpuBuffer,
    out_confidence: GpuBuffer,
    out_subpixel: GpuBuffer,
    radius: u32,
    frame_counter: u64,
}

impl BenchFlowRun {
    /// Builds a steady-state [FlowPass] benchmark fixture from host luma planes using the baseline
    /// kernel selector.
    pub fn new(
        client: &GpuClient,
        width: u32,
        height: u32,
        temporal_radius: u32,
        host_frames: &[&[f32]],
        subpixel: bool,
    ) -> Result<Self, anyhow::Error> {
        Self::new_with_selector(
            client,
            width,
            height,
            temporal_radius,
            host_frames,
            subpixel,
            KernelSelector::baseline(client),
        )
    }

    /// Builds a steady-state [FlowPass] benchmark fixture from host luma planes with `kernels`.
    pub fn new_with_selector(
        client: &GpuClient,
        width: u32,
        height: u32,
        temporal_radius: u32,
        host_frames: &[&[f32]],
        subpixel: bool,
        kernels: KernelSelector,
    ) -> Result<Self, anyhow::Error> {
        let align = StorageAlign::from_gpu_client(client);
        let radius = temporal_radius.max(1);
        let ring_depth = 2 * radius + 4;
        let grid = fine_motion_ctx(width, height, radius, align);
        let mut pass = FlowPass::new(client, width, height, radius, ring_depth, FlowParams::default())?;
        pass.set_subpixel(subpixel);

        let mut frames = Vec::with_capacity(host_frames.len());
        for frame in host_frames {
            frames.push(client.upload_read_only(frame)?);
        }

        let neighbours = u64::from(2 * radius);
        let out_vectors = client.alloc(neighbours * grid.mv_field_bytes_per_neighbour())?;
        let out_confidence = client.alloc(neighbours * grid.confidence_bytes_per_neighbour())?;
        let out_subpixel = client.alloc(neighbours * grid.mv_field_bytes_per_neighbour())?;

        // Prime initial frames so steady-state `step` runs both `add_frame_with_selector` and
        // `compose_window`.
        let mut frame_counter = 0u64;
        for _ in 0..(2 * radius + 1) {
            let buf = &frames[frame_counter as usize % frames.len()];
            pass.add_frame_with_selector(client, &kernels, frame_counter, buf)?;
            frame_counter += 1;
        }

        Ok(Self {
            pass,
            kernels,
            grid,
            frames,
            out_vectors,
            out_confidence,
            out_subpixel,
            radius,
            frame_counter,
        })
    }

    /// Runs a warm-up, census, and per-site tuning pass over `host_frames`, returning a settled
    /// [KernelSelector] with no attached ledger.
    pub fn tune_flow_selector(
        client: &GpuClient,
        width: u32,
        height: u32,
        temporal_radius: u32,
        host_frames: &[&[f32]],
        subpixel: bool,
        deterministic: bool,
    ) -> Result<KernelSelector, anyhow::Error> {
        if host_frames.is_empty() {
            anyhow::bail!("tune_flow_selector requires at least one host frame");
        }

        let radius = temporal_radius.max(1);
        let ring_depth = 2 * radius + 4;
        let mut pass = FlowPass::new(client, width, height, radius, ring_depth, FlowParams::default())?;
        pass.set_subpixel(subpixel);

        let mut frames = Vec::with_capacity(host_frames.len());
        for frame in host_frames {
            frames.push(client.upload_read_only(frame)?);
        }

        let identity = DeviceIdentity::from_gpu_client(client);
        let limits = DeviceLimits::from_gpu_client(client);
        let profile = DeviceProfile {
            identity: identity.clone(),
            limits,
        };
        let legality = Legality::for_device(&profile);
        let priority = priority_for(DeviceClass::of(&identity), &identity.backend);
        let ledger = TuneLedger::new(deterministic);
        let tune_selector = KernelSelector::new(
            client,
            EngineKernels {
                plan: KernelPlan::default(),
                profile: PipelineProfile::default(),
                ledger: Some(ledger.clone()),
                legality,
                priority,
            },
        );

        let mut frame_counter = 0u64;
        let warmup_frames = frames.len().max(2);
        for _ in 0..warmup_frames {
            let buf = &frames[frame_counter as usize % frames.len()];
            pass.add_frame_with_selector(client, &tune_selector, frame_counter, buf)?;
            frame_counter += 1;
        }
        client.sync()?;

        ledger.set_phase(TunePhase::Census);
        let census_start = Instant::now();
        let census_buf = &frames[frame_counter as usize % frames.len()];
        pass.add_frame_with_selector(client, &tune_selector, frame_counter, census_buf)?;
        frame_counter += 1;
        client.sync()?;
        let frame_time = census_start.elapsed();
        let census = ledger.take_census();

        let order = tuning_order(key_values(&census), frame_time, true);
        let max_attempts = frames.len().max(2);
        ledger.set_phase(TunePhase::Tune);

        for item in order {
            ledger.set_target(item.key);
            for _ in 0..max_attempts {
                if ledger.target_settled() {
                    break;
                }

                let buf = &frames[frame_counter as usize % frames.len()];
                pass.add_frame_with_selector(client, &tune_selector, frame_counter, buf)?;
                frame_counter += 1;
            }
            ledger.clear_target();
        }

        ledger.set_phase(TunePhase::Idle);
        let plan = ledger.result().kernel_plan(deterministic);

        Ok(KernelSelector::new(
            client,
            EngineKernels {
                plan,
                profile: PipelineProfile::default(),
                ledger: None,
                legality,
                priority,
            },
        ))
    }

    /// Runs one steady-state frame (`add_frame_with_selector` + `compose_window` for `±radius`).
    pub fn step(&mut self, client: &GpuClient) -> Result<(), anyhow::Error> {
        let buf = &self.frames[self.frame_counter as usize % self.frames.len()];
        self.pass
            .add_frame_with_selector(client, &self.kernels, self.frame_counter, buf)?;
        let centre = self.frame_counter - u64::from(self.radius);
        let mut neighbours = Vec::with_capacity((2 * self.radius) as usize);
        for offset in -(self.radius as i64)..=(self.radius as i64) {
            if offset != 0 {
                neighbours.push((centre as i64 + offset) as u64);
            }
        }
        self.pass.compose_window(
            client,
            centre,
            &neighbours,
            &self.grid,
            &self.out_vectors,
            &self.out_confidence,
            Some(&self.out_subpixel),
        )?;
        self.frame_counter += 1;

        Ok(())
    }

    /// Runs `FlowPass` over a clip of `2 * radius + 1` frames using the baseline kernel selector and
    /// returns a [MotionSnapshot] centred on `radius` for `mc_accuracy` scoring.
    pub fn snapshot_clip(
        client: &GpuClient,
        width: u32,
        height: u32,
        radius: u32,
        frames: &[Vec<f32>],
        subpixel: bool,
    ) -> Result<MotionSnapshot, anyhow::Error> {
        Self::snapshot_clip_with_selector(
            client,
            width,
            height,
            radius,
            frames,
            subpixel,
            &KernelSelector::baseline(client),
        )
    }

    /// Runs `FlowPass` over a clip of `2 * radius + 1` frames with `kernels` and returns a
    /// [MotionSnapshot] centred on `radius` for `mc_accuracy` scoring.
    pub fn snapshot_clip_with_selector(
        client: &GpuClient,
        width: u32,
        height: u32,
        radius: u32,
        frames: &[Vec<f32>],
        subpixel: bool,
        kernels: &KernelSelector,
    ) -> Result<MotionSnapshot, anyhow::Error> {
        let align = StorageAlign::from_gpu_client(client);
        let grid = fine_motion_ctx(width, height, radius, align);
        let ring_depth = (2 * radius + 4).max(4);
        let mut pass = FlowPass::new(client, width, height, radius, ring_depth, FlowParams::default())?;
        pass.set_subpixel(subpixel);

        for (idx, frame) in frames.iter().enumerate() {
            let buf = client.upload_read_only(frame)?;
            pass.add_frame_with_selector(client, kernels, idx as u64, &buf)?;
        }

        let centre = u64::from(radius);
        let mut offsets = Vec::with_capacity((2 * radius) as usize);
        let mut neighbours = Vec::with_capacity((2 * radius) as usize);
        for k in -(radius as i32)..=(radius as i32) {
            if k != 0 {
                offsets.push(k);
                neighbours.push((centre as i64 + i64::from(k)) as u64);
            }
        }

        let nb_count = neighbours.len() as u64;
        let out_vectors = client.alloc(nb_count * grid.mv_field_bytes_per_neighbour())?;
        let out_confidence = client.alloc(nb_count * grid.confidence_bytes_per_neighbour())?;
        pass.compose_window(
            client,
            centre,
            &neighbours,
            &grid,
            &out_vectors,
            &out_confidence,
            None,
        )?;

        let raw_vecs: Vec<i32> = client.read(&out_vectors)?;
        let raw_conf: Vec<f32> = client.read(&out_confidence)?;
        let mv_stride = grid.mv_stride() as usize;
        let conf_stride = grid.conf_stride() as usize;
        let blocks = (grid.blocks_x * grid.blocks_y) as usize;

        let mut vectors = Vec::with_capacity(neighbours.len());
        let mut confidence = Vec::with_capacity(neighbours.len());
        for t in 0..neighbours.len() {
            let v_base = t * mv_stride;
            let c_base = t * conf_stride;
            let mut nb_vecs = Vec::with_capacity(blocks);
            for b in 0..blocks {
                nb_vecs.push([raw_vecs[v_base + b * 2], raw_vecs[v_base + b * 2 + 1]]);
            }
            vectors.push(nb_vecs);
            confidence.push(raw_conf[c_base..c_base + blocks].to_vec());
        }

        Ok(MotionSnapshot {
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            step: grid.step,
            blksize: grid.blksize,
            offsets,
            vectors,
            confidence,
        })
    }
}
