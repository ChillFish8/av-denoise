use bytemuck::{Pod, Zeroable};

use super::ring::FlowRingBuffers;
use crate::engine::align::StorageAlign;
use crate::gpu::shader_index::FLOW_COMPOSE_LAGS;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, MAX_WRITE_SMALL_BYTES, WORD_BYTES};
#[cfg(any(test, feature = "bench-api"))]
use crate::motion::pass::PassRingBuffers;
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::ring::RingLayout;

/// Maximum adjacent-pair hops in one composed lag.
pub(crate) const MAX_COMPOSE_STEPS: usize = 16;

/// `u32` words per lag descriptor in `ComposeScratch::lag_table`.
pub(crate) const COMPOSE_ENTRY_WORDS: usize = 6 + MAX_COMPOSE_STEPS * 2;

/// Controls what `flow_compose_lags` writes to `out_offsets`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum OffsetMode {
    None = 0,
    /// Writes fractional sub-pixel remainder `mv - round(mv)`.
    Fractional = 1,
    /// Writes full `f32` total motion vector `mv`.
    Total = 2,
}

/// One lag's descriptor uploaded to `flow_compose_lags`.
#[derive(Debug, Clone)]
pub(crate) struct ComposeLagEntry {
    pub lag_signed: i32,
    pub steps: u32,
    pub out_vec_base: u32,
    pub out_conf_base: u32,
    pub out_stats_base: u32,
    pub present: bool,
    pub step_slots: [u32; MAX_COMPOSE_STEPS],
    pub rev_slots: [u32; MAX_COMPOSE_STEPS],
}

impl ComposeLagEntry {
    /// Builds a present lag entry chaining `step_slots` in forward/backward order.
    pub(crate) fn present(
        lag_signed: i32,
        slots: &[u32],
        out_vec_base: u32,
        out_conf_base: u32,
        out_stats_base: u32,
    ) -> Self {
        assert!(
            !slots.is_empty() && slots.len() <= MAX_COMPOSE_STEPS,
            "compose step count {} out of 1..={MAX_COMPOSE_STEPS}",
            slots.len()
        );
        let mut step_slots = [0_u32; MAX_COMPOSE_STEPS];
        let mut rev_slots = [0_u32; MAX_COMPOSE_STEPS];
        let len = slots.len();
        for (idx, &slot) in slots.iter().enumerate() {
            step_slots[idx] = slot;
            rev_slots[len - 1 - idx] = slot;
        }

        Self {
            lag_signed,
            steps: len as u32,
            out_vec_base,
            out_conf_base,
            out_stats_base,
            present: true,
            step_slots,
            rev_slots,
        }
    }

    /// Builds a missing/cut lag entry that emits `(0, 0)`, `conf = -1.0`, and `cut = 1`.
    pub(crate) fn missing(
        lag_signed: i32,
        out_vec_base: u32,
        out_conf_base: u32,
        out_stats_base: u32,
    ) -> Self {
        Self {
            lag_signed,
            steps: 0,
            out_vec_base,
            out_conf_base,
            out_stats_base,
            present: false,
            step_slots: [0_u32; MAX_COMPOSE_STEPS],
            rev_slots: [0_u32; MAX_COMPOSE_STEPS],
        }
    }

    fn write_words(&self, dst: &mut Vec<u32>) {
        dst.push(self.lag_signed as u32);
        dst.push(self.steps);
        dst.push(self.out_vec_base);
        dst.push(self.out_conf_base);
        dst.push(self.out_stats_base);
        dst.push(u32::from(self.present));
        dst.extend_from_slice(&self.step_slots);
        dst.extend_from_slice(&self.rev_slots);
    }
}

/// Reusable lag-table buffer for Stage 6 multi-lag composition.
pub(crate) struct ComposeScratch {
    pub lag_table: GpuBuffer,
    max_lags: usize,
}

impl ComposeScratch {
    pub(crate) fn new(client: &GpuClient, max_lags: usize) -> Result<Self, GpuError> {
        let cap = max_lags.max(1);
        let bytes = (cap * COMPOSE_ENTRY_WORDS) as u64 * WORD_BYTES;
        assert!(
            bytes <= MAX_WRITE_SMALL_BYTES as u64,
            "compose lag table ({bytes} bytes) exceeds MAX_WRITE_SMALL_BYTES ({MAX_WRITE_SMALL_BYTES})"
        );
        let lag_table = client.alloc(bytes)?;

        Ok(Self {
            lag_table,
            max_lags: cap,
        })
    }

    pub(crate) fn memory_bytes(max_lags: usize) -> u64 {
        (max_lags.max(1) * COMPOSE_ENTRY_WORDS) as u64 * WORD_BYTES
    }
}

/// Depth-1, span-4 composed lag scratch consumed by `scene_cell_readings` (`±1, ±2`).
pub(crate) struct ComposedSceneLags {
    pub layout: RingLayout,
    pub vectors: GpuBuffer,
    pub offsets: GpuBuffer,
    pub confidence: GpuBuffer,
    pub stats: GpuBuffer,
}

impl ComposedSceneLags {
    pub(crate) fn new(client: &GpuClient, grid: &PassGrid, align: StorageAlign) -> Result<Self, GpuError> {
        Self::with_reach(client, grid, 2, align)
    }

    pub(crate) fn with_reach(
        client: &GpuClient,
        grid: &PassGrid,
        reach: u32,
        align: StorageAlign,
    ) -> Result<Self, GpuError> {
        let layout = RingLayout::new(grid, reach, 1, align);
        let vectors = client.alloc(layout.vector_bytes())?;
        let offsets = client.alloc(layout.vector_bytes())?;
        let confidence = client.alloc(layout.confidence_bytes())?;
        let stats = client.alloc(layout.stats_bytes())?;

        Ok(Self {
            layout,
            vectors,
            offsets,
            confidence,
            stats,
        })
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub(crate) fn as_pass_ring(&self) -> PassRingBuffers<'_> {
        PassRingBuffers {
            vectors: &self.vectors,
            offsets: &self.offsets,
            confidence: &self.confidence,
            stats: &self.stats,
            layout: &self.layout,
        }
    }

    pub(crate) fn memory_bytes(grid: &PassGrid, align: StorageAlign) -> u64 {
        let layout = RingLayout::new(grid, 2, 1, align);
        2 * layout.vector_bytes() + layout.confidence_bytes() + layout.stats_bytes()
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct ComposePush {
    l1_width: u32,
    l1_height: u32,
    flow_stride_words: u32,
    conf_stride_words: u32,
    flags_stride_words: u32,
    write_offsets: u32,
    write_stats: u32,
}

const _: () = assert!(size_of::<ComposePush>() == FLOW_COMPOSE_LAGS.push_bytes as usize);
const _: () = assert!(FLOW_COMPOSE_LAGS.workgroup[0] == 64);

/// Composes one or more lags from `ring` into consumer buffers in a single GPU dispatch.
#[expect(
    clippy::too_many_arguments,
    reason = "binds FlowRing inputs and consumer output buffers"
)]
pub(crate) fn compose_lags(
    client: &GpuClient,
    ring: FlowRingBuffers<'_>,
    entries: &[ComposeLagEntry],
    scratch: &ComposeScratch,
    out_vectors: &GpuBuffer,
    out_offsets: Option<&GpuBuffer>,
    out_confidence: &GpuBuffer,
    out_stats: Option<&GpuBuffer>,
    offset_mode: OffsetMode,
) -> Result<(), GpuError> {
    if entries.is_empty() {
        return Ok(());
    }
    assert!(
        entries.len() <= scratch.max_lags,
        "compose lag count {} exceeds scratch capacity {}",
        entries.len(),
        scratch.max_lags
    );

    let mut table_words = Vec::with_capacity(entries.len() * COMPOSE_ENTRY_WORDS);
    for entry in entries {
        entry.write_words(&mut table_words);
    }
    client.write_small(&scratch.lag_table, &table_words)?;

    let dummy = client.dummy_buffer();
    let offsets_buf = out_offsets.unwrap_or(dummy);
    let stats_buf = out_stats.unwrap_or(dummy);
    let write_offsets = if out_offsets.is_some() {
        offset_mode as u32
    } else {
        OffsetMode::None as u32
    };
    let write_stats = u32::from(out_stats.is_some());

    let push = ComposePush {
        l1_width: ring.layout.blocks_x,
        l1_height: ring.layout.blocks_y,
        flow_stride_words: ring.layout.flow_stride_words(),
        conf_stride_words: ring.layout.conf_stride_words(),
        flags_stride_words: ring.layout.flags_stride_words(),
        write_offsets,
        write_stats,
    };
    let bindings = [
        ring.flow_fwd.whole(),
        ring.flow_bwd.whole(),
        ring.conf_fwd.whole(),
        ring.conf_bwd.whole(),
        ring.flags.whole(),
        scratch.lag_table.whole(),
        out_vectors.whole(),
        offsets_buf.whole(),
        out_confidence.whole(),
        stats_buf.whole(),
    ];

    let total_blocks = ring.layout.blocks_x * ring.layout.blocks_y;
    let groups = [
        total_blocks.div_ceil(FLOW_COMPOSE_LAGS.workgroup[0]),
        entries.len() as u32,
        1,
    ];

    client.dispatch(&Launch {
        kernel: &FLOW_COMPOSE_LAGS,
        spec: &[],
        push: bytemuck::bytes_of(&push),
        bindings: &bindings,
        groups,
    })
}
