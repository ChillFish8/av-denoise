use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;

/// Byte strides and dimensions for a [FlowRing] holding `depth` adjacent-pair slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FlowRingLayout {
    pub depth: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub flow_stride_bytes: u64,
    pub conf_stride_bytes: u64,
    pub flags_stride_bytes: u64,
}

impl FlowRingLayout {
    /// Computes storage-aligned per-pair strides matching `grid`'s per-neighbour field sizes.
    pub(crate) fn new(grid: &MotionCtx, depth: u32, align: StorageAlign) -> Self {
        Self {
            depth,
            blocks_x: grid.blocks_x,
            blocks_y: grid.blocks_y,
            flow_stride_bytes: grid.mv_field_bytes_per_neighbour(),
            conf_stride_bytes: grid.confidence_bytes_per_neighbour(),
            flags_stride_bytes: align.pad_bytes(WORD_BYTES),
        }
    }

    pub(crate) fn flow_stride_words(&self) -> u32 {
        (self.flow_stride_bytes / WORD_BYTES) as u32
    }

    pub(crate) fn conf_stride_words(&self) -> u32 {
        (self.conf_stride_bytes / WORD_BYTES) as u32
    }

    pub(crate) fn flags_stride_words(&self) -> u32 {
        (self.flags_stride_bytes / WORD_BYTES) as u32
    }

    pub(crate) fn flow_bytes(&self) -> u64 {
        u64::from(self.depth) * self.flow_stride_bytes
    }

    pub(crate) fn conf_bytes(&self) -> u64 {
        u64::from(self.depth) * self.conf_stride_bytes
    }

    pub(crate) fn flags_bytes(&self) -> u64 {
        u64::from(self.depth) * self.flags_stride_bytes
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        2 * self.flow_bytes() + 2 * self.conf_bytes() + self.flags_bytes()
    }
}

/// Compact ring of adjacent-pair bidirectional flows, confidences, and pair flags.
pub(crate) struct FlowRing {
    pub layout: FlowRingLayout,
    pub flow_fwd: GpuBuffer,
    pub flow_bwd: GpuBuffer,
    pub conf_fwd: GpuBuffer,
    pub conf_bwd: GpuBuffer,
    pub flags: GpuBuffer,
}

impl FlowRing {
    pub(crate) fn new(client: &GpuClient, layout: FlowRingLayout) -> Result<Self, GpuError> {
        let flow_fwd = client.alloc(layout.flow_bytes())?;
        let flow_bwd = client.alloc(layout.flow_bytes())?;
        let conf_fwd = client.alloc(layout.conf_bytes())?;
        let conf_bwd = client.alloc(layout.conf_bytes())?;
        let flags = client.alloc(layout.flags_bytes())?;

        Ok(Self {
            layout,
            flow_fwd,
            flow_bwd,
            conf_fwd,
            conf_bwd,
            flags,
        })
    }

    pub(crate) fn buffers(&self) -> FlowRingBuffers<'_> {
        FlowRingBuffers {
            layout: &self.layout,
            flow_fwd: &self.flow_fwd,
            flow_bwd: &self.flow_bwd,
            conf_fwd: &self.conf_fwd,
            conf_bwd: &self.conf_bwd,
            flags: &self.flags,
        }
    }
}

/// Borrowed view over a [FlowRing]'s GPU buffers for composition and chroma sharing.
#[derive(Clone, Copy)]
pub(crate) struct FlowRingBuffers<'a> {
    pub layout: &'a FlowRingLayout,
    pub flow_fwd: &'a GpuBuffer,
    pub flow_bwd: &'a GpuBuffer,
    pub conf_fwd: &'a GpuBuffer,
    pub conf_bwd: &'a GpuBuffer,
    pub flags: &'a GpuBuffer,
}
