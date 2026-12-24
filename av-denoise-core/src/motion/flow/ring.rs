use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::MotionCtx;

/// Direct 1-step backward flow `B_{t->t-1}` for a single frame.
#[expect(dead_code, reason = "wired into RingView and LumaMotionRing in Task 8")]
pub(crate) struct BackwardFlow {
    pub flow: GpuBuffer,
    pub confidence: GpuBuffer,
    pub pair_flags: GpuBuffer,
}

impl BackwardFlow {
    /// Allocates device buffers sized to match `grid`'s storage-aligned per-neighbour strides.
    #[expect(dead_code, reason = "used by FrameFront and LumaMotionRing in Task 8")]
    pub(crate) fn allocate(client: &GpuClient, grid: &MotionCtx) -> Result<Self, GpuError> {
        let flow = client.alloc(grid.mv_field_bytes_per_neighbour())?;
        let confidence = client.alloc(grid.confidence_bytes_per_neighbour())?;
        let pair_flags = client.alloc(WORD_BYTES)?;

        Ok(Self {
            flow,
            confidence,
            pair_flags,
        })
    }

    /// Total GPU bytes held by one [BackwardFlow].
    #[expect(dead_code, reason = "used by memory sizing in Task 8")]
    pub(crate) fn memory_bytes(grid: &MotionCtx) -> u64 {
        grid.mv_field_bytes_per_neighbour() + grid.confidence_bytes_per_neighbour() + WORD_BYTES
    }
}

/// Byte strides and dimensions for a [FlowRing] holding `depth` adjacent-pair slots.
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(dead_code, reason = "fields used across Stages 1 to 6")]
pub(crate) struct FlowRingLayout {
    pub depth: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
    pub flow_stride_bytes: u64,
    pub conf_stride_bytes: u64,
    pub flags_stride_bytes: u64,
}

#[expect(dead_code, reason = "methods used across Stages 1 to 6")]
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

    pub(crate) fn flow_offset(&self, slot: u32) -> u64 {
        assert!(
            slot < self.depth,
            "flow slot {slot} outside ring depth {}",
            self.depth
        );
        u64::from(slot) * self.flow_stride_bytes
    }

    pub(crate) fn conf_offset(&self, slot: u32) -> u64 {
        assert!(
            slot < self.depth,
            "conf slot {slot} outside ring depth {}",
            self.depth
        );
        u64::from(slot) * self.conf_stride_bytes
    }

    pub(crate) fn flags_offset(&self, slot: u32) -> u64 {
        assert!(
            slot < self.depth,
            "flags slot {slot} outside ring depth {}",
            self.depth
        );
        u64::from(slot) * self.flags_stride_bytes
    }
}

/// Compact ring of adjacent-pair bidirectional flows, confidences, and pair flags.
#[expect(dead_code, reason = "fields used across Stages 1 to 6")]
pub(crate) struct FlowRing {
    pub layout: FlowRingLayout,
    pub flow_fwd: GpuBuffer,
    pub flow_bwd: GpuBuffer,
    pub conf_fwd: GpuBuffer,
    pub conf_bwd: GpuBuffer,
    pub flags: GpuBuffer,
}

#[expect(dead_code, reason = "methods used across Stages 1 to 6")]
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
#[expect(dead_code, reason = "used by Stage 6 composition and LumaMotionRing")]
pub(crate) struct FlowRingBuffers<'a> {
    pub layout: &'a FlowRingLayout,
    pub flow_fwd: &'a GpuBuffer,
    pub flow_bwd: &'a GpuBuffer,
    pub conf_fwd: &'a GpuBuffer,
    pub conf_bwd: &'a GpuBuffer,
    pub flags: &'a GpuBuffer,
}
