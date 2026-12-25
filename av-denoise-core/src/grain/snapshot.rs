use super::consts::CHUNK_FRAMES;

/// CPU-side ring buffer of each frame's sigma reading and 5-knot curves.
pub(super) struct CpuSigmaRing {
    frame_len: usize,
    slots: Vec<f32>,
}

impl CpuSigmaRing {
    pub(super) fn new(ring_frames: u32, frame_len: usize) -> Self {
        let slots = vec![0.0_f32; ring_frames as usize * frame_len];

        Self { frame_len, slots }
    }

    /// Stores `values` into `ring_slot`.
    pub(super) fn keep(&mut self, values: &[f32], ring_slot: u32) {
        debug_assert_eq!(
            values.len(),
            self.frame_len,
            "sigma snapshot length matches plane layout"
        );

        let start = ring_slot as usize * self.frame_len;
        let target = &mut self.slots[start..start + self.frame_len];
        target.copy_from_slice(values);
    }

    /// Allocates an empty CPU chunk with capacity for [CHUNK_FRAMES] frames.
    pub(super) fn open_chunk(&self) -> Vec<f32> {
        Vec::with_capacity(CHUNK_FRAMES as usize * self.frame_len)
    }

    /// Appends `ring_slot`'s sigma values to `chunk`.
    pub(super) fn measure(&self, ring_slot: u32, chunk: &mut Vec<f32>) {
        let start = ring_slot as usize * self.frame_len;
        let values = &self.slots[start..start + self.frame_len];
        chunk.extend_from_slice(values);
    }

    /// Returns the sanitized positive frame sigma for `plane` in `ring_slot`, or `0.0`.
    pub(super) fn plane_sigma(&self, ring_slot: u32, plane: usize) -> f32 {
        let value = self.slots[ring_slot as usize * self.frame_len + plane];
        if value.is_finite() && value > 0.0 {
            value
        } else {
            0.0
        }
    }
}

/// CPU-side ring buffer of each frame's motion calm weight in `0.0..=1.0`.
pub(super) struct CpuCalmRing {
    slots: Vec<f32>,
}

impl CpuCalmRing {
    pub(super) fn new(ring_frames: u32) -> Self {
        Self {
            slots: vec![1.0_f32; ring_frames as usize],
        }
    }

    /// Stores `weight` into `ring_slot`.
    pub(super) fn keep(&mut self, weight: f32, ring_slot: u32) {
        self.slots[ring_slot as usize] = weight;
    }

    /// Allocates an empty CPU chunk with capacity for [CHUNK_FRAMES] frames.
    pub(super) fn open_chunk(&self) -> Vec<f32> {
        Vec::with_capacity(CHUNK_FRAMES as usize)
    }

    /// Appends `ring_slot`'s calm weight to `chunk`.
    pub(super) fn measure(&self, ring_slot: u32, chunk: &mut Vec<f32>) {
        chunk.push(self.slots[ring_slot as usize]);
    }
}
