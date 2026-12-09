pub(crate) mod grain_autocov;
pub(crate) mod history;
pub(crate) mod select;
pub(crate) mod spatial;
pub(crate) mod spectrum;
pub(crate) mod temporal;
pub(crate) mod temporal_ring;

/// The size of one frame of an interleaved ring.
#[derive(Debug, Clone, Copy)]
pub struct FrameGeometry {
    pub width: u32,
    pub height: u32,
}
