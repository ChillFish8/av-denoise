pub(crate) mod cells;
pub(crate) mod constants;
pub(crate) mod fit;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod gpu;
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) mod gpu_state;
pub(crate) mod kernels;
mod map;
mod nnls;
mod state;
#[cfg(test)]
mod tests;
pub(crate) mod window;

#[cfg_attr(not(test), expect(unused_imports, reason = "CubeCL legacy removed in Wave 4"))]
pub(crate) use self::state::{SceneReading, SceneShape};
