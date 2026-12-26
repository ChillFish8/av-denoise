mod ar_selection;
mod cases;
mod chroma;
mod coarseness_and_recovery;
mod curve_guard;
mod diff_measure;
#[cfg(feature = "vulkan")]
mod divisors;
mod export;
mod fine_noise;
mod fit;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod gpu_repeat;
mod guard;
mod kernel_checks;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod kernels;
mod mirror;
mod modes;
#[cfg(all(any(feature = "vulkan", feature = "metal"), feature = "avds"))]
mod overhaul_e2e;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod persistence;
mod persistence_checks;
mod refine;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod removed;
mod repeat;
mod report;
mod runs;
mod seeds;
mod segment;
mod snapshot;
#[cfg(any(feature = "vulkan", feature = "metal"))]
mod spatial_measure;
mod synthetic;
mod table;
mod template;
