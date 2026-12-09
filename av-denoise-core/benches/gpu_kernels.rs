#[cfg(any(feature = "vulkan", feature = "metal"))]
#[path = "kernels/mod.rs"]
#[expect(dead_code, reason = "only the ported kernel benches run here")]
mod kernels;

#[cfg(any(feature = "vulkan", feature = "metal"))]
#[path = "gpu_kernels/bench.rs"]
mod bench;

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn main() {
    bench::run();
}

#[cfg(not(any(feature = "vulkan", feature = "metal")))]
fn main() {
    println!("this bench needs the vulkan or metal feature");
}
