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
