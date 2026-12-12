use spirv_std::spirv;

use crate::helpers::{unroll, write_unchecked};
use crate::motion::MODEL_WORDS;

const _: () = assert!(
    MODEL_WORDS == 5,
    "mc_model_identity writes a, b, tx, ty and the valid word"
);

/// Push constants for [mc_model_identity].
#[repr(C)]
#[derive(Copy, Clone)]
pub struct ModelIdentityParams {
    /// The ring slot to write.
    pub slot: u32,
}

/// Writes identity with `valid` at 0 to ring slot `slot` of `models`.
#[spirv(compute(threads(1)))]
pub fn mc_model_identity(
    #[spirv(push_constant)] params: &ModelIdentityParams,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] models: &mut [f32],
) {
    let base = params.slot * MODEL_WORDS;
    write_unchecked(models, base, 1.0);

    unroll!(WORD in 1..5 => {
        write_unchecked(models, base + WORD, 0.0);
    });
}
