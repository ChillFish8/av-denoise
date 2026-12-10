#![cfg_attr(target_arch = "spirv", no_std)]
#![cfg_attr(target_arch = "spirv", feature(asm_experimental_arch))]
#![feature(f16)]
#![feature(macro_metavar_expr_concat)]

mod helpers;
mod shared;
mod sized;

pub mod engine;
pub mod motion;
pub mod noise;
pub mod tests;
