use super::constants::{CENSUS_TAU_MIN, CENSUS_TAU_SCALE};

/// Tunable parameters for the adjacent-pair optical flow solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FlowParams {
    pub census_tau_min: f32,
    pub census_tau_scale: f32,
    pub weight_census: f32,
    pub weight_mrsad: f32,
    pub weight_chroma: f32,
    pub weight_smooth: f32,
    pub weight_smooth_flat: f32,
    pub smooth_cap: f32,
    pub ic_iters: u32,
    pub ic_min_active_trits: u32,
    pub ic_beta: f32,
    pub fb_tau0: f32,
    pub fb_alpha: f32,
    pub cut_valid_ratio: f32,
    pub cut_edge_ratio: f32,
}

impl Default for FlowParams {
    fn default() -> Self {
        Self {
            census_tau_min: CENSUS_TAU_MIN,
            census_tau_scale: CENSUS_TAU_SCALE,
            weight_census: 0.65,
            weight_mrsad: 0.35,
            weight_chroma: 0.60,
            weight_smooth: 0.015,
            weight_smooth_flat: 0.08,
            smooth_cap: 4.0,
            ic_iters: 4,
            ic_min_active_trits: 20,
            ic_beta: 0.02,
            fb_tau0: 1.0,
            fb_alpha: 0.05,
            cut_valid_ratio: 0.25,
            cut_edge_ratio: 0.15,
        }
    }
}
