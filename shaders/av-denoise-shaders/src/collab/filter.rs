use super::aggregate::{AccumLayout, ScatterTarget, scatter_patch};
use super::cell_map::{cell_map_value, mapped_luma_scale};
use super::colour::{PatchColour, threshold_gains};
use super::grid::{grid_fwd, grid_inv};
use super::group::unpack_t;
use super::plane_ops::plane_ssd_reduce8;
use super::pooled::pooled_threshold;
use super::transforms::{haar_reg_fwd_level, haar_reg_inv_level, safe_reciprocal};
use super::{PATCH_AREA, PATCH_SIZE, RECIPROCAL_FLOOR};
use crate::helpers::{clamp_fast, ffma, fmax, fpow, fsqrt, read_unchecked, unroll, write_unchecked};
use crate::noise::colour_fit::ColourTableDivisors;
use crate::noise::window::{DERIVED_FLAT_CUT, DERIVED_SPECTRUM};
use crate::noise::{DERIVED_SIGMA, DERIVED_SIGMA_SCALE, DERIVED_WEIGHT_SCALE};
use crate::shared::dct8::{dct8_reg_fwd, dct8_reg_inv};
use crate::shared::transpose::transpose8;

/// The patch-to-flat-cut AC ratio at and below which a luma band takes its full factor.
pub const LOCAL_RAISE_LO: f32 = 1.0;

/// The patch-to-flat-cut AC ratio at and above which a luma band keeps a factor of 1.
pub const LOCAL_RAISE_HI: f32 = 3.0;

/// Storage buffers read and written by [filter_group].
pub struct FilterBuffers<'a> {
    /// The frame ring, in ring-slot order, `CHANNELS` words per pixel.
    pub ring: &'a [f32],
    /// The ring slot of each packed neighbour index.
    pub neighbour_slots: &'a [u32],
    /// The derived noise buffer.
    pub noise: &'a [f32],
    /// One log gain table per chroma channel, read only for chroma.
    pub colour_gains: &'a [f32],
    /// The centre frame's block means, read only for chroma.
    pub colour_means: &'a [f32],
    /// The luma noise level of each 8x8 cell, read only for luma.
    pub noise_map: &'a [f32],
    /// Eight DCT noise profile values.
    pub dct_profile: &'a [f32],
    /// Eight aggregation window taps.
    pub kaiser: &'a [f32],
    /// Every region's fixed-point weighted values, `CHANNELS` words per pixel.
    pub accum: &'a mut [i32],
    /// Every region's patch-weight map, one word per pixel.
    pub wsum: &'a mut [i32],
    /// One inverse-variance group weight per reference patch.
    pub group_weight: &'a mut [f32],
}

/// Per-group metadata passed to [filter_group].
#[derive(Copy, Clone)]
pub struct FilterGroupInfo {
    /// The member count clamped to `1..=8`.
    pub k_use: u32,
    /// Whether the group is a volume grid.
    pub use_grid: bool,
    /// Lane `sub`'s sum of channel 0 down the reference column.
    pub column_first: f32,
    /// Lane `sub`'s sum of channel 1 down the reference column.
    pub column_second: f32,
    /// Colour lookup coordinates for the reference patch.
    pub colour: PatchColour,
    /// Reference patch left column in pixels.
    pub ref_x: u32,
    /// Reference patch top row in pixels.
    pub ref_y: u32,
    /// Reference patch index in row-major order.
    pub ref_idx: u32,
    /// Whether this group owns a real reference and may write outputs.
    pub live: bool,
    /// Lane index within the 8-lane group.
    pub sub: u32,
    /// Group index within the workgroup.
    pub group: u32,
}

/// Frame geometry and runtime parameters for [filter_group].
#[derive(Copy, Clone)]
pub struct FilterConfig {
    /// Ring slot the pass is centred on.
    pub centre_slot: u32,
    /// Hard threshold in standard deviations.
    pub lambda_ht: f32,
    /// Fixed-point scale of `accum`.
    pub accum_scale: f32,
    /// Pooled threshold scale relative to `lambda_ht`.
    pub pool_ratio: f32,
    /// Frames per volume in a grid group, 2 or 4.
    pub grid_frames: u32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Non-zero when pooled thresholding runs.
    pub pooled: u32,
    /// Inexact divisors for the chroma colour table lookup.
    pub colour_divisors: ColourTableDivisors,
}

/// Column `sub` of the patch at `(x, y)` in frame `slot`, every channel, row by row.
#[inline(always)]
pub fn load_reference_column<const CHANNELS: u32>(
    ring: &[f32],
    x: u32,
    y: u32,
    slot: u32,
    sub: u32,
    width: u32,
    height: u32,
) -> [f32; 16] {
    let mut column = [0.0_f32; 16];

    unroll!(R in 0..8 => {
        let pixel_index = (slot * height + y + R) * width + x + sub;
        let base = pixel_index * CHANNELS;
        unroll!(C in 0..2 => {
            if C < CHANNELS {
                let sample = read_unchecked(ring, base + C);
                column[(R * CHANNELS + C) as usize] = sample;
            }
        });
    });

    column
}

/// The sum of channel `CHANNEL` down a column loaded by [load_reference_column], 0 when absent.
#[inline(always)]
pub fn column_sum_of<const CHANNEL: u32, const CHANNELS: u32>(column: &[f32; 16]) -> f32 {
    let mut column_sum = 0.0_f32;

    if CHANNEL < CHANNELS {
        unroll!(R in 0..8 => {
            column_sum += column[(R * CHANNELS + CHANNEL) as usize];
        });
    }

    column_sum
}

/// The AC energy of the reference patch at `(ref_x, ref_y)` on the centre frame.
///
/// Lane `sub` reads column `sub` and every lane gets the group's total.
#[inline(always)]
pub fn reference_patch_ac(
    ring: &[f32],
    ref_x: u32,
    ref_y: u32,
    centre_slot: u32,
    sub: u32,
    width: u32,
    height: u32,
) -> f32 {
    let mut column = [0.0_f32; 8];
    let mut column_sum = 0.0_f32;

    unroll!(R in 0..8 => {
        let line_index = (centre_slot * height + ref_y + R) * width + ref_x + sub;
        let value = read_unchecked(ring, line_index);
        column[R as usize] = value;
        column_sum += value;
    });

    let patch_sum = plane_ssd_reduce8(column_sum);
    let patch_mean = patch_sum / (PATCH_AREA as f32);

    let mut column_energy = 0.0_f32;
    unroll!(R in 0..8 => {
        let centred = column[R as usize] - patch_mean;
        column_energy = ffma(centred, centred, column_energy);
    });

    plane_ssd_reduce8(column_energy)
}

/// The power a patch raises each luma band factor to.
///
/// It is 1 at or below [LOCAL_RAISE_LO] times the frame's flat cut and falls linearly to 0 at
/// [LOCAL_RAISE_HI] times it. A frame with no flat cut gives 0.
#[inline(always)]
pub fn local_raise_weight(patch_ac: f32, flat_cut: f32) -> f32 {
    let safe_cut = fmax(flat_cut, 1.0e-20_f32);
    let ratio = patch_ac / safe_cut;
    let span = LOCAL_RAISE_HI - LOCAL_RAISE_LO;
    let blend = (LOCAL_RAISE_HI - ratio) / span;
    let weight = clamp_fast(blend, 0.0_f32, 1.0_f32);

    if flat_cut > 0.0_f32 { weight } else { 0.0_f32 }
}

/// The ring slot of the frame a packed member position lies in.
#[inline(always)]
pub fn member_frame_slot(position: u32, neighbour_slots: &[u32], centre_slot: u32) -> u32 {
    let neighbour_field = unpack_t(position);
    let mut slot = centre_slot;
    if neighbour_field > 0 {
        let index = neighbour_field - 1;
        slot = read_unchecked(neighbour_slots, index);
    }

    slot
}

/// The forward stack Haar for a single-frame group of `k_use` members.
#[inline(always)]
pub fn stack_haar_fwd(stack: &mut [f32; 64], k_use: u32) {
    if k_use >= 8 {
        haar_reg_fwd_level::<8>(stack);
    }

    if k_use >= 4 {
        haar_reg_fwd_level::<4>(stack);
    }

    if k_use >= 2 {
        haar_reg_fwd_level::<2>(stack);
    }
}

/// The inverse of [stack_haar_fwd].
#[inline(always)]
pub fn stack_haar_inv(stack: &mut [f32; 64], k_use: u32) {
    if k_use >= 2 {
        haar_reg_inv_level::<2>(stack);
    }

    if k_use >= 4 {
        haar_reg_inv_level::<4>(stack);
    }

    if k_use >= 8 {
        haar_reg_inv_level::<8>(stack);
    }
}

/// Filters the group in `member_pos` and scatters every member back into its own frame.
///
/// The channel loop stays runtime so only one copy of the 32-barrier filter body is emitted.
/// `info.live` gates every write.
#[inline(always)]
pub fn filter_group<const CHANNELS: u32, const TRANSPOSE: usize>(
    buffers: &mut FilterBuffers<'_>,
    transpose_buf: &mut [f32; TRANSPOSE],
    member_pos: &[u32; 8],
    info: FilterGroupInfo,
    config: FilterConfig,
) {
    let prof_sub = read_unchecked(buffers.dct_profile, info.sub);
    let weight_scale = read_unchecked(buffers.noise, DERIVED_WEIGHT_SCALE);

    let mut first_lambda = config.lambda_ht;
    let mut second_lambda = config.lambda_ht;
    let mut raise_weight = 0.0_f32;

    if CHANNELS == 1 {
        let map_value = cell_map_value(
            buffers.noise_map,
            info.ref_x,
            info.ref_y,
            config.width,
            config.height,
        );
        let derived_sigma = read_unchecked(buffers.noise, DERIVED_SIGMA);
        let sigma_scale = read_unchecked(buffers.noise, DERIVED_SIGMA_SCALE);
        let luma_scale = mapped_luma_scale(map_value, derived_sigma, sigma_scale);
        first_lambda = config.lambda_ht * luma_scale;

        let patch_ac = reference_patch_ac(
            buffers.ring,
            info.ref_x,
            info.ref_y,
            config.centre_slot,
            info.sub,
            config.width,
            config.height,
        );
        let flat_cut = read_unchecked(buffers.noise, DERIVED_FLAT_CUT);
        raise_weight = local_raise_weight(patch_ac, flat_cut);
    }

    if CHANNELS > 1 {
        let patch_first_sum = plane_ssd_reduce8(info.column_first);
        let patch_second_sum = plane_ssd_reduce8(info.column_second);
        let patch_first = patch_first_sum / (PATCH_AREA as f32);
        let patch_second = patch_second_sum / (PATCH_AREA as f32);
        let (first_gain, second_gain) = threshold_gains(
            buffers.colour_gains,
            buffers.colour_means,
            info.colour,
            patch_first,
            patch_second,
            config.colour_divisors,
        );
        first_lambda = config.lambda_ht * first_gain;
        second_lambda = config.lambda_ht * second_gain;
    }

    let frame_pixels = config.width * config.height;
    let layout = AccumLayout {
        width: config.width,
        channels: CHANNELS,
        frame_pixels,
        accum_scale: config.accum_scale,
    };

    let mut scaled_weight = 0.0_f32;
    let mut channel = 0_u32;

    loop {
        let sigma_index = DERIVED_SIGMA + channel;
        let sigma_c = read_unchecked(buffers.noise, sigma_index);
        let base_sig2 = sigma_c * sigma_c;

        let mut stack = [0.0_f32; 64];
        let mut member_variance = [0.0_f32; 8];

        unroll!(M in 0..8 => {
            let position = member_pos[M as usize];
            let member_x = position & 0x1FFF;
            let member_y = (position >> 13) & 0x1FFF;
            let src_slot = member_frame_slot(position, buffers.neighbour_slots, config.centre_slot);
            member_variance[M as usize] = base_sig2;

            unroll!(R in 0..8 => {
                let line_index = (src_slot * config.height + member_y + R) * config.width + member_x + info.sub;
                let value_index = line_index * CHANNELS + channel;
                let sample = read_unchecked(buffers.ring, value_index);
                stack[(M * PATCH_SIZE + R) as usize] = sample;
            });
        });

        unroll!(M in 0..8 => {
            let mut line = [0.0_f32; 8];
            unroll!(I in 0..8 => {
                line[I as usize] = stack[(M * PATCH_SIZE + I) as usize];
            });

            dct8_reg_fwd(&mut line);
            transpose8(transpose_buf, &mut line, info.sub, info.group);
            dct8_reg_fwd(&mut line);

            unroll!(I in 0..8 => {
                stack[(M * PATCH_SIZE + I) as usize] = line[I as usize];
            });
        });

        if info.use_grid {
            if config.grid_frames == 2 {
                grid_fwd::<2>(&mut stack);
            } else {
                grid_fwd::<4>(&mut stack);
            }
        } else {
            stack_haar_fwd(&mut stack, info.k_use);
        }

        let first_channel = channel == 0;
        let channel_lambda = if first_channel {
            first_lambda
        } else {
            second_lambda
        };

        let retained_v = if config.pooled != 0 {
            let threshold = channel_lambda * config.pool_ratio;
            if CHANNELS == 1 {
                let mut band = [0.0_f32; 8];
                unroll!(I in 0..8 => {
                    let band_index = DERIVED_SPECTRUM + I + info.sub;
                    let factor = read_unchecked(buffers.noise, band_index);
                    band[I as usize] = fpow(factor, raise_weight);
                });

                pooled_threshold::<true>(
                    &mut stack,
                    &member_variance,
                    buffers.dct_profile,
                    &band,
                    prof_sub,
                    info.sub,
                    info.k_use,
                    threshold,
                    channel_lambda,
                )
            } else {
                let unused_band = [0.0_f32; 8];
                pooled_threshold::<false>(
                    &mut stack,
                    &member_variance,
                    buffers.dct_profile,
                    &unused_band,
                    prof_sub,
                    info.sub,
                    info.k_use,
                    threshold,
                    channel_lambda,
                )
            }
        } else {
            plain_threshold::<CHANNELS>(
                &mut stack,
                &member_variance,
                buffers.dct_profile,
                buffers.noise,
                prof_sub,
                info.sub,
                info.k_use,
                channel_lambda,
                raise_weight,
            )
        };

        let sum = plane_ssd_reduce8(retained_v);
        let weight = safe_reciprocal(sum, RECIPROCAL_FLOOR);
        let writes_group_weight = info.live & (info.sub == 0) & first_channel;
        if writes_group_weight {
            write_unchecked(buffers.group_weight, info.ref_idx, weight);
        }

        if first_channel {
            scaled_weight = weight * weight_scale;
        }

        if info.use_grid {
            if config.grid_frames == 2 {
                grid_inv::<2>(&mut stack);
            } else {
                grid_inv::<4>(&mut stack);
            }
        } else {
            stack_haar_inv(&mut stack, info.k_use);
        }

        unroll!(M in 0..8 => {
            let mut line = [0.0_f32; 8];
            unroll!(I in 0..8 => {
                line[I as usize] = stack[(M * PATCH_SIZE + I) as usize];
            });

            dct8_reg_inv(&mut line);
            transpose8(transpose_buf, &mut line, info.sub, info.group);
            dct8_reg_inv(&mut line);

            unroll!(I in 0..8 => {
                stack[(M * PATCH_SIZE + I) as usize] = line[I as usize];
            });
        });

        unroll!(M in 0..8 => {
            let scatters_member = info.live & (M < info.k_use);
            if scatters_member {
                let position = member_pos[M as usize];
                let member_x = position & 0x1FFF;
                let member_y = (position >> 13) & 0x1FFF;
                let dst_slot = member_frame_slot(position, buffers.neighbour_slots, config.centre_slot);
                let target = ScatterTarget {
                    patch_x: member_x,
                    patch_y: member_y,
                    frame_slot: dst_slot,
                };

                unroll!(R in 0..8 => {
                    let value = stack[(M * PATCH_SIZE + R) as usize];
                    let tid = R * PATCH_SIZE + info.sub;
                    let write_weight = first_channel & (R == 0);
                    scatter_patch(
                        buffers.accum,
                        buffers.wsum,
                        buffers.kaiser,
                        value,
                        scaled_weight,
                        target,
                        tid,
                        write_weight,
                        channel,
                        layout,
                    );
                });
            }
        });

        channel += 1;
        if channel >= CHANNELS {
            break;
        }
    }
}

/// Hard-thresholds every coefficient independently against its scaled noise standard deviation.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a per-lane buffer or scalar the filter loop already holds"
)]
fn plain_threshold<const CHANNELS: u32>(
    stack: &mut [f32; 64],
    member_variance: &[f32; 8],
    dct_profile: &[f32],
    noise: &[f32],
    prof_sub: f32,
    sub: u32,
    k_use: u32,
    channel_lambda: f32,
    raise_weight: f32,
) -> f32 {
    let mut retained_v = 0.0_f32;

    unroll!(I in 0..8 => {
        let profile = read_unchecked(dct_profile, I);
        let factor = profile * prof_sub;
        let slot_lambda = if CHANNELS == 1 {
            let band_index = DERIVED_SPECTRUM + I + sub;
            let band_factor = read_unchecked(noise, band_index);
            let local_factor = fpow(band_factor, raise_weight);
            channel_lambda * local_factor
        } else {
            channel_lambda
        };

        unroll!(J in 0..8 => {
            if J < k_use {
                let coeff_variance = member_variance[J as usize] * factor;
                let slot = (J * PATCH_SIZE + I) as usize;
                let coeff = stack[slot];
                let magnitude = coeff.abs();
                let coeff_std = fsqrt(coeff_variance);
                let threshold = slot_lambda * coeff_std;
                let mut keep = magnitude >= threshold;

                if (J == 0) & (I == 0) {
                    keep |= sub == 0;
                }

                if keep {
                    retained_v += coeff_variance;
                } else {
                    stack[slot] = 0.0_f32;
                }
            }
        });
    });

    retained_v
}
