use std::f64::consts::PI;

use super::consts::AR_COEFFS;
use super::guard::{check_template_guard_with_var_factor, precompute_clump_var_factor};
use super::repeat::{
    HALF_COLS,
    HALF_ROWS,
    SeedScore,
    SeedScorer,
    assemble_seed_score,
    block_offsets,
    invalid_seed_score,
};
use super::template::{TemplatePlane, luma_template};
use crate::gpu::shader_index::{
    GRAIN_SEED_FFT_COL_PSD,
    GRAIN_SEED_FFT_ROW,
    GRAIN_SEED_IFFT_ROW,
    GRAIN_SEED_SCORE_REDUCE,
};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};

/// Maximum seeds uploaded and scored in a single GPU round-trip (matches `FGSE_SEEDS.len()`).
const MAX_UPLOAD_SEEDS: usize = 135;
/// Seeds processed per in-flight FFT scratch chunk (~92 MiB total VRAM footprint).
const CHUNK_SEEDS: usize = 32;
/// Side length of the tiled 2D grain field.
const FIELD_SIZE: usize = 512;
/// Number of `(cos, sin)` twiddle pairs for a 512-point radix-2 FFT (`FIELD_SIZE / 2`).
const TWIDDLE_PAIRS: usize = FIELD_SIZE / 2;
/// Elements in one 73x82 AV1 luma template.
const TEMPLATE_LEN: usize = 73 * 82;
/// 32x32 blocks per seed in a 512x512 field (`16 * 16`).
const BLOCKS_PER_SEED: usize = 16 * 16;
/// `f32` words written per seed by `grain_seed_score_reduce`.
const SEED_STATS_STRIDE: usize = 8;
/// Workgroup threads per FFT and reduction shader dispatch.
const FFT_THREADS: u32 = 256;
/// Upper bound on CPU threads preparing templates and guards per batch.
const MAX_PREP_WORKERS: usize = 8;

const _: () = assert!(
    GRAIN_SEED_FFT_ROW.workgroup[0] == FFT_THREADS
        && GRAIN_SEED_FFT_ROW.binding_slots() == 4
        && GRAIN_SEED_FFT_ROW.push_bytes == 8,
    "grain_seed_fft_row layout mismatch"
);
const _: () = assert!(
    GRAIN_SEED_FFT_COL_PSD.workgroup[0] == FFT_THREADS
        && GRAIN_SEED_FFT_COL_PSD.binding_slots() == 3
        && GRAIN_SEED_FFT_COL_PSD.push_bytes == 8,
    "grain_seed_fft_col_psd layout mismatch"
);
const _: () = assert!(
    GRAIN_SEED_IFFT_ROW.workgroup[0] == FFT_THREADS
        && GRAIN_SEED_IFFT_ROW.binding_slots() == 3
        && GRAIN_SEED_IFFT_ROW.push_bytes == 8,
    "grain_seed_ifft_row layout mismatch"
);
const _: () = assert!(
    GRAIN_SEED_SCORE_REDUCE.workgroup[0] == FFT_THREADS
        && GRAIN_SEED_SCORE_REDUCE.binding_slots() == 2
        && GRAIN_SEED_SCORE_REDUCE.push_bytes == 8,
    "grain_seed_score_reduce layout mismatch"
);
const _: () = assert!(
    HALF_ROWS * HALF_COLS <= FIELD_SIZE * FIELD_SIZE * 2,
    "autocov_half must fit inside aliased freq_a buffer"
);

#[derive(Debug, Clone, Copy, Default)]
struct TemplateGuardSummary {
    passed: bool,
    clump_excess: f64,
    marginal_banding: f64,
}

/// GPU-accelerated batched 512x512 2D FFT seed scorer with on-GPU half-plane reduction.
pub struct GpuSeedScorer {
    client: GpuClient,
    twiddles: GpuBuffer,
    templates: GpuBuffer,
    block_offsets: GpuBuffer,
    freq_a: GpuBuffer,
    freq_b: GpuBuffer,
    seed_stats: GpuBuffer,
    host_templates: Vec<i32>,
    host_offsets: Vec<u32>,
    guards: Vec<TemplateGuardSummary>,
}

fn build_fft_512_twiddles() -> [f32; TWIDDLE_PAIRS * 2] {
    let mut table = [0.0_f32; TWIDDLE_PAIRS * 2];
    for (idx, pair) in table.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let angle = PI * idx as f64 / TWIDDLE_PAIRS as f64;
        pair[0] = angle.cos() as f32;
        pair[1] = angle.sin() as f32;
    }

    table
}

#[expect(
    clippy::too_many_arguments,
    reason = "writes disjoint per-worker slices of pre-allocated host scratch buffers"
)]
fn prepare_seed_chunk(
    seeds: &[u16],
    coeffs: &[i32; AR_COEFFS],
    var_factor: f64,
    ar_shift: u32,
    grain_scale_shift: u32,
    templates_out: &mut [i32],
    offsets_out: &mut [u32],
    guards_out: &mut [TemplateGuardSummary],
) {
    for (idx, &seed) in seeds.iter().enumerate() {
        let template = luma_template(coeffs, ar_shift, grain_scale_shift, seed);
        let guard = check_template_guard_with_var_factor(
            &template,
            TemplatePlane::Luma,
            var_factor,
            grain_scale_shift,
        );
        guards_out[idx] = TemplateGuardSummary {
            passed: guard.passed,
            clump_excess: guard.clump_excess,
            marginal_banding: guard.marginal_banding,
        };

        let tmpl_dst = &mut templates_out[idx * TEMPLATE_LEN..(idx + 1) * TEMPLATE_LEN];
        tmpl_dst.copy_from_slice(&template);

        let off_dst = &mut offsets_out[idx * BLOCKS_PER_SEED..(idx + 1) * BLOCKS_PER_SEED];
        for row in 0..16u32 {
            let offsets = block_offsets(seed, row, 16);
            let row_base = row as usize * 16;
            for (col, (ox, oy)) in offsets.into_iter().enumerate() {
                off_dst[row_base + col] = (ox as u32) | ((oy as u32) << 16);
            }
        }
    }
}

impl GpuSeedScorer {
    /// Allocates reusable scratch buffers on `client` for single-round-trip scoring up to 135 seeds.
    pub fn new(client: GpuClient) -> Result<Self, GpuError> {
        let twiddle_data = build_fft_512_twiddles();
        let twiddles = client.alloc((TWIDDLE_PAIRS * 2) as u64 * WORD_BYTES)?;
        client.upload_into(&twiddles, &twiddle_data)?;

        let templates = client.alloc((MAX_UPLOAD_SEEDS * TEMPLATE_LEN) as u64 * WORD_BYTES)?;
        let block_offsets = client.alloc((MAX_UPLOAD_SEEDS * BLOCKS_PER_SEED) as u64 * WORD_BYTES)?;
        let freq_a = client.alloc((CHUNK_SEEDS * FIELD_SIZE * FIELD_SIZE * 2) as u64 * WORD_BYTES)?;
        let freq_b = client.alloc((CHUNK_SEEDS * HALF_ROWS * FIELD_SIZE * 2) as u64 * WORD_BYTES)?;
        let seed_stats = client.alloc((MAX_UPLOAD_SEEDS * SEED_STATS_STRIDE) as u64 * WORD_BYTES)?;

        Ok(Self {
            client,
            twiddles,
            templates,
            block_offsets,
            freq_a,
            freq_b,
            seed_stats,
            host_templates: vec![0; MAX_UPLOAD_SEEDS * TEMPLATE_LEN],
            host_offsets: vec![0; MAX_UPLOAD_SEEDS * BLOCKS_PER_SEED],
            guards: vec![TemplateGuardSummary::default(); MAX_UPLOAD_SEEDS],
        })
    }

    fn prepare_outer_batch(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        var_factor: f64,
        ar_shift: u32,
        grain_scale_shift: u32,
        batch: &[u16],
    ) {
        let count = batch.len();
        let templates_slice = &mut self.host_templates[..count * TEMPLATE_LEN];
        let offsets_slice = &mut self.host_offsets[..count * BLOCKS_PER_SEED];
        let guards_slice = &mut self.guards[..count];

        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_PREP_WORKERS)
            .min(count);
        if workers <= 1 {
            prepare_seed_chunk(
                batch,
                coeffs,
                var_factor,
                ar_shift,
                grain_scale_shift,
                templates_slice,
                offsets_slice,
                guards_slice,
            );
            return;
        }

        let chunk_len = count.div_ceil(workers);
        std::thread::scope(|scope| {
            let seed_chunks = batch.chunks(chunk_len);
            let tmpl_chunks = templates_slice.chunks_mut(chunk_len * TEMPLATE_LEN);
            let off_chunks = offsets_slice.chunks_mut(chunk_len * BLOCKS_PER_SEED);
            let guard_chunks = guards_slice.chunks_mut(chunk_len);

            for (((seeds_part, tmpl_part), off_part), guard_part) in
                seed_chunks.zip(tmpl_chunks).zip(off_chunks).zip(guard_chunks)
            {
                scope.spawn(move || {
                    prepare_seed_chunk(
                        seeds_part,
                        coeffs,
                        var_factor,
                        ar_shift,
                        grain_scale_shift,
                        tmpl_part,
                        off_part,
                        guard_part,
                    );
                });
            }
        });
    }

    fn score_outer_batch(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        var_factor: f64,
        ar_shift: u32,
        grain_scale_shift: u32,
        batch: &[u16],
    ) -> Result<Vec<SeedScore>, GpuError> {
        let count = batch.len();
        debug_assert!(count > 0 && count <= MAX_UPLOAD_SEEDS);

        self.prepare_outer_batch(coeffs, var_factor, ar_shift, grain_scale_shift, batch);

        let tmpl_elems = count * TEMPLATE_LEN;
        let off_elems = count * BLOCKS_PER_SEED;
        self.client
            .upload_into(&self.templates, &self.host_templates[..tmpl_elems])?;
        self.client
            .upload_into(&self.block_offsets, &self.host_offsets[..off_elems])?;

        let tmpl_bytes = tmpl_elems as u64 * WORD_BYTES;
        let off_bytes = off_elems as u64 * WORD_BYTES;
        let twiddle_binding = self.twiddles.whole();
        let stats_binding = self.seed_stats.whole();

        for chunk_start in (0..count).step_by(CHUNK_SEEDS) {
            let chunk_len = (count - chunk_start).min(CHUNK_SEEDS);
            let chunk_len_u32 = chunk_len as u32;
            let push = [chunk_len_u32, chunk_start as u32];
            let push_bytes = bytemuck::cast_slice(&push);

            let freq_a_bytes = (chunk_len * FIELD_SIZE * FIELD_SIZE * 2) as u64 * WORD_BYTES;
            let freq_b_bytes = (chunk_len * HALF_ROWS * FIELD_SIZE * 2) as u64 * WORD_BYTES;
            let half_bytes = (chunk_len * HALF_ROWS * HALF_COLS) as u64 * WORD_BYTES;

            // Pass 1: 512-point forward row FFT -> transposed `freq_a[b, x, y]`.
            let row_bindings = [
                self.templates.range(0, tmpl_bytes),
                self.block_offsets.range(0, off_bytes),
                self.freq_a.range(0, freq_a_bytes),
                twiddle_binding,
            ];
            self.client.dispatch(&Launch {
                kernel: &GRAIN_SEED_FFT_ROW,
                spec: &[],
                push: push_bytes,
                bindings: &row_bindings,
                groups: [FIELD_SIZE as u32, chunk_len_u32, 1],
            })?;

            // Pass 2: 512-point forward column FFT + DC zero + PSD + inverse column FFT -> `freq_b`.
            let col_bindings = [
                self.freq_a.range(0, freq_a_bytes),
                self.freq_b.range(0, freq_b_bytes),
                twiddle_binding,
            ];
            self.client.dispatch(&Launch {
                kernel: &GRAIN_SEED_FFT_COL_PSD,
                spec: &[],
                push: push_bytes,
                bindings: &col_bindings,
                groups: [FIELD_SIZE as u32, chunk_len_u32, 1],
            })?;

            // Pass 3: 512-point inverse row FFT for `y < 200` -> `autocov_half` aliased in `freq_a`.
            let ifft_bindings = [
                self.freq_b.range(0, freq_b_bytes),
                self.freq_a.range(0, half_bytes),
                twiddle_binding,
            ];
            self.client.dispatch(&Launch {
                kernel: &GRAIN_SEED_IFFT_ROW,
                spec: &[],
                push: push_bytes,
                bindings: &ifft_bindings,
                groups: [HALF_ROWS as u32, chunk_len_u32, 1],
            })?;

            // Pass 4: Exact on-GPU half-plane reduction -> compact `seed_stats[seed_offset + b]`.
            let reduce_bindings = [self.freq_a.range(0, half_bytes), stats_binding];
            self.client.dispatch(&Launch {
                kernel: &GRAIN_SEED_SCORE_REDUCE,
                spec: &[],
                push: push_bytes,
                bindings: &reduce_bindings,
                groups: [chunk_len_u32, 1, 1],
            })?;
        }

        let needed_bytes = count * SEED_STATS_STRIDE * WORD_BYTES as usize;
        let guards = &self.guards[..count];
        let scores = self.client.read_with(&self.seed_stats, |raw| {
            let floats: &[f32] = bytemuck::cast_slice(&raw[..needed_bytes]);
            let mut out = Vec::with_capacity(count);
            for (idx, (&seed, guard)) in batch.iter().zip(guards).enumerate() {
                let base = idx * SEED_STATS_STRIDE;
                let zero_lag = f64::from(floats[base]);
                let invalid_flag = floats[base + 5];
                if invalid_flag != 0.0 || !zero_lag.is_finite() || zero_lag <= 0.0 {
                    out.push(invalid_seed_score(
                        seed,
                        guard.clump_excess,
                        guard.marginal_banding,
                    ));
                    continue;
                }

                let max_r = f64::from(floats[base + 1]);
                let p999_r = f64::from(floats[base + 2]);
                let axis_streak = f64::from(floats[base + 3]);
                let block_grid = f64::from(floats[base + 4]);
                let tiling_score = max_r + 2.0 * p999_r;

                out.push(assemble_seed_score(
                    seed,
                    tiling_score,
                    axis_streak,
                    block_grid,
                    guard.passed,
                    guard.clump_excess,
                    guard.marginal_banding,
                ));
            }

            out
        })?;

        Ok(scores)
    }
}

impl SeedScorer for GpuSeedScorer {
    fn score_seeds(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        ar_shift: u32,
        grain_scale_shift: u32,
        seeds: &[u16],
    ) -> Result<Vec<SeedScore>, anyhow::Error> {
        if seeds.is_empty() {
            return Ok(Vec::new());
        }

        let scale = (1u32 << ar_shift) as f64;
        let coeffs_f64 = coeffs.map(|coeff| coeff as f64 / scale);
        let var_factor = precompute_clump_var_factor(&coeffs_f64);
        let mut results = Vec::with_capacity(seeds.len());
        for batch in seeds.chunks(MAX_UPLOAD_SEEDS) {
            let batch_scores =
                self.score_outer_batch(coeffs, var_factor, ar_shift, grain_scale_shift, batch)?;
            results.extend(batch_scores);
        }

        Ok(results)
    }
}
