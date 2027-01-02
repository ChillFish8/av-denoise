use super::consts::AR_COEFFS;
use super::guard::{check_template_guard_with_var_factor, precompute_clump_var_factor};
use super::repeat::{HALF_COLS, HALF_ROWS, SeedScore, SeedScorer, block_offsets, score_half_plane_autocov};
use super::template::{TemplatePlane, luma_template};
use crate::gpu::shader_index::{GRAIN_SEED_FFT_COL_PSD, GRAIN_SEED_FFT_ROW, GRAIN_SEED_IFFT_ROW};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, WORD_BYTES};

/// Maximum seeds scored per GPU dispatch batch (~50 MiB total VRAM footprint).
const BATCH_SEEDS: usize = 16;
/// Side length of the tiled 2D grain field.
const FIELD_SIZE: usize = 512;
/// Elements in one 73x82 AV1 luma template.
const TEMPLATE_LEN: usize = 73 * 82;
/// 32x32 blocks per seed in a 512x512 field (`16 * 16`).
const BLOCKS_PER_SEED: usize = 16 * 16;
/// Workgroup threads per FFT shader dispatch.
const FFT_THREADS: u32 = 256;

const _: () = assert!(
    GRAIN_SEED_FFT_ROW.workgroup[0] == FFT_THREADS
        && GRAIN_SEED_FFT_ROW.binding_slots() == 3
        && GRAIN_SEED_FFT_ROW.push_bytes == 4,
    "grain_seed_fft_row layout mismatch"
);
const _: () = assert!(
    GRAIN_SEED_FFT_COL_PSD.workgroup[0] == FFT_THREADS
        && GRAIN_SEED_FFT_COL_PSD.binding_slots() == 2
        && GRAIN_SEED_FFT_COL_PSD.push_bytes == 4,
    "grain_seed_fft_col_psd layout mismatch"
);
const _: () = assert!(
    GRAIN_SEED_IFFT_ROW.workgroup[0] == FFT_THREADS
        && GRAIN_SEED_IFFT_ROW.binding_slots() == 2
        && GRAIN_SEED_IFFT_ROW.push_bytes == 4,
    "grain_seed_ifft_row layout mismatch"
);

/// GPU-accelerated batched 512x512 2D FFT seed scorer reusing a fixed set of device buffers.
pub struct GpuSeedScorer {
    client: GpuClient,
    templates: GpuBuffer,
    block_offsets: GpuBuffer,
    freq_a: GpuBuffer,
    freq_b: GpuBuffer,
    autocov_half: GpuBuffer,
}

impl GpuSeedScorer {
    /// Allocates reusable scratch buffers on `client` for scoring up to 16 seeds per batch.
    pub fn new(client: GpuClient) -> Result<Self, GpuError> {
        let templates = client.alloc((BATCH_SEEDS * TEMPLATE_LEN) as u64 * WORD_BYTES)?;
        let block_offsets = client.alloc((BATCH_SEEDS * BLOCKS_PER_SEED) as u64 * WORD_BYTES)?;
        let freq_a = client.alloc((BATCH_SEEDS * FIELD_SIZE * FIELD_SIZE * 2) as u64 * WORD_BYTES)?;
        let freq_b = client.alloc((BATCH_SEEDS * HALF_ROWS * FIELD_SIZE * 2) as u64 * WORD_BYTES)?;
        let autocov_half = client.alloc((BATCH_SEEDS * HALF_ROWS * HALF_COLS) as u64 * WORD_BYTES)?;

        Ok(Self {
            client,
            templates,
            block_offsets,
            freq_a,
            freq_b,
            autocov_half,
        })
    }

    fn score_batch(
        &mut self,
        coeffs: &[i32; AR_COEFFS],
        var_factor: f64,
        ar_shift: u32,
        grain_scale_shift: u32,
        batch: &[u16],
    ) -> Result<Vec<SeedScore>, GpuError> {
        let count = batch.len();
        debug_assert!(count > 0 && count <= BATCH_SEEDS);

        let mut host_templates = Vec::with_capacity(count * TEMPLATE_LEN);
        let mut host_offsets = Vec::with_capacity(count * BLOCKS_PER_SEED);
        let mut guards = Vec::with_capacity(count);

        for &seed in batch {
            let template = luma_template(coeffs, ar_shift, grain_scale_shift, seed);
            let guard = check_template_guard_with_var_factor(
                &template,
                TemplatePlane::Luma,
                var_factor,
                grain_scale_shift,
            );
            guards.push((guard.passed, guard.clump_excess, guard.marginal_banding));
            host_templates.extend_from_slice(&template);

            for row in 0..16u32 {
                let offsets = block_offsets(seed, row, 16);
                for (ox, oy) in offsets {
                    host_offsets.push((ox as u32) | ((oy as u32) << 16));
                }
            }
        }

        self.client.upload_into(&self.templates, &host_templates)?;
        self.client.upload_into(&self.block_offsets, &host_offsets)?;

        let count_u32 = count as u32;
        let push = [count_u32];
        let push_bytes = bytemuck::cast_slice(&push);

        let tmpl_bytes = (count * TEMPLATE_LEN) as u64 * WORD_BYTES;
        let off_bytes = (count * BLOCKS_PER_SEED) as u64 * WORD_BYTES;
        let freq_a_bytes = (count * FIELD_SIZE * FIELD_SIZE * 2) as u64 * WORD_BYTES;
        let freq_b_bytes = (count * HALF_ROWS * FIELD_SIZE * 2) as u64 * WORD_BYTES;
        let half_bytes = (count * HALF_ROWS * HALF_COLS) as u64 * WORD_BYTES;

        // Pass 1: 512-point forward row FFT -> transposed `freq_a[b, x, y]`.
        let row_bindings = [
            self.templates.range(0, tmpl_bytes),
            self.block_offsets.range(0, off_bytes),
            self.freq_a.range(0, freq_a_bytes),
        ];
        self.client.dispatch(&Launch {
            kernel: &GRAIN_SEED_FFT_ROW,
            spec: &[],
            push: push_bytes,
            bindings: &row_bindings,
            groups: [FIELD_SIZE as u32, count_u32, 1],
        })?;

        // Pass 2: 512-point forward column FFT + DC zero + PSD + inverse column FFT -> `freq_b[b, y, x]`.
        let col_bindings = [
            self.freq_a.range(0, freq_a_bytes),
            self.freq_b.range(0, freq_b_bytes),
        ];
        self.client.dispatch(&Launch {
            kernel: &GRAIN_SEED_FFT_COL_PSD,
            spec: &[],
            push: push_bytes,
            bindings: &col_bindings,
            groups: [FIELD_SIZE as u32, count_u32, 1],
        })?;

        // Pass 3: 512-point inverse row FFT for `y < 200` -> `autocov_half[b, y, 0..400]`.
        let ifft_bindings = [
            self.freq_b.range(0, freq_b_bytes),
            self.autocov_half.range(0, half_bytes),
        ];
        self.client.dispatch(&Launch {
            kernel: &GRAIN_SEED_IFFT_ROW,
            spec: &[],
            push: push_bytes,
            bindings: &ifft_bindings,
            groups: [HALF_ROWS as u32, count_u32, 1],
        })?;

        let plane_elems = HALF_ROWS * HALF_COLS;
        let needed_bytes = half_bytes as usize;
        let scores = self.client.read_with(&self.autocov_half, |raw| {
            let floats: &[f32] = bytemuck::cast_slice(&raw[..needed_bytes]);
            let mut half_f64 = vec![0.0f64; plane_elems];
            let mut out = Vec::with_capacity(count);
            for (b, (&seed, &(passed, clump_excess, marginal_banding))) in
                batch.iter().zip(&guards).enumerate()
            {
                let slice = &floats[b * plane_elems..(b + 1) * plane_elems];
                for (dst, &src) in half_f64.iter_mut().zip(slice) {
                    *dst = f64::from(src);
                }
                let zero_lag = half_f64[0];
                out.push(score_half_plane_autocov(
                    seed,
                    &half_f64,
                    zero_lag,
                    passed,
                    clump_excess,
                    marginal_banding,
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
        for batch in seeds.chunks(BATCH_SEEDS) {
            let batch_scores = self.score_batch(coeffs, var_factor, ar_shift, grain_scale_shift, batch)?;
            results.extend(batch_scores);
        }

        Ok(results)
    }
}
