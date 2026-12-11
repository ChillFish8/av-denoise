use crate::collab::{MAX_K, PATCH_AREA, PATCH_SIZE};
use crate::gpu::shader_index::{
    COLLAB_CELL_MAP_PROBE,
    COLLAB_DIVERGENT_SHUFFLE_PROBE,
    COLLAB_GRAIN_DISTANCE_PROBE,
    COLLAB_GRID_PROBE,
    COLLAB_GROUP_PROBE,
    COLLAB_INSERT_PROBE,
    COLLAB_POOLED_PROBE,
    COLLAB_REDUCE_PROBE,
    COLLAB_TRANSFORM_PROBE,
    COLLAB_TRANSPOSE_PROBE,
    COLLAB_VOTE_PROBE_32,
    COLLAB_VOTE_PROBE_64,
};
use crate::gpu::{GpuBuffer, GpuClient, Launch};
use crate::noise::SPECTRUM_FACTORS;
use crate::testing::test_gpu_client;

/// Probe workgroup size for 8-group probes.
pub(super) const PROBE_THREADS: u32 = 64;

/// Mode for `plane_ssd_reduce8` in `collab_reduce_probe`.
const REDUCE_MODE_SSD: u32 = 0;

/// Mode for `scatter_sums8` in `collab_reduce_probe`.
const REDUCE_MODE_SCATTER: u32 = 1;

/// Insert form selector for `shift_insert8`.
pub(super) const INSERT_FORM_PLAIN: u32 = 0;

/// Insert form selector for `shift_insert8_cached`.
pub(super) const INSERT_FORM_CACHED: u32 = 1;

/// Insert form selector for `shift_insert8_ordered`.
pub(super) const INSERT_FORM_ORDERED: u32 = 2;

/// Insert form selector for `shift_insert8_ordered_cached`.
pub(super) const INSERT_FORM_ORDERED_CACHED: u32 = 3;

/// Transform mode selector for `safe_reciprocal`.
pub(super) const TRANSFORM_MODE_SAFE_RECIPROCAL: u32 = 0;

/// Transform mode selector for forward `dct8_reg_fwd`.
pub(super) const TRANSFORM_MODE_DCT8_FWD: u32 = 1;

/// Transform mode selector for `dct8_reg_fwd` followed by `dct8_reg_inv`.
pub(super) const TRANSFORM_MODE_DCT8_ROUND_TRIP: u32 = 2;

/// Transform mode selector for `haar_reg_fwd_level` followed by `haar_reg_inv_level`.
pub(super) const TRANSFORM_MODE_HAAR_ROUND_TRIP: u32 = 3;

/// Output of one `collab_insert_probe` run for a single 8-lane group.
pub(super) struct InsertResult {
    /// Sorted top-8 distances.
    pub(super) best_d: Vec<f32>,
    /// Packed positions corresponding to `best_d`.
    pub(super) best_p: Vec<u32>,
    /// Cached eighth-best distance per lane.
    pub(super) worst_d: Vec<f32>,
    /// Cached eighth-best position per lane.
    pub(super) worst_p: Vec<u32>,
}

/// Output of `collab_group_probe`.
pub(super) struct GroupProbeResult {
    /// Words produced by `pack_pos_t`.
    pub(super) packed_t: Vec<u32>,
    /// Neighbour indices produced by `unpack_t`.
    pub(super) unpacked_t: Vec<u32>,
    /// Coordinates clamped by `clamp_top_left`.
    pub(super) clamped: Vec<u32>,
}

/// Threshold arguments for one `collab_pooled_probe` launch.
#[derive(Clone, Copy)]
pub(super) struct PooledThresholds {
    /// Active member count.
    pub(super) k_use: u32,
    /// Pooled AC threshold.
    pub(super) threshold: f32,
    /// Spatial DC threshold.
    pub(super) dc_lambda: f32,
}

/// Output of `collab_cell_map_probe`.
pub(super) struct CellMapProbeResult {
    /// Bilinear map reads per pixel.
    pub(super) reads: Vec<f32>,
    /// Mapped luma threshold scales per pixel.
    pub(super) scales: Vec<f32>,
}

fn client() -> GpuClient {
    test_gpu_client()
}

fn alloc_words<T>(client: &GpuClient, count: usize) -> GpuBuffer {
    let bytes = (count * size_of::<T>()) as u64;
    client.alloc(bytes).unwrap()
}

/// Runs `plane_ssd_reduce8` over 64 lanes on rust-gpu.
pub(super) fn run_ssd_reduce(input: &[f32]) -> Vec<f32> {
    let client = client();
    let count = input.len();
    let mut padded = vec![0.0_f32; PROBE_THREADS as usize];
    padded[..count].copy_from_slice(input);

    let input_buf = client.upload(&padded).unwrap();
    let output_a = alloc_words::<f32>(&client, PROBE_THREADS as usize);
    let output_b = alloc_words::<f32>(&client, PROBE_THREADS as usize);
    let push = [REDUCE_MODE_SSD, count as u32];
    let launch = Launch {
        kernel: &COLLAB_REDUCE_PROBE,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[input_buf.whole(), output_a.whole(), output_b.whole()],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    let all = client.read::<f32>(&output_a).unwrap();
    all[..count].to_vec()
}

/// Runs `scatter_sums8` alongside `plane_ssd_reduce8` over `lanes` lanes on rust-gpu.
pub(super) fn run_scatter_sums(input: &[f32], lanes: usize) -> (Vec<f32>, Vec<f32>) {
    let client = client();
    let mut padded = vec![0.0_f32; PROBE_THREADS as usize * 8];
    padded[..input.len()].copy_from_slice(input);

    let input_buf = client.upload(&padded).unwrap();
    let scattered_buf = alloc_words::<f32>(&client, PROBE_THREADS as usize);
    let reduced_buf = alloc_words::<f32>(&client, PROBE_THREADS as usize);
    let push = [REDUCE_MODE_SCATTER, lanes as u32];
    let launch = Launch {
        kernel: &COLLAB_REDUCE_PROBE,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[input_buf.whole(), scattered_buf.whole(), reduced_buf.whole()],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    let scattered_all = client.read::<f32>(&scattered_buf).unwrap();
    let reduced_all = client.read::<f32>(&reduced_buf).unwrap();
    let scattered = scattered_all[..lanes].to_vec();
    let reduced = reduced_all[..lanes].to_vec();

    (scattered, reduced)
}

/// Runs one `shift_insert8*` form over `dists` and `posns` on rust-gpu.
pub(super) fn run_insert(form: u32, dists: &[f32], posns: &[u32]) -> InsertResult {
    assert_eq!(dists.len(), posns.len());
    let client = client();
    let count = dists.len() as u32;
    let dists_buf = client.upload(dists).unwrap();
    let posns_buf = client.upload(posns).unwrap();
    let out_d_buf = alloc_words::<f32>(&client, PROBE_THREADS as usize);
    let out_p_buf = alloc_words::<u32>(&client, PROBE_THREADS as usize);
    let out_worst_d_buf = alloc_words::<f32>(&client, PROBE_THREADS as usize);
    let out_worst_p_buf = alloc_words::<u32>(&client, PROBE_THREADS as usize);

    let spec = [form];
    let push = [count];
    let launch = Launch {
        kernel: &COLLAB_INSERT_PROBE,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &[
            dists_buf.whole(),
            posns_buf.whole(),
            out_d_buf.whole(),
            out_p_buf.whole(),
            out_worst_d_buf.whole(),
            out_worst_p_buf.whole(),
        ],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    let best_d_all = client.read::<f32>(&out_d_buf).unwrap();
    let best_p_all = client.read::<u32>(&out_p_buf).unwrap();
    let worst_d_all = client.read::<f32>(&out_worst_d_buf).unwrap();
    let worst_p_all = client.read::<u32>(&out_worst_p_buf).unwrap();
    let slots = MAX_K as usize;

    InsertResult {
        best_d: best_d_all[..slots].to_vec(),
        best_p: best_p_all[..slots].to_vec(),
        worst_d: worst_d_all[..slots].to_vec(),
        worst_p: worst_p_all[..slots].to_vec(),
    }
}

/// Runs `transpose8` across 8 groups of 8 lanes on rust-gpu.
pub(super) fn run_transpose(input: &[f32]) -> Vec<f32> {
    assert_eq!(input.len(), 64 * 8);
    let client = client();
    let input_buf = client.upload(input).unwrap();
    let output_buf = alloc_words::<f32>(&client, input.len());
    let launch = Launch {
        kernel: &COLLAB_TRANSPOSE_PROBE,
        spec: &[],
        push: &[],
        bindings: &[input_buf.whole(), output_buf.whole()],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    client.read::<f32>(&output_buf).unwrap()
}

/// Runs `group_any` at 32 or 64 lanes on rust-gpu.
pub(super) fn run_vote(flags: &[u32]) -> Vec<u32> {
    let kernel = match flags.len() {
        32 => &COLLAB_VOTE_PROBE_32,
        64 => &COLLAB_VOTE_PROBE_64,
        other => panic!("unsupported vote lane count {other}"),
    };
    let client = client();
    let flags_buf = client.upload(flags).unwrap();
    let output_buf = alloc_words::<u32>(&client, flags.len());
    let launch = Launch {
        kernel,
        spec: &[],
        push: &[],
        bindings: &[flags_buf.whole(), output_buf.whole()],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    client.read::<u32>(&output_buf).unwrap()
}

/// Runs `collab_divergent_shuffle_probe` across 8 groups of 8 lanes on rust-gpu.
pub(super) fn run_divergent_shuffle(inputs: &[f32]) -> Vec<f32> {
    assert_eq!(inputs.len(), PROBE_THREADS as usize);
    let client = client();
    let input_buf = client.upload(inputs).unwrap();
    let output_buf = alloc_words::<f32>(&client, inputs.len());
    let launch = Launch {
        kernel: &COLLAB_DIVERGENT_SHUFFLE_PROBE,
        spec: &[],
        push: &[],
        bindings: &[input_buf.whole(), output_buf.whole()],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    client.read::<f32>(&output_buf).unwrap()
}

/// Runs `pack_pos_t`, `unpack_t` and `clamp_top_left` on rust-gpu.
pub(super) fn run_group_helpers(
    xs: &[u32],
    ys: &[u32],
    ts: &[u32],
    coords: &[i32],
    max_pos: &[u32],
) -> GroupProbeResult {
    let count = xs.len();
    assert_eq!(ys.len(), count);
    assert_eq!(ts.len(), count);
    assert_eq!(coords.len(), count);
    assert_eq!(max_pos.len(), count);

    let client = client();
    let xs_buf = client.upload(xs).unwrap();
    let ys_buf = client.upload(ys).unwrap();
    let ts_buf = client.upload(ts).unwrap();
    let coords_buf = client.upload(coords).unwrap();
    let max_buf = client.upload(max_pos).unwrap();
    let packed_buf = alloc_words::<u32>(&client, count);
    let unpacked_buf = alloc_words::<u32>(&client, count);
    let clamped_buf = alloc_words::<u32>(&client, count);

    let push = [count as u32];
    let groups = (count as u32).div_ceil(PROBE_THREADS);
    let launch = Launch {
        kernel: &COLLAB_GROUP_PROBE,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[
            xs_buf.whole(),
            ys_buf.whole(),
            ts_buf.whole(),
            coords_buf.whole(),
            max_buf.whole(),
            packed_buf.whole(),
            unpacked_buf.whole(),
            clamped_buf.whole(),
        ],
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    let packed_t = client.read::<u32>(&packed_buf).unwrap();
    let unpacked_t = client.read::<u32>(&unpacked_buf).unwrap();
    let clamped = client.read::<u32>(&clamped_buf).unwrap();

    GroupProbeResult {
        packed_t,
        unpacked_t,
        clamped,
    }
}

/// Runs one mode of `collab_transform_probe` on rust-gpu.
pub(super) fn run_transform_probe(
    mode: u32,
    input_a: &[f32],
    input_b: &[f32],
    count: u32,
    output_len: usize,
) -> Vec<f32> {
    let client = client();
    let a_buf = client.upload(input_a).unwrap();
    let b_values = if input_b.is_empty() {
        &[0.0_f32][..]
    } else {
        input_b
    };
    let b_buf = client.upload(b_values).unwrap();
    let out_buf = alloc_words::<f32>(&client, output_len);

    let push = [mode, count];
    let groups = count.div_ceil(PROBE_THREADS);
    let launch = Launch {
        kernel: &COLLAB_TRANSFORM_PROBE,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[a_buf.whole(), b_buf.whole(), out_buf.whole()],
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    client.read::<f32>(&out_buf).unwrap()
}

/// Runs `grid_fwd` or `grid_inv` on rust-gpu for `grid_frames` in `{2, 4}`.
pub(super) fn run_grid_probe(stack: &[f32], grid_frames: u32, inverse: bool) -> Vec<f32> {
    assert_eq!(stack.len(), PATCH_AREA as usize);
    let client = client();
    let input_buf = client.upload(stack).unwrap();
    let output_buf = alloc_words::<f32>(&client, stack.len());

    let spec = [grid_frames, u32::from(inverse)];
    let push = [1_u32];
    let launch = Launch {
        kernel: &COLLAB_GRID_PROBE,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &[input_buf.whole(), output_buf.whole()],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    client.read::<f32>(&output_buf).unwrap()
}

/// Runs `pooled_threshold` on rust-gpu over one 8-lane group.
pub(super) fn run_pooled_probe(
    flat_group: &[f32],
    variances: &[f32; PATCH_SIZE as usize],
    profile: &[f32; PATCH_SIZE as usize],
    bands: &[f32; SPECTRUM_FACTORS as usize],
    thresholds: PooledThresholds,
) -> (Vec<f32>, f32) {
    let client = client();
    let input_buf = client.upload(flat_group).unwrap();
    let variances_buf = client.upload(variances).unwrap();
    let profile_buf = client.upload(profile).unwrap();
    let bands_buf = client.upload(bands).unwrap();
    let output_buf = alloc_words::<f32>(&client, flat_group.len());
    let retained_buf = alloc_words::<f32>(&client, PATCH_SIZE as usize);

    let push = [
        thresholds.k_use,
        thresholds.threshold.to_bits(),
        thresholds.dc_lambda.to_bits(),
    ];
    let launch = Launch {
        kernel: &COLLAB_POOLED_PROBE,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[
            input_buf.whole(),
            variances_buf.whole(),
            profile_buf.whole(),
            bands_buf.whole(),
            output_buf.whole(),
            retained_buf.whole(),
        ],
        groups: [1, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    let output = client.read::<f32>(&output_buf).unwrap();
    let retained_lanes = client.read::<f32>(&retained_buf).unwrap();
    let retained: f32 = retained_lanes.iter().sum();

    (output, retained)
}

/// Runs `cell_map_value` and `mapped_luma_scale` over every pixel of a `width` by `height` frame.
pub(super) fn run_cell_map_probe(
    cells: &[f32],
    width: u32,
    height: u32,
    derived_sigma: f32,
    sigma_scale: f32,
) -> CellMapProbeResult {
    let client = client();
    let pixels = (width * height) as usize;
    let map_buf = client.upload(cells).unwrap();
    let reads_buf = alloc_words::<f32>(&client, pixels);
    let scales_buf = alloc_words::<f32>(&client, pixels);

    let spec = [width, height];
    let push = [derived_sigma.to_bits(), sigma_scale.to_bits()];
    let groups = (pixels as u32).div_ceil(PROBE_THREADS);
    let launch = Launch {
        kernel: &COLLAB_CELL_MAP_PROBE,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &[map_buf.whole(), reads_buf.whole(), scales_buf.whole()],
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    let reads = client.read::<f32>(&reads_buf).unwrap();
    let scales = client.read::<f32>(&scales_buf).unwrap();

    CellMapProbeResult { reads, scales }
}

/// Runs `grain_corrected_distance` over `lags` on rust-gpu.
pub(super) fn run_grain_distance_probe(
    table: &[f32],
    lags: &[(i32, i32)],
    distance: f32,
    scale: f32,
) -> Vec<f32> {
    let client = client();
    let count = lags.len();
    let flat_lags: Vec<i32> = lags.iter().flat_map(|&(dx, dy)| [dx, dy]).collect();
    let lags_buf = client.upload(&flat_lags).unwrap();
    let table_buf = client.upload(table).unwrap();
    let output_buf = alloc_words::<f32>(&client, count);

    let push = [count as u32, distance.to_bits(), scale.to_bits()];
    let groups = (count as u32).div_ceil(PROBE_THREADS);
    let launch = Launch {
        kernel: &COLLAB_GRAIN_DISTANCE_PROBE,
        spec: &[],
        push: bytemuck::cast_slice(&push),
        bindings: &[lags_buf.whole(), table_buf.whole(), output_buf.whole()],
        groups: [groups, 1, 1],
    };
    client.dispatch(&launch).unwrap();

    client.read::<f32>(&output_buf).unwrap()
}
