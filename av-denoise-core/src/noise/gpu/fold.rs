use super::history::GpuReadingHistory;
use crate::gpu::shader_index::NOISE_WINDOW_FOLD;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, Launch, check_channels};
use crate::noise::NOISE_BLOCK_1D;
use crate::noise::correlation::build_spatial_offset_lut;
use crate::noise::derived::DerivedValues;
use crate::noise::fold::{FoldSettings, NO_SCENE_SIGMA, STATE_WORDS, fold_words};
use crate::noise::history::WindowBounds;

const _: () = assert!(
    NOISE_WINDOW_FOLD.workgroup[0] == NOISE_BLOCK_1D,
    "the window fold runs on the CubeCL workgroup size"
);

const _: () = assert!(
    NOISE_WINDOW_FOLD.binds_densely(7),
    "the window fold reads every binding"
);

/// The NLM noise-floor tables of one search window, one entry per candidate.
struct GpuOffsetTables {
    /// The search radius the tables cover.
    radius: u32,
    /// The main pass's noise offset scaled by the spatial offset factor at the folded rho.
    spatial: GpuBuffer,
    /// The input noise offset with a zero centre, which the NLM pilot reads.
    pilot: GpuBuffer,
}

impl GpuOffsetTables {
    /// The tables of a `radius` window built on the host from `derived` at a rho of 0.
    fn from_host(client: &GpuClient, radius: u32, derived: DerivedValues) -> Result<Self, GpuError> {
        let spatial_entries = build_spatial_offset_lut(radius, 0.0, derived.noise_offset);
        let pilot_entries = build_spatial_offset_lut(radius, 0.0, derived.input_noise_offset);

        let tables = GpuOffsetTables {
            radius,
            spatial: client.upload(&spatial_entries)?,
            pilot: client.upload(&pilot_entries)?,
        };

        Ok(tables)
    }
}

/// The buffers a noise stream's window folds write, and the settings they fold with.
pub struct GpuNoiseFold {
    /// The channels each fold covers.
    channels: u32,
    /// The fold settings words.
    settings: GpuBuffer,
    /// The windowed chains and rho.
    state: GpuBuffer,
    /// The derived values every noise consumer reads.
    derived: GpuBuffer,
    /// The offset tables, when the stream keeps them.
    tables: Option<GpuOffsetTables>,
}

impl GpuNoiseFold {
    /// The fold of a `width` by `height` plane with `channels` channels under `fold`.
    ///
    /// The derived values start at `initial`. The offset tables start as the host builds them from
    /// `initial` at a rho of 0.
    pub fn new(
        client: &GpuClient,
        width: u32,
        height: u32,
        channels: u32,
        fold: FoldSettings,
        initial: DerivedValues,
    ) -> Result<Self, GpuError> {
        check_channels(&NOISE_WINDOW_FOLD, channels)?;

        let settings_words = fold_words(width, height, fold);
        let state_words = [0.0_f32; STATE_WORDS as usize];
        let derived_words = initial.to_words();
        let tables = fold
            .offset_tables
            .map(|radius| GpuOffsetTables::from_host(client, radius, initial));

        let noise_fold = GpuNoiseFold {
            channels,
            settings: client.upload(&settings_words)?,
            state: client.upload(&state_words)?,
            derived: client.upload(&derived_words)?,
            tables: tables.transpose()?,
        };

        Ok(noise_fold)
    }

    /// The windowed chains and rho, as the stream state lays them out.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the parity tests read the state back")
    )]
    pub fn state(&self) -> &GpuBuffer {
        &self.state
    }

    /// The derived values, as the derived buffer lays them out.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the parity tests read the values back")
    )]
    pub fn derived(&self) -> &GpuBuffer {
        &self.derived
    }

    /// The spatial offset table, `None` without tables.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the parity tests read the table back")
    )]
    pub fn spatial_offsets(&self) -> Option<&GpuBuffer> {
        self.tables.as_ref().map(|tables| &tables.spatial)
    }

    /// The pilot offset table, `None` without tables.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the parity tests read the table back")
    )]
    pub fn pilot_offsets(&self) -> Option<&GpuBuffer> {
        self.tables.as_ref().map(|tables| &tables.pilot)
    }
}

/// Queues one fold of the history frames `bounds` names into the stream state, the derived values
/// and the offset tables, in one launch.
///
/// `luma_sigma`, when set, replaces channel 0's chains in the derived values. Without tables, both
/// table bindings take the client's dummy buffer, which the kernel never touches.
pub fn fold_history(
    client: &GpuClient,
    fold: &GpuNoiseFold,
    history: &GpuReadingHistory,
    bounds: WindowBounds,
    luma_sigma: Option<f32>,
) -> Result<(), GpuError> {
    let capacity = history.capacity();
    let dummy = client.dummy_buffer();
    let (radius, spatial, pilot) = match &fold.tables {
        Some(tables) => (tables.radius, &tables.spatial, &tables.pilot),
        None => (0, dummy, dummy),
    };

    let scene_sigma = luma_sigma.unwrap_or(NO_SCENE_SIGMA);
    let spec = [capacity, fold.channels, radius];
    let push = [
        bounds.centre(),
        bounds.first(),
        bounds.last(),
        scene_sigma.to_bits(),
    ];
    let bindings = [
        history.records().whole(),
        history.results().whole(),
        fold.settings.whole(),
        fold.state.whole(),
        fold.derived.whole(),
        spatial.whole(),
        pilot.whole(),
    ];
    let launch = Launch {
        kernel: &NOISE_WINDOW_FOLD,
        spec: &spec,
        push: bytemuck::cast_slice(&push),
        bindings: &bindings,
        groups: [1, 1, 1],
    };
    client.dispatch(&launch)
}
