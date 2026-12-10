use std::f32::consts::TAU;

use super::colour::queue_colour_levels;
use super::{WORD_BYTES, check_bytes};
use crate::gpu::shader_index::{
    NOISE_COLOUR_FIT_BASE,
    NOISE_COLOUR_FIT_CEILINGS,
    NOISE_COLOUR_FIT_GAINS,
    NOISE_COLOUR_FIT_KERNEL,
    NOISE_COLOUR_FIT_TABLE,
};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, Launch, check_channels};
use crate::noise::colour::{
    COLOUR_BLOCK_THREADS,
    COLOUR_CELL_WORDS,
    COLOUR_CELLS,
    COLOUR_CHROMA_GAIN_MAX,
    COLOUR_CHROMA_GAIN_MIN,
    COLOUR_FIT_CELL_FIELDS,
    COLOUR_FIT_KERNEL_LANES,
    COLOUR_FIT_KERNEL_THREADS,
    COLOUR_FIT_KNOTS,
    COLOUR_FIT_PLANE_WORDS,
    COLOUR_FIT_QUERIES,
    COLOUR_FIT_RIDGE,
    COLOUR_FIT_THREADS,
    COLOUR_KERNEL_CHROMA_STEP,
    COLOUR_LEVEL_FIELDS,
    COLOUR_SATURATION_CENTRES,
    record_count,
};

/// The codes between two knots of the brightness base, which spans 0 to 255.
const KNOT_STEP: f32 = 255.0 / (COLOUR_FIT_KNOTS - 1) as f32;

const _: () = {
    let entries = [
        (&NOISE_COLOUR_FIT_BASE, 4, COLOUR_FIT_THREADS),
        (&NOISE_COLOUR_FIT_KERNEL, 3, COLOUR_FIT_KERNEL_THREADS),
        (&NOISE_COLOUR_FIT_TABLE, 4, COLOUR_FIT_THREADS),
        (&NOISE_COLOUR_FIT_CEILINGS, 3, COLOUR_BLOCK_THREADS),
        (&NOISE_COLOUR_FIT_GAINS, 4, COLOUR_FIT_THREADS),
    ];
    let mut index = 0;
    while index < entries.len() {
        let (entry, bindings, threads) = entries[index];
        assert!(
            entry.workgroup[0] == threads,
            "the colour fit kernels run on the CubeCL workgroup sizes"
        );
        assert!(
            entry.binds_densely(bindings),
            "the colour fit kernels read every binding"
        );
        index += 1;
    }
};

/// The spec values of a colour table lookup, a full turn then the chroma magnitude between each
/// pair of neighbouring saturation centres, all as `f32` bits.
pub(crate) fn colour_table_spec() -> [u32; 6] {
    let mut spec = [0; 6];
    spec[0] = TAU.to_bits();

    for (level, pair) in COLOUR_SATURATION_CENTRES.windows(2).enumerate() {
        let span = pair[1] - pair[0];
        spec[level + 1] = span.to_bits();
    }

    spec
}

/// The grain model of one pass's planes, fitted from a window's cells, and its log gain tables.
///
/// Each plane's table holds [COLOUR_CELLS] log gains, one at each cell's centre, in the cell layout.
/// Chroma gains are relative to the plane's median grain, and a luma fit has none.
pub struct GpuColourFit {
    /// The planes the fit covers.
    planes: u32,
    /// Whether the planes are luma, which levels by the mean and has no gains.
    luma: bool,
    /// A ceiling past every histogram bin for every cell.
    open_ceilings: GpuBuffer,
    /// The first fit's ceilings.
    ceilings: GpuBuffer,
    /// Every cell's kept count and level.
    levels: GpuBuffer,
    /// Every cell's mean colour, weight and residual.
    fit_cells: GpuBuffer,
    /// Each plane's knots, prior, populated flag, kept blocks and luma span.
    fit_planes: GpuBuffer,
    /// Each plane's base at every cell's mean colour, then at every cell's centre.
    bases: GpuBuffer,
    /// Each plane's log grain at every cell centre.
    table: GpuBuffer,
    /// Each plane's log gain at every cell centre.
    gains: GpuBuffer,
}

impl GpuColourFit {
    /// The fit of `planes` planes, which are luma with `luma` and chroma otherwise.
    pub fn new(client: &GpuClient, planes: u32, luma: bool) -> Result<Self, GpuError> {
        check_channels(&NOISE_COLOUR_FIT_GAINS, planes)?;

        let cells = (planes * COLOUR_CELLS) as usize;
        let open = vec![f32::MAX; cells];
        let cell_zeroes = vec![0.0_f32; cells];
        let level_zeroes = vec![0.0_f32; cells * COLOUR_LEVEL_FIELDS as usize];
        let record_zeroes = vec![0.0_f32; cells * COLOUR_FIT_CELL_FIELDS as usize];
        let header_zeroes = vec![0.0_f32; (planes * COLOUR_FIT_PLANE_WORDS) as usize];
        let base_zeroes = vec![0.0_f32; (planes * COLOUR_FIT_QUERIES) as usize];

        let fit = GpuColourFit {
            planes,
            luma,
            open_ceilings: client.upload(&open)?,
            ceilings: client.upload(&cell_zeroes)?,
            levels: client.upload(&level_zeroes)?,
            fit_cells: client.upload(&record_zeroes)?,
            fit_planes: client.upload(&header_zeroes)?,
            bases: client.upload(&base_zeroes)?,
            table: client.upload(&cell_zeroes)?,
            gains: client.upload(&cell_zeroes)?,
        };

        Ok(fit)
    }

    /// Each plane's log gain table, plane after plane.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the CubeCL noise path reads the fit, so only the tests run it"
        )
    )]
    pub fn gains(&self) -> &GpuBuffer {
        &self.gains
    }

    /// Each plane's log grain table, plane after plane.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the CubeCL noise path reads the fit, so only the tests run it"
        )
    )]
    pub fn table(&self) -> &GpuBuffer {
        &self.table
    }

    /// Each plane's fit header, plane after plane.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the CubeCL noise path reads the fit, so only the tests run it"
        )
    )]
    pub fn fit_planes(&self) -> &GpuBuffer {
        &self.fit_planes
    }

    /// The ceilings the first fit sets, one per cell, plane after plane.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the parity tests read the ceilings back")
    )]
    pub fn ceilings(&self) -> &GpuBuffer {
        &self.ceilings
    }

    /// The last fit's kept count and level of every cell, plane after plane.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the parity tests read the levels back")
    )]
    pub fn levels(&self) -> &GpuBuffer {
        &self.levels
    }

    /// The last fit's record of every cell, plane after plane.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the parity tests read the cells back")
    )]
    pub fn fit_cells(&self) -> &GpuBuffer {
        &self.fit_cells
    }

    /// The last fit's base at every query, plane after plane.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "only the parity tests read the bases back")
    )]
    pub fn bases(&self) -> &GpuBuffer {
        &self.bases
    }

    /// Queues both fits of the window's sums `window` and the gain tables, in ten launches.
    ///
    /// The first fit keeps every block. The second leaves out each cell's blocks above the first
    /// fit's model plus log 2. A luma fit has no gains, so its gain table stays at 0.
    pub fn queue(&self, client: &GpuClient, window: &GpuBuffer) -> Result<(), GpuError> {
        let name = NOISE_COLOUR_FIT_BASE.name;
        let records = record_count(self.planes, self.luma);
        let window_bytes = u64::from(records * COLOUR_CELL_WORDS) * WORD_BYTES;
        check_bytes(name, "window bytes", window_bytes, window.whole())?;

        let cells = self.planes * COLOUR_CELLS;
        let window_range = window.range(0, window_bytes);

        queue_colour_levels(
            client,
            window,
            &self.open_ceilings,
            &self.levels,
            cells,
            self.luma,
        )?;
        self.queue_model(client, window_range)?;

        let [tau, span_1, span_2, span_3, span_4, span_5] = colour_table_spec();
        let ceilings_spec = [cells, tau, span_1, span_2, span_3, span_4, span_5];
        let ceilings_bindings = [window_range, self.table.whole(), self.ceilings.whole()];
        let cell_groups = cells.div_ceil(COLOUR_BLOCK_THREADS);
        let ceilings = Launch {
            kernel: &NOISE_COLOUR_FIT_CEILINGS,
            spec: &ceilings_spec,
            push: &[],
            bindings: &ceilings_bindings,
            groups: [cell_groups, 1, 1],
        };
        client.dispatch(&ceilings)?;

        queue_colour_levels(client, window, &self.ceilings, &self.levels, cells, self.luma)?;
        self.queue_model(client, window_range)?;

        if self.luma {
            return Ok(());
        }

        let gain_min = COLOUR_CHROMA_GAIN_MIN.to_bits();
        let gain_max = COLOUR_CHROMA_GAIN_MAX.to_bits();
        let gains_spec = [self.planes, gain_min, gain_max];
        let gains_bindings = [
            window_range,
            self.table.whole(),
            self.fit_planes.whole(),
            self.gains.whole(),
        ];
        let gains = Launch {
            kernel: &NOISE_COLOUR_FIT_GAINS,
            spec: &gains_spec,
            push: &[],
            bindings: &gains_bindings,
            groups: [self.planes, 1, 1],
        };
        client.dispatch(&gains)
    }

    /// Queues one fit of the current levels into the log grain table, in three launches.
    fn queue_model(&self, client: &GpuClient, window: BufferRange<'_>) -> Result<(), GpuError> {
        let knot_step = KNOT_STEP.to_bits();
        let chroma_step = COLOUR_KERNEL_CHROMA_STEP.to_bits();
        let query_threads = COLOUR_FIT_QUERIES * COLOUR_FIT_KERNEL_LANES;
        let query_groups = query_threads.div_ceil(COLOUR_FIT_KERNEL_THREADS);

        let ridge = COLOUR_FIT_RIDGE.to_bits();
        let base_spec = [knot_step, ridge];
        let base_bindings = [
            window,
            self.levels.whole(),
            self.fit_cells.whole(),
            self.fit_planes.whole(),
        ];
        let base = Launch {
            kernel: &NOISE_COLOUR_FIT_BASE,
            spec: &base_spec,
            push: &[],
            bindings: &base_bindings,
            groups: [self.planes, 1, 1],
        };
        client.dispatch(&base)?;

        let kernel_spec = [knot_step, chroma_step];
        let kernel_bindings = [
            self.fit_cells.whole(),
            self.fit_planes.whole(),
            self.bases.whole(),
        ];
        let kernel = Launch {
            kernel: &NOISE_COLOUR_FIT_KERNEL,
            spec: &kernel_spec,
            push: &[],
            bindings: &kernel_bindings,
            groups: [query_groups, self.planes, 1],
        };
        client.dispatch(&kernel)?;

        let table_spec = [u32::from(self.luma)];
        let table_bindings = [
            self.levels.whole(),
            self.fit_cells.whole(),
            self.bases.whole(),
            self.table.whole(),
        ];
        let table = Launch {
            kernel: &NOISE_COLOUR_FIT_TABLE,
            spec: &table_spec,
            push: &[],
            bindings: &table_bindings,
            groups: [self.planes, 1, 1],
        };
        client.dispatch(&table)
    }
}
