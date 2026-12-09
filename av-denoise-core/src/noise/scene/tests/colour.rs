use cubecl::prelude::*;

use super::samples::Noise;
use crate::collab::geometry::{CELL_SIZE, cell_map_len};
use crate::noise::colour::COLOUR_MEAN_FIELDS;
use crate::noise::scene::cells::cell_fields::{CB, CR, FIELDS, LEVEL};
use crate::noise::scene::cells::{cell_readings_len, run_cell_colour};
use crate::noise::temporal_stats_blocks;
use crate::testing::test_client;

/// A frame whose last cell column and row sit alone in their blocks.
pub(super) const WIDTH: u32 = 200;
pub(super) const HEIGHT: u32 = 120;

/// The Cb and Cr each cell takes from the block holding it, on the host.
fn host_cell_colour(means: &[f32], width: u32, height: u32) -> Vec<(f32, f32)> {
    let cells_x = width.div_ceil(CELL_SIZE);
    let cells_y = height.div_ceil(CELL_SIZE);
    let (blocks_x, _) = temporal_stats_blocks(width, height);
    let fields = COLOUR_MEAN_FIELDS as usize;

    (0..cells_y)
        .flat_map(|cell_y| (0..cells_x).map(move |cell_x| (cell_x, cell_y)))
        .map(|(cell_x, cell_y)| {
            let block = ((cell_y / 2) * blocks_x + cell_x / 2) as usize;
            let cb = means[block * fields + 1] + 128.0;
            let cr = means[block * fields + 2] + 128.0;
            (cb, cr)
        })
        .collect()
}

/// Hashed block means of a `width` by `height` frame, chroma centred on 0.
pub(super) fn hashed_means(width: u32, height: u32) -> Vec<f32> {
    let (blocks_x, blocks_y) = temporal_stats_blocks(width, height);
    let means_len = (blocks_x * blocks_y * COLOUR_MEAN_FIELDS) as usize;
    let mut noise = Noise::new(41);

    (0..means_len)
        .map(|_| noise.uniform(-90.0, 90.0) as f32)
        .collect()
}

/// Panics unless every cell of `readings` holds the Cb and Cr of [host_cell_colour] and every other
/// field still holds `fill`.
pub(super) fn assert_cell_colours(readings: &[f32], means: &[f32], width: u32, height: u32, fill: f32) {
    let want = host_cell_colour(means, width, height);
    assert_eq!(want.len(), cell_map_len(width, height));

    let (cell_readings, _) = readings.as_chunks::<{ FIELDS as usize }>();
    for (cell, (reading, (cb, cr))) in cell_readings.iter().zip(&want).enumerate() {
        assert_eq!(reading[CB as usize], *cb, "cell {cell} Cb");
        assert_eq!(reading[CR as usize], *cr, "cell {cell} Cr");
        assert_eq!(reading[LEVEL as usize], fill, "cell {cell} level was written");
    }
}

#[test]
fn cell_colour_reads_the_block_means() {
    let client = test_client();
    let means = hashed_means(WIDTH, HEIGHT);

    let readings_len = cell_readings_len(WIDTH, HEIGHT);
    let readings = vec![7.0f32; readings_len];
    let means_bytes = f32::as_bytes(&means);
    let means_handle = client.create_from_slice(means_bytes);
    let readings_bytes = f32::as_bytes(&readings);
    let readings_handle = client.create_from_slice(readings_bytes);
    run_cell_colour(&client, &means_handle, &readings_handle, WIDTH, HEIGHT);

    let bytes = client.read_one(readings_handle).expect("readback failed");
    let got = f32::from_bytes(&bytes);
    assert_cell_colours(got, &means, WIDTH, HEIGHT, 7.0);
}
