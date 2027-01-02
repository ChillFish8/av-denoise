use std::mem::size_of;

use crate::collab::geometry::{CELL_SIZE, cell_map_len};
use crate::noise::FrameGeometry;
use crate::noise::scene::cells::cell_fields;
use crate::noise::scene::kernels::{eb_blocks_len, run_map_eb_refine};
use crate::testing::test_gpu_client;

fn make_readings(width: u32, height: u32, fill: impl Fn(u32, u32) -> (f32, f32, f32)) -> Vec<f32> {
    let cells_x = width.div_ceil(CELL_SIZE);
    let cells_y = height.div_ceil(CELL_SIZE);
    let fields = cell_fields::FIELDS as usize;
    let mut readings = vec![0.0_f32; (cells_x * cells_y) as usize * fields];
    for cell_y in 0..cells_y {
        for cell_x in 0..cells_x {
            let base = (cell_y * cells_x + cell_x) as usize * fields;
            let (level, spatial_mid, spatial_fine) = fill(cell_x, cell_y);
            readings[base + cell_fields::LEVEL as usize] = level;
            readings[base + cell_fields::SPATIAL_MID as usize] = spatial_mid;
            readings[base + cell_fields::SPATIAL_FINE as usize] = spatial_fine;
            readings[base + cell_fields::MOTION as usize] = 0.0;
            readings[base + cell_fields::CONF_MEAN as usize] = 1.0;
            readings[base + cell_fields::LUMA as usize] = 128.0;
            readings[base + cell_fields::LUMA_MIN as usize] = 120.0;
            readings[base + cell_fields::LUMA_MAX as usize] = 136.0;
            readings[base + cell_fields::CB as usize] = 128.0;
            readings[base + cell_fields::CR as usize] = 128.0;
            readings[base + cell_fields::LOOKS as usize] = 4.0;
        }
    }

    readings
}

#[test]
fn eb_map_preserves_nan_map_sentinels_and_rejects_nan_readings() {
    let client = test_gpu_client();
    let width = 256_u32;
    let height = 192_u32;
    let cells_x = width.div_ceil(CELL_SIZE);
    let sigma_curve = 4.0_f32;

    let mut readings = make_readings(width, height, |cell_x, cell_y| {
        if (10..22).contains(&cell_x) && (6..18).contains(&cell_y) {
            (0.01, 0.01, 0.01)
        } else {
            (16.0, 16.0, 16.0)
        }
    });

    // Inject an explicit NaN reading into one interior CG cell.
    let nan_reading_cell = (12 * cells_x + 16) as usize;
    let fields = cell_fields::FIELDS as usize;
    readings[nan_reading_cell * fields + cell_fields::LEVEL as usize] = f32::NAN;

    // Inject an explicit NaN sentinel into the noise map at an adjacent interior cell.
    let mut initial_map = vec![sigma_curve; cell_map_len(width, height)];
    let nan_map_cell = (12 * cells_x + 15) as usize;
    initial_map[nan_map_cell] = f32::NAN;

    let readings_buf = client.upload(&readings).expect("upload readings");
    let map_buf = client.upload(&initial_map).expect("upload map with NaN sentinel");
    let scratch_buf = client
        .alloc((eb_blocks_len(width, height) * size_of::<f32>()) as u64)
        .expect("alloc eb scratch");

    let frame = FrameGeometry { width, height };
    run_map_eb_refine(
        &client,
        &readings_buf,
        &scratch_buf,
        &map_buf,
        0,
        frame,
        1.0,
        (16.0, 235.0),
    )
    .expect("run eb refine");

    let refined: Vec<f32> = client.read(&map_buf).expect("read refined map");

    assert!(
        refined[nan_map_cell].is_nan(),
        "NaN sentinel in noise_map must be preserved, got {}",
        refined[nan_map_cell],
    );
    assert!(
        refined[nan_reading_cell].is_finite(),
        "NaN reading must not poison refined noise_map cell, got {}",
        refined[nan_reading_cell],
    );

    let clean_cg_cell = (12 * cells_x + 14) as usize;
    assert!(
        refined[clean_cg_cell] < 2.5,
        "valid interior clean CG cell should pull down below 2.5, got {}",
        refined[clean_cg_cell],
    );

    let noisy_cell = (2 * cells_x + 2) as usize;
    assert!(
        (refined[noisy_cell] - sigma_curve).abs() < 1e-4,
        "non-CG noisy cell should stay near {sigma_curve}, got {}",
        refined[noisy_cell],
    );
}
