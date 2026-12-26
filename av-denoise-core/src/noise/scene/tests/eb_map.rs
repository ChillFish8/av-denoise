use std::mem::size_of;

use crate::collab::geometry::{CELL_SIZE, cell_map_len};
use crate::gpu::{Device, GpuClient};
use crate::noise::FrameGeometry;
use crate::noise::scene::cells::cell_fields;
use crate::noise::scene::kernels::{eb_blocks_len, run_map_eb_refine};

fn test_gpu_client() -> GpuClient {
    GpuClient::open(Device::default()).expect("open Vulkan GPU client for eb_map tests")
}

fn make_readings(width: u32, height: u32, fill: impl Fn(u32, u32) -> (f32, f32, f32)) -> Vec<f32> {
    let cells_x = width.div_ceil(CELL_SIZE);
    let cells_y = height.div_ceil(CELL_SIZE);
    let fields = cell_fields::FIELDS as usize;
    let mut readings = vec![0.0_f32; (cells_x * cells_y) as usize * fields];
    for cy in 0..cells_y {
        for cx in 0..cells_x {
            let base = (cy * cells_x + cx) as usize * fields;
            let (level, spatial_mid, spatial_fine) = fill(cx, cy);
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
fn eb_map_pulls_down_on_verified_clean_cg_overlay_only() {
    let client = test_gpu_client();
    let width = 256_u32;
    let height = 192_u32;
    let cells_x = width.div_ceil(CELL_SIZE);
    let cells_y = height.div_ceil(CELL_SIZE);
    let sigma_curve = 4.0_f32;

    // 96x96 clean CG overlay at cells x in 10..22, y in 6..18 (12x12 cells = 3x3 super-blocks).
    let readings = make_readings(width, height, |cx, cy| {
        if (10..22).contains(&cx) && (6..18).contains(&cy) {
            (0.01, 0.01, 0.01)
        } else {
            (16.0, 16.0, 16.0)
        }
    });

    let readings_buf = client.upload(&readings).expect("upload readings");
    let map_buf = client
        .upload(&vec![sigma_curve; cell_map_len(width, height)])
        .expect("upload map");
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
    // Interior CG cell (16, 12) should drop well below 2.5.
    let cg_sigma = refined[(12 * cells_x + 16) as usize];
    assert!(
        cg_sigma < 2.5,
        "interior clean CG cell should drop below 2.5, got {cg_sigma}"
    );

    // Far background cell (1, 1) should stay within 1% of sigma_curve = 4.0.
    let bg_sigma = refined[(cells_x + 1) as usize];
    assert!(
        (bg_sigma - sigma_curve).abs() / sigma_curve < 0.01,
        "grainy background cell should stay near {sigma_curve}, got {bg_sigma}"
    );
    assert_eq!(refined.len(), (cells_x * cells_y) as usize);
}

#[test]
fn eb_map_never_exceeds_curve_on_high_texture_or_motion_spike() {
    let client = test_gpu_client();
    let width = 256_u32;
    let height = 192_u32;
    let sigma_curve = 4.0_f32;

    let readings = make_readings(width, height, |cx, _| {
        if cx < 16 {
            (400.0, 400.0, 400.0)
        } else {
            (16.0, 16.0, 16.0)
        }
    });

    let readings_buf = client.upload(&readings).expect("upload readings");
    let map_buf = client
        .upload(&vec![sigma_curve; cell_map_len(width, height)])
        .expect("upload map");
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
    for (idx, &sigma_local) in refined.iter().enumerate() {
        assert!(
            sigma_local.is_finite() && sigma_local <= sigma_curve + 1.0e-5,
            "cell {idx} exceeded sigma_curve ({sigma_local} > {sigma_curve})"
        );
    }
}

#[test]
fn eb_map_requires_both_temporal_and_spatial_agreement() {
    let client = test_gpu_client();
    let width = 128_u32;
    let height = 128_u32;
    let sigma_curve = 4.0_f32;

    // Temporal level is 0.0 (held repeat), but spatial variance is 16.0 (grainy).
    let readings = make_readings(width, height, |_, _| (0.0, 16.0, 16.0));
    let readings_buf = client.upload(&readings).expect("upload readings");
    let map_buf = client
        .upload(&vec![sigma_curve; cell_map_len(width, height)])
        .expect("upload map");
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
    for (idx, &sigma_local) in refined.iter().enumerate() {
        assert!(
            sigma_local >= 3.95,
            "held repeat with spatial grain must not pull down cell {idx}: got {sigma_local}"
        );
    }
}

#[test]
fn eb_map_handles_non_multiple_of_32_dimensions_like_1080p() {
    let client = test_gpu_client();
    let width = 272_u32;
    let height = 136_u32;
    assert_eq!(height % 32, 8);
    let sigma_curve = 4.0_f32;

    let readings = make_readings(width, height, |cx, cy| {
        if (cx + cy) % 3 == 0 {
            (0.05, 0.05, 0.05)
        } else {
            (16.0, 16.0, 16.0)
        }
    });
    let readings_buf = client.upload(&readings).expect("upload readings");
    let map_buf = client
        .upload(&vec![sigma_curve; cell_map_len(width, height)])
        .expect("upload map");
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
    assert_eq!(refined.len(), cell_map_len(width, height));
    for (idx, &sigma_local) in refined.iter().enumerate() {
        assert!(
            sigma_local.is_finite() && sigma_local > 0.0 && sigma_local <= sigma_curve + 1.0e-5,
            "cell {idx} out of bounds: {sigma_local}"
        );
    }
}
