use std::fs;
use std::path::Path;

use anyhow::{Context, ensure};
use cubecl::prelude::*;

use super::HostIo;
use super::motion_pass::dump_fields;
use crate::collab::geometry::CELL_SIZE;
use crate::nl4d::denoiser::Nl4dDenoiser;
use crate::nl4d::params::Nl4dParams;

/// The bytes a `.npy` header is padded to a multiple of.
const NPY_ALIGN: usize = 64;

/// A `.npy` file of `values` in `shape`, whose dtype is `descr`.
fn npy_bytes(descr: &str, shape: &[usize], values: &[u8]) -> Vec<u8> {
    let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
    let trailing = if shape.len() == 1 { "," } else { "" };
    let shape_text = format!("({}{trailing})", dims.join(", "));
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_text}, }}");

    // The magic, version and length words take 10 bytes, and the header ends in a newline.
    let unpadded = 10 + header.len() + 1;
    let padding = unpadded.next_multiple_of(NPY_ALIGN) - unpadded;
    header.push_str(&" ".repeat(padding));
    header.push('\n');

    let header_len = header.len() as u16;
    let mut bytes = Vec::with_capacity(10 + header.len() + values.len());
    bytes.extend_from_slice(b"\x93NUMPY\x01\x00");
    bytes.extend_from_slice(&header_len.to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(values);

    bytes
}

fn write_npy(
    out_dir: &Path,
    name: &str,
    descr: &str,
    shape: &[usize],
    values: &[u8],
) -> Result<(), anyhow::Error> {
    let path = out_dir.join(name);
    let bytes = npy_bytes(descr, shape, values);

    let message = format!("failed to write {}", path.display());

    fs::write(&path, bytes).context(message)
}

/// Denoises the `width` by `height` luma `frames` with the default nl4d luma filter and writes what
/// its scene reading took into `out_dir`, with the motion pass fields of `temporal_radius`.
///
/// `centres.npy` holds each fitted centre, `sigma.npy` its frame sigma normalised so 1 is 255
/// codes, and `map.npy` its map, one standard deviation in 8-bit codes per 8x8 cell. `cuts.npy`
/// holds each pair's later frame and cut flag. The pass fields are written as
/// [dump_fields](crate::bench_api::motion_pass::dump_fields) writes them.
pub fn dump_scene(
    client: &Client,
    width: u32,
    height: u32,
    frames: &[Vec<f32>],
    temporal_radius: u32,
    out_dir: &Path,
) -> Result<(), anyhow::Error> {
    let params = Nl4dParams::default();
    let built = Nl4dDenoiser::new(client, params, width, height);
    let mut denoiser = built.map_err(anyhow::Error::msg)?;

    let scene = denoiser.scene_mut().context("the luma filter reads no scene")?;
    scene.start_trace();

    for frame in frames {
        denoiser.push_frame(frame);
        denoiser.denoise()?;
    }

    denoiser.flush(|_| {})?;

    let scene = denoiser.scene_mut().context("the luma filter reads no scene")?;
    let trace = scene.take_trace();
    ensure!(!trace.fits.is_empty(), "the scene reading fitted no centre");

    let columns = width.div_ceil(CELL_SIZE) as usize;
    let rows = height.div_ceil(CELL_SIZE) as usize;
    let mut centres = Vec::with_capacity(trace.fits.len());
    let mut sigmas = Vec::with_capacity(trace.fits.len());
    let mut maps = Vec::with_capacity(trace.fits.len() * columns * rows);

    for fit in trace.fits {
        let map = fit.map.context("the scene reading wrote no map")?;
        let bytes = client.read_one(map)?;
        let values = f32::from_bytes(&bytes);
        maps.extend_from_slice(values);
        centres.push(fit.centre as i64);
        sigmas.push(fit.sigma);
    }

    let cuts: Vec<i64> = trace
        .cuts
        .iter()
        .flat_map(|(frame, cut)| [*frame as i64, i64::from(*cut)])
        .collect();

    let message = format!("failed to create {}", out_dir.display());
    fs::create_dir_all(out_dir).context(message)?;

    let fitted = centres.len();
    let centre_bytes = i64::as_bytes(&centres);
    let sigma_bytes = f32::as_bytes(&sigmas);
    let map_bytes = f32::as_bytes(&maps);
    let cut_bytes = i64::as_bytes(&cuts);
    write_npy(out_dir, "centres.npy", "<i8", &[fitted], centre_bytes)?;
    write_npy(out_dir, "sigma.npy", "<f4", &[fitted], sigma_bytes)?;
    write_npy(out_dir, "map.npy", "<f4", &[fitted, rows, columns], map_bytes)?;
    write_npy(out_dir, "cuts.npy", "<i8", &[trace.cuts.len(), 2], cut_bytes)?;

    dump_fields(client, width, height, frames, temporal_radius, out_dir)
}
