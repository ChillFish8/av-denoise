use super::helpers::*;
use crate::bench_api::HostIo;
use crate::gpu::GpuClient;
use crate::nlmeans::*;
use crate::options::*;

const WIDTH_PX: u32 = 64;
const HEIGHT_PX: u32 = 48;

fn ramp(len: usize, start: f32) -> Vec<f32> {
    let mut values = Vec::with_capacity(len);
    for index in 0..len {
        let step = (index % 997) as f32 / 997.0;
        values.push(start + step * 0.9);
    }

    values
}

fn ring_params(channels: ChannelMode) -> NlmParams {
    NlmParams {
        temporal_radius: 2,
        channels,
        ..NlmParams::default()
    }
}

/// Reads both rings back and checks every slot of the search ring is the f16 of the input ring.
fn assert_search_ring_mirrors_input(front: &NlmDenoiser, client: &GpuClient) {
    let input: Vec<f32> = client.read(front.input_ring()).expect("input readback failed");
    let search_buf = front.search_ring().expect("search ring enabled");
    let search: Vec<u16> = client.read(search_buf).expect("search readback failed");

    for (index, value) in input.iter().enumerate() {
        let expected = half::f16::from_f32(*value);
        assert_eq!(search[index], expected.to_bits(), "element {index}");
    }
}

#[test]
fn the_search_ring_mirrors_every_pushed_and_duplicated_slot() {
    let client = make_client();

    for channels in [ChannelMode::Luma, ChannelMode::Chroma] {
        let params = ring_params(channels);
        let mut front = NlmDenoiser::new(&client, params, WIDTH_PX, HEIGHT_PX).expect("build denoiser");
        front.enable_search_ring().expect("enable search ring");

        let frame_len = (WIDTH_PX * HEIGHT_PX * channels.count()) as usize;
        let first = ramp(frame_len, 0.05);
        let second = ramp(frame_len, 0.3);
        front.push_frame(&first);
        front.push_frame(&second);

        // The first push primes two leading copies, so the fill adds one more copy of the second push.
        front.fill_ring_with_last_frame().expect("fill failed");

        assert_search_ring_mirrors_input(&front, &client);
    }
}
