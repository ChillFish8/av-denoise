use av_denoise_core::{ChromaLayout, DenoisingMode, NlmTuning, NlmeansOptions};

use crate::host::{Algorithm, ChannelIntent, DenoiserOptions, HostDenoiser, Pending};

/// A spatial luma denoiser with small radii, since wide kernels cost codegen stack.
fn spatial_luma(size: u32) -> HostDenoiser {
    let tuning = NlmTuning {
        search_radius: Some(3),
        patch_radius: Some(2),
        ..NlmTuning::default()
    };
    let nlmeans_options = NlmeansOptions {
        tuning,
        ..NlmeansOptions::default()
    };
    let algorithm = Algorithm::Nlmeans(nlmeans_options);
    let options = DenoiserOptions::builder()
        .intent(ChannelIntent::Luma)
        .chroma(ChromaLayout::Gray)
        .mode(DenoisingMode::Spacial)
        .algorithm(algorithm)
        .build();

    let accelerator = crate::testing::test_accelerator();
    let device = crate::testing::test_device();
    HostDenoiser::create(&[accelerator], &device, size, size, options).expect("denoiser construction failed")
}

/// Pushes one uniform frame and takes its readback out of the denoiser.
fn submit(denoiser: &mut HostDenoiser, size: u32) -> Pending {
    let plane = vec![128u8; (size * size) as usize];
    denoiser.push(&[&plane]).expect("push failed");

    let pending = denoiser.pending.pop_front();
    pending.expect("spatial mode submits one readback per push")
}

#[test]
fn pending_survives_denoiser_drop() {
    let pending = {
        let mut denoiser = spatial_luma(16);
        submit(&mut denoiser, 16)
    };

    let planes = pending.wait().expect("wait failed");

    assert_eq!(planes.len(), 1);
    assert_eq!(planes[0].len(), 16 * 16);

    for (index, &sample) in planes[0].iter().enumerate() {
        assert_eq!(sample, 128, "pixel {index}");
    }
}

#[test]
fn pending_wait_with_and_recv_into_reuse_buffers_without_reallocation() {
    let size = 16_u32;
    let len = (size * size) as usize;
    let mut denoiser = spatial_luma(size);
    let input_a = vec![96_u8; len];
    let input_b = vec![160_u8; len];

    // Verify Pending::wait_with matches Pending::wait bit-for-bit.
    denoiser.push(&[&input_a]).expect("push A for wait_with");
    let pending_a = denoiser.pending.pop_front().expect("pending A");
    let via_wait_with = pending_a
        .wait_with(|planes| {
            assert_eq!(planes.len(), 1);
            planes[0].to_vec()
        })
        .expect("wait_with failed");

    denoiser.push(&[&input_a]).expect("push A for recv");
    let via_recv = denoiser.recv().expect("recv A").expect("output A");
    assert_eq!(
        via_wait_with, via_recv[0],
        "wait_with must match recv bit-for-bit"
    );

    // Verify HostDenoiser::recv_into reuses preallocated buffers without reallocating.
    let mut reusable = vec![Vec::with_capacity(len)];
    let initial_ptr = reusable[0].as_ptr();
    let initial_cap = reusable[0].capacity();

    denoiser.push(&[&input_a]).expect("push A for recv_into");
    assert!(
        denoiser.recv_into(&mut reusable).expect("recv_into A"),
        "expected frame A"
    );
    assert_eq!(
        reusable[0], via_recv[0],
        "recv_into A must match recv bit-for-bit"
    );
    assert_eq!(reusable[0].as_ptr(), initial_ptr, "recv_into A reallocated");
    assert_eq!(
        reusable[0].capacity(),
        initial_cap,
        "recv_into A changed capacity"
    );

    denoiser.push(&[&input_b]).expect("push B for recv_into");
    assert!(
        denoiser.recv_into(&mut reusable).expect("recv_into B"),
        "expected frame B"
    );
    assert_eq!(reusable[0].as_ptr(), initial_ptr, "recv_into B reallocated");
    assert_eq!(
        reusable[0].capacity(),
        initial_cap,
        "recv_into B changed capacity"
    );

    denoiser.push(&[&input_b]).expect("push B for recv reference");
    let via_recv_b = denoiser.recv().expect("recv B").expect("output B");
    assert_eq!(
        reusable[0], via_recv_b[0],
        "recv_into B must match recv bit-for-bit"
    );

    assert!(
        !denoiser.recv_into(&mut reusable).expect("recv_into empty"),
        "recv_into on empty queue must return Ok(false)"
    );
}
