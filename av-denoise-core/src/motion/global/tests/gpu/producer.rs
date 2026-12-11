use crate::engine::SampleFormat;
use crate::gpu::{GpuBuffer, GpuClient};
use crate::motion::global::tests::producer::{
    HEIGHT,
    ProducerBackend,
    RING_DEPTH,
    WIDTH,
    check_a_46_px_pan_is_recovered_from_frame_0,
    check_a_cut_from_a_still_shot_into_a_fast_pan_is_recovered,
    check_a_fast_pan_after_a_reset_is_recovered,
    check_a_fast_pan_over_a_flat_wall_with_its_own_foreground_is_recovered,
    check_a_fractional_fast_pan_is_recovered_to_the_pixel,
    check_a_layer_crossing_mid_frame_on_a_still_camera_fits_no_motion,
    check_a_letterboxed_pan_with_grainy_black_bars_is_recovered,
    check_a_moving_subject_on_a_still_camera_fits_no_motion,
    check_a_pair_fits_the_same_model_in_any_run,
    check_a_pan_under_a_flickering_lamp_is_recovered,
    check_a_strip_moving_down_mid_frame_on_a_still_camera_fits_no_motion,
    check_a_synthetic_pan_is_recovered_frame_by_frame,
    check_a_synthetic_roll_is_recovered_with_one_refit,
    check_still_low_detail_grey_bands_around_a_moving_layer_fit_no_motion,
    check_the_first_frame_and_after_reset_are_identity,
};
use crate::motion::gpu::producer::GpuPairModelProducer;
use crate::testing::test_gpu_client;

/// The rust-gpu pair model producer on one client.
struct RustGpuProducers {
    /// The client every producer runs on.
    client: GpuClient,
}

impl RustGpuProducers {
    /// Producers on the test client.
    fn on_test_client() -> Self {
        let client = test_gpu_client();

        Self { client }
    }

    fn read_words(&self, buffer: &GpuBuffer) -> Vec<f32> {
        let read = self.client.read(buffer);

        read.expect("read a producer buffer")
    }
}

impl ProducerBackend for RustGpuProducers {
    type Producer = GpuPairModelProducer;

    fn new_producer(&self) -> GpuPairModelProducer {
        let built = GpuPairModelProducer::new(&self.client, WIDTH, HEIGHT, SampleFormat::F32, RING_DEPTH);

        built.expect("the producer builds")
    }

    fn push(
        &self,
        producer: &mut GpuPairModelProducer,
        samples: &[f32],
        frame: u32,
    ) -> Result<(), anyhow::Error> {
        let plane = self.client.upload_read_only(samples)?;
        producer.push(&self.client, &plane, frame)?;

        Ok(())
    }

    fn reset(&self, producer: &mut GpuPairModelProducer) {
        producer.reset();
    }

    fn read_models(&self, producer: &GpuPairModelProducer) -> Vec<f32> {
        let models = producer.models();

        self.read_words(models)
    }
}

#[test]
fn a_synthetic_pan_is_recovered_frame_by_frame_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_synthetic_pan_is_recovered_frame_by_frame(&backend);
}

#[test]
fn a_46_px_pan_is_recovered_from_frame_0_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_46_px_pan_is_recovered_from_frame_0(&backend);
}

#[test]
fn a_pair_fits_the_same_model_in_any_run_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_pair_fits_the_same_model_in_any_run(&backend);
}

#[test]
fn a_fractional_fast_pan_is_recovered_to_the_pixel_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_fractional_fast_pan_is_recovered_to_the_pixel(&backend);
}

#[test]
fn a_fast_pan_after_a_reset_is_recovered_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_fast_pan_after_a_reset_is_recovered(&backend);
}

#[test]
fn a_cut_from_a_still_shot_into_a_fast_pan_is_recovered_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_cut_from_a_still_shot_into_a_fast_pan_is_recovered(&backend);
}

#[test]
fn a_synthetic_roll_is_recovered_with_one_refit_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_synthetic_roll_is_recovered_with_one_refit(&backend);
}

#[test]
fn the_first_frame_and_after_reset_are_identity_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_the_first_frame_and_after_reset_are_identity(&backend);
}

#[test]
fn a_moving_subject_on_a_still_camera_fits_no_motion_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_moving_subject_on_a_still_camera_fits_no_motion(&backend);
}

#[test]
fn a_layer_crossing_mid_frame_on_a_still_camera_fits_no_motion_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_layer_crossing_mid_frame_on_a_still_camera_fits_no_motion(&backend);
}

#[test]
fn a_strip_moving_down_mid_frame_on_a_still_camera_fits_no_motion_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_strip_moving_down_mid_frame_on_a_still_camera_fits_no_motion(&backend);
}

#[test]
fn still_low_detail_grey_bands_around_a_moving_layer_fit_no_motion_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_still_low_detail_grey_bands_around_a_moving_layer_fit_no_motion(&backend);
}

#[test]
fn a_letterboxed_pan_with_grainy_black_bars_is_recovered_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_letterboxed_pan_with_grainy_black_bars_is_recovered(&backend);
}

#[test]
fn a_pan_under_a_flickering_lamp_is_recovered_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_pan_under_a_flickering_lamp_is_recovered(&backend);
}

#[test]
fn a_fast_pan_over_a_flat_wall_with_its_own_foreground_is_recovered_on_rust_gpu() {
    let backend = RustGpuProducers::on_test_client();
    check_a_fast_pan_over_a_flat_wall_with_its_own_foreground_is_recovered(&backend);
}
