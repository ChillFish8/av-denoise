use crate::gpu::parity::cubecl_client;
use crate::gpu::{GpuBuffer, GpuClient, WORD_BYTES};
use crate::motion::gpu::pass::guide::GpuLevelGuide;
use crate::motion::gpu::pass::run::{GpuMotionPass, GpuWindowFrames};
use crate::motion::pass::params::{LevelSpec, PassParams};
use crate::motion::pass::stats::resolve_cube_threads;
use crate::motion::pass::tests::clip::{CameraWindow, PassBackend, RING_DEPTH, RingWords, SliceStart};
use crate::motion::pass::tests::reference::{Affine, Plane};
use crate::motion::pass::tests::run::{
    check_a_letterboxed_hard_cut_reads_as_cut,
    check_a_turning_subject_reads_no_cut,
    check_a_windowboxed_hard_cut_reads_as_cut,
    check_an_edge_centre_tracks_a_fast_pan_at_twice_the_reach,
    check_an_off_centre_run_matches_host_pass,
    check_clean_sub_pixel_pan_reads_no_cut,
    check_cut_flag_on_a_hard_cut,
    check_fast_pan_is_tracked_at_lag_four,
    check_fast_whole_frame_pan_is_tracked_at_lag_four,
    check_grain_free_pan_reads_no_cut,
    check_lags_outside_the_window_are_zeroed,
    check_pass_is_a_function_of_the_window,
    check_reset_forgets_earlier_pictures,
    check_run_matches_host_pass,
};
use crate::testing::test_gpu_client;

/// The rust-gpu motion pass on one client.
pub(crate) struct RustGpuPasses {
    /// The client every pass runs on.
    pub client: GpuClient,
    /// The threads the grain stats reduce on.
    pub cube_threads: u32,
}

impl RustGpuPasses {
    /// Passes on the test client, the grain stats reduced on as many threads as CubeCL's.
    pub(crate) fn on_test_client() -> Self {
        let cubecl = cubecl_client();
        let cube_threads = resolve_cube_threads(&cubecl);

        Self {
            client: test_gpu_client(),
            cube_threads,
        }
    }

    fn upload_models(&self, models: &[Affine]) -> GpuBuffer {
        let words: Vec<f32> = models.iter().flatten().copied().collect();
        let uploaded = self.client.upload_read_only(&words);

        uploaded.expect("upload the camera models")
    }
}

impl PassBackend for RustGpuPasses {
    type Pass = GpuMotionPass;

    fn new_pass(&self, width: u32, height: u32, reach: u32, params: PassParams) -> GpuMotionPass {
        let threads = self.cube_threads;
        let built = GpuMotionPass::new(&self.client, width, height, reach, RING_DEPTH, params, threads);

        built.expect("pass builds")
    }

    fn add_frame(&self, pass: &mut GpuMotionPass, frame: u64, plane: &Plane) {
        let uploaded = self.client.upload_read_only(&plane.samples);
        let buffer = uploaded.expect("upload the frame");

        let added = pass.add_frame(&self.client, frame, &buffer);
        added.expect("the frame's guides queue");
    }

    fn run_centre(
        &self,
        pass: &mut GpuMotionPass,
        centre: u64,
        window: &CameraWindow,
    ) -> Result<(), anyhow::Error> {
        let lag_cameras = self.upload_models(window.lag_models);
        let step_cameras = self.upload_models(window.step_models);
        let frames = GpuWindowFrames {
            first: window.first,
            frames: window.frames,
            lag_cameras: &lag_cameras,
            step_cameras: &step_cameras,
        };

        pass.run_centre(&self.client, centre, &frames)
    }

    fn reset(&self, pass: &mut GpuMotionPass) {
        pass.reset();
    }

    fn holds_lag(&self, pass: &GpuMotionPass, centre: u64, neighbour: u64) -> bool {
        pass.holds_lag(centre, neighbour)
    }

    fn read_ring(&self, pass: &GpuMotionPass) -> RingWords {
        let ring = pass.ring();
        let client = &self.client;

        RingWords {
            vectors: client.read(ring.vectors).expect("read the vectors"),
            offsets: client.read(ring.offsets).expect("read the offsets"),
            costs: client.read(ring.costs).expect("read the costs"),
            stats: client.read(ring.stats).expect("read the stats"),
        }
    }

    fn slice_start(&self, pass: &GpuMotionPass, centre: u64, lag: i32) -> SliceStart {
        let ring = pass.ring();
        let slot = pass.ring_slot(centre);

        SliceStart {
            vectors: ring.layout.vector_offset(slot, lag),
            costs: ring.layout.cost_offset(slot, lag),
            stats: ring.layout.stats_offset(slot, lag),
        }
    }

    fn level_guide(&self, plane: &Plane, level: &LevelSpec) -> Plane {
        let client = &self.client;
        let (width, height) = (plane.width, plane.height);
        let plane_bytes = u64::from(width * height) * WORD_BYTES;
        let builder = GpuLevelGuide::new(client, level).expect("build the guide");
        let source = client.upload_read_only(&plane.samples).expect("upload the plane");
        let scratch = client.alloc(plane_bytes).expect("allocate the guide scratch");
        let guide = client.alloc(plane_bytes).expect("allocate the guide");

        let queued = builder.run(client, &source, width, height, &scratch, &guide);
        queued.expect("the guide queues");

        let samples = client.read(&guide).expect("read the guide");

        Plane::new(width, height, samples)
    }
}

#[test]
fn fast_pan_is_tracked_at_lag_four_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_fast_pan_is_tracked_at_lag_four(&backend);
}

#[test]
fn fast_whole_frame_pan_is_tracked_at_lag_four_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_fast_whole_frame_pan_is_tracked_at_lag_four(&backend);
}

#[test]
fn cut_flag_on_a_hard_cut_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_cut_flag_on_a_hard_cut(&backend);
}

#[test]
fn a_letterboxed_hard_cut_reads_as_cut_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_a_letterboxed_hard_cut_reads_as_cut(&backend);
}

#[test]
fn a_windowboxed_hard_cut_reads_as_cut_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_a_windowboxed_hard_cut_reads_as_cut(&backend);
}

#[test]
fn pass_is_a_function_of_the_window_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_pass_is_a_function_of_the_window(&backend);
}

#[test]
fn reset_forgets_earlier_pictures_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_reset_forgets_earlier_pictures(&backend);
}

#[test]
fn lags_outside_the_window_are_zeroed_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_lags_outside_the_window_are_zeroed(&backend);
}

#[test]
fn grain_free_pan_reads_no_cut_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_grain_free_pan_reads_no_cut(&backend);
}

#[test]
fn an_edge_centre_tracks_a_fast_pan_at_twice_the_reach_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_an_edge_centre_tracks_a_fast_pan_at_twice_the_reach(&backend);
}

#[test]
fn clean_sub_pixel_pan_reads_no_cut_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_clean_sub_pixel_pan_reads_no_cut(&backend);
}

#[test]
fn a_turning_subject_reads_no_cut_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_a_turning_subject_reads_no_cut(&backend);
}

#[test]
fn run_matches_host_pass_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_run_matches_host_pass(&backend);
}

#[test]
fn an_off_centre_run_matches_host_pass_on_rust_gpu() {
    let backend = RustGpuPasses::on_test_client();
    check_an_off_centre_run_matches_host_pass(&backend);
}
