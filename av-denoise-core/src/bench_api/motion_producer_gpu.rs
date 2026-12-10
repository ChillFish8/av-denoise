use crate::engine::SampleFormat;
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::motion::gpu::producer::GpuPairModelProducer;

/// The rust-gpu pair model producer, one push per launch over frames it cycles through.
pub struct BenchProducer {
    /// The producer, fitting into its own ring.
    producer: GpuPairModelProducer,
    /// The luma planes the stream cycles through.
    frames: Vec<GpuBuffer>,
    /// The stream frame the last launch pushed.
    frame: u32,
}

impl BenchProducer {
    /// Uploads `frames` of `width` by `height` `f32` luma and pushes the first, so every launch fits
    /// one new pair into a ring `depth` slots deep.
    pub fn new(
        client: &GpuClient,
        width: u32,
        height: u32,
        frames: &[&[f32]],
        depth: u32,
    ) -> Result<Self, GpuError> {
        let producer = GpuPairModelProducer::new(client, width, height, SampleFormat::F32, depth)?;

        let mut buffers = Vec::with_capacity(frames.len());
        for frame in frames {
            let buffer = client.upload(frame)?;
            buffers.push(buffer);
        }

        let mut bench = Self {
            producer,
            frames: buffers,
            frame: 0,
        };
        bench.push(client)?;

        Ok(bench)
    }

    /// Queues the push of the next stream frame.
    pub fn launch(&mut self, client: &GpuClient) -> Result<(), GpuError> {
        self.frame += 1;

        self.push(client)
    }

    /// Queues the push of the current stream frame.
    fn push(&mut self, client: &GpuClient) -> Result<(), GpuError> {
        let index = self.frame as usize % self.frames.len();
        let plane = &self.frames[index];

        self.producer.push(client, plane, self.frame)
    }
}
