use crate::engine::ChromaLayout;
use crate::engine::align::StorageAlign;
use crate::gpu::{GpuBuffer, GpuClient, GpuError};
use crate::motion::pass::grid::PassGrid;
use crate::motion::pass::params::FINE;
use crate::motion::pass::ring::RingLayout;
use crate::noise::gpu::FrameGeometry;
use crate::noise::scene::cells::cell_readings_len;
use crate::noise::scene::gpu::{GpuCellStack, GpuCentreChroma, GpuPassRing, GpuStackMember, run_scene_cells};

/// The reach of the bench ring, which holds every lag up to 4 frames from the centre.
const RING_REACH: u32 = 2;

/// The ring slot the bench stack's centre sits in.
const CENTRE_SLOT: u32 = 0;

/// The bytes of one `f32` or `u32` word.
const WORD_BYTES: usize = size_of::<f32>();

/// The host data of a cell stack whose frames all show one plane.
pub struct CellStackData {
    /// The frame width, in pixels.
    pub width: u32,
    /// The frame height, in pixels.
    pub height: u32,
    /// The luma plane every frame of the stack shows.
    pub plane: Vec<f32>,
    /// The centre's interleaved 4:2:0 Cb and Cr, or none for a luma reading.
    pub chroma: Option<Vec<f32>>,
    /// Each member's lag from the centre.
    pub lags: Vec<i32>,
    /// Each member's whole-pixel vectors, two words per fine block, member after member.
    pub vectors: Vec<i32>,
    /// Each member's sub-pixel offsets, laid out as the vectors.
    pub offsets: Vec<f32>,
}

/// The rust-gpu buffers of one cell stack and the ring its fields sit in.
pub struct GpuSceneCells {
    /// The size of every frame of the stack.
    frame: FrameGeometry,
    /// Each member's lag from the centre.
    lags: Vec<i32>,
    /// The centre's plane, then one plane per member.
    planes: Vec<GpuBuffer>,
    /// The centre's interleaved 4:2:0 chroma, or none for a luma reading.
    chroma: Option<GpuBuffer>,
    /// Where each lag's fields sit in the ring.
    layout: RingLayout,
    /// The ring's whole-pixel vectors.
    vectors: GpuBuffer,
    /// The ring's sub-pixel offsets.
    offsets: GpuBuffer,
    /// The ring's per-lag stats, every lag uncut.
    stats: GpuBuffer,
    /// The cell readings.
    out: GpuBuffer,
}

impl GpuSceneCells {
    /// Uploads `data`, each member's field placed at its lag in a ring of one centre slot.
    pub fn new(client: &GpuClient, data: &CellStackData) -> Result<Self, GpuError> {
        let grid = PassGrid::for_level(data.width, data.height, &FINE);
        let alignment = client.properties().storage_offset_alignment;
        let align = StorageAlign::new(alignment);
        let layout = RingLayout::new(&grid, RING_REACH, 1, align);

        let ring_words = layout.vector_bytes() as usize / WORD_BYTES;
        let member_words = grid.blocks() as usize * 2;
        let mut vectors = vec![0_i32; ring_words];
        let mut offsets = vec![0.0_f32; ring_words];
        for (member, lag) in data.lags.iter().enumerate() {
            let source = member * member_words;
            let target = layout.vector_offset(CENTRE_SLOT, *lag) / WORD_BYTES;
            let member_vectors = &data.vectors[source..source + member_words];
            let member_offsets = &data.offsets[source..source + member_words];
            vectors[target..target + member_words].copy_from_slice(member_vectors);
            offsets[target..target + member_words].copy_from_slice(member_offsets);
        }

        let stats_words = layout.stats_bytes() as usize / WORD_BYTES;
        let stats = vec![0_u32; stats_words];
        let out_len = cell_readings_len(data.width, data.height);
        let out_bytes = (out_len * WORD_BYTES) as u64;

        let mut planes = Vec::with_capacity(data.lags.len() + 1);
        for _ in 0..=data.lags.len() {
            let plane = client.upload(&data.plane)?;
            planes.push(plane);
        }

        let chroma = match &data.chroma {
            Some(samples) => {
                let plane = client.upload(samples)?;
                Some(plane)
            },
            None => None,
        };

        let vectors = client.upload(&vectors)?;
        let offsets = client.upload(&offsets)?;
        let stats = client.upload(&stats)?;
        let out = client.alloc(out_bytes)?;

        Ok(Self {
            frame: FrameGeometry {
                width: data.width,
                height: data.height,
            },
            lags: data.lags.clone(),
            planes,
            chroma,
            layout,
            vectors,
            offsets,
            stats,
            out,
        })
    }

    /// Queues one reading of every cell of the stack.
    pub fn queue(&self, client: &GpuClient) -> Result<(), GpuError> {
        let members: Vec<GpuStackMember> = self
            .lags
            .iter()
            .zip(&self.planes[1..])
            .map(|(lag, plane)| GpuStackMember { lag: *lag, plane })
            .collect();
        let chroma = self.chroma.as_ref().map(|plane| GpuCentreChroma {
            plane,
            layout: ChromaLayout::Yuv420,
        });
        let stack = GpuCellStack {
            frame: self.frame,
            centre: &self.planes[0],
            members: &members,
            chroma,
        };
        let ring = GpuPassRing {
            vectors: &self.vectors,
            offsets: &self.offsets,
            stats: &self.stats,
            layout: &self.layout,
        };

        run_scene_cells(client, &ring, CENTRE_SLOT, &stack, &self.out)
    }
}
