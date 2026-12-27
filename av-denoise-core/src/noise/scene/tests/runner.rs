use super::reference::HostStack;
use crate::gpu::GpuClient;
use crate::motion::pass::constants::STATS_CUT;
use crate::motion::pass::ring::RingLayout;
use crate::noise::FrameGeometry;
use crate::noise::scene::cells::cell_fields::FIELDS;
use crate::noise::scene::cells::cell_readings_len;
use crate::noise::scene::kernels::{
    CellStack,
    PassRing,
    StackMember,
    run_scene_cells as rust_gpu_run_scene_cells,
};
use crate::noise::tests::device_align;

/// The ring slot every test centre uses.
pub(super) const CENTRE_SLOT: u32 = 0;

/// The least reach of a test ring, the pass's own floor.
const MIN_REACH: u32 = 2;

/// Every cell's reading, in row order.
pub(super) type Readings = Vec<[f32; FIELDS as usize]>;

/// The centre slots of a test ring and the slot a stack's centre sits in.
#[derive(Debug, Clone, Copy)]
pub(super) struct RingPlacement {
    /// The centre slots the ring holds.
    pub depth: u32,
    /// The slot of the stack's centre, below `depth`.
    pub centre_slot: u32,
}

impl RingPlacement {
    /// A ring of one centre slot, [CENTRE_SLOT].
    pub(super) const SINGLE: RingPlacement = RingPlacement {
        depth: 1,
        centre_slot: CENTRE_SLOT,
    };
}

/// The reach of a ring that holds every member of `stack`.
fn ring_reach(stack: &HostStack) -> u32 {
    let furthest = stack
        .members
        .iter()
        .map(|member| member.lag.unsigned_abs())
        .max()
        .unwrap_or(MIN_REACH);

    furthest.div_ceil(2).max(MIN_REACH)
}

/// The words of a pass ring holding each member's field and cut flag at its lag from a centre slot.
struct HostRing {
    /// The ring's whole-pixel vectors.
    vectors: Vec<i32>,
    /// The ring's sub-pixel offsets.
    offsets: Vec<f32>,
    /// The ring's pair stats, with each member's cut flag set.
    stats: Vec<u32>,
}

impl HostRing {
    /// The words of a `layout` ring with `stack`'s members around `centre_slot`.
    fn fill(stack: &HostStack, layout: &RingLayout, centre_slot: u32) -> Self {
        let word = size_of::<u32>();
        let vector_words = layout.vector_bytes() as usize / word;
        let stats_words = layout.stats_bytes() as usize / word;
        let mut vectors = vec![0_i32; vector_words];
        let mut offsets = vec![0.0_f32; vector_words];
        let mut stats = vec![0_u32; stats_words];

        for member in &stack.members {
            let vector_base = layout.vector_offset(centre_slot, member.lag) / word;
            let stats_base = layout.stats_offset(centre_slot, member.lag) / word;
            for (block, (vector, offset)) in member.vectors.iter().zip(&member.offsets).enumerate() {
                let index = vector_base + block * 2;
                vectors[index..index + 2].copy_from_slice(vector);
                offsets[index..index + 2].copy_from_slice(offset);
            }

            stats[stats_base + STATS_CUT as usize] = u32::from(member.cut);
        }

        Self {
            vectors,
            offsets,
            stats,
        }
    }
}

/// Splits `values` into one reading per cell.
fn split_readings(values: &[f32]) -> Readings {
    let (readings, rest) = values.as_chunks::<{ FIELDS as usize }>();
    assert!(rest.is_empty(), "the readings end part way through a cell");

    readings.to_vec()
}

/// Every cell's reading of `stack` from rust-gpu, with its centre at `placement`'s slot.
///
/// The readings start as NaN, so a cell the kernel skips shows up.
pub(super) fn rust_gpu_cell_readings_at(
    client: &GpuClient,
    stack: &HostStack,
    placement: RingPlacement,
) -> Readings {
    let reach = ring_reach(stack);
    let align = device_align(client);
    let grid = stack.grid();
    let layout = RingLayout::new(&grid, reach, placement.depth, align);
    let words = HostRing::fill(stack, &layout, placement.centre_slot);
    let vectors = client.upload(&words.vectors).expect("upload the vectors");
    let offsets = client.upload(&words.offsets).expect("upload the offsets");
    let confidence_words = layout.confidence_bytes() as usize / size_of::<f32>();
    let confidence = client
        .upload(&vec![1.0_f32; confidence_words])
        .expect("upload the confidence");
    let stats = client.upload(&words.stats).expect("upload the stats");
    let ring = PassRing {
        vectors: &vectors,
        offsets: &offsets,
        confidence: &confidence,
        stats: &stats,
        layout: &layout,
    };

    let centre = client.upload(&stack.centre).expect("upload the centre");
    let planes: Vec<_> = stack
        .members
        .iter()
        .map(|member| client.upload(&member.plane).expect("upload a member"))
        .collect();
    let members: Vec<StackMember> = stack
        .members
        .iter()
        .zip(&planes)
        .map(|(member, plane)| StackMember {
            lag: member.lag,
            plane: plane.whole(),
        })
        .collect();

    let cell_stack = CellStack {
        frame: FrameGeometry {
            width: stack.width,
            height: stack.height,
        },
        centre: centre.whole(),
        members: &members,
    };
    let out_len = cell_readings_len(stack.width, stack.height);
    let out_fill = vec![f32::NAN; out_len];
    let out = client.upload(&out_fill).expect("upload the readings");
    let centre_slot = placement.centre_slot;
    let launched = rust_gpu_run_scene_cells(client, &ring, centre_slot, &cell_stack, &out);
    launched.expect("cell reading failed");

    let values: Vec<f32> = client.read(&out).expect("read the readings");

    split_readings(&values)
}

/// Every cell's reading of `stack` from rust-gpu, with its centre at [CENTRE_SLOT].
pub(super) fn rust_gpu_cell_readings(client: &GpuClient, stack: &HostStack) -> Readings {
    rust_gpu_cell_readings_at(client, stack, RingPlacement::SINGLE)
}
