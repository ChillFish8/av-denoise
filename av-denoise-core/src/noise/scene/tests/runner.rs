use cubecl::prelude::*;

use super::reference::HostStack;
use crate::gpu::GpuClient;
use crate::motion::pass::kernels::STATS_CUT;
use crate::motion::pass::ring::{PassRing, RingLayout};
use crate::noise::gpu::FrameGeometry;
use crate::noise::scene::cells::cell_fields::FIELDS;
use crate::noise::scene::cells::{
    CellStack,
    CentreChroma,
    MemberTables,
    StackMember,
    cell_readings_len,
    run_scene_cells,
};
use crate::noise::scene::gpu::{
    GpuCellStack,
    GpuCentreChroma,
    GpuPassRing,
    GpuStackMember,
    run_scene_cells as rust_gpu_run_scene_cells,
};
use crate::noise::tests::gpu::device_align;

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

/// A pass ring holding each member's field and cut flag at its lag from `placement`'s slot.
fn ring_for(client: &Client, stack: &HostStack, placement: RingPlacement) -> PassRing {
    let reach = ring_reach(stack);
    let grid = stack.grid();
    let mut ring = PassRing::new(client, grid, reach, placement.depth);
    let layout = ring.layout();
    let words = HostRing::fill(stack, layout, placement.centre_slot);

    let vector_bytes = i32::as_bytes(&words.vectors);
    let offset_bytes = f32::as_bytes(&words.offsets);
    let stats_bytes = u32::as_bytes(&words.stats);
    ring.vectors = client.create_from_slice(vector_bytes);
    ring.offsets = client.create_from_slice(offset_bytes);
    ring.stats = client.create_from_slice(stats_bytes);

    ring
}

/// Splits `values` into one reading per cell.
fn split_readings(values: &[f32]) -> Readings {
    let (readings, rest) = values.as_chunks::<{ FIELDS as usize }>();
    assert!(rest.is_empty(), "the readings end part way through a cell");

    readings.to_vec()
}

/// Every cell's reading of `stack` from CubeCL, with its centre at `placement`'s slot.
pub(super) fn gpu_cell_readings_at(client: &Client, stack: &HostStack, placement: RingPlacement) -> Readings {
    let ring = ring_for(client, stack, placement);
    let centre_bytes = f32::as_bytes(&stack.centre);
    let centre = client.create_from_slice(centre_bytes);
    let planes: Vec<_> = stack
        .members
        .iter()
        .map(|member| {
            let bytes = f32::as_bytes(&member.plane);
            client.create_from_slice(bytes)
        })
        .collect();
    let members: Vec<StackMember> = stack
        .members
        .iter()
        .zip(&planes)
        .map(|(member, plane)| StackMember {
            lag: member.lag,
            plane,
        })
        .collect();
    let chroma_planes = stack.chroma.as_ref().map(|(samples, layout)| {
        let bytes = f32::as_bytes(samples);
        (client.create_from_slice(bytes), *layout)
    });
    let chroma = chroma_planes.as_ref().map(|(plane, layout)| CentreChroma {
        plane,
        layout: *layout,
    });

    let cell_stack = CellStack {
        width: stack.width,
        height: stack.height,
        centre: &centre,
        members: &members,
        chroma,
    };
    let out_len = cell_readings_len(stack.width, stack.height);
    let out = client.empty(out_len * size_of::<f32>());
    let mut tables = MemberTables::new(placement.depth);
    let centre_slot = placement.centre_slot;
    let launched = run_scene_cells(client, &ring, centre_slot, &cell_stack, &mut tables, &out);
    launched.expect("cell reading failed");

    let bytes = client.read_one(out).expect("readback failed");
    let values = f32::from_bytes(&bytes);

    split_readings(values)
}

/// Every cell's reading of `stack` from CubeCL, with its centre at [CENTRE_SLOT].
pub(super) fn gpu_cell_readings(client: &Client, stack: &HostStack) -> Readings {
    gpu_cell_readings_at(client, stack, RingPlacement::SINGLE)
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
    let stats = client.upload(&words.stats).expect("upload the stats");
    let ring = GpuPassRing {
        vectors: &vectors,
        offsets: &offsets,
        stats: &stats,
        layout: &layout,
    };

    let centre = client.upload(&stack.centre).expect("upload the centre");
    let planes: Vec<_> = stack
        .members
        .iter()
        .map(|member| client.upload(&member.plane).expect("upload a member"))
        .collect();
    let members: Vec<GpuStackMember> = stack
        .members
        .iter()
        .zip(&planes)
        .map(|(member, plane)| GpuStackMember {
            lag: member.lag,
            plane,
        })
        .collect();
    let chroma_plane = stack
        .chroma
        .as_ref()
        .map(|(samples, _)| client.upload(samples).expect("upload the chroma"));
    let chroma_layout = stack.chroma.as_ref().map(|(_, layout)| *layout);
    let chroma = chroma_plane
        .as_ref()
        .zip(chroma_layout)
        .map(|(plane, layout)| GpuCentreChroma { plane, layout });

    let cell_stack = GpuCellStack {
        frame: FrameGeometry {
            width: stack.width,
            height: stack.height,
        },
        centre: &centre,
        members: &members,
        chroma,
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
