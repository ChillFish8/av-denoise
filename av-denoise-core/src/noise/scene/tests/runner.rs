use cubecl::prelude::*;

use super::reference::HostStack;
use crate::motion::pass::kernels::STATS_CUT;
use crate::motion::pass::ring::PassRing;
use crate::noise::scene::cells::cell_fields::FIELDS;
use crate::noise::scene::cells::{
    CellStack,
    CentreChroma,
    MemberTables,
    StackMember,
    cell_readings_len,
    run_scene_cells,
};

/// The ring slot every test centre uses.
pub(super) const CENTRE_SLOT: u32 = 0;

/// The least reach of a test ring, the pass's own floor.
const MIN_REACH: u32 = 2;

/// A pass ring holding each member's field and cut flag at its lag from slot [CENTRE_SLOT].
pub(super) fn ring_for(client: &Client, stack: &HostStack) -> PassRing {
    let furthest = stack
        .members
        .iter()
        .map(|member| member.lag.unsigned_abs())
        .max()
        .unwrap_or(MIN_REACH);
    let reach = furthest.div_ceil(2).max(MIN_REACH);
    let mut ring = PassRing::new(client, stack.grid(), reach, 1);

    let layout = ring.layout().clone();
    let word = size_of::<u32>();
    let mut vectors = vec![0i32; layout.vector_bytes() as usize / word];
    let mut offsets = vec![0.0f32; layout.vector_bytes() as usize / word];
    let mut stats = vec![0u32; layout.stats_bytes() as usize / word];
    for member in &stack.members {
        let vector_base = ring.vector_offset(CENTRE_SLOT, member.lag) / word;
        let stats_base = ring.stats_offset(CENTRE_SLOT, member.lag) / word;
        for (block, (vector, offset)) in member.vectors.iter().zip(&member.offsets).enumerate() {
            let index = vector_base + block * 2;
            vectors[index..index + 2].copy_from_slice(vector);
            offsets[index..index + 2].copy_from_slice(offset);
        }

        stats[stats_base + STATS_CUT as usize] = u32::from(member.cut);
    }

    let vector_bytes = i32::as_bytes(&vectors);
    let offset_bytes = f32::as_bytes(&offsets);
    let stats_bytes = u32::as_bytes(&stats);
    ring.vectors = client.create_from_slice(vector_bytes);
    ring.offsets = client.create_from_slice(offset_bytes);
    ring.stats = client.create_from_slice(stats_bytes);

    ring
}

/// Every cell's reading of `stack` from the GPU, in row order.
pub(super) fn gpu_cell_readings(client: &Client, stack: &HostStack) -> Vec<[f32; FIELDS as usize]> {
    let ring = ring_for(client, stack);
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
    let mut tables = MemberTables::new(1);
    run_scene_cells(client, &ring, CENTRE_SLOT, &cell_stack, &mut tables, &out).expect("cell reading failed");

    let bytes = client.read_one(out).expect("readback failed");
    let values = f32::from_bytes(&bytes);

    let (readings, rest) = values.as_chunks::<{ FIELDS as usize }>();
    assert!(rest.is_empty(), "the readings end part way through a cell");

    readings.to_vec()
}
