use cubecl::prelude::*;

pub use crate::collab::constants::{
    Centre,
    CollabVariant,
    GROUP_LANES,
    TRANSPOSE_REGION_FLOATS,
    Walk,
    tile_height,
    tile_width,
};
use crate::collab::needs_warp_uniform_search;

impl CollabVariant {
    /// The untuned variant on `client`'s runtime.
    pub fn for_client(client: &Client) -> CollabVariant {
        let uniform_only = needs_warp_uniform_search(client);
        CollabVariant::baseline_for(uniform_only)
    }
}
