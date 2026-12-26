use crate::seq_header::SequenceHeader;

pub(crate) const NUM_REF_FRAMES: usize = 8;
pub(crate) const REFS_PER_FRAME: usize = 7;
pub(crate) const PRIMARY_REF_NONE: usize = 7;
pub(crate) const WARPEDMODEL_PREC_BITS: i32 = 16;

const LAST_FRAME: usize = 0;
const LAST2_FRAME: usize = 1;
const LAST3_FRAME: usize = 2;
const GOLDEN_FRAME: usize = 3;
const BWDREF_FRAME: usize = 4;
const ALTREF2_FRAME: usize = 5;
const ALTREF_FRAME: usize = 6;

/// AV1 coded frame type (AV1 §6.8.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FrameType {
    Key,
    Inter,
    IntraOnly,
    Switch,
}

impl FrameType {
    pub(crate) fn from_u32(val: u32) -> Self {
        match val & 3 {
            0 => Self::Key,
            1 => Self::Inter,
            2 => Self::IntraOnly,
            _ => Self::Switch,
        }
    }

    pub(crate) fn is_intra(self) -> bool {
        matches!(self, Self::Key | Self::IntraOnly)
    }
}

/// Identifies a coded frame header OBU within an IVF stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct FrameLocation {
    pub(crate) tu_idx: usize,
    pub(crate) obu_idx: usize,
}

/// Saved AV1 §5.9.14 segmentation feature table for inheritance via `primary_ref_frame`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SavedSegmentation {
    pub(crate) feature_enabled: [[bool; 8]; 8],
    pub(crate) feature_data: [[i16; 8]; 8],
}

/// Default identity global motion parameter matrix (`[0, 0, 1<<16, 0, 0, 1<<16]` per ref).
pub(crate) fn identity_gm_params() -> [[i32; 6]; REFS_PER_FRAME] {
    let id = [0, 0, 1 << WARPEDMODEL_PREC_BITS, 0, 0, 1 << WARPEDMODEL_PREC_BITS];
    [id; REFS_PER_FRAME]
}

/// State stored per AV1 reference frame slot (`0..8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RefSlot {
    pub(crate) valid: bool,
    pub(crate) frame_type: FrameType,
    pub(crate) order_hint: u32,
    pub(crate) frame_id: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) upscaled_width: u32,
    pub(crate) render_width: u32,
    pub(crate) render_height: u32,
    pub(crate) segmentation: SavedSegmentation,
    pub(crate) gm_params: [[i32; 6]; REFS_PER_FRAME],
    pub(crate) owner: Option<FrameLocation>,
}

impl Default for RefSlot {
    fn default() -> Self {
        Self {
            valid: false,
            frame_type: FrameType::Key,
            order_hint: 0,
            frame_id: 0,
            width: 0,
            height: 0,
            upscaled_width: 0,
            render_width: 0,
            render_height: 0,
            segmentation: SavedSegmentation::default(),
            gm_params: identity_gm_params(),
            owner: None,
        }
    }
}

/// AV1 8-slot decoded picture buffer metadata tracker.
#[derive(Debug, Clone, Default)]
pub(crate) struct RefSlots {
    slots: [RefSlot; NUM_REF_FRAMES],
}

impl RefSlots {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn slot(&self, idx: usize) -> &RefSlot {
        &self.slots[idx & 7]
    }

    /// Updates all slots whose corresponding bit is set in `refresh_frame_flags`.
    pub(crate) fn refresh(&mut self, refresh_frame_flags: u8, state: &RefSlot) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if ((refresh_frame_flags >> i) & 1) != 0 {
                *slot = *state;
            }
        }
    }

    /// Copies slot `idx` into all 8 slots (AV1 §5.9.2 / §7.20 `show_existing_frame` of a keyframe).
    pub(crate) fn refresh_all_from(&mut self, idx: usize) {
        let state = self.slots[idx & 7];
        self.slots.fill(state);
    }
}

/// AV1 §5.9.3 `get_relative_dist(a, b)` signed modular order-hint distance.
pub(crate) fn get_relative_dist(a: u32, b: u32, order_hint_bits: u8) -> i32 {
    if order_hint_bits == 0 {
        return 0;
    }
    let diff = (a as i32).wrapping_sub(b as i32);
    let half_range = 1i32 << (order_hint_bits - 1);
    (diff & (half_range - 1)) - (diff & half_range)
}

/// AV1 §7.8 `set_frame_refs()` short-signaling reference frame assignment.
pub(crate) fn set_frame_refs(
    seq: &SequenceHeader,
    ref_order_hint: &[u32; NUM_REF_FRAMES],
    order_hint: u32,
    last_frame_idx: usize,
    gold_frame_idx: usize,
) -> [usize; REFS_PER_FRAME] {
    let mut ref_frame_idx = [usize::MAX; REFS_PER_FRAME];
    let mut used_frame = [false; NUM_REF_FRAMES];

    ref_frame_idx[LAST_FRAME] = last_frame_idx & 7;
    used_frame[last_frame_idx & 7] = true;
    ref_frame_idx[GOLDEN_FRAME] = gold_frame_idx & 7;
    used_frame[gold_frame_idx & 7] = true;

    let cur_frame_hint = if seq.order_hint_bits > 0 {
        1i32 << (seq.order_hint_bits - 1)
    } else {
        0
    };

    let mut shifted = [0i32; NUM_REF_FRAMES];
    for (i, sh) in shifted.iter_mut().enumerate() {
        *sh = cur_frame_hint + get_relative_dist(ref_order_hint[i], order_hint, seq.order_hint_bits);
    }

    if let Some(slot) = find_latest_backward(&shifted, &used_frame, cur_frame_hint) {
        ref_frame_idx[ALTREF_FRAME] = slot;
        used_frame[slot] = true;
    }

    if let Some(slot) = find_earliest_backward(&shifted, &used_frame, cur_frame_hint) {
        ref_frame_idx[BWDREF_FRAME] = slot;
        used_frame[slot] = true;
    }

    if let Some(slot) = find_earliest_backward(&shifted, &used_frame, cur_frame_hint) {
        ref_frame_idx[ALTREF2_FRAME] = slot;
        used_frame[slot] = true;
    }

    const REF_LIST: [usize; 5] = [
        LAST2_FRAME,
        LAST3_FRAME,
        BWDREF_FRAME,
        ALTREF2_FRAME,
        ALTREF_FRAME,
    ];
    for rf in REF_LIST {
        if ref_frame_idx[rf] == usize::MAX
            && let Some(slot) = find_latest_forward(&shifted, &used_frame, cur_frame_hint)
        {
            ref_frame_idx[rf] = slot;
            used_frame[slot] = true;
        }
    }

    let mut earliest = 0usize;
    let mut earliest_hint = shifted[0];
    for (i, &hint) in shifted.iter().enumerate().skip(1) {
        if hint < earliest_hint {
            earliest_hint = hint;
            earliest = i;
        }
    }

    for slot in &mut ref_frame_idx {
        if *slot == usize::MAX {
            *slot = earliest;
        }
    }

    ref_frame_idx
}

fn find_latest_backward(
    shifted: &[i32; NUM_REF_FRAMES],
    used: &[bool; NUM_REF_FRAMES],
    cur_frame_hint: i32,
) -> Option<usize> {
    let mut best: Option<(usize, i32)> = None;
    for i in 0..NUM_REF_FRAMES {
        if !used[i] && shifted[i] >= cur_frame_hint && best.is_none_or(|(_, h)| shifted[i] >= h) {
            best = Some((i, shifted[i]));
        }
    }

    best.map(|(i, _)| i)
}

fn find_earliest_backward(
    shifted: &[i32; NUM_REF_FRAMES],
    used: &[bool; NUM_REF_FRAMES],
    cur_frame_hint: i32,
) -> Option<usize> {
    let mut best: Option<(usize, i32)> = None;
    for i in 0..NUM_REF_FRAMES {
        if !used[i] && shifted[i] >= cur_frame_hint && best.is_none_or(|(_, h)| shifted[i] < h) {
            best = Some((i, shifted[i]));
        }
    }

    best.map(|(i, _)| i)
}

fn find_latest_forward(
    shifted: &[i32; NUM_REF_FRAMES],
    used: &[bool; NUM_REF_FRAMES],
    cur_frame_hint: i32,
) -> Option<usize> {
    let mut best: Option<(usize, i32)> = None;
    for i in 0..NUM_REF_FRAMES {
        if !used[i] && shifted[i] < cur_frame_hint && best.is_none_or(|(_, h)| shifted[i] >= h) {
            best = Some((i, shifted[i]));
        }
    }

    best.map(|(i, _)| i)
}
