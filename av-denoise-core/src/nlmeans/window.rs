use super::buckets::WindowBucket;
use super::window_entries::{
    PAIR_C1,
    PAIR_C2,
    PAIR_REF_C1,
    PAIR_REF_C2,
    SINGLE_C1,
    SINGLE_C2,
    SINGLE_REF_C1,
    SINGLE_REF_C2,
    WindowEntries,
};
use super::{AccumBuffers, ConfidenceViews, NlmGeometry};
use crate::gpu::{GpuBuffer, GpuClient, GpuError, KernelEntry, Launch, WORD_BYTES, check_channels};
use crate::motion::check_frame_slot;
use crate::noise::DERIVED_WORDS;
use crate::tune::sites::WindowCandidate;

/// Window push-constant mode that adds into existing accumulators.
const WINDOW_MODE_ACCUMULATE: u32 = 0;

/// Window push-constant mode that overwrites accumulators without reading them.
const WINDOW_MODE_OVERWRITE: u32 = 1;

/// Window push-constant mode that normalises and writes directly to the output ring slot.
const WINDOW_MODE_FINISH: u32 = 2;

/// How a window kernel writes its sums into the accumulators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowWriteMode {
    /// Adds into the existing accumulator buffers.
    Accumulate,
    /// Writes directly without reading prior accumulator contents.
    Overwrite,
}

impl WindowWriteMode {
    fn push_value(self) -> u32 {
        match self {
            WindowWriteMode::Accumulate => WINDOW_MODE_ACCUMULATE,
            WindowWriteMode::Overwrite => WINDOW_MODE_OVERWRITE,
        }
    }
}

/// Rounds `words` up so the next slot's byte offset meets `alignment_bytes`.
#[cfg(any(test, feature = "bench-api"))]
pub fn aligned_slot_words(words: u32, alignment_bytes: u64) -> u32 {
    let words_per_boundary = alignment_bytes.div_ceil(WORD_BYTES).max(1) as u32;

    words.next_multiple_of(words_per_boundary)
}

/// Which window kernel an entry runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowKind {
    /// The frame weighed against itself, with distances from the input ring.
    Single,
    /// The frame weighed against itself, with distances from a reference ring.
    SingleRef,
    /// A symmetric neighbour pair weighed against the centre frame, with distances from the input
    /// ring.
    Pair,
    /// A symmetric neighbour pair weighed against the centre frame, with distances from a
    /// reference ring.
    PairRef,
}

/// The window entry of `kind` for `channels`, `candidate` and `bucket`.
///
/// Any count past 1 picks the two-channel entry.
pub(crate) fn window_entry(
    kind: WindowKind,
    channels: u32,
    candidate: WindowCandidate,
    bucket: WindowBucket,
) -> &'static KernelEntry {
    let table = entry_table(kind, channels);
    let shape = candidate_slot(candidate);
    let size = bucket_slot(bucket);

    table[shape][size]
}

fn entry_table(kind: WindowKind, channels: u32) -> &'static WindowEntries {
    match (kind, channels) {
        (WindowKind::Single, 1) => &SINGLE_C1,
        (WindowKind::SingleRef, 1) => &SINGLE_REF_C1,
        (WindowKind::Pair, 1) => &PAIR_C1,
        (WindowKind::PairRef, 1) => &PAIR_REF_C1,
        (WindowKind::Single, _) => &SINGLE_C2,
        (WindowKind::SingleRef, _) => &SINGLE_REF_C2,
        (WindowKind::Pair, _) => &PAIR_C2,
        (WindowKind::PairRef, _) => &PAIR_REF_C2,
    }
}

/// The candidate's row in a [WindowEntries] table.
fn candidate_slot(candidate: WindowCandidate) -> usize {
    match candidate {
        WindowCandidate::Block32x8 => 0,
        WindowCandidate::Block32x16 => 1,
        WindowCandidate::Separable32x8 => 2,
        WindowCandidate::Separable32x16 => 3,
        WindowCandidate::Separable16x16 => 4,
    }
}

/// The bucket's column in a [WindowEntries] table.
fn bucket_slot(bucket: WindowBucket) -> usize {
    match bucket {
        WindowBucket::P4R6 => 0,
        WindowBucket::P4R8 => 1,
        WindowBucket::P6R10 => 2,
        WindowBucket::P8R12 => 3,
        WindowBucket::P8R16 => 4,
    }
}

/// The patch and search radii of a window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowRadii {
    /// The patch radius, 0 to 8.
    pub patch_radius: u32,
    /// The search radius, 0 to 8.
    pub search_radius: u32,
}

/// One window launch over a frame of `geometry`, at one candidate's workgroup shape.
///
/// `input` and `reference` are rings of whole frames. The strength is word `h2_field` of the
/// derived buffer `noise`.
#[derive(Clone, Copy)]
pub struct WindowLaunch<'a> {
    /// The workgroup shape and patch sum form.
    pub candidate: WindowCandidate,
    /// The size and channels of each frame.
    pub geometry: NlmGeometry,
    /// The patch and search radii.
    pub radii: WindowRadii,
    /// The ring the weighed pixels come from.
    pub input: &'a GpuBuffer,
    /// The ring the distances are read from, or `None` to read them from `input`.
    pub reference: Option<&'a GpuBuffer>,
    /// The derived noise words.
    pub noise: &'a GpuBuffer,
    /// The ring slot of the centre frame.
    pub frame_t: u32,
    /// The word of `noise` that holds the strength.
    pub h2_field: u32,
}

impl WindowLaunch<'_> {
    /// Queues the frame weighed against itself over the whole search window into `accum`.
    ///
    /// `offsets` holds one noise floor offset per window offset, row-major over the window, as the
    /// spatial or the pilot table does. The zero offset is skipped.
    #[cfg(any(test, feature = "bench-api"))]
    pub fn single(
        &self,
        client: &GpuClient,
        offsets: &GpuBuffer,
        accum: &AccumBuffers,
    ) -> Result<(), GpuError> {
        self.single_mode(client, offsets, accum, WindowWriteMode::Accumulate)
    }

    /// Queues the frame weighed against itself with the given accumulator write `mode`.
    pub fn single_mode(
        &self,
        client: &GpuClient,
        offsets: &GpuBuffer,
        accum: &AccumBuffers,
        mode: WindowWriteMode,
    ) -> Result<(), GpuError> {
        let channels = self.geometry.channels;
        let patch_radius = self.radii.patch_radius;
        let search_radius = self.radii.search_radius;
        let bucket = WindowBucket::for_radii(patch_radius, search_radius)?;
        let kind = match self.reference {
            Some(_) => WindowKind::SingleRef,
            None => WindowKind::Single,
        };
        let entry = window_entry(kind, channels, self.candidate, bucket);
        check_channels(entry, channels)?;
        self.check_rings(entry)?;
        check_h2_field(entry, self.h2_field)?;

        let frame_bytes = self.geometry.frame_words() * WORD_BYTES;
        let pixel_bytes = self.geometry.pixels() * WORD_BYTES;
        let noise_bytes = u64::from(DERIVED_WORDS) * WORD_BYTES;
        let side = u64::from(2 * search_radius + 1);
        let offsets_bytes = side * side * WORD_BYTES;

        let input_range = self.input.whole();
        let accum_range = accum.accum.range(0, frame_bytes);
        let weight_range = accum.weight_sum.range(0, pixel_bytes);
        let max_weight_range = accum.max_weight.range(0, pixel_bytes);
        let noise_range = self.noise.range(0, noise_bytes);
        let offsets_range = offsets.range(0, offsets_bytes);

        let spec = [
            self.geometry.width,
            self.geometry.height,
            patch_radius,
            search_radius,
        ];
        let push = [self.frame_t, self.h2_field, mode.push_value(), 0, 0];
        let push_bytes = bytemuck::cast_slice(&push);
        let groups = self.groups();

        match self.reference {
            Some(reference) => {
                let bindings = [
                    input_range,
                    reference.whole(),
                    accum_range,
                    weight_range,
                    max_weight_range,
                    noise_range,
                    offsets_range,
                ];
                let launch = Launch {
                    kernel: entry,
                    spec: &spec,
                    push: push_bytes,
                    bindings: &bindings,
                    groups,
                };
                client.dispatch(&launch)
            },
            None => {
                let bindings = [
                    input_range,
                    accum_range,
                    weight_range,
                    max_weight_range,
                    noise_range,
                    offsets_range,
                ];
                let launch = Launch {
                    kernel: entry,
                    spec: &spec,
                    push: push_bytes,
                    bindings: &bindings,
                    groups,
                };
                client.dispatch(&launch)
            },
        }
    }

    /// Queues the fused spatial pilot, writing the finished frame into `output_frame` of `output`.
    ///
    /// Binds `output.whole()` and indexes `output_frame` in the shader so odd frame sizes never
    /// violate storage buffer alignment.
    pub fn single_finish(
        &self,
        client: &GpuClient,
        offsets: &GpuBuffer,
        output: &GpuBuffer,
        output_frame: u32,
        wref: f32,
    ) -> Result<(), GpuError> {
        debug_assert!(
            self.reference.is_none(),
            "single_finish only supports the non-reference single window kernel"
        );

        let channels = self.geometry.channels;
        let patch_radius = self.radii.patch_radius;
        let search_radius = self.radii.search_radius;
        let bucket = WindowBucket::for_radii(patch_radius, search_radius)?;
        let entry = window_entry(WindowKind::Single, channels, self.candidate, bucket);
        check_channels(entry, channels)?;
        self.check_rings(entry)?;
        check_h2_field(entry, self.h2_field)?;

        let frame_bytes = self.geometry.frame_words() * WORD_BYTES;
        let output_frames = output.bytes() / frame_bytes;
        check_frame_slot(entry, output_frame, output_frames as u32)?;

        let noise_bytes = u64::from(DERIVED_WORDS) * WORD_BYTES;
        let side = u64::from(2 * search_radius + 1);
        let offsets_bytes = side * side * WORD_BYTES;

        let input_range = self.input.whole();
        let output_range = output.whole();
        let dummy = client.dummy_buffer().whole();
        let noise_range = self.noise.range(0, noise_bytes);
        let offsets_range = offsets.range(0, offsets_bytes);

        let spec = [
            self.geometry.width,
            self.geometry.height,
            patch_radius,
            search_radius,
        ];
        let push = [
            self.frame_t,
            self.h2_field,
            WINDOW_MODE_FINISH,
            wref.to_bits(),
            output_frame,
        ];
        let push_bytes = bytemuck::cast_slice(&push);
        let groups = self.groups();
        let bindings = [
            input_range,
            output_range,
            dummy,
            dummy,
            noise_range,
            offsets_range,
        ];
        let launch = Launch {
            kernel: entry,
            spec: &spec,
            push: push_bytes,
            bindings: &bindings,
            groups,
        };

        client.dispatch(&launch)
    }

    /// Queues a symmetric neighbour pair over the whole search window into `accum`.
    ///
    /// `frames` holds `(frame_fwd, frame_bwd)`. When `confidence` is `None`, both confidence
    /// bindings take the client's dummy buffer and confidence weighting is disabled.
    #[cfg(any(test, feature = "bench-api"))]
    pub fn pair(
        &self,
        client: &GpuClient,
        frames: (u32, u32),
        confidence: Option<ConfidenceViews<'_>>,
        accum: &AccumBuffers,
    ) -> Result<(), GpuError> {
        self.pair_mode(client, frames, confidence, accum, WindowWriteMode::Accumulate)
    }

    /// Queues a symmetric neighbour pair with the given accumulator write `mode`.
    pub fn pair_mode(
        &self,
        client: &GpuClient,
        frames: (u32, u32),
        confidence: Option<ConfidenceViews<'_>>,
        accum: &AccumBuffers,
        mode: WindowWriteMode,
    ) -> Result<(), GpuError> {
        let (frame_fwd, frame_bwd) = frames;
        let channels = self.geometry.channels;
        let patch_radius = self.radii.patch_radius;
        let search_radius = self.radii.search_radius;
        let bucket = WindowBucket::for_radii(patch_radius, search_radius)?;
        let kind = match self.reference {
            Some(_) => WindowKind::PairRef,
            None => WindowKind::Pair,
        };
        let entry = window_entry(kind, channels, self.candidate, bucket);
        check_channels(entry, channels)?;
        self.check_ring_slot(entry, self.frame_t)?;
        self.check_ring_slot(entry, frame_fwd)?;
        self.check_ring_slot(entry, frame_bwd)?;
        check_h2_field(entry, self.h2_field)?;

        let frame_bytes = self.geometry.frame_words() * WORD_BYTES;
        let pixel_bytes = self.geometry.pixels() * WORD_BYTES;
        let noise_bytes = u64::from(DERIVED_WORDS) * WORD_BYTES;
        let dummy = client.dummy_buffer().whole();
        let (conf_fwd, conf_bwd, use_confidence, step, blocks_x, blocks_y) = match confidence {
            Some(views) => (
                views.forward,
                views.backward,
                1_u32,
                views.step,
                views.blocks_x,
                views.blocks_y,
            ),
            None => (dummy, dummy, 0_u32, 1_u32, 1_u32, 1_u32),
        };

        let input_range = self.input.whole();
        let accum_range = accum.accum.range(0, frame_bytes);
        let weight_range = accum.weight_sum.range(0, pixel_bytes);
        let max_weight_range = accum.max_weight.range(0, pixel_bytes);
        let noise_range = self.noise.range(0, noise_bytes);

        let spec = [
            self.geometry.width,
            self.geometry.height,
            patch_radius,
            search_radius,
            use_confidence,
            step,
            blocks_x,
            blocks_y,
        ];
        let push = [
            self.frame_t,
            frame_fwd,
            frame_bwd,
            self.h2_field,
            mode.push_value(),
        ];
        let push_bytes = bytemuck::cast_slice(&push);
        let groups = self.groups();

        match self.reference {
            Some(reference) => {
                let bindings = [
                    input_range,
                    reference.whole(),
                    accum_range,
                    weight_range,
                    max_weight_range,
                    conf_fwd,
                    conf_bwd,
                    noise_range,
                ];
                let launch = Launch {
                    kernel: entry,
                    spec: &spec,
                    push: push_bytes,
                    bindings: &bindings,
                    groups,
                };
                client.dispatch(&launch)
            },
            None => {
                let bindings = [
                    input_range,
                    accum_range,
                    weight_range,
                    max_weight_range,
                    conf_fwd,
                    conf_bwd,
                    noise_range,
                ];
                let launch = Launch {
                    kernel: entry,
                    spec: &spec,
                    push: push_bytes,
                    bindings: &bindings,
                    groups,
                };
                client.dispatch(&launch)
            },
        }
    }

    /// Fails unless `frame_t` is a whole frame of `input` and of `reference` when it is set.
    fn check_rings(&self, entry: &KernelEntry) -> Result<(), GpuError> {
        self.check_ring_slot(entry, self.frame_t)
    }

    /// Fails unless `slot` is a whole frame of `input` and of `reference` when it is set.
    fn check_ring_slot(&self, entry: &KernelEntry, slot: u32) -> Result<(), GpuError> {
        let frame_bytes = self.geometry.frame_words() * WORD_BYTES;
        let input_frames = self.input.bytes() / frame_bytes;
        check_frame_slot(entry, slot, input_frames as u32)?;

        let Some(reference) = self.reference else {
            return Ok(());
        };

        let reference_frames = reference.bytes() / frame_bytes;
        check_frame_slot(entry, slot, reference_frames as u32)
    }

    /// The workgroups that cover the frame, one per block of the candidate's shape.
    fn groups(&self) -> [u32; 3] {
        let (block_x, block_y) = self.candidate.block();
        let groups_x = self.geometry.width.div_ceil(block_x);
        let groups_y = self.geometry.height.div_ceil(block_y);

        [groups_x, groups_y, 1]
    }
}

/// Fails unless `h2_field` is a word of the derived buffer.
fn check_h2_field(entry: &KernelEntry, h2_field: u32) -> Result<(), GpuError> {
    if h2_field < DERIVED_WORDS {
        return Ok(());
    }

    Err(GpuError::LaunchMismatch {
        name: entry.name,
        what: "derived words",
        expected: h2_field as usize + 1,
        got: DERIVED_WORDS as usize,
    })
}
