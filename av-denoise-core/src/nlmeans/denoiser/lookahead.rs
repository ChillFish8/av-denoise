use anyhow::Context;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::NlmDenoiser;
use super::noise::measures_noise;
use crate::engine::align::StorageAlign;
use crate::engine::timing::timed;
use crate::engine::{DevicePlane, IngestTarget, SampleFormat, ingest};
use crate::motion::pass::ring::pass_reach;
use crate::motion::{self, MotionCtx, run_pyramid_build};
use crate::nlmeans::params::NlmParams;
use crate::noise::NOISE_WINDOW_RADIUS;

/// The frames the look-ahead of a front with a `temporal_radius` window holds before releasing the
/// oldest into the frame ring.
///
/// A frame's noise window reaches [NOISE_WINDOW_RADIUS] frames ahead of it, and the frame enters the
/// ring `temporal_radius` frames before its own window runs. On the motion pass a frame is read once
/// the pass centred on it has run, which takes the pass's whole window of frames at a stream's head.
pub(crate) const fn lookahead_frames(temporal_radius: u32) -> u32 {
    let noise_window = NOISE_WINDOW_RADIUS + temporal_radius;
    let pass_window = 2 * pass_reach(temporal_radius) + 1;
    if pass_window > noise_window {
        return pass_window;
    }

    noise_window
}

/// The frames a push waits in the look-ahead of a front built from `params`.
///
/// It is [lookahead_frames] for a front that measures the noise and 0 otherwise.
pub(crate) fn lookahead_depth_for(params: &NlmParams) -> usize {
    if measures_noise(params) {
        let frames = lookahead_frames(params.temporal_radius);
        frames as usize
    } else {
        0
    }
}

/// A ring of the newest pushed frames, which the noise is read from before they enter the frame
/// ring.
///
/// Each frame's noise is read against a neighbour frame and the reading is recorded. Without motion
/// compensation a frame is read as it is pushed, against the frame before it. A front on the motion
/// pass reads each frame against the frame after it, along the pass's motion, once the pass has
/// searched that pair. A frame enters the frame ring [lookahead_frames] pushes later, so every frame
/// a noise window reaches is read by then.
pub(crate) struct LookAhead {
    /// The held frames, one slot per frame in the frame ring's layout.
    pub(super) input: Handle,
    /// How many frames the look-ahead holds.
    pub(super) frames: u32,
    /// The luma pyramid of each held frame, present when the front refines the luma pass's motion.
    pyramid: Option<Handle>,
    /// One single-slot table per held slot, so a refine can name any held frame as its neighbour.
    pub(super) slot_tables: Vec<Handle>,
    /// Frames pushed since the stream started.
    pub(super) pushed: u32,
    /// Frames released into the frame ring since the stream started.
    released: u32,
    /// Frames whose noise reading is recorded since the stream started.
    pub(super) read: u32,
}

impl LookAhead {
    /// The look-ahead of a front with `frame_bytes` per frame, holding `frames` frames.
    pub(super) fn new(client: &Client, frame_bytes: usize, frames: u32) -> Self {
        let input = client.empty(frame_bytes * frames as usize);

        Self {
            input,
            frames,
            pyramid: None,
            slot_tables: Vec::new(),
            pushed: 0,
            released: 0,
            read: 0,
        }
    }

    /// The frames pushed but not yet released.
    pub(super) fn held(&self) -> u32 {
        self.pushed - self.released
    }

    /// The look-ahead slot of stream frame `frame`.
    pub(super) fn slot(&self, frame: u32) -> u32 {
        frame % self.frames
    }

    /// Whether the look-ahead holds a pyramid of each frame.
    pub(super) fn has_pyramid(&self) -> bool {
        self.pyramid.is_some()
    }

    pub(super) fn pyramid(&self) -> &Handle {
        self.pyramid
            .as_ref()
            .expect("the look-ahead has a pyramid on a front refining the luma pass's motion")
    }

    pub(super) fn reset(&mut self) {
        self.pushed = 0;
        self.released = 0;
        self.read = 0;
    }

    /// Adds a pyramid ring that holds only the full-resolution level of each frame.
    pub(super) fn keep_one_pyramid_level(
        &mut self,
        client: &Client,
        width: u32,
        height: u32,
        align: StorageAlign,
    ) {
        let pyramid = pyramid_ring(client, width, height, align, self.frames);
        self.pyramid = Some(pyramid);

        if self.slot_tables.is_empty() {
            self.slot_tables = slot_tables(client, self.frames);
        }
    }

    /// The look-ahead's buffers by the names the buffer sizes list them under.
    #[cfg(all(test, any(feature = "vulkan", feature = "metal")))]
    pub(crate) fn buffers_for_test(&self) -> [(&'static str, Option<&Handle>); 2] {
        [
            ("noise look-ahead ring", Some(&self.input)),
            ("look-ahead pyramid ring", self.pyramid.as_ref()),
        ]
    }
}

/// The bit depth of frames pushed in `format`, 8 for float frames.
fn format_bit_depth(format: SampleFormat) -> u32 {
    match format {
        SampleFormat::U16 { depth } => u32::from(depth),
        SampleFormat::U8 | SampleFormat::F32 => 8,
    }
}

/// The full-resolution pyramid level for each of `frames` held frames.
fn pyramid_ring(client: &Client, width: u32, height: u32, align: StorageAlign, frames: u32) -> Handle {
    let pyramid_pixels = motion::pyramid_pixels_per_frame(width, height, 1, align);
    let pyramid_bytes = pyramid_pixels * frames as usize * size_of::<f32>();

    client.empty(pyramid_bytes)
}

/// One single-slot table for each of `frames` held slots.
fn slot_tables(client: &Client, frames: u32) -> Vec<Handle> {
    (0..frames)
        .map(|slot| {
            let table = [slot];
            let table_bytes = u32::as_bytes(&table);
            client.create_from_slice(table_bytes)
        })
        .collect()
}

impl NlmDenoiser {
    /// Pushes `planes` into the look-ahead, releasing its oldest frame first when it is full.
    pub(super) fn push_into_lookahead(
        &mut self,
        planes: &[DevicePlane<'_>],
        format: SampleFormat,
    ) -> Result<(), anyhow::Error> {
        let lookahead = self.lookahead();
        let frames = lookahead.frames;
        if lookahead.held() == frames {
            self.release_oldest()?;
        }

        let frame = self.lookahead().pushed;
        if frame == 0 {
            self.clear_shared_readings();
        }

        let slot = self.lookahead().slot(frame);
        let pixels = self.width * self.height;
        let channels = self.params.channels.count();
        let frame_len = pixels * channels;
        let input_len = frames as usize * frame_len as usize;
        let input = self.lookahead().input.clone();
        let target = IngestTarget {
            ring: &input,
            ring_len: input_len,
            offset: slot * frame_len,
            pixels,
            channels,
            bias: self.params.channels.float_bias(),
        };

        ingest(&self.client, planes, format, &self.placeholder, target);
        self.feed_motion_pass(&input, input_len, slot * frame_len)?;

        if let Some(scene) = self.scene.as_mut() {
            if frame == 0 {
                let bit_depth = format_bit_depth(format);
                scene.set_bit_depth(bit_depth);
            }

            let offset = slot * frame_len;
            let stream_frame = u64::from(frame);
            scene.store_plane(&self.client, &input, input_len, offset, stream_frame);
        }

        if self.groups_on_motion_pass() {
            return self.push_onto_pass_lookahead(frame);
        }

        let client = self.client.clone();
        timed(&client, self, move |front| front.read_lookahead_noise(frame))?;

        self.lookahead_mut().pushed += 1;
        self.lookahead_mut().read += 1;

        Ok(())
    }

    /// Records the readings of every frame the look-ahead still holds unread, then releases its
    /// oldest frame into the next frame-ring slot.
    ///
    /// It runs at a stream's end, once no frame follows. Returns `false` when the look-ahead holds
    /// nothing.
    pub(crate) fn release_held_frame(&mut self) -> Result<bool, anyhow::Error> {
        let Some(lookahead) = self.lookahead.as_ref() else {
            return Ok(false);
        };

        if lookahead.held() == 0 {
            return Ok(false);
        }

        let newest = lookahead.pushed - 1;
        self.read_pass_frames_through(newest)?;
        self.release_oldest()?;

        Ok(true)
    }

    /// Moves the oldest held frame into the next frame-ring slot and runs its per-frame stages.
    fn release_oldest(&mut self) -> Result<(), anyhow::Error> {
        let lookahead = self.lookahead();
        let frame = lookahead.released;
        debug_assert_eq!(
            frame as usize, self.real_pushes,
            "frames leave the look-ahead in stream order"
        );

        // A frame leaves only once read, which on the motion pass can take reading it early.
        if lookahead.read <= frame {
            self.read_pass_frames_through(frame)?;
        }

        let lookahead = self.lookahead();
        let source = lookahead.input.clone();
        let source_slot = lookahead.slot(frame) as usize;
        let held_slots = lookahead.frames as usize;
        let total_frames = self.params.total_frames() as usize;
        let slot = self.ring_head % total_frames;
        let input_buf = self.input_buf.clone();
        let client = self.client.clone();

        timed(&client, self, move |front| {
            front.copy_frame_into_slot(&input_buf, slot, &source, source_slot, held_slots);
            front.mirror_search_slot(slot);
        });

        self.lookahead_mut().released += 1;
        self.run_post_upload_stages(slot)
    }

    /// The frames the look-ahead holds, 0 for a front without one.
    pub(crate) fn held_frames(&self) -> usize {
        self.lookahead
            .as_ref()
            .map_or(0, |lookahead| lookahead.held() as usize)
    }

    /// The frames a push waits in the look-ahead before it enters the frame ring.
    ///
    /// It is 0 for a front that does not measure the noise.
    pub(crate) fn lookahead_depth(&self) -> usize {
        self.lookahead
            .as_ref()
            .map_or(0, |lookahead| lookahead.frames as usize)
    }

    pub(super) fn lookahead(&self) -> &LookAhead {
        self.lookahead
            .as_ref()
            .expect("a front that measures the noise has a look-ahead")
    }

    pub(super) fn lookahead_mut(&mut self) -> &mut LookAhead {
        self.lookahead
            .as_mut()
            .expect("a front that measures the noise has a look-ahead")
    }

    /// Reads and records the noise of stream frame `frame`, just written to the look-ahead, against
    /// the frame before it as it stands.
    ///
    /// A stream's first frame has nothing before it, so it keeps only its Immerkær values. Each
    /// reading also pools into the colour cells, on a front that measures them.
    fn read_lookahead_noise(&self, frame: u32) -> Result<(), anyhow::Error> {
        let lookahead = self.lookahead();
        let input = &lookahead.input;
        let slot = lookahead.slot(frame);
        let previous = frame.checked_sub(1).map(|previous| lookahead.slot(previous));

        self.noise.queue_stats(input, slot, previous)?;
        self.noise.queue_reading(slot)?;
        self.noise.queue_colour_cells(slot, frame)?;
        self.noise.record_reading(slot, frame);

        Ok(())
    }

    pub(super) fn build_lookahead_pyramid(
        &self,
        motion_ctx: &MotionCtx,
        slot: u32,
    ) -> Result<(), anyhow::Error> {
        let lookahead = self.lookahead();
        let pyramid = lookahead.pyramid();

        run_pyramid_build(
            &self.client,
            motion_ctx,
            self.width,
            self.height,
            lookahead.frames,
            slot,
            &lookahead.input,
            pyramid,
            self.params.channels.count(),
        )
        .context("look-ahead pyramid build dispatch failed")
    }
}
