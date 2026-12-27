use anyhow::Context;

use super::noise::measures_noise;
use super::ring::{NoopRingHooks, RingHooks};
use super::{FrameFront, FrontParams, MotionChroma};
use crate::engine::SampleFormat;
use crate::engine::align::StorageAlign;
use crate::engine::io::{IngestTarget, ingest};
use crate::engine::timing::timed;
use crate::gpu::{GpuBuffer, GpuClient, GpuError, WORD_BYTES};
use crate::motion::pass::ring::pass_reach;
use crate::motion::pyramid::run_pyramid_build;
use crate::motion::{self, MotionCtx};
use crate::noise::NOISE_WINDOW_RADIUS;

/// The frames the look-ahead of a front with a `temporal_radius` window holds before releasing the
/// oldest into the frame ring.
///
/// The extra frame past `NOISE_WINDOW_RADIUS + temporal_radius` keeps the next centre's full
/// scene-fit window recorded one frame early so prefetch overlaps GPU work.
pub(crate) const fn lookahead_frames(temporal_radius: u32) -> u32 {
    let noise_window = NOISE_WINDOW_RADIUS + temporal_radius + 1;
    let pass_window = 2 * pass_reach(temporal_radius) + 1;
    if pass_window > noise_window {
        return pass_window;
    }

    noise_window
}

/// The frames a push waits in the look-ahead of a front built from `params`.
pub(crate) fn lookahead_depth_for(params: &FrontParams) -> usize {
    if measures_noise(params) {
        let frames = lookahead_frames(params.temporal_radius);
        frames as usize
    } else {
        0
    }
}

/// A ring of the newest pushed frames, which the noise is read from before they enter the frame
/// ring.
pub(crate) struct LookAhead {
    /// The held frames, one slot per frame in the frame ring's layout.
    pub(super) input: GpuBuffer,
    /// How many frames the look-ahead holds.
    pub(super) frames: u32,
    /// The luma pyramid of each held frame, present when the front refines the luma pass's motion.
    pyramid: Option<GpuBuffer>,
    /// One single-slot table per held slot, so a refine can name any held frame as its neighbour.
    pub(super) slot_tables: Vec<GpuBuffer>,
    /// Frames pushed since the stream started.
    pub(super) pushed: u32,
    /// Frames released into the frame ring since the stream started.
    released: u32,
    /// Frames whose noise reading is recorded since the stream started.
    pub(super) read: u32,
}

impl LookAhead {
    /// The look-ahead of a front with `frame_bytes` per frame, holding `frames` frames.
    pub(super) fn new(client: &GpuClient, frame_bytes: u64, frames: u32) -> Result<Self, GpuError> {
        let total_bytes = frame_bytes * u64::from(frames);
        let input = client.alloc(total_bytes)?;

        Ok(Self {
            input,
            frames,
            pyramid: None,
            slot_tables: Vec::new(),
            pushed: 0,
            released: 0,
            read: 0,
        })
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

    pub(super) fn pyramid(&self) -> &GpuBuffer {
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
        client: &GpuClient,
        width: u32,
        height: u32,
        align: StorageAlign,
    ) -> Result<(), GpuError> {
        let pyramid = pyramid_ring(client, width, height, align, self.frames)?;
        self.pyramid = Some(pyramid);

        if self.slot_tables.is_empty() {
            let tables = slot_tables(client, self.frames)?;
            self.slot_tables = tables;
        }

        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn buffers_for_test(&self) -> Vec<(&'static str, Option<&GpuBuffer>)> {
        vec![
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
fn pyramid_ring(
    client: &GpuClient,
    width: u32,
    height: u32,
    align: StorageAlign,
    frames: u32,
) -> Result<GpuBuffer, GpuError> {
    let pyramid_pixels = motion::pyramid_pixels_per_frame(width, height, 1, align) as u64;
    let pyramid_bytes = pyramid_pixels * u64::from(frames) * WORD_BYTES;

    client.alloc(pyramid_bytes)
}

/// One single-slot table for each of `frames` held slots.
fn slot_tables(client: &GpuClient, frames: u32) -> Result<Vec<GpuBuffer>, GpuError> {
    let mut tables = Vec::with_capacity(frames as usize);
    for slot in 0..frames {
        let entry = [slot];
        let buffer = client.upload_read_only(&entry)?;
        tables.push(buffer);
    }

    Ok(tables)
}

impl FrameFront {
    /// Pushes `planes` into the look-ahead, releasing its oldest frame first when it is full.
    pub(super) fn push_into_lookahead(
        &mut self,
        planes: &[GpuBuffer],
        format: SampleFormat,
        chroma: Option<MotionChroma<'_>>,
        hooks: &mut impl RingHooks,
    ) -> Result<(), anyhow::Error> {
        let lookahead = self.lookahead();
        let frames = lookahead.frames;
        if lookahead.held() == frames {
            self.release_oldest(hooks)?;
        }

        let frame = self.lookahead().pushed;
        if frame == 0 {
            self.clear_shared_readings();
        }

        let slot = self.lookahead().slot(frame);
        let pixels = self.width * self.height;
        let channels = self.params.channels.count();
        let frame_len = pixels * channels;
        let offset = slot * frame_len;
        let input = self.lookahead().input.clone();
        let target = IngestTarget {
            ring: &input,
            offset,
            pixels,
            channels,
            bias: self.params.channels.float_bias(),
        };

        ingest(&self.client, planes, format, &self.placeholder, target)?;
        self.feed_motion_pass(&input, offset, chroma)?;

        if let Some(scene) = self.scene.as_mut() {
            if frame == 0 {
                let bit_depth = format_bit_depth(format);
                scene.set_bit_depth(bit_depth);
            }

            let stream_frame = u64::from(frame);
            scene.store_plane(&self.client, &input, offset, stream_frame)?;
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
    pub(crate) fn release_held_frame(&mut self) -> Result<bool, anyhow::Error> {
        let mut hooks = NoopRingHooks;
        self.release_held_frame_with(&mut hooks)
    }

    /// Records the readings of every frame the look-ahead still holds unread, then releases its
    /// oldest frame into the next frame-ring slot.
    pub(crate) fn release_held_frame_with(
        &mut self,
        hooks: &mut impl RingHooks,
    ) -> Result<bool, anyhow::Error> {
        let Some(lookahead) = self.lookahead.as_ref() else {
            return Ok(false);
        };

        if lookahead.held() == 0 {
            return Ok(false);
        }

        let newest = lookahead.pushed - 1;
        self.read_pass_frames_through(newest)?;
        if let Some(scene) = self.scene.as_mut() {
            scene.finish_input(u64::from(newest));
        }
        self.release_oldest(hooks)?;

        Ok(true)
    }

    /// Moves the oldest held frame into the next frame-ring slot and runs its per-frame stages.
    fn release_oldest(&mut self, hooks: &mut impl RingHooks) -> Result<(), anyhow::Error> {
        let lookahead = self.lookahead();
        let frame = lookahead.released;
        debug_assert_eq!(
            frame as usize, self.real_pushes,
            "frames leave the look-ahead in stream order"
        );

        if lookahead.read <= frame {
            self.read_pass_frames_through(frame)?;
        }

        let lookahead = self.lookahead();
        let source = lookahead.input.clone();
        let source_slot = lookahead.slot(frame) as usize;
        let total_frames = self.params.total_frames() as usize;
        let slot = self.ring_head % total_frames;
        let input_buf = self.input_buf.clone();
        let client = self.client.clone();

        timed(&client, self, move |front| {
            front.copy_frame_into_slot(&input_buf, slot, &source, source_slot)?;
            front.mirror_search_slot(slot)
        })?;

        self.lookahead_mut().released += 1;
        self.run_post_upload_stages(slot, hooks)
    }

    /// The frames the look-ahead holds, 0 for a front without one.
    pub(crate) fn held_frames(&self) -> usize {
        self.lookahead
            .as_ref()
            .map_or(0, |lookahead| lookahead.held() as usize)
    }

    /// The frames a push waits in the look-ahead before it enters the frame ring.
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

    /// Reads and records the noise of stream frame `frame`, just written to the look-ahead.
    fn read_lookahead_noise(&self, frame: u32) -> Result<(), anyhow::Error> {
        let lookahead = self.lookahead();
        let input = &lookahead.input;
        let slot = lookahead.slot(frame);

        self.noise.queue_spatial_stats(input, slot)?;
        self.noise.queue_reading(slot)?;
        self.noise.record_reading(slot, frame)?;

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
