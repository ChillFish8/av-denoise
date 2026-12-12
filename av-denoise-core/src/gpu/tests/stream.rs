use std::collections::HashSet;

use crate::gpu::GpuApi;
use crate::gpu::parity::{FieldBound, assert_bits_eq, assert_field_parity, assert_fma_field_parity};

/// Where one push lands in a [FrameRing].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RingSlot {
    /// The slot the push is written to.
    pub(crate) slot: u32,
    /// The slot of the push before it, `None` for the first push of a stream.
    pub(crate) previous: Option<u32>,
}

/// A host ring of `slots` frames, which each push writes into the next slot.
pub(crate) struct FrameRing {
    /// The frames the ring holds.
    pub(crate) slots: u32,
    /// The samples of one frame.
    frame_len: usize,
    /// Every slot's samples, slot after slot.
    samples: Vec<f32>,
    /// The pushes since the stream started.
    pushed: u32,
}

impl FrameRing {
    /// A zeroed ring of `slots` frames of `frame_len` samples.
    pub(crate) fn new(slots: u32, frame_len: usize) -> Self {
        let samples = vec![0.0_f32; frame_len * slots as usize];

        Self {
            slots,
            frame_len,
            samples,
            pushed: 0,
        }
    }

    /// Writes `frame` into the next slot.
    ///
    /// The first push of a stream lands in slot 0 and has no previous slot.
    pub(crate) fn push(&mut self, frame: &[f32]) -> RingSlot {
        assert_eq!(frame.len(), self.frame_len, "one frame's samples");

        let slot = self.pushed % self.slots;
        let previous = (self.pushed > 0).then_some((slot + self.slots - 1) % self.slots);

        let start = slot as usize * self.frame_len;
        let end = start + self.frame_len;
        self.samples[start..end].copy_from_slice(frame);
        self.pushed += 1;

        RingSlot { slot, previous }
    }

    /// Starts a new stream, so the next push lands in slot 0 with no previous slot.
    pub(crate) fn reset(&mut self) {
        self.pushed = 0;
    }

    /// Every slot's samples, slot after slot.
    pub(crate) fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// The pushes since the stream started.
    pub(crate) fn pushed(&self) -> u32 {
        self.pushed
    }
}

/// One backend's run of a stateful stream, which a twin on the other backend must match.
pub(crate) trait StreamTwin {
    /// Pushes `frame` and queues everything the stream runs for it.
    fn push(&mut self, frame: &[f32]) -> Result<(), anyhow::Error>;

    /// Starts a new stream.
    fn reset(&mut self);

    /// Reads back every word the twins compare, in the order of their [FieldLayout]s.
    fn read(&self) -> Vec<u32>;
}

/// How the words of one [FieldLayout] compare.
#[derive(Debug, Clone, Copy)]
pub(crate) enum FieldKind {
    /// `f32` records of this many words, compared with [assert_field_parity].
    Floats(u32),
    /// `f32` records of one word per bound, compared with [assert_fma_field_parity].
    #[expect(dead_code, reason = "retained for bounded float stream comparisons")]
    FmaFloats(&'static [FieldBound]),
    /// Integer words, compared bit for bit on every API.
    Bits,
}

/// One run of words in what a [StreamTwin] reads back.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FieldLayout {
    /// The name a mismatch is reported under.
    pub(crate) name: &'static str,
    /// The words the run holds.
    pub(crate) words: usize,
    /// How the words compare.
    pub(crate) kind: FieldKind,
}

/// Pushes `frames` through both twins and compares what they read back after every push.
///
/// Both twins reset before each push `resets` names. A mismatch panics with the first push that
/// differs and the name of its field.
pub(crate) fn run_twins(
    api: GpuApi,
    reference: &mut dyn StreamTwin,
    rust_gpu: &mut dyn StreamTwin,
    frames: &[Vec<f32>],
    resets: &[usize],
    fields: &[FieldLayout],
) {
    let names: HashSet<&str> = fields.iter().map(|field| field.name).collect();
    assert_eq!(names.len(), fields.len(), "every field has a name of its own");

    for (push, frame) in frames.iter().enumerate() {
        if resets.contains(&push) {
            reference.reset();
            rust_gpu.reset();
        }

        push_twin(reference, "reference", push, frame);
        push_twin(rust_gpu, "rust-gpu", push, frame);

        let expected = reference.read();
        let got = rust_gpu.read();
        assert_push_parity(api, push, &expected, &got, fields);
    }
}

fn push_twin(twin: &mut dyn StreamTwin, side: &str, push: usize, frame: &[f32]) {
    let pushed = twin.push(frame);

    if let Err(error) = pushed {
        panic!("push {push} fails on {side}: {error:#}");
    }
}

/// Compares the words of one push, field by field.
fn assert_push_parity(api: GpuApi, push: usize, expected: &[u32], got: &[u32], fields: &[FieldLayout]) {
    let words: usize = fields.iter().map(|field| field.words).sum();
    assert_eq!(expected.len(), words, "push {push}: the reference twin's words");
    assert_eq!(got.len(), words, "push {push}: the rust-gpu twin's words");

    let mut start = 0;
    for field in fields {
        let end = start + field.words;
        let label = format!("push {push} {}", field.name);
        let expected_words = &expected[start..end];
        let got_words = &got[start..end];

        match field.kind {
            FieldKind::Bits => assert_bits_eq(&label, expected_words, got_words),
            FieldKind::Floats(record) => {
                let expected_values = as_floats(expected_words);
                let got_values = as_floats(got_words);
                assert_field_parity(api, &label, &expected_values, &got_values, record);
            },
            FieldKind::FmaFloats(bounds) => {
                let expected_values = as_floats(expected_words);
                let got_values = as_floats(got_words);
                assert_fma_field_parity(api, &label, &expected_values, &got_values, bounds);
            },
        }

        start = end;
    }
}

fn as_floats(words: &[u32]) -> Vec<f32> {
    words.iter().copied().map(f32::from_bits).collect()
}

/// A twin that reads back its push count, plus `offset` from push `from` on.
struct CountingTwin {
    /// The pushes since the last reset.
    pushed: u32,
    /// What the count reads high by, from push `from` on.
    offset: u32,
    /// The push count past which the count reads high.
    from: u32,
    /// The resets so far.
    resets: u32,
}

impl StreamTwin for CountingTwin {
    fn push(&mut self, _frame: &[f32]) -> Result<(), anyhow::Error> {
        self.pushed += 1;
        Ok(())
    }

    fn reset(&mut self) {
        self.pushed = 0;
        self.resets += 1;
    }

    fn read(&self) -> Vec<u32> {
        let shift = if self.pushed > self.from { self.offset } else { 0 };
        let count = self.pushed + shift;
        let value = count as f32;

        vec![count, value.to_bits()]
    }
}

fn counting_twin(offset: u32, from: u32) -> CountingTwin {
    CountingTwin {
        pushed: 0,
        offset,
        from,
        resets: 0,
    }
}

fn counting_fields() -> [FieldLayout; 2] {
    [
        FieldLayout {
            name: "count",
            words: 1,
            kind: FieldKind::Bits,
        },
        FieldLayout {
            name: "count value",
            words: 1,
            kind: FieldKind::Floats(1),
        },
    ]
}

#[test]
fn a_frame_ring_steps_through_its_slots_and_back_to_zero_on_a_reset() {
    let mut ring = FrameRing::new(3, 2);
    let frame = [1.0, 2.0];

    let slots: Vec<RingSlot> = (0..4).map(|_| ring.push(&frame)).collect();
    ring.reset();
    let after_reset = ring.push(&frame);

    let expected = [
        RingSlot {
            slot: 0,
            previous: None,
        },
        RingSlot {
            slot: 1,
            previous: Some(0),
        },
        RingSlot {
            slot: 2,
            previous: Some(1),
        },
        RingSlot {
            slot: 0,
            previous: Some(2),
        },
    ];
    assert_eq!(slots, expected);
    assert_eq!(
        after_reset,
        RingSlot {
            slot: 0,
            previous: None,
        }
    );
    assert_eq!(ring.pushed(), 1);
}

#[test]
fn a_frame_ring_writes_each_push_into_its_slot() {
    let mut ring = FrameRing::new(2, 2);

    ring.push(&[1.0, 2.0]);
    ring.push(&[3.0, 4.0]);
    ring.push(&[5.0, 6.0]);

    assert_eq!(ring.samples(), &[5.0, 6.0, 3.0, 4.0]);
}

#[test]
fn matching_twins_pass_through_a_reset() {
    let api = crate::testing::test_gpu_client().api();
    let mut reference = counting_twin(0, 0);
    let mut rust_gpu = counting_twin(0, 0);
    let frames = vec![Vec::new(); 5];
    let fields = counting_fields();

    run_twins(api, &mut reference, &mut rust_gpu, &frames, &[3], &fields);

    for twin in [&reference, &rust_gpu] {
        assert_eq!(twin.resets, 1, "each twin resets once");
        assert_eq!(twin.pushed, 2, "each twin counts only the pushes after its reset");
    }
}

#[test]
#[should_panic(expected = "push 2 count: 1 words differ")]
fn diverging_twins_name_the_first_push_that_differs() {
    let api = crate::testing::test_gpu_client().api();
    let mut reference = counting_twin(0, 0);
    let mut rust_gpu = counting_twin(7, 2);
    let frames = vec![Vec::new(); 5];
    let fields = counting_fields();

    run_twins(api, &mut reference, &mut rust_gpu, &frames, &[], &fields);
}
