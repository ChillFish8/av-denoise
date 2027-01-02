use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::thread;
use std::time::Duration;

use av_denoise::Planes;
use indicatif::ProgressBar;
use y4m::Frame as Y4mFrame;

use super::source::SourceInfo;
use crate::progress::{self, denoise_progress_bar};
use crate::y4m_format::subsampling_to_y4m;

/// Output buffer size for Y4M frame writes (8 MiB holds a full 1080p10 frame plus its header).
const OUTPUT_BUFFER_BYTES: usize = 8 << 20;

/// Buffers Y4M output while flushing the stream header immediately on its terminating newline.
struct HeaderFlushingWriter<W: Write> {
    inner: BufWriter<W>,
    header_flushed: bool,
}

impl<W: Write> HeaderFlushingWriter<W> {
    fn new(output: W, capacity: usize) -> Self {
        Self {
            inner: BufWriter::with_capacity(capacity, output),
            header_flushed: false,
        }
    }
}

impl<W: Write> Write for HeaderFlushingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        if !self.header_flushed && buf[..written].contains(&b'\n') {
            self.inner.flush()?;
            self.header_flushed = true;
        }

        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// A denoised frame tagged with its position in the output.
pub struct OutputMsg {
    pub global_idx: u64,
    pub planes: Planes,
}

pub fn spawn_coordinator<W: std::io::Write + Send + 'static>(
    info: SourceInfo,
    outputs: crossbeam_channel::Receiver<OutputMsg>,
    staged: crossbeam_channel::Receiver<u64>,
    visible: bool,
    permits: crossbeam_channel::Sender<()>,
    recycle: Option<crossbeam_channel::Sender<Planes>>,
    output: W,
) -> thread::JoinHandle<Result<(), anyhow::Error>> {
    thread::spawn(move || run_coordinator(info, outputs, staged, visible, permits, recycle, output))
}

/// Writes the y4m header, then every frame the workers send, in order.
pub fn run_coordinator<W: std::io::Write>(
    info: SourceInfo,
    outputs: crossbeam_channel::Receiver<OutputMsg>,
    staged: crossbeam_channel::Receiver<u64>,
    visible: bool,
    permits: crossbeam_channel::Sender<()>,
    recycle: Option<crossbeam_channel::Sender<Planes>>,
    output: W,
) -> Result<(), anyhow::Error> {
    let framerate = info.details.frame_rate;
    let ratio = y4m::Ratio::new(*framerate.numer() as usize, *framerate.denom() as usize);
    let layout = info.layout;
    let colorspace = subsampling_to_y4m(layout.subsampling, layout.depth, layout.chroma_siting)?;

    let mut builder =
        y4m::encode(layout.width as usize, layout.height as usize, ratio).with_colorspace(colorspace);

    if let Some(pixel_aspect) = info.pixel_aspect {
        builder = builder.with_pixel_aspect(pixel_aspect);
    }

    for extension in info.vendor_extensions {
        builder = builder.append_vendor_extension(extension);
    }

    let mut buffered = HeaderFlushingWriter::new(output, OUTPUT_BUFFER_BYTES);
    let result = {
        let mut encoder = builder.write_header(&mut buffered)?;

        // Counts frames written rather than read, which lags by the depth of the worker pipelines.
        // Written frames are the honest measure because the count stalls whenever the consumer of
        // stdout stops reading.
        let progress_bar = denoise_progress_bar(info.estimated_frames, visible);

        // The first frame only lands once a worker has compiled its kernels, which takes seconds. A
        // steady tick draws the bar right away and keeps its elapsed time moving until then.
        progress_bar.enable_steady_tick(Duration::from_millis(250));

        let emitted = emit_frames(
            &mut encoder,
            &outputs,
            &staged,
            &progress_bar,
            &permits,
            recycle.as_ref(),
        );
        progress::finish(&progress_bar);

        emitted
    };

    result?;
    buffered.flush()?;

    Ok(())
}

/// Reorders worker output by frame index and writes it out, updating `progress_bar` as frames land.
///
/// Runs until every worker has hung up, then checks the frames written against the count the
/// dispatcher staged. No count means the dispatcher failed and reports its own error.
pub fn emit_frames<W: std::io::Write>(
    encoder: &mut y4m::Encoder<W>,
    outputs: &crossbeam_channel::Receiver<OutputMsg>,
    staged: &crossbeam_channel::Receiver<u64>,
    progress_bar: &ProgressBar,
    permits: &crossbeam_channel::Sender<()>,
    recycle: Option<&crossbeam_channel::Sender<Planes>>,
) -> Result<(), anyhow::Error> {
    let mut pending: BTreeMap<u64, Planes> = BTreeMap::new();
    let mut next_emit: u64 = 0;

    while let Ok(message) = outputs.recv() {
        pending.insert(message.global_idx, message.planes);

        while let Some(planes) = pending.remove(&next_emit) {
            let frame = Y4mFrame::new([&planes.y, &planes.u, &planes.v], None);
            encoder.write_frame(&frame)?;
            next_emit += 1;

            if let Some(recycle_tx) = recycle {
                let _ = recycle_tx.try_send(planes);
            }

            // Returning the permit lets the decoder run further ahead. The send never blocks
            // because permits held plus permits waiting always equal the channel's capacity.
            // Its result is discarded because it fails once the dispatcher has errored out and
            // dropped its receiver.
            let _ = permits.send(());
        }

        progress_bar.set_position(next_emit);
    }

    let Ok(total) = staged.recv() else {
        return Ok(());
    };

    progress_bar.set_length(total);

    if next_emit != total {
        anyhow::bail!(
            "wrote {next_emit} frames but expected {total}. Every worker disconnected \
             before the stream finished, so a frame index was likely lost"
        );
    }

    Ok(())
}
