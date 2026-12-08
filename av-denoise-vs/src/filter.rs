use anyhow::{Error, Result, anyhow, bail};
use av_denoise::tune::tuning_mode_from_env;
use av_denoise::{FrameLayout, Planes, WarmUp};
use vapoursynth::core::CoreRef;
use vapoursynth::plugins::{Filter, FrameContext};
use vapoursynth::prelude::{API, FrameRef, FrameRefMut, Node, Property};
use vapoursynth::video_info::{Resolution, VideoInfo};

use crate::driver::{ClipShape, StreamDriver};
use crate::frames::{pack_plane, unpack_plane_into};
use crate::params::{
    AlgorithmKind,
    RawFormat,
    RawParams,
    full_range_from_props,
    layout_from_format,
    plane_options_from,
};
use crate::{init_logging, pin_plugin_library};

/// A denoising filter backed by one [StreamDriver] shared by every request.
///
/// `avd.NLMeans` and `avd.NL4D` both build one, differing only in the algorithm the denoiser runs.
pub struct Denoise<'core> {
    source: Node<'core>,
    layout: FrameLayout,
    driver: StreamDriver,
}

impl<'core> Denoise<'core> {
    /// Builds an `avd.NLMeans` or `avd.NL4D` filter.
    ///
    /// Rejects the source's format and resolution before touching the GPU, including a
    /// variable-resolution source, which [FrameLayout] has no way to represent. The colour range is
    /// read from the first frame's props.
    pub(crate) fn create(
        _api: API,
        core: CoreRef<'core>,
        source: Node<'core>,
        algorithm_kind: AlgorithmKind,
        raw: &RawParams,
    ) -> Result<Self, Error> {
        init_logging();
        pin_plugin_library();

        // cubecl spawns its codegen thread when the denoiser below is created, so the stack limit is
        // raised first. `export_vapoursynth_plugin!` owns the plugin's entry point, so there is no
        // earlier hook of ours to do it in.
        // SAFETY: best-effort mutation at the earliest hook this plugin gets. The host may already
        // have other threads touching the environment, so this cannot guarantee exclusive access, but
        // the alternative is a hard abort during codegen.
        unsafe { av_denoise::raise_codegen_stack_limit() };

        let info = source.info();

        let (width, height) = match info.resolution {
            Property::Constant(resolution) => (resolution.width as u32, resolution.height as u32),
            Property::Variable => {
                bail!("clips with variable resolution are not supported");
            },
        };

        let format = info.format;
        let raw_format = RawFormat {
            sample_type: format.sample_type(),
            bits_per_sample: format.bits_per_sample(),
            subsampling_w: format.sub_sampling_w(),
            subsampling_h: format.sub_sampling_h(),
            color_family: format.color_family(),
        };

        let mut layout = layout_from_format(raw_format, width, height)?;
        layout.full_range = first_frame_is_full_range(&source)?;

        let mut plane_options = plane_options_from(raw, algorithm_kind)?;
        plane_options.tuning = tuning_mode_from_env(plane_options.tuning);

        // Av1an runs one of these per chunk, so without a cache every chunk pays the ten seconds it
        // takes to compile the kernels. The queue keeps the first wave of chunks from all paying it at
        // once.
        av_denoise::install_compilation_cache_once();
        let cache_key = av_denoise::kernel_key(&plane_options, layout);
        let warm_up = WarmUp::begin(cache_key);

        let core_info = core.info();
        let shape = ClipShape {
            layout,
            frames: info.num_frames,
            threads: core_info.num_threads,
        };
        let driver = StreamDriver::new(&plane_options, shape, warm_up)?;

        Ok(Self {
            source,
            layout,
            driver,
        })
    }

    /// Renders output frame `n` and wraps it in a frame carrying the source frame's properties.
    ///
    /// Source frames are packed only when the stream actually pushes them.
    fn serve(&self, core: CoreRef<'core>, context: FrameContext, n: usize) -> Result<FrameRef<'core>, Error> {
        let depth_bytes = self.layout.depth.bytes_per_sample();
        let fetch = |index: usize| -> Result<Planes, Error> {
            let frame = self
                .source
                .get_frame_filter(context, index)
                .ok_or_else(|| anyhow!("couldn't get source frame {index}"))?;
            let packed = pack_frame(&frame, depth_bytes);
            Ok(packed)
        };

        let planes = self.driver.render(n, fetch)?;

        let props_source = self
            .source
            .get_frame_filter(context, n)
            .ok_or_else(|| anyhow!("couldn't get source frame {n}"))?;
        let format = props_source.format();
        let resolution = Resolution {
            width: self.layout.width as usize,
            height: self.layout.height as usize,
        };

        // SAFETY: the frame's plane data starts uninitialized, but
        // `unpack_into_frame` below writes every byte of every plane
        // before the frame is returned to VapourSynth.
        let mut output_frame =
            unsafe { FrameRefMut::new_uninitialized(core, Some(&props_source), format, resolution) };
        unpack_into_frame(&mut output_frame, &planes, depth_bytes);

        Ok(output_frame.into())
    }
}

/// Whether the first frame of `source` is tagged as full range.
fn first_frame_is_full_range(source: &Node) -> Result<bool, Error> {
    let frame = source
        .get_frame(0)
        .map_err(|error| anyhow!("couldn't read the range of source frame 0: {error}"))?;
    let props = frame.props();
    let range = props.get_int("_Range").ok();
    let color_range = props.get_int("_ColorRange").ok();

    Ok(full_range_from_props(range, color_range))
}

/// Packs one source frame's three planes into a [Planes], dropping each plane's row padding.
fn pack_frame(frame: &FrameRef, depth_bytes: usize) -> Planes {
    let pack = |plane: usize| -> Vec<u8> {
        let stride = frame.stride(plane);
        let height = frame.height(plane);
        let width_bytes = frame.width(plane) * depth_bytes;
        // SAFETY: `stride * height` is exactly the byte range VapourSynth
        // allocated for this plane, and `frame` outlives the slice.
        let data = unsafe { std::slice::from_raw_parts(frame.data_ptr(plane), stride * height) };
        pack_plane(data, stride, width_bytes, height)
    };

    let y_plane = pack(0);
    let u_plane = pack(1);
    let v_plane = pack(2);

    Planes {
        y: y_plane,
        u: u_plane,
        v: v_plane,
    }
}

/// Writes a denoised [Planes] into a freshly allocated output frame.
fn unpack_into_frame(frame: &mut FrameRefMut, planes: &Planes, depth_bytes: usize) {
    let sources = [&planes.y, &planes.u, &planes.v];
    for (plane, packed) in sources.into_iter().enumerate() {
        let stride = frame.stride(plane);
        let height = frame.height(plane);
        let width_bytes = frame.width(plane) * depth_bytes;
        // SAFETY: `stride * height` is exactly the byte range VapourSynth
        // allocated for this plane.
        let data = unsafe { std::slice::from_raw_parts_mut(frame.data_ptr_mut(plane), stride * height) };
        unpack_plane_into(data, stride, width_bytes, height, packed);
    }
}

impl<'core> Filter<'core> for Denoise<'core> {
    fn video_info(&self, _api: API, _core: CoreRef<'core>) -> Vec<VideoInfo<'core>> {
        vec![self.source.info()]
    }

    fn get_frame_initial(
        &self,
        _api: API,
        _core: CoreRef<'core>,
        context: FrameContext,
        output_index: usize,
    ) -> Result<Option<FrameRef<'core>>, Error> {
        self.driver.register(output_index);

        let geometry = self.driver.geometry();
        let range = geometry.request_range(output_index);
        for index in range {
            self.source.request_frame_filter(context, index);
        }

        Ok(None)
    }

    fn get_frame(
        &self,
        _api: API,
        core: CoreRef<'core>,
        context: FrameContext,
        output_index: usize,
    ) -> Result<FrameRef<'core>, Error> {
        let result = self.serve(core, context, output_index);
        self.driver.finish(output_index);

        result
    }
}
