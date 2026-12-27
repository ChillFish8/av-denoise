use super::planar::PlanarEngine;
use super::{ChromaLayout, EdgePadding, Engine, Geometry, PassGeometry, WindowSpan};
use crate::error::Error;
use crate::gpu::GpuClient;
use crate::nl4d::{Nl4d, Nl4dOptions, validate_stabilize_options};
use crate::nlmeans::{Nlmeans, NlmeansAlgorithm, resolve_params};
use crate::options::ChannelMode;
use crate::tune::EngineKernels;

/// Which engine to build, and for what planes.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PassSpec {
    Nlmeans {
        algorithm: NlmeansAlgorithm,
        geometry: PassGeometry,
    },
    Nl4d {
        options: Nl4dOptions,
        geometry: PassGeometry,
    },
}

impl PassSpec {
    /// The most frames the engine this describes holds before it emits one.
    pub fn max_held_frames(&self) -> usize {
        match self {
            PassSpec::Nlmeans { algorithm, geometry } => {
                Nlmeans::held_frames_for(algorithm, geometry.channels)
            },
            PassSpec::Nl4d { options, geometry } => Nl4d::held_frames_for(options, geometry.channels),
        }
    }

    pub fn geometry(&self) -> PassGeometry {
        match self {
            PassSpec::Nlmeans { geometry, .. } | PassSpec::Nl4d { geometry, .. } => *geometry,
        }
    }

    /// The frames before and after a target frame the engine this describes reads.
    pub fn window_span(&self) -> WindowSpan {
        match self {
            PassSpec::Nlmeans { .. } => {
                let held = self.max_held_frames();
                WindowSpan {
                    behind: held,
                    ahead: held,
                    edges: EdgePadding::Repeat,
                }
            },
            PassSpec::Nl4d { options, geometry } => Nl4d::window_span_for(options, geometry.channels),
        }
    }

    /// The base window span without post-denoising temporal stabilisation latency.
    pub(crate) fn base_window_span(&self) -> WindowSpan {
        match self {
            PassSpec::Nlmeans { .. } => self.window_span(),
            PassSpec::Nl4d { options, geometry } => Nl4d::base_window_span_for(options, geometry.channels),
        }
    }

    /// The pass's temporal radius, when it compensates motion.
    pub(crate) fn motion(&self) -> Option<u32> {
        let (compensates, radius) = match self {
            PassSpec::Nlmeans { algorithm, geometry } => {
                let params = resolve_params(algorithm, geometry.channels);
                (params.compensates_motion(), params.temporal_radius)
            },
            PassSpec::Nl4d { options, .. } => (options.temporal_radius > 0, options.temporal_radius),
        };

        compensates.then_some(radius)
    }

    /// This pass's settings at another plane's `geometry`.
    fn with_geometry(&self, geometry: PassGeometry) -> PassSpec {
        match *self {
            PassSpec::Nlmeans { algorithm, .. } => PassSpec::Nlmeans { algorithm, geometry },
            PassSpec::Nl4d { options, .. } => PassSpec::Nl4d { options, geometry },
        }
    }
}

/// Which engine to build, and which planes of the frame it cleans.
///
/// A `Some` option cleans that plane group with those options. Luma is plane 0 and chroma is planes
/// 1 and 2. A plane group left `None` comes out unchanged. A chroma group with motion compensation
/// still searches luma motion to guide it.
#[derive(Debug, Clone, Copy)]
pub enum EngineSpec {
    Nlmeans {
        luma: Option<NlmeansAlgorithm>,
        chroma: Option<NlmeansAlgorithm>,
        geometry: Geometry,
    },
    Nl4d {
        luma: Option<Nl4dOptions>,
        chroma: Option<Nl4dOptions>,
        geometry: Geometry,
    },
}

impl EngineSpec {
    pub fn geometry(&self) -> Geometry {
        match self {
            EngineSpec::Nlmeans { geometry, .. } | EngineSpec::Nl4d { geometry, .. } => *geometry,
        }
    }

    /// The pass that cleans the luma plane and the pass that cleans the chroma planes.
    ///
    /// Each runs at its own plane size, luma at the frame size and chroma at the chroma size.
    pub(crate) fn passes(&self) -> (Option<PassSpec>, Option<PassSpec>) {
        let geometry = self.geometry();
        let luma_geometry = self.luma_geometry();
        let chroma_dims = geometry.chroma.chroma_dims(geometry.width, geometry.height);
        let chroma_geometry = chroma_dims.map(|(width, height)| PassGeometry {
            width,
            height,
            channels: ChannelMode::Chroma,
            input: geometry.input,
            output: geometry.output,
            full_range: geometry.full_range,
        });

        match *self {
            EngineSpec::Nlmeans { luma, chroma, .. } => {
                let luma_pass = luma.map(|algorithm| PassSpec::Nlmeans {
                    algorithm,
                    geometry: luma_geometry,
                });
                let chroma_pass = chroma
                    .zip(chroma_geometry)
                    .map(|(algorithm, geometry)| PassSpec::Nlmeans { algorithm, geometry });

                (luma_pass, chroma_pass)
            },
            EngineSpec::Nl4d { luma, chroma, .. } => {
                let luma_pass = luma.map(|options| PassSpec::Nl4d {
                    options,
                    geometry: luma_geometry,
                });
                let chroma_pass = chroma
                    .zip(chroma_geometry)
                    .map(|(options, geometry)| PassSpec::Nl4d { options, geometry });

                (luma_pass, chroma_pass)
            },
        }
    }

    /// The luma plane's pass geometry.
    fn luma_geometry(&self) -> PassGeometry {
        let geometry = self.geometry();

        PassGeometry {
            width: geometry.width,
            height: geometry.height,
            channels: ChannelMode::Luma,
            input: geometry.input,
            output: geometry.output,
            full_range: geometry.full_range,
        }
    }

    /// The luma pass a chroma only run builds to search the motion its chroma pass reads.
    ///
    /// It takes the chroma pass's settings at the luma plane's size. It exists only when the spec
    /// has no luma pass and its chroma pass compensates motion.
    fn guide_pass(&self) -> Option<PassSpec> {
        let (luma, chroma) = self.passes();
        if luma.is_some() {
            return None;
        }

        let chroma = chroma?;
        chroma.motion()?;

        let luma_geometry = self.luma_geometry();
        let guide = chroma.with_geometry(luma_geometry);
        Some(guide)
    }

    /// The pass that searches luma motion, the luma pass or else the guide pass.
    fn luma_motion_pass(&self) -> Option<PassSpec> {
        let (luma, _) = self.passes();
        luma.or_else(|| self.guide_pass())
    }

    /// Every pass that cleans a plane group, luma before chroma.
    pub(crate) fn pass_specs(&self) -> Vec<PassSpec> {
        let (luma, chroma) = self.passes();
        luma.into_iter().chain(chroma).collect()
    }

    pub(crate) fn is_nl4d(&self) -> bool {
        matches!(self, EngineSpec::Nl4d { .. })
    }

    /// The most frames the engine this describes holds before it emits one.
    ///
    /// It is 0 for a spec that cleans nothing.
    pub fn max_held_frames(&self) -> usize {
        self.pass_specs()
            .into_iter()
            .map(|pass| pass.max_held_frames())
            .max()
            .unwrap_or(0)
    }

    /// The frames before and after a target frame the engine this describes reads.
    pub fn window_span(&self) -> WindowSpan {
        let widest = self
            .pass_specs()
            .into_iter()
            .map(|pass| pass.window_span())
            .max_by_key(WindowSpan::frame_count);
        if let Some(span) = widest {
            return span;
        }

        let edges = match self {
            EngineSpec::Nlmeans { .. } => EdgePadding::Repeat,
            EngineSpec::Nl4d { .. } => EdgePadding::Shifted,
        };

        WindowSpan {
            behind: 0,
            ahead: 0,
            edges,
        }
    }

    /// Rejects a spec that cleans nothing, cleans chroma a frame lacks, mixes window spans, or gives
    /// the passes different motion settings.
    ///
    /// The chroma pass takes its motion from the luma pass, so both need the same motion search and
    /// temporal radius.
    ///
    /// A plane group passed through is copied word for word, so it also needs matching input and
    /// output formats.
    pub fn validate(&self) -> Result<(), Error> {
        let geometry = self.geometry();
        geometry.validate()?;

        let (has_luma, has_chroma) = match self {
            EngineSpec::Nlmeans { luma, chroma, .. } => (luma.is_some(), chroma.is_some()),
            EngineSpec::Nl4d { luma, chroma, .. } => (luma.is_some(), chroma.is_some()),
        };

        if !has_luma && !has_chroma {
            let message = "a spec must clean luma, chroma or both".to_string();
            return Err(Error::InvalidOptions(message));
        }

        let gray = geometry.chroma == ChromaLayout::Gray;
        if has_chroma && gray {
            let message = "a gray frame has no chroma planes to clean".to_string();
            return Err(Error::InvalidGeometry(message));
        }

        let passes_through = !gray && has_luma != has_chroma;
        if passes_through && geometry.input != geometry.output {
            let message = format!(
                "an uncleaned plane needs the same input and output format, got {:?} and {:?}",
                geometry.input, geometry.output,
            );
            return Err(Error::InvalidGeometry(message));
        }

        for pass in self.pass_specs() {
            if let PassSpec::Nl4d { options, .. } = pass {
                validate_stabilize_options(options.stabilize, options.stabilize_smoothing)?;
            }
        }

        let (_, chroma) = self.passes();
        let luma = self.luma_motion_pass();
        if let (Some(luma), Some(chroma)) = (luma, chroma) {
            let luma_span = luma.base_window_span();
            let chroma_span = chroma.base_window_span();
            if luma_span != chroma_span {
                let message =
                    format!("the luma pass reads {luma_span:?} but the chroma pass reads {chroma_span:?}");
                return Err(Error::InvalidOptions(message));
            }

            // The chroma pass takes its motion from the luma pass.
            let luma_motion = luma.motion();
            let chroma_motion = chroma.motion();
            if luma_motion != chroma_motion {
                let message = format!(
                    "the chroma pass takes its motion from the luma pass, so both need the same motion \
                     search and temporal radius, got {luma_motion:?} and {chroma_motion:?}"
                );
                return Err(Error::InvalidOptions(message));
            }
        }

        Ok(())
    }

    /// Builds the engine on `client`, picking each pass's launch site candidates from `kernels`.
    ///
    /// A stream of gray frames logs a warning once, as it starts.
    pub(crate) fn build(
        &self,
        client: &GpuClient,
        kernels: impl FnMut(&PassSpec) -> EngineKernels,
    ) -> Result<Box<dyn Engine>, Error> {
        let engine = PlanarEngine::from_spec_with_kernels(client, self, kernels, true)?;
        Ok(Box::new(engine))
    }

    /// [Self::build] without the stream warnings, for engines that only time kernels.
    pub(crate) fn build_quiet(
        &self,
        client: &GpuClient,
        kernels: impl FnMut(&PassSpec) -> EngineKernels,
    ) -> Result<Box<dyn Engine>, Error> {
        let engine = PlanarEngine::from_spec_with_kernels(client, self, kernels, false)?;
        Ok(Box::new(engine))
    }
}
