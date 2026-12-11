use crate::engine::{DevicePlane, EngineSpec};
use crate::error::Error;
use crate::gpu::{GpuBuffer, GpuClient};

/// One frame on the GPU, as each engine of a group reads it.
#[derive(Debug, Clone)]
pub struct TuningFrame {
    planes: Vec<Vec<GpuBuffer>>,
}

impl TuningFrame {
    /// A frame whose buffers the caller has uploaded, one list per engine in group order.
    ///
    /// Each list holds every plane of the frame its engine reads, luma first, and each buffer holds
    /// at least that plane's input bytes. [tune_frames](crate::tune::tune_frames) skips a frame set
    /// that breaks this.
    pub fn new(planes: Vec<Vec<GpuBuffer>>) -> Self {
        Self { planes }
    }

    /// Copies `planes` on the device into new buffers, one list of planes per engine in `specs`.
    ///
    /// Each buffer holds its plane's input bytes, rounded up to whole words. A list that does not
    /// match its engine's planes is a [Error::PlaneMismatch].
    pub fn copy_from(
        client: &GpuClient,
        specs: &[EngineSpec],
        planes: &[&[DevicePlane<'_>]],
    ) -> Result<Self, Error> {
        check_engine_count(specs, planes)?;

        let mut copied = Vec::with_capacity(specs.len());

        for (spec, engine_planes) in specs.iter().zip(planes) {
            let geometry = spec.geometry();
            let input = geometry.input;
            geometry.check_planes(engine_planes, input)?;

            let mut buffers = Vec::with_capacity(engine_planes.len());
            for (index, plane) in engine_planes.iter().enumerate() {
                let bytes = geometry.plane_bytes(index, input) as u64;
                let buffer = copy_plane(client, plane, bytes)?;
                buffers.push(buffer);
            }

            copied.push(buffers);
        }

        Ok(Self::new(copied))
    }

    /// The planes engine `engine` reads, each at the size `spec` gives it.
    pub(crate) fn planes_for(&self, engine: usize, spec: &EngineSpec) -> Vec<DevicePlane<'_>> {
        let geometry = spec.geometry();
        geometry.device_planes(0, &self.planes[engine])
    }
}

/// Checks every frame holds the planes each engine of `specs` reads, with buffers large enough.
pub(crate) fn check_frames(specs: &[EngineSpec], frames: &[TuningFrame]) -> Result<(), Error> {
    for frame in frames {
        let expected = specs.len();
        let given = frame.planes.len();
        if expected != given {
            let message = format!("expected a tuning frame for {expected} engines, got {given}");
            return Err(Error::PlaneMismatch(message));
        }

        for (index, spec) in specs.iter().enumerate() {
            let planes = frame.planes_for(index, spec);
            let geometry = spec.geometry();
            geometry.check_planes(&planes, geometry.input)?;
        }
    }

    Ok(())
}

/// Checks there is one list of planes per engine in `specs`.
pub(crate) fn check_engine_count(specs: &[EngineSpec], planes: &[&[DevicePlane<'_>]]) -> Result<(), Error> {
    let expected = specs.len();
    let given = planes.len();
    if expected == given {
        return Ok(());
    }

    let message = format!("expected planes for {expected} engines, got {given}");
    Err(Error::PlaneMismatch(message))
}

fn copy_plane(client: &GpuClient, plane: &DevicePlane<'_>, bytes: u64) -> Result<GpuBuffer, Error> {
    let destination = client.alloc(bytes)?;
    let source = plane.buffer().range(0, bytes);
    let target = destination.range(0, bytes);
    client.copy_range(source, target)?;

    Ok(destination)
}
