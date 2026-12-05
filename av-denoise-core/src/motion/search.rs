/// How motion compensation is set up for a denoise pass.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MotionCompensationMode {
    /// Motion compensation is off, and no extra buffers are allocated.
    #[default]
    None,
    /// The shared motion pass tracks each block, and the neighbouring frames are shifted toward the
    /// centre frame at denoise time.
    Pass,
}

impl MotionCompensationMode {
    pub(crate) fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn none_is_inactive() {
        let mode = MotionCompensationMode::None;

        assert!(!mode.is_active());
    }

    #[test]
    fn the_pass_is_active() {
        let mode = MotionCompensationMode::Pass;

        assert!(mode.is_active());
    }
}
