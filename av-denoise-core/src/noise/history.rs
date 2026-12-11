/// The frames a noise window reaches on each side of its centre.
pub(crate) const NOISE_WINDOW_RADIUS: u32 = 8;
/// The most frames one noise window holds.
pub(crate) const NOISE_WINDOW_LEN: u32 = 2 * NOISE_WINDOW_RADIUS + 1;

/// The history slots a stream with `temporal_radius` keeps.
pub(crate) fn history_capacity(temporal_radius: u32) -> u32 {
    NOISE_WINDOW_LEN + temporal_radius
}

/// The stream frames one window fold reads, inclusive at both ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WindowBounds {
    centre: u32,
    first: u32,
    last: u32,
}

impl WindowBounds {
    /// The window centred on frame `centre` of a stream whose newest recorded frame is `newest`.
    ///
    /// The window shortens where it would reach before frame 0 or past `newest`.
    pub(crate) fn around(centre: u32, newest: u32) -> Self {
        assert!(
            centre <= newest,
            "the centre {centre} is past the newest frame {newest}"
        );

        let first = centre.saturating_sub(NOISE_WINDOW_RADIUS);
        let reach = centre + NOISE_WINDOW_RADIUS;
        let last = reach.min(newest);

        Self { centre, first, last }
    }

    pub(crate) fn centre(&self) -> u32 {
        self.centre
    }

    pub(crate) fn first(&self) -> u32 {
        self.first
    }

    pub(crate) fn last(&self) -> u32 {
        self.last
    }

    pub(crate) fn len(&self) -> u32 {
        self.last - self.first + 1
    }
}
