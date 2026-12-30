//! Whether fixes come often enough to show how the vehicle moves.

use crate::Micros;

/// The accepted positions and headings. Each kind is one stream, whichever source it is from.
#[derive(Clone, Copy, Debug)]
pub(super) struct PoseStream {
    positions: Stream,
    headings: Stream,
}

impl PoseStream {
    /// Fixes that are further apart than `longest_gap` don't show the motion.
    pub(super) const fn new(longest_gap: Micros) -> Self {
        let silent = Stream {
            longest_gap,
            unbroken: None,
        };
        Self {
            positions: silent,
            headings: silent,
        }
    }

    pub(super) fn hear_position(&mut self, time: Micros) {
        self.positions.hear(time);
    }

    pub(super) fn hear_heading(&mut self, time: Micros) {
        self.headings.hear(time);
    }

    /// The newest time for which both kinds show the motion, or `None` if they don't.
    pub(super) fn motion_at(&self) -> Option<Micros> {
        Some(self.positions.motion_at()?.min(self.headings.motion_at()?))
    }
}

/// The fixes of one kind.
#[derive(Clone, Copy, Debug)]
struct Stream {
    longest_gap: Micros,
    /// The first and the newest fix since the last gap.
    unbroken: Option<(Micros, Micros)>,
}

impl Stream {
    /// Fixes that come out of order leave the newest as it is.
    fn hear(&mut self, time: Micros) {
        let goes_on = |(_, newest): &(Micros, Micros)| time.since(*newest).is_none_or(|gap| gap <= self.longest_gap);
        self.unbroken = Some(
            self.unbroken
                .filter(goes_on)
                .map_or((time, time), |(first, newest)| (first, newest.max(time))),
        );
    }

    /// The newest fix, once they have come for half of the longest gap. Two that are measured at nearly the same time,
    /// by two cameras, say nothing about a speed.
    fn motion_at(&self) -> Option<Micros> {
        let (first, newest) = self.unbroken?;
        let lasted = newest.since(first)?;
        (lasted.0 >= self.longest_gap.0.div_ceil(2)).then_some(newest)
    }
}

#[cfg(test)]
mod tests {
    use super::PoseStream;
    use crate::Micros;

    /// The motion after poses at these times, in milliseconds, with a longest gap of 250 ms.
    fn motion_after(times: &[u64]) -> Option<u64> {
        let mut poses = PoseStream::new(Micros(250_000));
        for time in times {
            let time = Micros(time.saturating_mul(1_000));
            poses.hear_position(time);
            poses.hear_heading(time);
        }
        poses.motion_at().map(|time| time.0 / 1_000)
    }

    #[test]
    fn poses_show_the_motion_once_they_have_come_for_a_while() {
        assert_eq!(motion_after(&[]), None);
        assert_eq!(motion_after(&[1_000]), None);
        assert_eq!(motion_after(&[1_000, 1_100]), None);
        assert_eq!(motion_after(&[1_000, 1_100, 1_125]), Some(1_125));
        assert_eq!(motion_after(&[1_000, 1_250]), Some(1_250));
    }

    #[test]
    fn a_gap_begins_a_new_stream() {
        assert_eq!(motion_after(&[1_000, 1_200, 1_451]), None);
        assert_eq!(motion_after(&[1_000, 1_200, 1_451, 1_600]), Some(1_600));
        // Two cameras that each see a tag every other second.
        assert_eq!(motion_after(&[1_000, 1_010, 3_000, 3_010]), None);
    }

    #[test]
    fn an_older_pose_changes_nothing() {
        assert_eq!(motion_after(&[1_000, 1_200, 1_100]), Some(1_200));
        assert_eq!(motion_after(&[1_000, 900]), None);
    }

    #[test]
    fn it_takes_positions_and_headings() {
        let mut poses = PoseStream::new(Micros(250_000));
        for time in (0..=1_000_000).step_by(100_000).map(Micros) {
            poses.hear_position(time);
            if time <= Micros(500_000) {
                poses.hear_heading(time);
            }
        }
        assert_eq!(poses.motion_at(), Some(Micros(500_000)));
    }
}
