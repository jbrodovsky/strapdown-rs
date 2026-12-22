//! Files whose rows must each be later than the one before.
//!
//! A row that isn't is skipped. That is right for an isolated one, but one stamp that is too far ahead
//! would take every row up to its time with it. So a file that would lose too many is refused.

use std::path::Path;

use super::ImportError;

/// Of this many rows of a file, one may be skipped.
const ROWS_PER_SKIPPED: usize = 100;

/// Decides which rows of a file are kept, one after the other.
pub(super) struct TimeOrder<'a> {
    path: &'a Path,
    /// The line and the time of every row that was kept.
    kept: Vec<(u64, i64)>,
    skipped: usize,
    /// The line of the first row that was skipped.
    first_skipped: Option<u64>,
    /// How many rows were skipped since the last one that was kept.
    skipped_in_a_row: usize,
    /// The line of the jump ahead that these were skipped for, if it was one.
    jump: Option<u64>,
    /// The line of the jump ahead that cost the most rows, and how many.
    worst_jump: Option<(u64, usize)>,
}

impl<'a> TimeOrder<'a> {
    /// For the file at `path`.
    pub(super) const fn new(path: &'a Path) -> Self {
        Self {
            path,
            kept: Vec::new(),
            skipped: 0,
            first_skipped: None,
            skipped_in_a_row: 0,
            jump: None,
            worst_jump: None,
        }
    }

    /// Whether the next row, which is on line `line` and was measured at `time`, is kept: it must be
    /// later than the last one that was.
    pub(super) fn keeps(&mut self, line: u64, time: i64) -> bool {
        if self.kept.last().is_none_or(|(_, last)| *last < time) {
            self.kept.push((line, time));
            self.skipped_in_a_row = 0;
            return true;
        }
        if self.skipped_in_a_row == 0 {
            self.jump = self.jump_past(time);
        }
        self.first_skipped.get_or_insert(line);
        self.skipped = self.skipped.saturating_add(1);
        self.skipped_in_a_row = self.skipped_in_a_row.saturating_add(1);
        if let Some(jump) = self.jump
            && self.worst_jump.is_none_or(|(_, cost)| cost < self.skipped_in_a_row)
        {
            self.worst_jump = Some((jump, self.skipped_in_a_row));
        }
        false
    }

    /// The line at which time jumped ahead, if that is why a row at `time` is not later than the last
    /// one that was kept. If the row went back by itself, or shares its stamp, there is none.
    fn jump_past(&self, time: i64) -> Option<u64> {
        // The first row that is later than `time` is where the jump would be.
        let place = self.kept.partition_point(|(_, kept)| *kept <= time);
        let &(line, landing) = self.kept.get(place)?;
        let Some((_, takeoff)) = place.checked_sub(1).and_then(|before| self.kept.get(before)) else {
            // Every row so far is later. One alone is wrong itself. After several, the clock may as well
            // have been set back.
            return (self.kept.len() == 1).then_some(line);
        };
        let (_, last) = self.kept.last()?;
        // A jump leads over most of the way that the row at `time` goes back. Where the clock was set
        // back, time has passed that way in small steps before.
        let (ahead, back) = (landing.abs_diff(*takeoff), last.abs_diff(time));
        (ahead >= back / 2).then_some(line)
    }

    /// How many rows were skipped.
    ///
    /// # Errors
    ///
    /// Returns [`ImportError::TimeJumpsAhead`] or [`ImportError::NotInOrder`] if it is more than 1 % of
    /// all rows.
    pub(super) fn finish(self) -> Result<usize, ImportError> {
        let skipped = self.skipped;
        let rows = self.kept.len().saturating_add(skipped);
        let Some(first_skipped) = self
            .first_skipped
            .filter(|_| skipped.saturating_mul(ROWS_PER_SKIPPED) > rows)
        else {
            return Ok(skipped);
        };
        let path = self.path.to_owned();
        Err(match self.worst_jump {
            Some((line, _)) => ImportError::TimeJumpsAhead {
                path,
                line,
                skipped,
                rows,
            },
            None => ImportError::NotInOrder {
                path,
                line: first_skipped,
                skipped,
                rows,
            },
        })
    }
}
