//! Files whose rows must each be later than the one before.
//!
//! A row that isn't is skipped. That is right for an isolated one, but one stamp that is too far ahead
//! would take every row up to its time with it. So a file that would lose too many is refused.

use std::path::Path;

use super::ImportError;

/// Of this many rows of a file, one may be skipped.
const ROWS_PER_SKIPPED: usize = 100;

/// A refused file is blamed on the first fault that cost at least one of this many of the rows that the
/// worst one did. An isolated swap costs a row and does no harm, but several faults of about the same
/// size are best mended from the first.
const SHARE_OF_THE_WORST: usize = 10;

/// Decides which rows of a file are kept, one after the other.
pub(super) struct TimeOrder<'a> {
    path: &'a Path,
    /// The line and the time of every row that was kept.
    kept: Vec<(u64, i64)>,
    skipped: usize,
    /// Why rows were skipped, in the order of the file.
    faults: Vec<Fault>,
    /// Whether the row before was skipped, so that the next one belongs to the same fault.
    skipping: bool,
}

/// Why rows that follow each other are skipped.
#[derive(Clone, Copy)]
struct Fault {
    /// The line to look at: that of the jump ahead, or else the first of the rows.
    line: u64,
    /// Whether time jumped ahead, so that the rows after the jump are right and only look late.
    jumped_ahead: bool,
    /// How many rows it cost so far.
    skipped: usize,
}

impl<'a> TimeOrder<'a> {
    /// For the file at `path`.
    pub(super) const fn new(path: &'a Path) -> Self {
        Self {
            path,
            kept: Vec::new(),
            skipped: 0,
            faults: Vec::new(),
            skipping: false,
        }
    }

    /// Whether the next row, which is on line `line` and was measured at `time`, is kept: it must be
    /// later than the last one that was.
    pub(super) fn keeps(&mut self, line: u64, time: i64) -> bool {
        if self.kept.last().is_none_or(|(_, last)| *last < time) {
            self.kept.push((line, time));
            self.skipping = false;
            return true;
        }
        self.skipped = self.skipped.saturating_add(1);
        if !self.skipping {
            self.skipping = true;
            let jump = self.jump_past(time);
            self.faults.push(Fault {
                line: jump.unwrap_or(line),
                jumped_ahead: jump.is_some(),
                skipped: 0,
            });
        }
        if let Some(fault) = self.faults.last_mut() {
            fault.skipped = fault.skipped.saturating_add(1);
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
    /// all rows. Either names the first fault that cost at least a tenth of the rows that the worst one
    /// did.
    pub(super) fn finish(self) -> Result<usize, ImportError> {
        let skipped = self.skipped;
        let rows = self.kept.len().saturating_add(skipped);
        if skipped.saturating_mul(ROWS_PER_SKIPPED) <= rows {
            return Ok(skipped);
        }
        let most = self.faults.iter().map(|fault| fault.skipped).max().unwrap_or_default();
        let matters = |fault: &&Fault| fault.skipped.saturating_mul(SHARE_OF_THE_WORST) >= most;
        // Rows were skipped, so there is a fault, and the worst one matters.
        let Some(&Fault { line, jumped_ahead, .. }) = self.faults.iter().find(matters) else {
            return Ok(skipped);
        };
        let path = self.path.to_owned();
        Err(if jumped_ahead {
            ImportError::TimeJumpsAhead {
                path,
                line,
                skipped,
                rows,
            }
        } else {
            ImportError::NotInOrder {
                path,
                line,
                skipped,
                rows,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the order says about rows with these times, the first of which is on line 2.
    fn fault(times: impl IntoIterator<Item = i64>) -> (&'static str, u64) {
        let mut order = TimeOrder::new(Path::new("a.csv"));
        for (line, time) in (2..).zip(times) {
            order.keeps(line, time);
        }
        match order.finish() {
            Err(ImportError::NotInOrder { line, .. }) => ("not in order", line),
            Err(ImportError::TimeJumpsAhead { line, .. }) => ("jumps ahead", line),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_fault_that_costs_the_most_is_named() {
        // Rows 0 to 299, then the clock is set back by 100: line 302.
        let set_back = || (0..300).chain(200..400);
        assert_eq!(fault(set_back()), ("not in order", 302));
        // Two rows swapped on lines 12 and 13.
        let swapped = set_back().enumerate().map(|(row, time)| match row {
            10 => 11,
            11 => 10,
            _ => time,
        });
        assert_eq!(fault(swapped), ("not in order", 302));
        // One stamp too far ahead, on line 12, which costs a single row.
        let jumped = set_back()
            .enumerate()
            .map(|(row, time)| if row == 10 { 11 } else { time });
        assert_eq!(fault(jumped), ("not in order", 302));
        // And a swap before a real jump.
        let ahead = (0..300).map(|row| match row {
            10 => 11,
            11 => 10,
            50 => 150,
            _ => row,
        });
        assert_eq!(fault(ahead), ("jumps ahead", 52));
    }

    #[test]
    fn a_fault_matters_from_a_tenth_of_the_worst_on() {
        // Two rows swapped on lines 12 and 13, which costs one row. After row 299, on line 301, the clock is
        // set back, which costs `rows`.
        let swapped_and_set_back = |rows: i64| {
            let swapped = (0..300).map(|row| match row {
                10 => 11,
                11 => 10,
                _ => row,
            });
            swapped.chain(300 - rows..400)
        };
        assert_eq!(fault(swapped_and_set_back(10)), ("jumps ahead", 12));
        assert_eq!(fault(swapped_and_set_back(11)), ("not in order", 302));
    }
}
