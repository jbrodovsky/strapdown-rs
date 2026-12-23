//! Tables for a terminal.

use std::fmt::Write as _;

/// A table of `rows` under `headings`. The first column is aligned to the left, and the others to the right.
pub(crate) fn table<const COLUMNS: usize>(headings: [&str; COLUMNS], rows: &[[String; COLUMNS]]) -> String {
    let mut widths = headings.map(|heading| heading.chars().count());
    for row in rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = cell.chars().count().max(*width);
        }
    }
    let mut table = String::new();
    for row in std::iter::once(&headings.map(str::to_owned)).chain(rows) {
        for (index, (cell, width)) in row.iter().zip(widths).enumerate() {
            // Writing to a string cannot fail.
            if index == 0 {
                write!(table, "{cell:<width$}").ok();
            } else {
                write!(table, "  {cell:>width$}").ok();
            }
        }
        table.push('\n');
    }
    table
}

#[cfg(test)]
mod tests {
    use super::table;

    #[test]
    fn numbers_are_aligned_to_the_right_under_their_headings() {
        let rows = [["ekf", "1"], ["ukf, cautious", "12345"]].map(|row| row.map(str::to_owned));
        let expected = "name            used\n\
                        ekf                1\n\
                        ukf, cautious  12345\n";
        assert_eq!(table(["name", "used"], &rows), expected);
    }
}
