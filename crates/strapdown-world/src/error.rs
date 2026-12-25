//! What can go wrong with a simulated room.

use std::io;
use std::path::PathBuf;

use strapdown::NavError;

/// Why a floor plan can't be read, or a sensor can't be simulated.
#[derive(Debug, thiserror::Error)]
pub enum WorldError {
    /// A file can't be read.
    #[error("can't read {path}: {source}")]
    Read {
        /// The file.
        path: PathBuf,
        /// Why not.
        source: io::Error,
    },
    /// The TOML of a floor plan isn't right.
    #[error("the floor plan isn't right: {0}")]
    Toml(#[from] toml::de::Error),
    /// A map's image or the file that describes it isn't right.
    #[error("the map isn't right: {0}")]
    Map(String),
    /// A number can't be used.
    #[error(transparent)]
    Number(#[from] NavError),
}

/// Checks that a number is finite and more than zero.
pub(crate) fn check_positive(number: f64, what: &'static str) -> Result<(), NavError> {
    check_not_negative(number, what)?;
    if number <= 0.0 {
        return Err(NavError::Invalid { what });
    }
    Ok(())
}

/// Checks that a number is finite and not negative.
pub(crate) const fn check_not_negative(number: f64, what: &'static str) -> Result<(), NavError> {
    if !number.is_finite() {
        return Err(NavError::NonFinite { what });
    }
    if number < 0.0 {
        return Err(NavError::Invalid { what });
    }
    Ok(())
}
