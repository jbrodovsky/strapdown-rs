//! Output files that appear under their names only once they are complete.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::ErrorKind;
use std::iter;
use std::path::{Path, PathBuf};

/// How many names are tried for an unfinished file after the first one.
const OTHER_NAMES: u32 = 9;

/// A new file beside the place where it belongs, until it is put there.
///
/// If it is dropped before that, the file is removed. Close the file first: some systems do not
/// remove an open one.
#[derive(Debug)]
pub(crate) struct Unfinished {
    path: PathBuf,
    output: PathBuf,
    in_place: bool,
}

/// Why an unfinished file could not be made or put in its place.
#[derive(Debug)]
pub(crate) enum UnfinishedError {
    /// A file could not be created or renamed.
    Io { path: PathBuf, cause: std::io::Error },
    /// Every name that the file could have is taken: `path` and `others` more like it.
    NoFreeName { path: PathBuf, others: u32 },
}

impl Unfinished {
    /// Creates the file that is to become `output`, under the first name that nothing has:
    /// `<output>.partial`, `<output>.partial-1` and so on up to 9.
    pub(crate) fn create(output: &Path) -> Result<(Self, File), UnfinishedError> {
        let with_ending = |ending: &str| {
            let mut name = OsString::from(output);
            name.push(ending);
            PathBuf::from(name)
        };
        let first = with_ending(".partial");
        let others = (1..=OTHER_NAMES).map(|number| with_ending(&format!(".partial-{number}")));
        for path in iter::once(first.clone()).chain(others) {
            // This does not open a file that exists, and does not follow a link.
            match File::create_new(&path) {
                Ok(file) => {
                    let unfinished = Self {
                        path,
                        output: output.to_owned(),
                        in_place: false,
                    };
                    return Ok((unfinished, file));
                }
                Err(cause) if cause.kind() == ErrorKind::AlreadyExists => {}
                Err(cause) => return Err(UnfinishedError::Io { path, cause }),
            }
        }
        Err(UnfinishedError::NoFreeName {
            path: first,
            others: OTHER_NAMES,
        })
    }

    /// Where the file is until it is put in its place.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Gives the file its name, replacing any file that has it.
    pub(crate) fn put_in_place(mut self) -> Result<(), UnfinishedError> {
        fs::rename(&self.path, &self.output).map_err(|cause| UnfinishedError::Io {
            path: self.output.clone(),
            cause,
        })?;
        self.in_place = true;
        Ok(())
    }
}

impl Drop for Unfinished {
    fn drop(&mut self) {
        if !self.in_place {
            // Whatever went wrong before is the error to report.
            fs::remove_file(&self.path).ok();
        }
    }
}
