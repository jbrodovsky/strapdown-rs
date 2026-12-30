//! Files: output that appears under its name only once it is complete, and what can go wrong.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{ErrorKind, Write as _};
use std::iter;
use std::path::{Path, PathBuf};

use serde::Serialize;

/// How many names are tried for an unfinished file after the first one.
const OTHER_NAMES: u32 = 9;

/// A new file beside the place where it belongs, until it is put there.
///
/// If it is dropped before that, the file is removed. Close the file first: some systems do not
/// remove an open one.
#[derive(Debug)]
pub struct Unfinished {
    path: PathBuf,
    output: PathBuf,
    in_place: bool,
}

/// What went wrong with a file of an import, a replay or a flight.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum FileError {
    /// A file or folder could not be opened, read, made, written, renamed or removed.
    #[error("{}: {cause}", path.display())]
    Io {
        /// The file or folder.
        path: PathBuf,
        /// What the operating system said.
        cause: std::io::Error,
    },
    /// There is a folder where a file of the output belongs, or the path can only name one, such as `..`.
    #[error("{}: this names a folder, not a file", path.display())]
    NotAFile {
        /// The folder.
        path: PathBuf,
    },
    /// Every name that an unfinished file could have is taken.
    #[error(
        "{}: this file and {others} more like it exist; remove those that a killed program left",
        path.display()
    )]
    NoFreeName {
        /// The first of the names.
        path: PathBuf,
        /// How many others were tried.
        others: u32,
    },
}

/// Makes a [`FileError::Io`] about `path`.
pub fn io_error(path: &Path) -> impl FnOnce(std::io::Error) -> FileError {
    let path = path.to_owned();
    move |cause| FileError::Io { path, cause }
}

/// Writes `text` to `output`, replacing any file there. An older file stays as it was if that fails.
///
/// # Errors
///
/// Returns a [`FileError`] if the file can't be made or written.
pub fn write_text(output: &Path, text: &str) -> Result<(), FileError> {
    let (unfinished, mut file) = Unfinished::create(output)?;
    file.write_all(text.as_bytes()).map_err(io_error(unfinished.path()))?;
    drop(file);
    unfinished.put_in_place()
}

/// Writes `value` to `output` as JSON, as [`write_text`] does.
///
/// # Errors
///
/// Returns a [`FileError`] if the file can't be made or written.
pub fn write_json(output: &Path, value: &impl Serialize) -> Result<(), FileError> {
    let text = serde_json::to_string_pretty(value).map_err(|cause| io_error(output)(cause.into()))?;
    write_text(output, &format!("{text}\n"))
}

impl Unfinished {
    /// Creates the file that is to become `output`, under the first name that nothing has:
    /// `<output>.partial`, `<output>.partial-1` and so on up to 9.
    ///
    /// # Errors
    ///
    /// Returns a [`FileError`] if `output` is a folder, all of these names are taken, or the file can't be made.
    pub fn create(output: &Path) -> Result<(Self, File), FileError> {
        if output.is_dir() {
            return Err(FileError::NotAFile {
                path: output.to_owned(),
            });
        }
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
                Err(cause) => return Err(FileError::Io { path, cause }),
            }
        }
        Err(FileError::NoFreeName {
            path: first,
            others: OTHER_NAMES,
        })
    }

    /// Where the file is until it is put in its place.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Removes the file that has the name that this one is to get, if there is one.
    ///
    /// # Errors
    ///
    /// Returns a [`FileError`] if it can't be removed.
    pub fn remove_older(&self) -> Result<(), FileError> {
        match fs::remove_file(&self.output) {
            Err(cause) if cause.kind() != ErrorKind::NotFound => Err(io_error(&self.output)(cause)),
            _ => Ok(()),
        }
    }

    /// Gives the file its name, replacing any file that has it.
    ///
    /// # Errors
    ///
    /// Returns a [`FileError`] if the file can't be renamed.
    pub fn put_in_place(self) -> Result<(), FileError> {
        let output = self.output.clone();
        self.put_at(&output)
    }

    /// Gives the file another name than the one that it was created for, replacing any file that has it.
    ///
    /// # Errors
    ///
    /// Returns a [`FileError`] if the file can't be renamed.
    pub fn put_at(mut self, output: &Path) -> Result<(), FileError> {
        fs::rename(&self.path, output).map_err(io_error(output))?;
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
