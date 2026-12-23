//! Where the log of an import goes.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::ErrorKind;
use std::iter;
use std::path::{Path, PathBuf, is_separator};

use super::error::io_error;
use super::{ImportError, ImportSummary};
use crate::log::LogWriter;

/// How many names are tried for the unfinished log after the first one.
const OTHER_NAMES: u32 = 9;

/// Runs `import` and puts the log it writes at `output`, replacing any file there. The log appears
/// there only once it is complete.
///
/// Until then it is in a new file beside `output`, called `<output>.partial`. If something has that
/// name already, it is left alone, and the file is called `<output>.partial-1`, or the next number up
/// to 9 that is free. If the import fails, the new file is removed and `output` is left as it was. A
/// process that is killed leaves its unfinished file behind.
///
/// `recording` is the file or folder that `import` reads. An `output` that is inside it, also by way
/// of `..` or a symbolic link, is refused before anything is written. So is one that a link in the
/// recording's folder leads to.
///
/// # Errors
///
/// Returns an [`ImportError`] if `output` is a folder, if it is inside `recording` or a link there
/// leads to it, if its folder does not exist, if ten unfinished logs of it exist, if the log cannot
/// be written, or if `import` fails.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use strapdown_cli::import;
///
/// let folder = Path::new("2025-06-08_20-39-13");
/// let summary = import::to_file(folder, Path::new("drive.mcap"), |out| import::sensor_logger(folder, out))?;
/// println!("{summary}");
/// # Ok::<(), import::ImportError>(())
/// ```
pub fn to_file(
    recording: &Path,
    output: &Path,
    import: impl FnOnce(&mut LogWriter) -> Result<ImportSummary, ImportError>,
) -> Result<ImportSummary, ImportError> {
    refuse_folder(output)?;
    refuse_inside(recording, output)?;
    let (partial, file) = create_beside(output)?;
    let imported = write_log(&partial, file, import).and_then(|summary| {
        fs::rename(&partial, output).map_err(io_error(output))?;
        Ok(summary)
    });
    if imported.is_err() {
        // The first error is the one to report.
        fs::remove_file(&partial).ok();
    }
    imported
}

/// Creates a file for the unfinished log beside `output`, under the first name that nothing has.
fn create_beside(output: &Path) -> Result<(PathBuf, File), ImportError> {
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
            Ok(file) => return Ok((path, file)),
            Err(cause) if cause.kind() == ErrorKind::AlreadyExists => {}
            Err(cause) => return Err(io_error(&path)(cause)),
        }
    }
    Err(ImportError::NoFreeName {
        path: first,
        others: OTHER_NAMES,
    })
}

/// Runs `import` on a new log in `file`, which is at `path`, and closes the log.
fn write_log(
    path: &Path,
    file: File,
    import: impl FnOnce(&mut LogWriter) -> Result<ImportSummary, ImportError>,
) -> Result<ImportSummary, ImportError> {
    let mut writer = LogWriter::start(path, file)?;
    let summary = import(&mut writer)?;
    writer.finish()?;
    Ok(summary)
}

/// Fails if `output` is a folder, or can only name one because it ends in a separator.
fn refuse_folder(output: &Path) -> Result<(), ImportError> {
    let last = output.as_os_str().as_encoded_bytes().last();
    let ends_in_separator = last.is_some_and(|byte| is_separator(char::from(*byte)));
    if ends_in_separator || output.is_dir() {
        return Err(not_a_file(output));
    }
    Ok(())
}

fn not_a_file(output: &Path) -> ImportError {
    ImportError::NotAFile {
        path: output.to_owned(),
    }
}

/// Fails if `output` is `recording` or anything inside it, or the file that a link in it leads to.
fn refuse_inside(recording: &Path, output: &Path) -> Result<(), ImportError> {
    let name = output.file_name().ok_or_else(|| not_a_file(output))?;
    let folder = match output.parent() {
        Some(parent) if parent != Path::new("") => parent,
        _ => Path::new("."),
    };
    let real_folder = folder.canonicalize().map_err(io_error(folder))?;
    let real_recording = match recording.canonicalize() {
        Ok(real) => real,
        // Nothing can be inside it, and the importer says better what is missing.
        Err(cause) if cause.kind() == ErrorKind::NotFound => return Ok(()),
        Err(cause) => return Err(io_error(recording)(cause)),
    };
    // The output itself can be a link that leads into the recording. If it does not exist yet, no
    // link leads to it.
    let linked = match output.canonicalize() {
        Ok(real) => real.starts_with(&real_recording) || an_entry_leads_to(&real_recording, &real)?,
        Err(_) => false,
    };
    if linked || real_folder.join(name).starts_with(&real_recording) {
        return Err(ImportError::OutputInside {
            output: output.to_owned(),
            recording: recording.to_owned(),
        });
    }
    Ok(())
}

/// Whether something in the folder `recording` is `file`, or a link that leads to it.
fn an_entry_leads_to(recording: &Path, file: &Path) -> Result<bool, ImportError> {
    if !recording.is_dir() {
        return Ok(false);
    }
    for entry in fs::read_dir(recording).map_err(io_error(recording))? {
        let entry = entry.map_err(io_error(recording))?;
        // A link that leads nowhere does not lead to a file.
        if entry.path().canonicalize().is_ok_and(|real| real == file) {
            return Ok(true);
        }
    }
    Ok(false)
}
