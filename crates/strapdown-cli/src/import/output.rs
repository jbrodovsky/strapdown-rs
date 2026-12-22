//! Where the log of an import goes.

use std::ffi::OsString;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use super::error::io_error;
use super::{ImportError, ImportSummary};
use crate::log::LogWriter;

/// Runs `import` and puts the log it writes at `output`, replacing any file there. The log appears
/// there only once it is complete.
///
/// Until then it is in a file beside `output`, called `<output>.partial`. If the import fails, that
/// file is removed and `output` is left as it was. A process that is killed leaves the partial file
/// behind, and the next import to the same output replaces it.
///
/// `recording` is the file or folder that `import` reads. An `output` that is inside it, also by way
/// of `..` or a symbolic link, is refused before anything is written.
///
/// # Errors
///
/// Returns an [`ImportError`] if `output` is inside `recording`, if its folder does not exist, if the
/// log cannot be written, or if `import` fails.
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
    refuse_inside(recording, output)?;
    let mut partial = OsString::from(output);
    partial.push(".partial");
    let partial = PathBuf::from(partial);
    // Creating a file writes through a link, which could lead into the recording. Removing it does
    // not.
    match fs::remove_file(&partial) {
        Err(cause) if cause.kind() != ErrorKind::NotFound => return Err(io_error(&partial)(cause)),
        _ => {}
    }
    let imported = write_log(&partial, import).and_then(|summary| {
        fs::rename(&partial, output).map_err(io_error(output))?;
        Ok(summary)
    });
    if imported.is_err() {
        // There may be nothing to remove, and the first error is the one to report.
        fs::remove_file(&partial).ok();
    }
    imported
}

/// Runs `import` on a new log at `path`, and closes the log.
fn write_log(
    path: &Path,
    import: impl FnOnce(&mut LogWriter) -> Result<ImportSummary, ImportError>,
) -> Result<ImportSummary, ImportError> {
    let mut writer = LogWriter::create(path)?;
    let summary = import(&mut writer)?;
    writer.finish()?;
    Ok(summary)
}

/// Fails if `output` is `recording` or anything inside it.
fn refuse_inside(recording: &Path, output: &Path) -> Result<(), ImportError> {
    let name = output.file_name().ok_or_else(|| ImportError::NotAFile {
        path: output.to_owned(),
    })?;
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
    // The output itself can be a link that leads into the recording.
    let linked = output
        .canonicalize()
        .is_ok_and(|real| real.starts_with(&real_recording));
    if linked || real_folder.join(name).starts_with(&real_recording) {
        return Err(ImportError::OutputInside {
            output: output.to_owned(),
            recording: recording.to_owned(),
        });
    }
    Ok(())
}
