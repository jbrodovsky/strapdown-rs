# strapdown-cli

The command-line tool of [strapdown](https://github.com/jbrodovsky/strapdown-rs/tree/v2), in
development. The binary is `strapdown`, and its only command so far is `import`, of a Sensor Logger
folder or of a table as v1 replayed it. It can't replay a log yet.

## Importing a recording

A recording of the Sensor Logger phone app:

```bash
cargo run --release -p strapdown-cli -- import --from sensor-logger <folder> -o drive.mcap
```

This turns a folder of CSV files from the Sensor Logger phone app into a log, and prints how many
samples, fixes, gaps and segments it wrote. It also prints how many fixes it dropped, and how many
gyroscope and accelerometer rows it skipped because they were out of order. It doesn't count the
other samples that it leaves out, such as those before the first usable fix. It reads the files of
Android phones and of iPhones.

- The recording is only read. An output inside its folder is refused, and so is one that a link in
  that folder leads to.
- The log appears under its name once it is complete, and only then replaces an older one. Until then
  it is `<output>.partial`, or `<output>.partial-1` and so on if that name is taken. A failed import
  removes its own unfinished file and no other. One that is killed leaves it behind.
- A hole of up to 1 s in the IMU data becomes a gap. After a longer one, a new segment starts at the
  first fix with a position, a speed and bearing, and an orientation.
- If the accelerometer reads gravity upside down, every force is negated, and the summary says so.

What it doesn't do yet:

- From a folder, it reads only the gyroscope, accelerometer, orientation, GNSS and metadata files.
- It takes the phone's orientation as it is. In a vehicle, the heading can be far off, and nothing
  checks it.
- It refuses an iPhone recording from version 1.51 of the app or later if "Standardise Units &
  Frames" was on, because the app then changes the orientation and doesn't say how. It also refuses
  one that may be such a recording, because its version or that setting can't be read.
- The log's body axes are the phone's own, not the vehicle's.

### Tables, as version 1 replayed them

```bash
cargo run --release -p strapdown-cli -- import --from table --stamps start <file.csv> -o drive.mcap
```

This reads a recording that was resampled into one CSV file with a fixed spacing between its rows.

- `--stamps` says which end of its row each stamp is at, because the file doesn't. The tables that
  came with v1 are stamped at the `start`, and so are those that the `memsnav` package made before
  2026-12-22; those that it made since are stamped at the `end`. The wrong one shifts the IMU data by a row against the fixes.
- `--fix-offset <seconds>` says how long after its row's stamp each fix was measured. It is 0 if not
  given, may be negative, and is at most 10 either way. v1's 1 Hz test recording needs 0.805.
- **A table made from an iPhone recording must not be imported this way.** A table doesn't say which
  phone made it, and the orientation is read as Android reports it. Import the raw recording instead.
- A row whose quaternion is blank, not finite or shorter than 0.5 has no orientation. Its IMU data and
  fix are still used. A run starts with the orientation of the nearest row that has one, if that row's
  middle is within 1 s of the start, and otherwise at a later fix. So a table whose rows are more than
  2 s apart can't start a run. v1's
  preprocessing averaged the quaternions of each row, which shortens them where their sign changes. A
  longer one is taken as it is, although it can be off.
- A blank cell of the gyroscope or the accelerometer is an error.

The rules in full are in the documentation of `strapdown_cli::import`.

## Logs

The library half also has the log format, in `strapdown_cli::log`. A log is an
[MCAP](https://mcap.dev) file that holds a recording's start states and sensor events, and the
solutions and reports of a replay, as JSON messages. `LogWriter` writes one and `LogReader` reads
it back a piece at a time, so a long recording is never in memory whole.

- Every number reads back bit for bit. NaN and infinity are refused when written.
- A log that was cut short, or whose writer was killed, gives the messages of every complete
  chunk and then an error. At most one chunk is lost: 65 KiB, under 3 s of 100 Hz IMU data.
- A damaged log gives an error. It can come at the end of the file, after items around a lost chunk,
  so trust what a log gave only once all of it has been read.
- A log takes about 300 bytes per message, so an hour of 100 Hz IMU data is about 100 MB. Logs are
  not compressed, because the compressors that MCAP names need a C compiler.

## License

Licensed under either the Apache License, Version 2.0 or the MIT license, at your option.
