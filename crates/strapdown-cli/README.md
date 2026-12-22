# strapdown-cli

The command-line tool of [strapdown](https://github.com/jbrodovsky/strapdown-rs/tree/v2), in
development. The binary is `strapdown`. It has no commands yet: it prints its help.

The library half has the log format, in `strapdown_cli::log`. A log is an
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

```bash
cargo run --release -p strapdown-cli
```

## License

Licensed under either the Apache License, Version 2.0 or the MIT license, at your option.
