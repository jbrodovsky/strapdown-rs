# The command-line tool

`strapdown` runs recorded or simulated sensor data through the navigation, without a program of your own. Its commands are:

| Command | What it does |
|---|---|
| `setup` | [prints a config file](replay.md#the-config) for a replay, with every option explained |
| `import` | [turns a recording](replay.md) of real sensors into a log |
| `replay` | [runs a log through](replay.md) one or more estimators |
| `repair` | [makes a whole log](replay.md#a-log-that-was-cut-short) of one that was cut short |
| `simulate` | [makes many simulated runs](simulate.md), and says how large the errors were and whether the estimators knew |
| `budget` | [says how large the errors will be](budget.md) and which source causes how much of them, from one run |
| `observe` | [says which states a flight shows](observe.md), how well, and which part of the way does it |
| `parts` | [lists the sensors](parts.md) that a config can name, and those of a file of your own |
| `states` | [lists what the filters of a config estimate](states.md), and what each measurement shows of it |
| `noise` | [finds the noise of an IMU](noise.md), from a recording in which it lay still |

Run it from the repository:

```bash
cargo run --release -p strapdown-cli -- replay examples/replay.toml
```

or install it:

```bash
cargo install --path crates/strapdown-cli
strapdown replay examples/replay.toml
```

**Paths in a config file are relative to the folder in which the command runs**, not to that of the file. An unknown key
is an error, and nothing runs.

## Logs

`import` and `replay` write logs as [MCAP](https://mcap.dev) files, with JSON messages. They hold
the sensor events, the solutions, and what was done with each measurement. Every number reads back bit for bit. An
hour of IMU data at 100 Hz takes about 100 MB.

[Look at a log](view.md) in 3D and as plots, also while it is written. [The log format](log-format.md) is there for programs
of your own.

A log of a recording has the places of the recording in it. Treat it like the recording.
