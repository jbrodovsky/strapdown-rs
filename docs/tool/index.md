# The command-line tool

`strapdown` does without a program of your own what the crates do. It has four commands:

| Command | What it does | Page |
|---|---|---|
| `fly` | flies a simulated vehicle along legs or through a mission | [Fly](fly.md) |
| `plan` | finds a route around forbidden areas and hills | [Plan](plan.md) |
| `import` | turns a recording of real sensors into a log | [Import and replay](replay.md) |
| `replay` | runs a log through one or more estimators | [Import and replay](replay.md) |

Run it from the repository:

```bash
cargo run --release -p strapdown-cli -- fly examples/demo/multirotor.toml
```

or install it:

```bash
cargo install --path crates/strapdown-cli
strapdown fly examples/demo/multirotor.toml
```

**Paths in a config file are relative to the folder in which the command runs**, not to that of the file. An unknown key
is an error, and nothing runs.

## Logs

`fly`, `import` and `replay` write logs as [MCAP](https://mcap.dev) files, with JSON messages. They hold
the sensor events, the solutions, and what was done with each measurement. That of a flight also has the truth. Every number reads back bit for bit. An
hour of IMU data at 100 Hz takes about 100 MB.

A log of a recording has the places of the recording in it. Treat it like the recording.
