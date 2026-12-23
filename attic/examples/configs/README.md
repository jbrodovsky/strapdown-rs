# Example Configuration Files

This directory contains example scenario configuration files for use with `strapdown-sim`. Every `.yaml`, `.toml` and `.json` file at the top level is a complete `SimulationConfig` document: until the v1.0 freeze most were bare aiding fragments, which `--config` could not accept at all -- it parses a `SimulationConfig` and rejected them with ``missing field `mode` ``. The files under `json/` are not configuration files; see [Other files](#other-files). These scenarios demonstrate the various GNSS denial and degradation modes supported by the simulation.

## Configuration File Format

Each file is a `SimulationConfig`. `mode` is the only field without a default, and the aiding
settings live under an **`aiding`** block:

```yaml
mode: closed-loop
aiding:
  scheduler: { kind: pass_through }
  fault: { kind: none }
  seed: 42
```

Inside `aiding`:
- **scheduler**: Controls when GNSS measurements are available
- **fault**: Controls how GNSS measurements are corrupted
- **baro_scheduler**, **magnetometer_scheduler**: the same scheduling for the other two aiding
  channels, each on its own clock. Both default to `fixed_interval` at 1 Hz when omitted, so
  none of the files here sets them; neither channel is ever corrupted.
- **seed**: Random seed for reproducibility

`aiding` was called `gnss_degradation` before the v1.0 freeze -- it now carries the barometer
and magnetometer too, so the name no longer fitted. The old spelling still parses
(`#[serde(alias)]`), so existing config files keep working.

None of these files sets `is_enu`, so each one declares the **NED** default. Sensor Logger
exports are ENU, and `--enu` is ignored alongside `--config` like every other subcommand
argument, so add `is_enu: true` to the file when running one of these against Sensor Logger
data. The frame is checked rather than guessed: declaring the wrong one is rejected up front
with an error naming what to set (``Error: invalid configuration for `is_enu`: ...``), not
silently mechanized at 2 g.

`input` and `output` may be omitted, in which case they are `input.csv` and `output.csv` in the
working directory. **`--config` supplies the entire run**, so a subcommand and its `-i`/`-o`
and `--seed` arguments are ignored when it is present -- the CLI says as much in
`strapdown-sim --help` ("any subcommand given alongside it is ignored"). `--config` is a
top-level option and goes before any subcommand: `strapdown-sim cl --config x.toml` is rejected
with ``unexpected argument '--config' found``. Most of the scenario files here set neither
`input` nor `output`; the exceptions are `closed-loop-ukf.toml` (`input.csv` and `output.csv`,
the defaults), `parallel_example.toml` (`data/input` and `data/output`) and
`geonav_example.toml` (`data/input/sample.csv` and `data/output/geonav_result.csv`). Point a
scenario at your own data by setting those two keys in the file (or a copy of it), not by
passing paths on the command line.

See the [configuration guide](https://jbrodovsky.github.io/strapdown-rs/user-guide/configuration.html) for every key.

---

## Available Scenarios

### Baseline (No Degradation)

**File:** `baseline.yaml`

No GNSS degradation - all measurements pass through unchanged. Use this as a reference for comparing degraded scenarios.

```bash
strapdown-sim --config baseline.yaml
```

---

### Degraded Accuracy Scenarios

#### Full Rate with Degraded Accuracy

**File:** `degraded_fullrate.yaml`

GNSS measurements at full rate but with AR(1)-correlated position and velocity errors. Models low-SNR or multipath conditions.

#### Reduced Rate with Degraded Accuracy

**File:** `degraded_5s.yaml`

GNSS measurements every 5 seconds with degraded accuracy. Combines scheduling and fault injection.

---

### Scheduling Scenarios

#### Fixed Interval

**File:** `sched_10s.yaml`

GNSS updates every 10 seconds with no measurement corruption. Models reduced update rate.

#### Duty Cycle

**File:** `duty_10on_2off.yaml`

Alternates between 10 seconds of GNSS availability and 2 seconds of denial. Models periodic outages.

---

### Spoofing Scenarios

#### Slow Bias (Soft Spoofing)

**File:** `slowbias.yaml`

Slowly drifting position bias that appears plausible to the filter. Simulates gradual trajectory manipulation.

**File:** `slowbias_rot.yaml`

Same as above but with rotating drift direction.

#### Hijack (Hard Spoofing)

**File:** `hijack.yaml`

Abrupt position offset during a fixed time window. Simulates hard spoofing attack.

---

### Combined Scenarios

#### Combo: Reduced Rate + Degraded

**File:** `combo.yaml`

Combines reduced update rate (5s) with degraded measurement accuracy.

#### Combo: Duty Cycle + Hijack

**File:** `combo_duty_hijack.yaml`

Combines duty-cycled availability with hard spoofing.

---

### Longer Outages

**File:** `extended_gnss_denied.yaml`

Duty cycle of 60 s with GNSS and 300 s without. With `start_phase_s: 0.0` the run opens with
the 5-minute outage, before any fix.

**File:** `simple_dropout.yaml`

Duty cycle of 120 s with GNSS and 30 s without, opening with the 30 s outage.

---

### Filter Selection and Whole Runs

**File:** `particle_filter_comparison.yaml`

Closed loop with the UKF (`closed_loop.filter: ukf`), GNSS every 5 s with AR(1) errors
(`sigma_pos_m: 5.0`). The particle-filter half of the comparison is a copy of this file with
`mode: particle-filter`; the header comment walks through it.

**File:** `closed-loop-ukf.toml`

Closed loop with the UKF and no degradation, in TOML. Sets `input = "input.csv"` and
`output = "output.csv"`, which are the defaults anyway.

**File:** `parallel_example.toml`

Closed loop with the UKF over every CSV in `data/input`, written to `data/output`, with
`parallel = true` and logging to `simulation.log`. Run it from a directory that has a
`data/input` of trajectories, or change the two paths.

**File:** `geonav_example.toml`

Closed loop with the UKF plus gravity (`one_minute`) and magnetic (`two_minutes`) anomaly
aiding, one geophysical measurement per second. Needs `strapdown-sim` built with
`--features geonav`. Its `input`, `data/input/sample.csv`, is a placeholder that no file in the
repository matches: point it at a trajectory with `_gravity.nc` and `_magnetic.nc` maps beside
it.

---

## Usage Examples

### Command Line

```bash
# Using a config file. `input` and `output` come from the file; a subcommand and its
# arguments would be ignored here, so none is given.
strapdown-sim --config examples/configs/degraded_5s.yaml
```

To run a scenario against your own data, or with a different seed, set it in the file --
`--seed` on the command line is ignored alongside `--config` just as `-i`/`-o` are:

```yaml
input: data/input.csv
output: results/degraded_5s.csv
aiding:
  seed: 123
```

### Batch Processing

Because `--config` ignores `-i`/`-o`, a batch has to vary the paths *in the file*. Write a
copy per scenario and run that:

```bash
#!/bin/bash
# Run all scenarios, each against data/input.csv and into its own output file.
mkdir -p results .scenarios
for config in examples/configs/*.yaml; do
  name=$(basename "$config" .yaml)
  { cat "$config"
    echo "input: data/input.csv"
    echo "output: results/${name}.csv"
  } > ".scenarios/${name}.yaml"
  strapdown-sim --config ".scenarios/${name}.yaml"
done
```

Passing `-o "results/${name}.csv"` instead would be silently ignored and every scenario would
write to the same `output.csv`.

---

## Other Files

`gnss_degradation.yaml`, `gnss_degradation.toml` and `gnss_degradation.json` are one scenario
-- GNSS every 10 s with AR(1) errors -- written in each of the three formats `--config` reads.
They are the only scenario provided in more than one format.

`json/` holds ten `{"name", "args"}` files (`baseline`, `combo`, `combo_duty_hijack`,
`degraded_5s`, `degraded_fullrate`, `duty_10on_2off`, `hijack`, `sched_10s`, `slowbias`,
`slowbias_rot`). They are **not** configuration files: each is a list of command-line
arguments for the YAML scenario of the same name, in the command line's vocabulary
(`--sched fixed`, `--fault slowbias`) rather than the configuration file's (`fixed_interval`,
`slow_bias`). Nothing in the repository reads them, and `--config` rejects them with
``missing field `mode` ``.

---

## Creating Custom Scenarios

To create a custom scenario:

1. Copy an existing configuration as a starting point
2. Modify the scheduler and/or fault sections
3. Save with a `.yaml`, `.json`, or `.toml` extension

### Scheduler Options

These all sit under the `aiding:` block shown above.

```yaml
# All measurements pass through
scheduler:
  kind: pass_through

# Fixed interval updates
scheduler:
  kind: fixed_interval
  interval_s: 10.0
  phase_s: 0.0

# Duty cycle (ON/OFF periods)
scheduler:
  kind: duty_cycle
  on_s: 30.0
  off_s: 60.0
  start_phase_s: 0.0   # note: not `phase_s`, which belongs to fixed_interval
```

The same three kinds configure `baro_scheduler` and `magnetometer_scheduler`. Both default to
one measurement per second rather than to `pass_through`: before #375 they were emitted once
per record, which tied their rate to the log's rather than the sensor's — 1 Hz on a Sensor
Logger export, 50 Hz on a synthetic trajectory. Set `kind: pass_through` explicitly to get one
per record back.

```yaml
baro_scheduler:
  kind: duty_cycle       # a barometer outage, independent of the GNSS one
  on_s: 60.0
  off_s: 60.0
  start_phase_s: 0.0
```

> **Config files and CLI flags use different names for the same thing.** In a config file the
> scheduler kinds are `pass_through`, `fixed_interval` and `duty_cycle`, matching the
> `MeasurementScheduler` variants. The equivalent CLI flags are `--sched passthrough|fixed|duty`, and
> the duty phase is `--duty-phase-s` rather than `--phase-s`. A misspelled *value* is an
> error: an unknown `kind` stops the run with ``unknown variant `dutycycle`, expected one of
> `pass_through`, `fixed_interval`, `duty_cycle` ``, and so does a missing required field,
> such as a `duty_cycle` without `start_phase_s`. A misspelled *key or section* is silently
> ignored: `schedular:` in place of `scheduler:`, or `aidng:` in place of `aiding:`, leaves
> that setting at its default and the run proceeds with no degradation at all.
> `core/tests/example_configs.rs` guards the files in this directory against exactly that.

### Fault Model Options

These all sit under the `aiding:` block shown above.

```yaml
# No corruption
fault:
  kind: none

# AR(1) correlated noise
fault:
  kind: degraded
  rho_pos: 0.99
  sigma_pos_m: 3.0
  rho_vel: 0.95
  sigma_vel_mps: 0.3
  r_scale: 5.0

# Slow drifting bias
fault:
  kind: slow_bias
  drift_n_mps: 0.02
  drift_e_mps: 0.0
  q_bias: 1e-6
  rotate_omega_rps: 0.0

# Hard spoofing window
fault:
  kind: hijack
  offset_n_m: 50.0
  offset_e_m: 0.0
  start_s: 120.0
  duration_s: 60.0
```

---

## Reproducibility Notes

- Always specify the `seed` value for reproducible results
- The same seed with the same configuration will produce identical results
- Use different seeds to generate multiple realizations for Monte Carlo analysis
