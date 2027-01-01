//! Every number that the filter of a config works with, for a program that builds the same filter on the vehicle.
//!
//! A config says little: `kind = "ekf"`, the part of the IMU and which sensors there are. The rest are defaults, numbers of data sheets and
//! rules that lead from one to the other. [`EstimatorSettings`] is what comes of all that, in SI units and to the last bit, so that a
//! filter that is made of it by hand works with the numbers of the [estimator](crate::replay::AnyScheme) itself. What only the
//! start knows isn't here: its biases and their deviations, and the [magnetic field](crate::magnetic_field) of the place.

use serde::Serialize;
use strapdown::{
    BlockSigmas, GateConfig, GaussMarkov, InsConfig, InsNoise, LastingGnssError, NavError, StateLayout, blocks,
};

use crate::config::{BlockRole, EstimatorConfig, LateMeasurements, STANDSTILL_ACCEL_NOISE, STANDSTILL_GYRO_NOISE};
use crate::replay::by_history::{DELAY_STEPS, ROLLBACK_STEPS, WAITING};
use crate::replay::{OTHER_HEADINGS, UNUSED_BARO_BIAS, UNUSED_MAG_BIAS};

/// What an estimator works with. As JSON it is for a program.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EstimatorSettings {
    /// What the config calls the estimator.
    pub name: String,
    /// The [scheme](crate::config::Scheme) of its INS, as in a config. With several INS, the rest here is for each of them.
    pub scheme: &'static str,
    /// The [kind](crate::config::EstimatorKind) of its filter, as in a config.
    pub kind: &'static str,
    /// How many states its filter has.
    pub states: usize,
    /// The [blocks] of its states besides the motion itself.
    pub blocks: Vec<BlockSettings>,
    /// Whether the config chose the blocks. Otherwise they follow from the sensors, and the filter is one of the [states with a
    /// name](strapdown::NavState), such as [`NavState19`](strapdown::NavState19).
    pub are_blocks_chosen: bool,
    /// The [states of one's own](EstimatorConfig::own_states) after those of the blocks. They aren't in [`states`](Self::states).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub own_states: Option<OwnStatesSettings>,
    /// Which sensors it uses besides the IMU and the receivers.
    pub sensors: UsedSensors,
    /// What it does about measurements that come late.
    pub late_measurements: LateSettings,
    /// How many other headings it tries besides that of the start. Zero for none.
    pub other_headings: usize,
    /// What the standard deviations of each fix are multiplied by.
    pub gnss_scale: f64,
    /// The noise that it expects.
    pub noise: NoiseSettings,
    /// How it takes measurements in.
    pub ins: InsSettings,
    /// How uncertain it is at its start of what no start says.
    pub start: StartSettings,
}

/// A block of states.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BlockSettings {
    /// The name of its constant in [`strapdown::blocks`].
    pub name: &'static str,
    /// Whether the filter only [considers](crate::config::BlockRole::Considered) it.
    pub is_considered: bool,
}

/// States of one's own. How uncertain they are at the start, and their noise, are in the code of their block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct OwnStatesSettings {
    /// What they are called.
    pub name: &'static str,
    /// How many there are.
    pub states: usize,
    /// Whether the filter only [considers](crate::config::BlockRole::Considered) them.
    pub is_considered: bool,
}

impl OwnStatesSettings {
    /// Those of `config`, if its filter has any.
    fn of(config: &EstimatorConfig) -> Option<Self> {
        let own = config.own_states.as_ref()?;
        let states = own.states();
        (own.role() != BlockRole::LeftOut).then(|| Self {
            name: states.name,
            states: states.states.len(),
            is_considered: own.role() == BlockRole::Considered,
        })
    }
}

/// Which sensors an estimator uses besides the IMU and the receivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct UsedSensors {
    /// A barometer.
    pub baro: bool,
    /// A magnetometer. It needs the Earth's magnetic field at the start.
    pub mag: bool,
    /// An airspeed sensor.
    pub airspeed: bool,
}

/// What an estimator does about measurements that come late.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum LateSettings {
    /// It reports them as unused.
    Unused,
    /// It goes back to their time, as [`with_rollback`](strapdown::Ins::with_rollback).
    Rollback {
        /// How many steps it stores.
        steps: usize,
    },
    /// Its filter stays behind, as [`with_delayed_horizon`](strapdown::Ins::with_delayed_horizon).
    DelayedHorizon {
        /// By how many steps.
        steps: usize,
        /// How many measurements can wait for it.
        waiting: usize,
    },
}

/// The [noise](InsNoise) of a filter. Each number is what the type of its field gives with `si()`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct NoiseSettings {
    /// Of the accelerometer, in m/s² per √Hz.
    pub accel: f64,
    /// Of the gyroscope, in rad/s per √Hz.
    pub gyro: f64,
    /// The random walk of the accelerometer's bias, in m/s² per √s.
    pub accel_bias: f64,
    /// That of the gyroscope's bias, in rad/s per √s.
    pub gyro_bias: f64,
    /// That of the barometer's bias, in m per √s.
    pub baro_bias: f64,
    /// That of the magnetometer's bias, in T per √s.
    pub mag_bias: f64,
    /// That of the wind, in m/s per √s.
    pub wind: f64,
    /// The lasting error of the GNSS position, in metres.
    pub gnss_error: WanderSettings,
    /// The current of the water, in m/s.
    pub water_current: WanderSettings,
}

/// Something that [wanders](strapdown::GaussMarkov) about zero.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct WanderSettings {
    /// Its standard deviation in the long run, in SI units.
    pub deviation: f64,
    /// How long it takes until 37 % are left, in seconds.
    pub time_constant_s: f64,
}

/// How an INS takes measurements in: an [`InsConfig`] without its noise.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct InsSettings {
    /// From the navigated point to the GNSS antenna, forward, right and down, in metres.
    pub gnss_lever_arm_m: [f64; 3],
    /// How long IMU samples are joined, in microseconds.
    pub filter_interval_us: u64,
    /// Which measurements are rejected. `None` for none.
    pub gate: Option<GateSettings>,
    /// How far a magnetometer is off besides its noise and its bias, in T.
    pub unmodeled_magnetic_field_t: f64,
    /// The lasting error of the receiver to the north, to the east and down, in metres. `None` for what it states.
    pub lasting_gnss_error_ned_m: Option<[f64; 3]>,
    /// How far the time of a fix may be off, in seconds.
    pub gnss_timing_error_s: f64,
    /// How far the velocity of a fix is off besides what the receiver states, in m/s.
    pub unmodeled_gnss_velocity_m_s: f64,
    /// How much the vehicle accelerates on average over a second, in m/s². `None` to make nothing of that.
    pub unaided_acceleration_m_s2: Option<f64>,
    /// Whether the vehicle only moves along its nose.
    pub moves_nose_first: bool,
    /// From which airspeed on the sensor is used, in m/s.
    pub least_airspeed_m_s: f64,
    /// How far the nose of an aircraft is off from its way through the air, in radians. `None` to make nothing of that.
    pub sideslip_rad: Option<f64>,
    /// The noise of an IMU that stands, by which a standstill is told. `None` to make nothing of one.
    ///
    /// [`Movement::limits`](strapdown::Movement::limits) takes it with the deviations of the biases at the start. The norm of the gyroscope's
    /// bias there goes on top of `gyro_mean`, and that of the accelerometer's on top of `accel_offset`.
    pub standstill: Option<RestSettings>,
}

/// Which measurements a filter rejects: a [`GateConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct GateSettings {
    /// The share of good measurements that pass.
    pub probability: f64,
    /// How many times the stated deviation is allowed.
    pub inflation: f64,
    /// After how many rejections in a row one is fused all the same. `None` for never.
    pub forced_after: Option<u32>,
}

/// The noise of an IMU that stands.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct RestSettings {
    /// Of the accelerometer, in m/s² per √Hz.
    pub accel: f64,
    /// Of the gyroscope, in rad/s per √Hz.
    pub gyro: f64,
}

/// How uncertain a filter is at its start, as standard deviations: a [`BlockSigmas`] and what replaces numbers of the start.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct StartSettings {
    /// Of the barometer's bias, in metres, in place of the start's. `None` if the start has to state it, or if there is no such state.
    pub baro_bias_m: Option<f64>,
    /// Of the magnetometer's bias, in T, in place of the start's. `None` as for the barometer.
    pub mag_bias_t: Option<f64>,
    /// Of the wind along each axis, in m/s, in place of the usual one.
    pub wind_m_s: Option<f64>,
    /// Of the scale of the accelerometer, as a ratio.
    pub accel_scale: f64,
    /// Of the misalignment of the accelerometer, in radians.
    pub accel_misalignment_rad: f64,
    /// Of the scale of the gyroscope, as a ratio.
    pub gyro_scale: f64,
    /// Of the misalignment of the gyroscope, in radians.
    pub gyro_misalignment_rad: f64,
    /// Of the lever arm of the antenna, in metres.
    pub gnss_lever_arm_m: f64,
    /// Of the lasting error of the GNSS position, in metres.
    pub gnss_error_m: f64,
    /// Whether the position of the start is that of a fix, with this error in it.
    pub starts_from_a_fix: bool,
    /// Of the scale of the odometer, as a ratio.
    pub odometer_scale: f64,
    /// Of the current of the water, in m/s.
    pub water_current_m_s: f64,
    /// Of the delay of the receiver, in seconds.
    pub gnss_delay_s: f64,
}

/// The names of the lists of one block in [`strapdown::blocks`], in the order of the states.
const NAMES: [(&str, u32); 14] = [
    ("ACCEL_BIAS", blocks::ACCEL_BIAS),
    ("GYRO_BIAS", blocks::GYRO_BIAS),
    ("BARO_BIAS", blocks::BARO_BIAS),
    ("MAG_BIAS", blocks::MAG_BIAS),
    ("WIND", blocks::WIND),
    ("ACCEL_SCALE", blocks::ACCEL_SCALE),
    ("ACCEL_MISALIGNMENT", blocks::ACCEL_MISALIGNMENT),
    ("GYRO_SCALE", blocks::GYRO_SCALE),
    ("GYRO_MISALIGNMENT", blocks::GYRO_MISALIGNMENT),
    ("GNSS_LEVER_ARM", blocks::GNSS_LEVER_ARM),
    ("GNSS_ERROR", blocks::GNSS_ERROR),
    ("ODOMETER_SCALE", blocks::ODOMETER_SCALE),
    ("WATER_CURRENT", blocks::WATER_CURRENT),
    ("GNSS_DELAY", blocks::GNSS_DELAY),
];

impl EstimatorSettings {
    /// What the estimator of `config` works with.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`], which names the setting, if one of the estimator's cannot be used.
    pub fn of(config: &EstimatorConfig) -> Result<Self, NavError> {
        let ins = config.ins_config()?;
        let chosen = config.chosen_blocks();
        let known = chosen.map_or_else(|| config.usual_blocks(), |chosen| chosen.known);
        let considered = chosen.map_or(blocks::NONE, |chosen| chosen.considered);
        let noise = chosen.map_or(ins.noise, |_| {
            crate::replay::by_blocks::noise_of(&ins.noise, config.blocks.noise(known), known)
        });
        Ok(Self {
            name: config.name().to_owned(),
            scheme: config.scheme.name(),
            kind: config.kind.name(),
            states: StateLayout::of_blocks(known).map_or(0, |layout| layout.states().count()),
            blocks: NAMES
                .into_iter()
                .filter(|(_, block)| known & block != 0)
                .map(|(name, block)| BlockSettings {
                    name,
                    is_considered: considered & block != 0,
                })
                .collect(),
            are_blocks_chosen: chosen.is_some(),
            own_states: OwnStatesSettings::of(config),
            sensors: UsedSensors {
                baro: config.baro,
                mag: config.mag,
                airspeed: config.airspeed,
            },
            late_measurements: config.late_measurements.into(),
            other_headings: if config.heading_search { OTHER_HEADINGS } else { 0 },
            gnss_scale: config.gnss_scale,
            noise: noise.into(),
            ins: InsSettings::of(&ins, config),
            start: StartSettings::of(config, known),
        })
    }
}

impl From<LateMeasurements> for LateSettings {
    fn from(late: LateMeasurements) -> Self {
        match late {
            LateMeasurements::Unused => Self::Unused,
            LateMeasurements::Rollback => Self::Rollback { steps: ROLLBACK_STEPS },
            LateMeasurements::DelayedHorizon => Self::DelayedHorizon {
                steps: DELAY_STEPS,
                waiting: WAITING,
            },
        }
    }
}

impl From<InsNoise> for NoiseSettings {
    fn from(noise: InsNoise) -> Self {
        let GaussMarkov {
            deviation: error,
            time_constant: error_lasts,
        } = noise.blocks.gnss_error;
        let GaussMarkov {
            deviation: current,
            time_constant: current_lasts,
        } = noise.blocks.water_current;
        Self {
            accel: noise.accel.si(),
            gyro: noise.gyro.si(),
            accel_bias: noise.accel_bias.si(),
            gyro_bias: noise.gyro_bias.si(),
            baro_bias: noise.baro_bias.si(),
            mag_bias: noise.mag_bias.si(),
            wind: noise.wind.si(),
            gnss_error: WanderSettings {
                deviation: error.value,
                time_constant_s: error_lasts.value,
            },
            water_current: WanderSettings {
                deviation: current.value,
                time_constant_s: current_lasts.value,
            },
        }
    }
}

impl InsSettings {
    /// Those of `ins`, which `config` asked for.
    fn of(ins: &InsConfig, config: &EstimatorConfig) -> Self {
        // Each field is named, so that a new one can't be forgotten here. The two that are passed over need the start.
        let InsConfig {
            noise: _,
            gnss_lever_arm,
            filter_interval,
            gate,
            magnetic_field: _,
            unmodeled_magnetic_field,
            lasting_gnss_error,
            gnss_timing_error,
            unmodeled_gnss_velocity,
            unaided_acceleration,
            moves_nose_first,
            least_airspeed,
            sideslip,
            standstill: _,
        } = *ins;
        Self {
            gnss_lever_arm_m: (*gnss_lever_arm.si()).into(),
            filter_interval_us: filter_interval.0,
            gate: gate.map(GateSettings::from),
            unmodeled_magnetic_field_t: unmodeled_magnetic_field.value,
            lasting_gnss_error_ned_m: match lasting_gnss_error {
                LastingGnssError::AsStated | LastingGnssError::AsStatedByMore(_) => None,
                LastingGnssError::NorthEastDown(deviations) => Some(deviations.map(|deviation| deviation.value)),
            },
            gnss_timing_error_s: gnss_timing_error.value,
            unmodeled_gnss_velocity_m_s: unmodeled_gnss_velocity.value,
            unaided_acceleration_m_s2: unaided_acceleration.map(|acceleration| acceleration.value),
            moves_nose_first,
            least_airspeed_m_s: least_airspeed.value,
            sideslip_rad: sideslip.map(|angle| angle.value),
            standstill: config.standstill.then(|| RestSettings {
                accel: config
                    .standstill_accel_noise_m_s2_per_sqrt_hz
                    .unwrap_or(STANDSTILL_ACCEL_NOISE),
                gyro: config
                    .standstill_gyro_noise_rad_s_per_sqrt_hz
                    .unwrap_or(STANDSTILL_GYRO_NOISE),
            }),
        }
    }
}

impl From<GateConfig> for GateSettings {
    fn from(gate: GateConfig) -> Self {
        Self {
            probability: gate.probability,
            inflation: gate.inflation,
            forced_after: gate.forced_after.map(u32::from),
        }
    }
}

impl StartSettings {
    /// Those of a filter that knows of the blocks in `known`.
    fn of(config: &EstimatorConfig, known: u32) -> Self {
        let BlockSigmas {
            calibration,
            gnss_lever_arm,
            gnss_error,
            starts_from_a_fix,
            odometer_scale,
            water_current,
            gnss_delay,
        } = config.blocks.sigmas(config.calibration_sigmas());
        let is_unused = |block: u32, is_used: bool| known & block != 0 && !is_used;
        Self {
            baro_bias_m: is_unused(blocks::BARO_BIAS, config.baro).then_some(UNUSED_BARO_BIAS),
            mag_bias_t: is_unused(blocks::MAG_BIAS, config.mag).then_some(UNUSED_MAG_BIAS),
            wind_m_s: config.blocks.wind.and_then(|wind| wind.start_m_s),
            accel_scale: calibration.accel_scale.value,
            accel_misalignment_rad: calibration.accel_misalignment.value,
            gyro_scale: calibration.gyro_scale.value,
            gyro_misalignment_rad: calibration.gyro_misalignment.value,
            gnss_lever_arm_m: gnss_lever_arm.value,
            gnss_error_m: gnss_error.value,
            starts_from_a_fix,
            odometer_scale,
            water_current_m_s: water_current.value,
            gnss_delay_s: gnss_delay.value,
        }
    }
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroU32;

    use strapdown::uom::si::f64::{Acceleration, Angle, Length, MagneticFluxDensity, Time, Velocity};
    use strapdown::uom::si::{acceleration, angle, length, magnetic_flux_density, time, velocity};
    use strapdown::{
        AccelBiasWalk, AccelNoise, BaroBiasWalk, BlockNoise, GyroBiasWalk, GyroNoise, MagBiasWalk, Micros, NavState,
        Vec3, WindWalk,
    };

    use super::*;

    /// The settings of an estimator with `keys` in its section of a config file.
    fn settings(keys: &str) -> EstimatorSettings {
        let config: EstimatorConfig = toml::from_str(keys).unwrap();
        EstimatorSettings::of(&config).unwrap()
    }

    #[test]
    fn the_blocks_are_those_that_the_filter_has() {
        let plain = settings("kind = \"ukf\"\nbaro = true");
        let names: Vec<_> = plain.blocks.iter().map(|block| block.name).collect();
        assert_eq!(names, ["ACCEL_BIAS", "GYRO_BIAS", "BARO_BIAS", "MAG_BIAS"]);
        assert_eq!((plain.states, plain.are_blocks_chosen, plain.kind), (19, false, "ukf"));

        let chosen = settings(
            "kind = \"ekf\"\nblocks = { gyro_bias = { role = \"left_out\" }, gnss_delay = { role = \"considered\", start_s = 0.1 } }",
        );
        let blocks: Vec<_> = (chosen.blocks.iter())
            .map(|block| (block.name, block.is_considered))
            .collect();
        assert_eq!(blocks, [("ACCEL_BIAS", false), ("GNSS_DELAY", true)]);
        assert_eq!((chosen.states, chosen.are_blocks_chosen), (13, true));
        assert_eq!(chosen.start.gnss_delay_s.to_bits(), 0.1_f64.to_bits());
    }

    #[test]
    fn every_name_is_that_of_a_different_block() {
        let all = NAMES.iter().fold(blocks::NONE, |all, (_, block)| {
            assert_eq!(all & block, 0);
            all | block
        });
        let layout = StateLayout::of_blocks(all).unwrap();
        assert_eq!(layout.states().count(), blocks::error_states(all));
        assert!(layout.states().count() > NavState::<f64, 24, 39>::layout().states().count());
    }

    #[test]
    fn a_sensor_that_is_not_used_replaces_what_the_start_says_of_its_bias() {
        assert_eq!(settings("kind = \"ekf\"").start.baro_bias_m, None);
        let with_baro = settings("kind = \"ekf\"\nbaro = true").start;
        assert_eq!((with_baro.baro_bias_m, with_baro.mag_bias_t), (None, Some(1e-6)));
        let with_both = settings("kind = \"ekf\"\nbaro = true\nmag = true").start;
        assert_eq!((with_both.baro_bias_m, with_both.mag_bias_t), (None, None));
    }

    /// The INS that a program makes of the numbers.
    fn made_of(settings: &EstimatorSettings) -> InsConfig {
        let (noise, ins) = (&settings.noise, &settings.ins);
        let length = Length::new::<length::meter>;
        let velocity = Velocity::new::<velocity::meter_per_second>;
        let seconds = Time::new::<time::second>;
        let [forward, right, down] = ins.gnss_lever_arm_m;
        InsConfig {
            gnss_lever_arm: Vec3::forward_right_down::<length::meter>(forward, right, down),
            filter_interval: Micros(ins.filter_interval_us),
            gate: ins.gate.map(|gate| GateConfig {
                probability: gate.probability,
                inflation: gate.inflation,
                forced_after: gate.forced_after.and_then(NonZeroU32::new),
            }),
            unmodeled_magnetic_field: MagneticFluxDensity::new::<magnetic_flux_density::tesla>(
                ins.unmodeled_magnetic_field_t,
            ),
            lasting_gnss_error: ins
                .lasting_gnss_error_ned_m
                .map_or(LastingGnssError::AsStated, |error| {
                    LastingGnssError::NorthEastDown(error.map(length))
                }),
            gnss_timing_error: seconds(ins.gnss_timing_error_s),
            unmodeled_gnss_velocity: velocity(ins.unmodeled_gnss_velocity_m_s),
            unaided_acceleration: ins
                .unaided_acceleration_m_s2
                .map(Acceleration::new::<acceleration::meter_per_second_squared>),
            moves_nose_first: ins.moves_nose_first,
            least_airspeed: velocity(ins.least_airspeed_m_s),
            sideslip: ins.sideslip_rad.map(Angle::new::<angle::radian>),
            ..InsConfig::new(InsNoise {
                accel: AccelNoise::from_si(noise.accel),
                gyro: GyroNoise::from_si(noise.gyro),
                accel_bias: AccelBiasWalk::from_si(noise.accel_bias),
                gyro_bias: GyroBiasWalk::from_si(noise.gyro_bias),
                baro_bias: BaroBiasWalk::from_si(noise.baro_bias),
                mag_bias: MagBiasWalk::from_si(noise.mag_bias),
                wind: WindWalk::from_si(noise.wind),
                blocks: BlockNoise {
                    gnss_error: GaussMarkov {
                        deviation: length(noise.gnss_error.deviation),
                        time_constant: seconds(noise.gnss_error.time_constant_s),
                    },
                    water_current: GaussMarkov {
                        deviation: velocity(noise.water_current.deviation),
                        time_constant: seconds(noise.water_current.time_constant_s),
                    },
                },
            })
        }
    }

    #[test]
    fn an_ins_made_of_the_numbers_has_the_settings_of_the_estimator() {
        let everything = "kind = \"ekf\"\nimu = \"bmi088\"\nimu_noise_scale = 5.0\nbaro = true\nmag = true\nairspeed = true\n\
                          gnss_lever_arm_m = [0.3, 0.1, -0.2]\ngate_probability = 0.99\ngate_forced_after = 0\n\
                          unmodeled_magnetic_field_ut = 7.0\ngnss_lasting_error_ned_m = [1.0, 1.1, 2.3]\n\
                          gnss_timing_error_s = 0.03\ngnss_unmodeled_velocity_m_s = 0.3\nunaided_acceleration_m_s2 = 0.3\n\
                          moves_nose_first = true\nleast_airspeed_m_s = 9.7\nsideslip_deg = 17.0\n\
                          baro_bias_walk_m_per_sqrt_h = 7.1\nmag_bias_walk_ut_per_sqrt_h = 0.7\nwind_walk_m_s_per_sqrt_s = 0.13";
        for keys in ["kind = \"ekf\"", "kind = \"ekf\"\ngate = false", everything] {
            let config: EstimatorConfig = toml::from_str(keys).unwrap();
            let settings = EstimatorSettings::of(&config).unwrap();
            // As a program gets them.
            let text = serde_json::to_string(&settings).unwrap();
            let read: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert_eq!(read, serde_json::to_value(&settings).unwrap());

            let mut expected = config.ins_config().unwrap();
            // Without such states, nothing uses how they change.
            expected.noise.blocks = made_of(&settings).noise.blocks;
            assert_eq!(made_of(&settings), expected, "{keys}");
        }
    }
}
