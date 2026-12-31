//! The blocks of states that a config chooses for the filter of an estimator.

use serde::Deserialize;
use strapdown::uom::si::angle::degree;
use strapdown::uom::si::f64::{Angle, Length, Ratio, Time, Velocity};
use strapdown::uom::si::length::meter;
use strapdown::uom::si::ratio::ratio;
use strapdown::uom::si::time::second;
use strapdown::uom::si::velocity::meter_per_second;
use strapdown::{BlockNoise, BlockSigmas, CalibrationSigmas, GaussMarkov, NavError, blocks};

use super::{EstimatorConfig, EstimatorKind, Scheme};

/// What the filter does with a block of states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockRole {
    /// It estimates them.
    #[default]
    Estimated,
    /// It knows how uncertain they are and what that does to the others, and never corrects them. For a parameter that is too weakly
    /// observed to be estimated well.
    Considered,
    /// It doesn't know of them. What they stand for counts as zero, and as sure.
    LeftOut,
}

/// A block whose numbers are elsewhere: the start says how uncertain it is there, and the config has its random walk as
/// `accel_bias_walk_m_s2_per_sqrt_s` and so on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BiasBlock {
    /// What the filter does with it.
    pub role: BlockRole,
}

/// The wind towards the north and the east. Its random walk is `wind_walk_m_s_per_sqrt_s`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WindBlock {
    /// What the filter does with it.
    pub role: BlockRole,
    /// The standard deviation at the start along each axis, in m/s. `None` is 10.
    pub start_m_s: Option<f64>,
}

/// Errors in proportion to what is measured. They stay the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScaleBlock {
    /// What the filter does with it.
    pub role: BlockRole,
    /// The standard deviation at the start, as a ratio: 0.01 is one percent. `None` is that of the IMU of the config, or 0.02 for an
    /// odometer.
    pub start_ratio: Option<f64>,
}

/// How far the axes of a sensor lean towards each other. It stays the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MisalignmentBlock {
    /// What the filter does with it.
    pub role: BlockRole,
    /// The standard deviation at the start, in degrees. `None` is that of the IMU of the config.
    pub start_deg: Option<f64>,
}

/// What the GNSS antenna is away from where the config says it is. It stays the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LeverArmBlock {
    /// What the filter does with it.
    pub role: BlockRole,
    /// The standard deviation at the start along each axis of the body, in metres. `None` is 0.1.
    pub start_m: Option<f64>,
}

/// The error of the GNSS position that lasts from fix to fix, along north, east and down. It wanders about zero.
///
/// See [`BlockNoise::gnss_error`] for which receivers this suits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GnssErrorBlock {
    /// What the filter does with it.
    pub role: BlockRole,
    /// The standard deviation at the start along each axis, in metres. `None` is `deviation_m`.
    pub start_m: Option<f64>,
    /// The standard deviation in the long run along each axis, in metres. It has to be less than what the receiver states of
    /// a fix. `None` is 1.5.
    pub deviation_m: Option<f64>,
    /// How long it takes until 37 % of an error are left, in seconds. `None` is 300.
    pub time_constant_s: Option<f64>,
    /// Whether the position at the start is that of a fix, and so has this error too. See [`BlockSigmas::starts_from_a_fix`].
    pub starts_from_a_fix: bool,
}

/// The current of the water towards the north and the east. It wanders about zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WaterCurrentBlock {
    /// What the filter does with it.
    pub role: BlockRole,
    /// The standard deviation at the start along each axis, in m/s. `None` is `deviation_m_s`.
    pub start_m_s: Option<f64>,
    /// The standard deviation in the long run along each axis, in m/s. `None` is 0.5.
    pub deviation_m_s: Option<f64>,
    /// How long it takes until 37 % of a current are left, in seconds. `None` is 3600.
    pub time_constant_s: Option<f64>,
}

/// How much later than the config says the GNSS receiver measures. It stays the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GnssDelayBlock {
    /// What the filter does with it.
    pub role: BlockRole,
    /// The standard deviation at the start, in seconds. `None` is 0.05.
    pub start_s: Option<f64>,
}

/// The [blocks of states](strapdown::blocks) of a filter that are to be otherwise than its sensors ask for.
///
/// A block that isn't here is as without this section: the filter estimates the biases of the IMU, those of a barometer and a
/// magnetometer if it uses one of these or an airspeed sensor, the wind if it uses the latter, and the calibration of the IMU if
/// the config says `imu_calibration`. It has none of the others. A block that is here is [estimated](BlockRole::Estimated) unless
/// its `role` says otherwise.
///
/// **Without any, the filter is the one that it has always been, bit for bit.** With one, it is an
/// [`EstimatorKind::Ekf`] with room for all blocks, in which those that it doesn't have are held at zero. That is the same
/// filter up to the last digits, and needs room and time for all of them: twice the time of the
/// usual 15 states. For a vehicle, build one [with its own list](strapdown::NavState).
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BlocksConfig {
    /// The bias of the accelerometer.
    pub accel_bias: Option<BiasBlock>,
    /// The bias of the gyroscope.
    pub gyro_bias: Option<BiasBlock>,
    /// The bias of the barometer.
    pub baro_bias: Option<BiasBlock>,
    /// The bias of the magnetometer.
    pub mag_bias: Option<BiasBlock>,
    /// The wind.
    pub wind: Option<WindBlock>,
    /// The scale errors of the accelerometer.
    pub accel_scale: Option<ScaleBlock>,
    /// The misalignment of the accelerometer.
    pub accel_misalignment: Option<MisalignmentBlock>,
    /// The scale errors of the gyroscope.
    pub gyro_scale: Option<ScaleBlock>,
    /// The misalignment of the gyroscope.
    pub gyro_misalignment: Option<MisalignmentBlock>,
    /// The error of the lever arm of the GNSS antenna.
    pub gnss_lever_arm: Option<LeverArmBlock>,
    /// The error of the GNSS position that lasts.
    pub gnss_error: Option<GnssErrorBlock>,
    /// The scale error of an odometer.
    pub odometer_scale: Option<ScaleBlock>,
    /// The current of the water.
    pub water_current: Option<WaterCurrentBlock>,
    /// The delay of the GNSS receiver.
    pub gnss_delay: Option<GnssDelayBlock>,
}

/// The four parts of the calibration of the IMU.
pub(crate) const CALIBRATION: u32 =
    blocks::ACCEL_SCALE | blocks::ACCEL_MISALIGNMENT | blocks::GYRO_SCALE | blocks::GYRO_MISALIGNMENT;

/// Which blocks a filter has, as [lists](strapdown::blocks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChosenBlocks {
    /// Those that it knows of, estimated or not.
    pub(crate) known: u32,
    /// Those of them that it only considers.
    pub(crate) considered: u32,
}

impl BlocksConfig {
    /// No choice: the filter has the blocks that its sensors ask for.
    pub const NONE: Self = Self {
        accel_bias: None,
        gyro_bias: None,
        baro_bias: None,
        mag_bias: None,
        wind: None,
        accel_scale: None,
        accel_misalignment: None,
        gyro_scale: None,
        gyro_misalignment: None,
        gnss_lever_arm: None,
        gnss_error: None,
        odometer_scale: None,
        water_current: None,
        gnss_delay: None,
    };

    /// What the config says of each block.
    fn roles(&self) -> [(u32, Option<BlockRole>); 14] {
        [
            (blocks::ACCEL_BIAS, self.accel_bias.map(|block| block.role)),
            (blocks::GYRO_BIAS, self.gyro_bias.map(|block| block.role)),
            (blocks::BARO_BIAS, self.baro_bias.map(|block| block.role)),
            (blocks::MAG_BIAS, self.mag_bias.map(|block| block.role)),
            (blocks::WIND, self.wind.map(|block| block.role)),
            (blocks::ACCEL_SCALE, self.accel_scale.map(|block| block.role)),
            (
                blocks::ACCEL_MISALIGNMENT,
                self.accel_misalignment.map(|block| block.role),
            ),
            (blocks::GYRO_SCALE, self.gyro_scale.map(|block| block.role)),
            (
                blocks::GYRO_MISALIGNMENT,
                self.gyro_misalignment.map(|block| block.role),
            ),
            (blocks::GNSS_LEVER_ARM, self.gnss_lever_arm.map(|block| block.role)),
            (blocks::GNSS_ERROR, self.gnss_error.map(|block| block.role)),
            (blocks::ODOMETER_SCALE, self.odometer_scale.map(|block| block.role)),
            (blocks::WATER_CURRENT, self.water_current.map(|block| block.role)),
            (blocks::GNSS_DELAY, self.gnss_delay.map(|block| block.role)),
        ]
    }

    /// Whether every number can be used, and otherwise which can't.
    fn check_numbers(&self) -> Result<(), NavError> {
        let named = [
            (
                self.wind.and_then(|block| block.start_m_s),
                "blocks.wind.start_m_s: it must be finite and more than zero",
            ),
            (
                self.accel_scale.and_then(|block| block.start_ratio),
                "blocks.accel_scale.start_ratio: it must be finite and more than zero",
            ),
            (
                self.accel_misalignment.and_then(|block| block.start_deg),
                "blocks.accel_misalignment.start_deg: it must be finite and more than zero",
            ),
            (
                self.gyro_scale.and_then(|block| block.start_ratio),
                "blocks.gyro_scale.start_ratio: it must be finite and more than zero",
            ),
            (
                self.gyro_misalignment.and_then(|block| block.start_deg),
                "blocks.gyro_misalignment.start_deg: it must be finite and more than zero",
            ),
            (
                self.gnss_lever_arm.and_then(|block| block.start_m),
                "blocks.gnss_lever_arm.start_m: it must be finite and more than zero",
            ),
            (
                self.gnss_error.and_then(|block| block.start_m),
                "blocks.gnss_error.start_m: it must be finite and more than zero",
            ),
            (
                self.gnss_error.and_then(|block| block.deviation_m),
                "blocks.gnss_error.deviation_m: it must be finite and more than zero",
            ),
            (
                self.gnss_error.and_then(|block| block.time_constant_s),
                "blocks.gnss_error.time_constant_s: it must be finite and more than zero",
            ),
            (
                self.odometer_scale.and_then(|block| block.start_ratio),
                "blocks.odometer_scale.start_ratio: it must be finite and more than zero",
            ),
            (
                self.water_current.and_then(|block| block.start_m_s),
                "blocks.water_current.start_m_s: it must be finite and more than zero",
            ),
            (
                self.water_current.and_then(|block| block.deviation_m_s),
                "blocks.water_current.deviation_m_s: it must be finite and more than zero",
            ),
            (
                self.water_current.and_then(|block| block.time_constant_s),
                "blocks.water_current.time_constant_s: it must be finite and more than zero",
            ),
            (
                self.gnss_delay.and_then(|block| block.start_s),
                "blocks.gnss_delay.start_s: it must be finite and more than zero",
            ),
        ];
        let is_bad = |number: &Option<f64>| !number.is_none_or(|number| number.is_finite() && number > 0.0);
        match named.into_iter().find(|(number, _)| is_bad(number)) {
            Some((_, what)) => Err(NavError::Invalid { what }),
            None => Ok(()),
        }
    }

    /// How the blocks change, for a filter that knows of `known`. The others stay where they are.
    pub(crate) fn noise(&self, known: u32) -> BlockNoise {
        let usual = BlockNoise::DEFAULT;
        let seconds = |constant: Option<f64>, usual: Time| constant.map_or(usual, Time::new::<second>);
        let error = self.gnss_error.unwrap_or_default();
        let current = self.water_current.unwrap_or_default();
        BlockNoise {
            gnss_error: GaussMarkov {
                deviation: if known & blocks::GNSS_ERROR == 0 {
                    Length::default()
                } else {
                    error
                        .deviation_m
                        .map_or(usual.gnss_error.deviation, Length::new::<meter>)
                },
                time_constant: seconds(error.time_constant_s, usual.gnss_error.time_constant),
            },
            water_current: GaussMarkov {
                deviation: if known & blocks::WATER_CURRENT == 0 {
                    Velocity::default()
                } else {
                    let deviation = current.deviation_m_s;
                    deviation.map_or(usual.water_current.deviation, Velocity::new::<meter_per_second>)
                },
                time_constant: seconds(current.time_constant_s, usual.water_current.time_constant),
            },
        }
    }

    /// How uncertain the blocks are at the start, for an IMU whose calibration is as uncertain as `imu` says.
    pub(crate) fn sigmas(&self, imu: CalibrationSigmas) -> BlockSigmas {
        let usual = BlockSigmas::from(imu);
        let noise = self.noise(u32::MAX);
        let scale = |block: Option<ScaleBlock>, usual: Ratio| {
            let start = block.and_then(|block| block.start_ratio);
            start.map_or(usual, Ratio::new::<ratio>)
        };
        let misalignment = |block: Option<MisalignmentBlock>, usual: Angle| {
            let start = block.and_then(|block| block.start_deg);
            start.map_or(usual, Angle::new::<degree>)
        };
        let arm = self.gnss_lever_arm.and_then(|block| block.start_m);
        let error = self.gnss_error.and_then(|block| block.start_m);
        let current = self.water_current.and_then(|block| block.start_m_s);
        let odometer = self.odometer_scale.and_then(|block| block.start_ratio);
        let delay = self.gnss_delay.and_then(|block| block.start_s);
        BlockSigmas {
            calibration: CalibrationSigmas {
                accel_scale: scale(self.accel_scale, imu.accel_scale),
                accel_misalignment: misalignment(self.accel_misalignment, imu.accel_misalignment),
                gyro_scale: scale(self.gyro_scale, imu.gyro_scale),
                gyro_misalignment: misalignment(self.gyro_misalignment, imu.gyro_misalignment),
            },
            gnss_lever_arm: arm.map_or(usual.gnss_lever_arm, Length::new::<meter>),
            gnss_error: error.map_or(noise.gnss_error.deviation, Length::new::<meter>),
            odometer_scale: odometer.unwrap_or(usual.odometer_scale),
            water_current: current.map_or(noise.water_current.deviation, Velocity::new::<meter_per_second>),
            gnss_delay: delay.map_or(usual.gnss_delay, Time::new::<second>),
            starts_from_a_fix: self.gnss_error.is_some_and(|block| block.starts_from_a_fix),
        }
    }
}

impl EstimatorConfig {
    /// The blocks that the filter has because of its sensors, if nothing chooses others.
    pub(crate) const fn usual_blocks(&self) -> u32 {
        let mut usual = blocks::ACCEL_BIAS | blocks::GYRO_BIAS;
        if self.baro || self.mag || self.airspeed {
            usual |= blocks::BARO_BIAS | blocks::MAG_BIAS;
        }
        if self.airspeed {
            usual |= blocks::WIND;
        }
        if self.imu_calibration {
            usual |= CALIBRATION;
        }
        usual
    }

    /// The blocks that the filter has, or `None` if they are those of its sensors.
    pub(crate) fn chosen_blocks(&self) -> Option<ChosenBlocks> {
        let has_own = self
            .own_states
            .as_ref()
            .is_some_and(|own| own.role() != BlockRole::LeftOut);
        if self.blocks == BlocksConfig::default() && !has_own {
            return None;
        }
        let mut chosen = ChosenBlocks {
            known: self.usual_blocks(),
            considered: blocks::NONE,
        };
        for (block, role) in self.blocks.roles() {
            match role {
                None => {}
                Some(BlockRole::Estimated) => chosen.known |= block,
                Some(BlockRole::Considered) => {
                    chosen.known |= block;
                    chosen.considered |= block;
                }
                Some(BlockRole::LeftOut) => chosen.known &= !block,
            }
        }
        Some(chosen)
    }

    /// Refuses a choice of blocks, for what works with those of the sensors.
    pub(crate) fn refuse_chosen_blocks(&self) -> Result<(), NavError> {
        if self.chosen_blocks().is_none() {
            return Ok(());
        }
        Err(NavError::Invalid {
            what: "blocks: only the blocks that follow from the sensors can be used here",
        })
    }

    /// Checks that the filter can have the blocks that the config chooses.
    pub(super) fn check_blocks(&self) -> Result<(), NavError> {
        let Some(ChosenBlocks { known, .. }) = self.chosen_blocks() else {
            return Ok(());
        };
        let lacks = |block: u32| known & block == 0;
        let what = if self.kind != EstimatorKind::Ekf {
            "blocks: only `kind = \"ekf\"` can choose its blocks"
        } else if self.scheme != Scheme::Single {
            "blocks: only a `single` INS can choose its blocks"
        } else if self.baro && lacks(blocks::BARO_BIAS) {
            "blocks.baro_bias: it can't be left out with `baro = true`, because the weather moves a barometer by metres. It can be \
             `considered`"
        } else if self.mag && lacks(blocks::MAG_BIAS) {
            "blocks.mag_bias: it can't be left out with `mag = true`. It can be `considered`"
        } else if self.airspeed && lacks(blocks::WIND) {
            "blocks.wind: it can't be left out with `airspeed = true`, which without it says nothing about the ground. It can be \
             `considered`"
        } else if known & blocks::GNSS_ERROR != 0 && self.gnss_lasting_error_ned_m.is_some() {
            "gnss_lasting_error_ned_m: it has no use with `blocks.gnss_error`, which is the same error as states"
        } else {
            return self.blocks.check_numbers();
        };
        Err(NavError::Invalid { what })
    }
}
