//! Which vehicle something belongs to, and which random numbers it gets.

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;

/// The number of a vehicle, which no other vehicle of the same run has.
///
/// A run with a single vehicle uses the default, 0.
///
/// # Examples
///
/// ```
/// use strapdown_physics::VehicleId;
///
/// assert_eq!(VehicleId::default(), VehicleId(0));
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VehicleId(
    /// The number.
    pub u32,
);

/// Where the random numbers of one vehicle in one run come from.
///
/// The same seed gives the same numbers. Vehicles of one run share its number and differ in their own, so their
/// sensors and their gusts are independent of each other. Adding a vehicle changes nothing for the others.
///
/// # Examples
///
/// Two vehicles in the same run:
///
/// ```
/// use strapdown::uom::si::acceleration::meter_per_second_squared;
/// use strapdown::uom::si::f64::Acceleration;
/// use strapdown_physics::{ImuErrors, Seed, SensorErrors, SensorSuite, VehicleId};
///
/// let accel_turn_on = Acceleration::new::<meter_per_second_squared>(0.05);
/// let errors = SensorErrors::new(ImuErrors { accel_turn_on, ..ImuErrors::bmi088() });
/// let first = SensorSuite::new(errors, Seed { run: 7, vehicle: VehicleId(1) })?;
/// let second = SensorSuite::new(errors, Seed { run: 7, vehicle: VehicleId(2) })?;
/// assert_ne!(first.imu_biases(), second.imu_biases());
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Seed {
    /// The number of the run, which all of its vehicles share.
    pub run: u64,
    /// The vehicle.
    pub vehicle: VehicleId,
}

impl Seed {
    /// The seed of the only vehicle of a run.
    pub const fn single(run: u64) -> Self {
        Self {
            run,
            vehicle: VehicleId(0),
        }
    }

    /// The generator for `purpose`, such as one sensor of the vehicle.
    ///
    /// The upper half of the number of its stream is the vehicle, and the lower half the purpose. This crate uses the
    /// purposes below 100, and `strapdown-world` those from 100 to 199. Two sensors with the same one would have the same
    /// noise.
    pub fn generator(self, purpose: u32) -> ChaCha12Rng {
        let mut rng = ChaCha12Rng::seed_from_u64(self.run);
        rng.set_stream(u64::from(self.vehicle.0) << 32 | u64::from(purpose));
        rng
    }
}

#[cfg(test)]
mod tests {
    use rand_chacha::ChaCha12Rng;
    use rand_core::{Rng, SeedableRng};

    use super::{Seed, VehicleId};

    #[test]
    fn every_vehicle_and_purpose_has_numbers_of_its_own() {
        let mut firsts = std::collections::BTreeSet::new();
        for vehicle in [0, 1, 2, 7, u32::MAX].map(VehicleId) {
            for purpose in [0, 1, 2, 7, u32::MAX] {
                let seed = Seed { run: 5, vehicle };
                assert_eq!(seed.generator(purpose).next_u64(), seed.generator(purpose).next_u64());
                assert!(
                    firsts.insert(seed.generator(purpose).next_u64()),
                    "{vehicle:?}, {purpose}"
                );
            }
        }
    }

    /// Others, such as the tests that draw the start of a filter, take their own streams of the run by number.
    #[test]
    fn the_streams_of_a_single_vehicle_are_the_purposes() {
        let mut expected = ChaCha12Rng::seed_from_u64(9);
        expected.set_stream(4);
        assert_eq!(Seed::single(9).generator(4).next_u64(), expected.next_u64());
    }
}
