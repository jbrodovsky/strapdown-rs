//! v2's Earth-fixed mechanization against v1's local-level one.
//!
//! Both are given the same start and the same IMU increments along [`Weave::default`], so what
//! separates them is how they integrate those increments and which Earth they assume.

use nalgebra34::{Matrix3, Rotation3, Vector3};
use strapdown::uom::si::f64::{Angle, Length};
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{
    Body, Ecef, Geodetic, LatitudeLongitude, Micros, Motion, NavState15, Position, Quantity, UnitOf, Vec3, mechanize,
};
use strapdown_physics::{PrescribedMotion, Weave};
use strapdown_v1 as v1;

/// The largest distance, in metres, between v2's and v1's positions over a flight of `duration`
/// sampled every `interval`.
///
/// The flight is [`Weave::default`] from 45° N, 10° E, 100 m above the ellipsoid. The positions
/// are compared, as Earth-fixed coordinates, after every sample. A last piece of `duration`
/// shorter than `interval` is not flown.
///
/// v2 corrects each increment for coning and sculling; v1 takes it as it comes.
///
/// # Panics
///
/// If `interval` is zero, or if v1 refuses a sample, its propagation fails or it leaves the latitudes
/// of the Earth. A flight along the weave gives it no reason to.
pub fn largest_difference(interval: Micros, duration: Micros) -> f64 {
    let start = Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        },
        Length::new::<length::meter>(100.0),
    )
    .expect("the start is a place on the Earth");
    let flight = PrescribedMotion::new(start, Weave::default());
    let samples = duration.0.checked_div(interval.0).expect("the sample interval is zero");
    let mut state = flight.truth(Micros(0));
    let mut old_state = local_level(&state);
    let mut previous = None;
    let mut largest = 0.0_f64;
    for index in 0..samples {
        let from = Micros(index * interval.0);
        let sample = flight.increment(from, Micros(from.0 + interval.0));
        state = mechanize(&state, &Motion::corrected(previous.as_ref(), &sample));
        previous = Some(sample);
        let old_sample = v1::ImuSample::new(
            components::<velocity::meter_per_second, _>(sample.velocity),
            components::<angle::radian, _>(sample.angle),
            interval.as_seconds(),
        )
        .expect("v1 refused an IMU sample of the weave");
        v1::mechanize(&mut old_state, &old_sample).expect("v1 could not propagate along the weave");
        let difference = ecef(&old_state) - state.position;
        largest = largest.max(difference.norm().get::<length::meter>());
    }
    largest
}

/// `state` as v1 holds it: geodetic position, with velocity and attitude relative to north, east
/// and down.
fn local_level(state: &NavState15<f64>) -> v1::StrapdownState {
    let geodetic = Geodetic::from_ecef(&state.position).expect("the flight starts far from the Earth's centre");
    let to_ned = geodetic.ned_to_ecef().inverse();
    let velocity = (to_ned * state.velocity).get::<velocity::meter_per_second>();
    let attitude = (to_ned * state.attitude).raw().to_rotation_matrix();
    v1::StrapdownState {
        latitude: geodetic.latitude().get::<angle::radian>(),
        longitude: geodetic.longitude().get::<angle::radian>(),
        altitude: geodetic.height().get::<length::meter>(),
        velocity_north: velocity.x,
        velocity_east: velocity.y,
        velocity_vertical: velocity.z,
        // The two libraries use different versions of nalgebra, so the numbers are copied.
        attitude: Rotation3::from_matrix_unchecked(Matrix3::from_fn(|row, column| attitude[(row, column)])),
        is_enu: false,
    }
}

/// The Earth-fixed position of a v1 state.
fn ecef(state: &v1::StrapdownState) -> Vec3<Ecef, Position> {
    Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::radian>(state.latitude),
            longitude: Angle::new::<angle::radian>(state.longitude),
        },
        Length::new::<length::meter>(state.altitude),
    )
    .expect("v1 left the latitudes of the Earth")
    .to_ecef()
}

/// `vector` in the unit `U`, in the nalgebra of v1.
fn components<U: UnitOf<Q>, Q: Quantity>(vector: Vec3<Body, Q>) -> Vector3<f64> {
    let components = vector.get::<U>();
    Vector3::new(components.x, components.y, components.z)
}
