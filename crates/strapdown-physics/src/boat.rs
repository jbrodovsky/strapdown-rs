//! A boat with two hulls that steers with its two propellers.
//!
//! It is an [`Airframe`] that floats on [`Water`](crate::Water): [`FlightDynamics`](crate::FlightDynamics) moves it by the
//! forces on it, and a [`Simulator`](crate::Simulator) puts the same sensors on board as on an aircraft.
//!
//! The model and the numbers of [`Boat::otter`] are from the `otter.py` of T. I. Fossen's
//! [Python Vehicle Simulator](https://github.com/cybergalactic/PythonVehicleSimulator), Copyright (c) 2018 The Python
//! Packaging Authority, under the MIT licence, which is in this crate as `LICENSE-PythonVehicleSimulator`. The theory is in his *Handbook of Marine Craft Hydrodynamics and Motion
//! Control*, 2nd edition, Wiley 2021.
//!
//! # Equations
//!
//! `v` and `w` are the velocity and the rate relative to the water along the body's axes, at the middle of the hulls on the
//! waterline. There, with the added mass `A` and its parts `A1` and `A2` for `v` and for `w`, the water pushes and turns the
//! boat with:
//!
//! ```text
//! force  = -D1 v - w x (A1 v) + strips + thrust          - A1 v'
//! torque = -D2 w - w x (A2 w) - v x (A1 v) - N |r| r
//!          + strips + thrust                             - A2 w'
//! ```
//!
//! - `D` is a drag that grows with the speed, and `N` one for the rate `r` about the down axis.
//! - `strips` is the drag of water that crosses the hulls. Each hull is cut into 20 strips, and one that water crosses at
//!   `s` is pushed with `1/2 density C area |s| s`, sideways and up.
//! - The thrust of a propeller that turns at `n` is `k |n| n`, with another `k` backwards. The boat turns if one gives more
//!   than the other. The propellers follow their commands with a lag.
//! - The added mass is water that has to speed up with the boat. The simulator only knows the mass of the boat itself. So
//!   [`loads`](Airframe::loads) solves for the accelerations of both together, and hands over what the water adds.
//!
//! It floats like this. `d` is the way down as things on the water feel it, square to its surface, and `g` how hard they
//! feel it. With the volume `V` that it displaces at rest, the area `S` that the hulls cut out of the surface, how much
//! deeper than at rest `z` they are at the centre of that area, and the metacentric heights `GM`:
//!
//! ```text
//! force  = -density g (V + S z) d
//! torque = density g V (-GM_roll d_y, GM_pitch d_x, 0)   and that of the part with S z about its centre
//! ```
//!
//! # What to expect of it
//!
//! **It doesn't hold its course by itself.** With both propellers at the same speed, the smallest turn grows, because the water
//! pushes a hull that moves a little sideways further round. At 1.8 m/s the Otter ends up in a circle with a radius of 25 m,
//! and the published model does the same. Something has to steer it all the time.
//!
//! # What is left out
//!
//! - The wind on what is above the water. A real boat drifts with it.
//! - How the boat changes the waves, and waves that aren't long compared to it. Each acts as if the surface were flat over
//!   the length of the boat, with the slope and the motion that it has below the centre of mass. The ones that the boat
//!   makes itself are part of its drag.
//! - Going under. What lifts it grows with the depth, also when a real boat has no more hull to push under, so it always comes up
//!   again. The water has no bottom either.
//! - Capsizing. What rights it grows up to a roll of 90 degrees, while a real boat gives up much earlier.
//! - Propellers that push less the faster the boat is, and those that come out of the water one by one. A boat that is more
//!   than half way out of the water gradually loses everything but its weight.
//!
//! # Examples
//!
//! A boat that isn't driven goes where the current goes:
//!
//! ```
//! use strapdown::nalgebra::SVector;
//! use strapdown::uom::si::f64::{Angle, Length};
//! use strapdown::uom::si::{angle, length, velocity};
//! use strapdown::{LatitudeLongitude, Micros, Vec3};
//! use strapdown_physics::{Boat, BoatActuators, Earth, Environment, FlightDynamics, Water, Wind};
//!
//! let below = LatitudeLongitude {
//!     latitude: Angle::new::<angle::degree>(63.4),
//!     longitude: Angle::new::<angle::degree>(10.4),
//! };
//! let calm = Environment { earth: Earth::wgs84(), wind: Wind::Calm, magnetic_field: Vec3::zeros() };
//! let fjord = Water {
//!     current: Vec3::north_east_down::<velocity::meter_per_second>(0.0, 0.5, 0.0),
//!     ..Water::sea(Length::new::<length::meter>(40.0))
//! };
//! let north = Angle::default();
//!
//! let mut boat = FlightDynamics::afloat(Boat::otter()?, calm, fjord, below, north, SVector::zeros(), Micros(0))?;
//! assert_eq!(boat.state().velocity, Vec3::zeros());
//! for _ in 0..10_000 {
//!     boat.step(&BoatActuators::default(), Micros(1_000))?;
//! }
//! let speed = boat.state().velocity.norm().get::<velocity::meter_per_second>();
//! assert!((speed - 0.5).abs() < 0.01, "{speed}");
//! # Ok::<(), strapdown::NavError>(())
//! ```

use strapdown::nalgebra::{Matrix3, Matrix6, SVector, Vector3, Vector6};
use strapdown::uom::si::f64::{AngularVelocity, Area, Length, Mass, MassDensity, Time, Volume};
use strapdown::uom::si::{angular_velocity, area, length, mass, time, volume};
use strapdown::{Body, NavError, Position, Vec3};

use crate::limits::command_within;
use crate::{Airframe, Conditions, Loads, MassProperties, WaterRelative};

/// Into how many strips the drag of crossing water cuts a hull.
const STRIPS: u32 = 20;

/// A boat with two hulls side by side and a propeller behind each. The [module](self) has the equations.
///
/// Its actuators are [`BoatActuators`]. Its own states, which [`FlightDynamics::new`](crate::FlightDynamics::new) asks for,
/// are the speeds of the left and the right propeller, in rad/s.
///
/// The six numbers of [`added_mass`](Self::added_mass) and of [`damping`](Self::damping) are for the motion forward, right
/// and down, and for the turns about these axes. They hold at the [middle](Self::middle).
///
/// Nothing checks the numbers of a boat of your own. Ones that make no sense can show up as an error of the first steps, or as a
/// boat that doesn't float well.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Boat {
    /// The mass and the inertia of the whole boat, without the water that moves with it.
    pub mass: MassProperties,
    /// The middle of the hulls on the waterline, from the centre of mass.
    pub middle: Vec3<Body, Position>,
    /// The water that moves with it, in kg and, for the turns, in kg m^2.
    pub added_mass: [f64; 6],
    /// The drag that grows with the speed, in N per m/s and, for the turns, in N m per rad/s.
    pub damping: [f64; 6],
    /// The torque against a turn about the down axis for each square of the rate, in N m per (rad/s)^2.
    pub yaw_drag: f64,
    /// How it floats.
    pub buoyancy: Buoyancy,
    /// Its hulls.
    pub hulls: Hulls,
    /// Its propellers.
    pub propellers: Propellers,
}

/// How a [`Boat`] floats.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Buoyancy {
    /// The water that it displaces when it lies on its waterline.
    pub displaced: Volume,
    /// The area that its hulls cut out of the surface.
    pub waterplane: Area,
    /// How far the centre of that area is ahead of the middle of the hulls.
    pub ahead: Length,
    /// How stiff it is against a roll: how far the metacentre is above the centre of mass.
    pub metacentric_height: Length,
    /// The same against a pitch.
    pub longitudinal_metacentric_height: Length,
}

/// The two hulls of a [`Boat`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hulls {
    /// How long they are.
    pub length: Length,
    /// How wide each of them is.
    pub beam: Length,
    /// How deep they are in the water.
    pub draft: Length,
    /// How far each is from the middle of the boat, to its side.
    pub side: Length,
    /// The drag coefficient of water that crosses them.
    pub drag_coefficient: f64,
}

/// The two propellers of a [`Boat`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Propellers {
    /// How far each is from the middle of the boat, to its side.
    pub side: Length,
    /// The thrust of one for each square of its speed, in N per (rad/s)^2, while it turns forwards.
    pub forward: f64,
    /// The same while it turns backwards.
    pub backward: f64,
    /// The largest speed forwards.
    pub max_speed: AngularVelocity,
    /// The largest speed backwards, as a positive number.
    pub max_reverse_speed: AngularVelocity,
    /// The time constant with which they follow their commands.
    pub lag: Time,
}

/// The speeds at which the propellers of a [`Boat`] are told to turn, negative to go backwards. One beyond what they can do
/// counts as the closest one that they can.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BoatActuators {
    /// The propeller on the left. Alone, it turns the boat to the right.
    pub left: AngularVelocity,
    /// The propeller on the right.
    pub right: AngularVelocity,
}

impl Boat {
    /// The Otter of Maritime Robotics, a boat of 2 m and 55 kg, with 25 kg of load.
    ///
    /// The [module](self) says where the numbers are from. One thing is left out of the published model: it counts the load
    /// twice, in the mass that floats and once more as a weight that pulls on it. That weight has a part along the deck when
    /// the boat pitches, and nothing holds against it. So the published boat pitches down by 1.5 degrees and then sails off at
    /// 8 cm/s with its propellers stopped. This one lies level and still. With both propellers at 90 rad/s, it is 5 % slower
    /// than the published one.
    ///
    /// # Errors
    ///
    /// None in practice: the numbers pass the checks of [`MassProperties::new`].
    pub fn otter() -> Result<Self, NavError> {
        let (density, gravity) = (1_025.0, 9.81);
        let (hull_mass, load) = (55.0, 25.0);
        let kilograms = hull_mass + load;
        let (length, width, beam, side) = (2.0, 1.08, 0.25, 0.395);
        let (block_coefficient, waterline_coefficient) = (0.4, 0.75);

        // From the middle of the hulls on the waterline.
        let load_place = Vector3::new(0.05, 0.0, -0.35);
        let centre = (Vector3::new(0.2, 0.0, -0.2) * hull_mass + load_place * load) / kilograms;
        let gyration = Vector3::new(0.4 * width, 0.25 * length, 0.25 * length);
        let inertia = Matrix3::from_diagonal(&gyration.component_mul(&gyration)) * hull_mass
            - centre.cross_matrix() * centre.cross_matrix() * hull_mass
            - load_place.cross_matrix() * load_place.cross_matrix() * load;

        let turning = inertia.diagonal();
        let added = Vector6::new(
            0.1 * hull_mass,
            1.5 * hull_mass,
            hull_mass,
            0.2 * turning.x,
            0.8 * turning.y,
            1.7 * turning.z,
        );
        // What it takes to move the boat and the water about the middle.
        let about_middle = inertia - centre.cross_matrix() * centre.cross_matrix() * kilograms;
        let moving = added
            + Vector6::new(
                kilograms,
                kilograms,
                kilograms,
                about_middle.m11,
                about_middle.m22,
                about_middle.m33,
            );

        let displaced = kilograms / density;
        let draft = displaced / (2.0 * block_coefficient * beam * length);
        let waterplane = 2.0 * waterline_coefficient * length * beam;
        let cubed = waterline_coefficient * waterline_coefficient * waterline_coefficient;
        let across = length * beam * beam * beam / 6.0 * 6.0 * cubed
            / ((1.0 + waterline_coefficient) * (1.0 + 2.0 * waterline_coefficient))
            + waterplane * side * side;
        let along = 0.8 * beam * length * length * length / 6.0;
        let centre_of_buoyancy = (2.5 * draft - 0.5 * displaced / (length * beam)) / 3.0;
        let above_keel = draft - centre.z;
        let metacentric_height = centre_of_buoyancy + across / displaced - above_keel;
        let longitudinal = centre_of_buoyancy + along / displaced - above_keel;

        // The drag that damps the heave, the roll and the pitch by these parts of the critical damping.
        let weight = density * gravity * displaced;
        let damped = |part: f64, stiffness: f64, moving: f64| 2.0 * part * libm::sqrt(stiffness * moving);
        let fastest = 6.0 * 0.5144;
        // After 1 s, a slide or a turn is down to a third.
        let time_constant = 1.0;
        let yaw_damping = moving.b / time_constant;

        let meters = Length::new::<length::meter>;
        let speed = |thrust: f64, factor: f64| {
            AngularVelocity::new::<angular_velocity::radian_per_second>(libm::sqrt(thrust * gravity / 2.0 / factor))
        };
        let (forward, backward) = (0.022_16 / 2.0, 0.012_89 / 2.0);
        Ok(Self {
            mass: MassProperties::new(Mass::new::<mass::kilogram>(kilograms), inertia)?,
            middle: Vec3::from_si(-centre),
            added_mass: added.into(),
            damping: [
                24.4 * gravity / fastest,
                moving.y / time_constant,
                damped(0.3, density * gravity * waterplane, moving.z),
                damped(0.2, weight * metacentric_height, moving.w),
                damped(0.4, weight * longitudinal, moving.a),
                yaw_damping,
            ],
            yaw_drag: 10.0 * yaw_damping,
            buoyancy: Buoyancy {
                displaced: Volume::new::<volume::cubic_meter>(displaced),
                waterplane: Area::new::<area::square_meter>(waterplane),
                ahead: meters(-0.2),
                metacentric_height: meters(metacentric_height),
                longitudinal_metacentric_height: meters(longitudinal),
            },
            hulls: Hulls {
                length: meters(length),
                beam: meters(beam),
                draft: meters(draft),
                side: meters(side),
                // Hoerner's, for this beam and draft.
                drag_coefficient: 1.004_18,
            },
            propellers: Propellers {
                side: meters(side),
                forward,
                backward,
                max_speed: speed(24.4, forward),
                max_reverse_speed: speed(13.6, backward),
                lag: Time::new::<time::second>(0.1),
            },
        })
    }

    /// How the boat floats at its place in the `water`.
    fn float(&self, water: &WaterRelative) -> Floating {
        let pull = water.pull.si();
        let strength = pull.norm();
        let down = pull / strength.max(f64::MIN_POSITIVE);
        let centre = self.middle.si() + Vector3::x() * self.buoyancy.ahead.value;
        let deeper = centre.dot(&down) - water.height.value;

        let weight = water.density.value * strength;
        let displaced = self.buoyancy.displaced.value;
        // It can't displace less than nothing.
        let more = (self.buoyancy.waterplane.value * deeper).max(-displaced);
        let wet = (2.0 * (1.0 + more / displaced)).clamp(0.0, 1.0);
        let righting = Vector3::new(
            -self.buoyancy.metacentric_height.value * down.y,
            self.buoyancy.longitudinal_metacentric_height.value * down.x,
            0.0,
        );
        Floating {
            wet,
            push: Push {
                force: down * (-weight * (displaced + more)),
                torque: (righting * (weight * displaced) - centre.cross(&down) * (weight * more)) * wet,
            },
        }
    }

    /// What the water does to the hulls and the propellers at these speeds in rad/s, about the middle, but for the water that
    /// has to speed up with them.
    fn drive(&self, moves: &Moves, propellers: [f64; 2], density: f64) -> Push {
        let Moves { velocity, rate } = moves;
        let [
            added_forward,
            added_right,
            added_down,
            added_roll,
            added_pitch,
            added_yaw,
        ] = self.added_mass;
        let [forward, right, down, roll, pitch, yaw] = self.damping;
        let carried = velocity.component_mul(&Vector3::new(added_forward, added_right, added_down));
        let turned = rate.component_mul(&Vector3::new(added_roll, added_pitch, added_yaw));
        let yaw_drag = self.yaw_drag * libm::fabs(rate.z) * rate.z;

        let mut push = Push {
            force: -velocity.component_mul(&Vector3::new(forward, right, down)) - rate.cross(&carried),
            torque: -rate.component_mul(&Vector3::new(roll, pitch, yaw))
                - rate.cross(&turned)
                - velocity.cross(&carried)
                - Vector3::z() * yaw_drag,
        };
        let sides = [-1.0, 1.0];
        for (side, speed) in sides.into_iter().zip(propellers) {
            let place = Vector3::y() * (side * self.propellers.side.value);
            push.add_at(&place, &(Vector3::x() * self.propellers.thrust(speed)));
        }
        for side in sides {
            self.hulls.cross(side, moves, density, &mut push);
        }
        push
    }

    /// The added mass about the centre of mass, for the motion of that.
    fn added_about_centre(&self, wet: f64) -> Matrix6<f64> {
        // How fast the middle moves: the velocity of the centre of mass, and the rate crossed with the way there.
        let mut to_middle = Matrix6::identity();
        to_middle
            .fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&-self.middle.si().cross_matrix());
        let added = Matrix6::from_diagonal(&(Vector6::from(self.added_mass) * wet));
        to_middle.transpose() * added * to_middle
    }
}

/// How the middle of a boat moves through the water, along the body's axes in SI units.
struct Moves {
    velocity: Vector3<f64>,
    rate: Vector3<f64>,
}

/// A force in N and a torque in N m along the body's axes.
struct Push {
    force: Vector3<f64>,
    torque: Vector3<f64>,
}

impl Push {
    /// Adds a `force` that acts at `place`.
    fn add_at(&mut self, place: &Vector3<f64>, force: &Vector3<f64>) {
        self.force += force;
        self.torque += place.cross(force);
    }
}

/// What makes a boat float.
struct Floating {
    /// 1 for a boat in the water, and 0 for one above it.
    wet: f64,
    /// About the centre of mass.
    push: Push,
}

impl Hulls {
    /// Adds the drag of the water that crosses one of the hulls. `side` is -1 for the left one and 1 for the right one.
    fn cross(&self, side: f64, moves: &Moves, density: f64, push: &mut Push) {
        let strip = self.length.value / f64::from(STRIPS);
        let drag = 0.5 * density * self.drag_coefficient * strip;
        for number in 0..STRIPS {
            let ahead = (f64::from(number) + 0.5) * strip - self.length.value / 2.0;
            let place = Vector3::new(ahead, side * self.side.value, 0.0);
            let through = moves.velocity + moves.rate.cross(&place);
            let area = Vector3::new(0.0, self.draft.value, self.beam.value);
            let force = through.component_mul(&through.abs()).component_mul(&area) * -drag;
            push.add_at(&place, &force);
        }
    }
}

impl Propellers {
    /// Of one that turns at this speed in rad/s, in N.
    fn thrust(&self, speed: f64) -> f64 {
        let factor = if speed > 0.0 { self.forward } else { self.backward };
        factor * libm::fabs(speed) * speed
    }

    /// The closest speed to `asked` that they can do, in rad/s.
    const fn limited(&self, asked: AngularVelocity) -> f64 {
        command_within(asked.value, -self.max_reverse_speed.value, self.max_speed.value)
    }
}

impl Airframe<2> for Boat {
    type Actuators = BoatActuators;

    fn mass(&self, _states: &SVector<f64, 2>) -> Result<MassProperties, NavError> {
        Ok(self.mass)
    }

    fn state_rate(
        &self,
        states: &SVector<f64, 2>,
        actuators: &BoatActuators,
        _conditions: &Conditions,
    ) -> SVector<f64, 2> {
        let asked = SVector::from([actuators.left, actuators.right].map(|asked| self.propellers.limited(asked)));
        (asked - states) / self.propellers.lag.value
    }

    fn loads(&self, states: &SVector<f64, 2>, conditions: &Conditions) -> Loads {
        let Some(water) = &conditions.water else {
            return Loads {
                force: Vec3::zeros(),
                torque: Vec3::zeros(),
            };
        };
        let (velocity, rate) = (water.velocity.si(), water.rate.si());
        let middle = self.middle.si();
        let moves = Moves {
            velocity: velocity + rate.cross(middle),
            rate: *rate,
        };
        let Floating { wet, push } = self.float(water);
        let drive = self.drive(&moves, (*states).into(), water.density.value);
        let force = push.force + drive.force * wet;
        let torque = push.torque + (drive.torque + middle.cross(&drive.force)) * wet;

        // The boat and the water that moves with it speed up together, as seen along the turning axes of the body.
        let added = self.added_about_centre(wet);
        let mass = self.mass.mass().value;
        let inertia = self.mass.inertia_kg_m2();
        let mut together = added;
        let mut pushing = together.fixed_view_mut::<3, 3>(0, 0);
        pushing += Matrix3::from_diagonal_element(mass);
        let mut turning = together.fixed_view_mut::<3, 3>(3, 3);
        turning += inertia;
        let forces = force + (water.pull.si() - rate.cross(velocity)) * mass;
        let torques = torque - rate.cross(&(inertia * rate));
        let mut pushes = Vector6::zeros();
        pushes.fixed_rows_mut::<3>(0).copy_from(&forces);
        pushes.fixed_rows_mut::<3>(3).copy_from(&torques);
        // Only numbers that no boat can have leave this without an answer. A NaN then ends the simulation with an error.
        let speeding_up = together
            .cholesky()
            .map_or_else(|| Vector6::repeat(f64::NAN), |factor| factor.solve(&pushes));
        let held_back = added * speeding_up;
        Loads {
            force: Vec3::from_si(force - held_back.fixed_rows::<3>(0)),
            torque: Vec3::from_si(torque - held_back.fixed_rows::<3>(3)),
        }
    }

    fn height_afloat(&self, density: MassDensity) -> Option<Length> {
        let displaced = self.mass.mass() / density;
        let deeper = (displaced - self.buoyancy.displaced) / self.buoyancy.waterplane;
        Some(Length::new::<length::meter>(self.middle.si().z) - deeper)
    }
}
