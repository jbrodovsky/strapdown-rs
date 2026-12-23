//! The commands that an aircraft takes.

use std::fmt::Write as _;

use crate::JsbSimError;

/// What the pilot, or an autopilot, sets: three control surfaces and a throttle.
///
/// The signs are JSBSim's. **A positive elevator pushes the nose down, and a positive rudder pushes it
/// to the left**: each surface then moves its trailing edge down or to the left.
///
/// Each surface goes from -1 to 1 and the throttle from 0 to 1. How far a surface moves at 1 is up to
/// the aircraft.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Controls {
    /// Positive rolls to the right.
    pub aileron: f64,
    /// Positive pushes the nose down.
    pub elevator: f64,
    /// Positive pushes the nose to the left.
    pub rudder: f64,
    /// From nothing at 0 to full power at 1. Only the first engine takes it.
    pub throttle: f64,
}

impl Controls {
    /// The controls with the JSBSim property that each one sets, and the lowest it can be. The highest
    /// is 1.
    const fn properties(&self) -> [(&'static str, f64, f64); 4] {
        [
            ("fcs/aileron-cmd-norm", self.aileron, -1.0),
            ("fcs/elevator-cmd-norm", self.elevator, -1.0),
            ("fcs/rudder-cmd-norm", self.rudder, -1.0),
            ("fcs/throttle-cmd-norm", self.throttle, 0.0),
        ]
    }

    /// Checks that every control is finite and within its range.
    pub(crate) fn check(&self) -> Result<(), JsbSimError> {
        for (what, value, lowest) in self.properties() {
            if !value.is_finite() {
                return Err(JsbSimError::NonFinite { what });
            }
            if !(lowest..=1.0).contains(&value) {
                return Err(JsbSimError::Invalid { what });
            }
        }
        Ok(())
    }

    /// The lines that set these controls in JSBSim.
    pub(crate) fn message(&self) -> String {
        self.properties()
            .iter()
            .fold(String::new(), |mut message, (name, value, _)| {
                // Writing to a `String` cannot fail.
                let _ = writeln!(message, "set {name} {value}");
                message
            })
    }
}

#[cfg(test)]
mod tests {
    use super::Controls;
    use crate::JsbSimError;

    #[test]
    fn every_control_sets_its_own_property() {
        let controls = Controls {
            aileron: 0.1,
            elevator: -0.25,
            rudder: 1e-9,
            throttle: 1.0,
        };
        assert_eq!(
            controls.message(),
            "set fcs/aileron-cmd-norm 0.1\nset fcs/elevator-cmd-norm -0.25\n\
             set fcs/rudder-cmd-norm 0.000000001\nset fcs/throttle-cmd-norm 1\n"
        );
    }

    #[test]
    fn controls_out_of_range_are_refused() {
        let good = Controls {
            aileron: -1.0,
            elevator: 1.0,
            rudder: -1.0,
            throttle: 0.0,
        };
        assert!(good.check().is_ok());
        for bad in [
            Controls { aileron: 1.1, ..good },
            Controls { elevator: -1.1, ..good },
            Controls { rudder: 2.0, ..good },
            Controls { throttle: -0.1, ..good },
        ] {
            assert!(matches!(bad.check(), Err(JsbSimError::Invalid { .. })), "{bad:?}");
        }
        let nan = Controls {
            rudder: f64::NAN,
            ..good
        };
        assert!(matches!(
            nan.check(),
            Err(JsbSimError::NonFinite {
                what: "fcs/rudder-cmd-norm"
            })
        ));
    }
}
