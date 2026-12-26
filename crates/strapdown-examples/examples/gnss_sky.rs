//! An hour of a GNSS receiver that stands still, with errors of three kinds: new in every fix, under an open sky, and in a street.

use std::io::{Write, stdout};

use strapdown::uom::si::length;
use strapdown::{Micros, RollPitchHeading, SensorSample, SensorSource};
use strapdown_examples::figure::{Color, Corner, Figure, save_panels};
use strapdown_examples::setup::{degrees, meters, meters_per_second, place};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{
    GnssErrors, GnssSky, GnssSystems, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Stationary, Street,
};

const HOUR: Micros = Micros(3_600_000_000);
const INTERVAL: Micros = Micros(10_000_000);

/// The errors of a fix along north, east and up, in metres, with the time in minutes.
type Fix = (f64, [f64; 3]);

// --8<-- [start:receivers]
fn receivers() -> [(&'static str, GnssErrors); 3] {
    let open = GnssErrors {
        interval: INTERVAL,
        ..GnssErrors::single_frequency()
    };
    let street = GnssErrors {
        sky: Some(GnssSky {
            street: Some(Street {
                direction: degrees(30.0),
                width: meters(20.0),
                height: meters(20.0),
            }),
            ..GnssSky::open(GnssSystems::GpsAndGalileo)
        }),
        ..open
    };
    let white = GnssErrors {
        position_ned: [1.0, 1.0, 2.0].map(meters),
        velocity_ned: [meters_per_second(0.05); 3],
        sky: None,
        ..open
    };
    [("new in every fix", white), ("open sky", open), ("street", street)]
}
// --8<-- [end:receivers]

/// The fixes of an hour.
fn fixes(errors: GnssErrors, seed: u64) -> Result<Vec<Fix>, Box<dyn std::error::Error>> {
    let place = place()?;
    let attitude = RollPitchHeading::default();
    let motion = PrescribedMotion::new(place, Stationary { attitude });
    let mut sensors = SimulatedSensors::new(
        motion,
        ImuErrors::perfect(),
        INTERVAL,
        Some(errors),
        HOUR,
        Seed::single(seed),
    )?;
    let to_ned = place.ned_to_ecef().inverse();
    let mut fixes = Vec::new();
    while let Some(event) = sensors.next()? {
        if let SensorSample::Gnss(fix) = event.sample {
            let [north, east, down] = (to_ned * (fix.position - place.to_ecef()))
                .get::<length::meter>()
                .into();
            fixes.push((event.measured_at.as_seconds() / 60.0, [north, east, -down]));
        }
    }
    Ok(fixes)
}

/// The error below which this share of them is, in percent, from many hours with other satellites each.
fn quantile(errors: &mut [f64], percent: usize) -> f64 {
    errors.sort_by(f64::total_cmp);
    let index = errors.len().saturating_mul(percent) / 100;
    errors.get(index).copied().unwrap_or(f64::NAN)
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    writeln!(
        out,
        "{:<20}{:>14}{:>14}{:>14}{:>14}",
        "", "across, 50 %", "95 %", "up, 50 %", "95 %"
    )?;
    for (name, errors) in receivers() {
        let (mut across, mut up) = (Vec::new(), Vec::new());
        for seed in 1..=50 {
            for (_, [north, east, height]) in fixes(errors, seed)? {
                across.push(north.hypot(east));
                up.push(height.abs());
            }
        }
        let shares = [50, 95];
        let [across, up] = [&mut across, &mut up].map(|errors| shares.map(|share| quantile(errors, share)));
        write!(out, "{name:<20}")?;
        for error in across.into_iter().chain(up) {
            write!(out, "{:>14}", format!("{error:.1} m"))?;
        }
        writeln!(out)?;
    }
    if wants_figure() {
        let colors = [Color::Grey, Color::Blue, Color::Orange];
        let panel = |label: &str, axis: usize| -> Result<Figure, Box<dyn std::error::Error>> {
            let mut figure = Figure::new("time (min)", label).legend(Corner::UpperRight);
            for ((name, errors), color) in receivers().into_iter().zip(colors) {
                let points = fixes(errors, 3)?
                    .into_iter()
                    .map(|(time, error)| (time, error.get(axis).copied().unwrap_or_default()));
                figure = figure.dots(name, color, points);
            }
            Ok(figure)
        };
        let panels = [
            panel("error towards the north (m)", 0)?,
            panel("error of the height (m)", 2)?,
        ];
        writeln!(out, "wrote {}", save_panels("gnss_sky", &panels)?.display())?;
    }
    Ok(())
}
