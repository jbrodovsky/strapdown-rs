//! The list of parts, as tables and as JSON.

use std::fmt;

use serde::Serialize;

use super::{BaroSection, GnssSection, ImuSection, MagSection, Parts, PriceClass};
use crate::table::table;

/// The parts for a JSON file.
///
/// Each has the keys of a file of parts, `null` for what isn't stated, and the keys of those in
/// `not_stated`. The noise and the misalignment are always under the first of their two keys.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PartsReport<'a> {
    /// The IMUs.
    pub imu: Vec<PartReport<'a, ImuSection>>,
    /// The GNSS receivers.
    pub gnss: Vec<PartReport<'a, GnssSection>>,
    /// The barometers.
    pub baro: Vec<PartReport<'a, BaroSection>>,
    /// The magnetometers.
    pub mag: Vec<PartReport<'a, MagSection>>,
}

/// One part for a JSON file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PartReport<'a, S> {
    /// What the part has.
    #[serde(flatten)]
    pub part: &'a S,
    /// The keys of what its source doesn't state.
    pub not_stated: Vec<&'static str>,
}

/// The reports of `parts`.
fn reports<S>(parts: &[S], not_stated: impl Fn(&S) -> Vec<&'static str>) -> Vec<PartReport<'_, S>> {
    let report = |part| PartReport {
        part,
        not_stated: not_stated(part),
    };
    parts.iter().map(report).collect()
}

impl<'a> From<&'a Parts> for PartsReport<'a> {
    fn from(parts: &'a Parts) -> Self {
        Self {
            imu: reports(&parts.imu, ImuSection::not_stated),
            gnss: reports(&parts.gnss, GnssSection::not_stated),
            baro: reports(&parts.baro, BaroSection::not_stated),
            mag: reports(&parts.mag, MagSection::not_stated),
        }
    }
}

/// A cell with a number to four digits, or a dash.
fn cell(number: Option<f64>) -> String {
    number.map_or_else(not_stated, |number| {
        // The powers of ten below the number, from 0.0001 on.
        let smaller = [1000.0, 100.0, 10.0, 1.0, 0.1, 0.01, 0.001, 0.0001];
        let digits = smaller.iter().take_while(|power| number.abs() < **power).count();
        let text = format!("{number:.digits$}");
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            text
        }
    })
}

fn not_stated() -> String {
    "-".to_owned()
}

fn price(price: Option<PriceClass>) -> String {
    price.map_or_else(not_stated, |price| price.label().to_owned())
}

/// Writes a table under a heading, unless it is empty.
fn section<const COLUMNS: usize>(
    f: &mut fmt::Formatter<'_>,
    heading: &str,
    columns: [&str; COLUMNS],
    rows: &[[String; COLUMNS]],
) -> fmt::Result {
    if rows.is_empty() {
        return Ok(());
    }
    writeln!(f, "{heading}\n\n{}", table(columns, rows))
}

impl fmt::Display for Parts {
    /// Prints a table for each kind of sensor, and then where the numbers of each part are from.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_imus(f)?;
        self.write_gnss(f)?;
        self.write_baros(f)?;
        self.write_mags(f)?;
        writeln!(f, "-: not stated\n\nWhere the numbers are from\n")?;
        self.write_sources(f)
    }
}

impl Parts {
    fn write_imus(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let accel = |part: &ImuSection| {
            let sensor = part.accel;
            [
                part.name.clone(),
                part.grade.map_or_else(not_stated, |grade| grade.to_string()),
                cell(sensor.max_rate_hz),
                cell(sensor.bandwidth_hz),
                cell(sensor.range_g),
                cell(sensor.noise_ug_per_sqrt_hz),
                cell(sensor.bias_instability_ug),
                price(part.price),
            ]
        };
        let gyro = |part: &ImuSection| {
            let sensor = part.gyro;
            [
                part.name.clone(),
                part.grade.map_or_else(not_stated, |grade| grade.to_string()),
                cell(sensor.max_rate_hz),
                cell(sensor.bandwidth_hz),
                cell(sensor.range_deg_s),
                cell(sensor.noise_mdeg_s_per_sqrt_hz),
                cell(sensor.bias_instability_deg_h),
                price(part.price),
            ]
        };
        let columns = |range, noise, instability| {
            [
                "name",
                "grade",
                "rate Hz",
                "bandwidth Hz",
                range,
                noise,
                instability,
                "price",
            ]
        };
        let rows: Vec<_> = self.imu.iter().map(accel).collect();
        let heading = columns("range g", "noise µg/√Hz", "bias µg");
        section(f, "IMUs: accelerometer", heading, &rows)?;
        let rows: Vec<_> = self.imu.iter().map(gyro).collect();
        let heading = columns("range °/s", "noise mdps/√Hz", "bias °/h");
        section(f, "IMUs: gyroscope", heading, &rows)
    }

    fn write_gnss(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let row = |part: &GnssSection| {
            [
                part.name.clone(),
                cell(part.rate_hz),
                cell(part.max_rate_hz),
                cell(part.horizontal_cep_m),
                cell(part.vertical_median_m),
                cell(part.velocity_median_m_s),
                cell(part.max_speed_m_s),
                cell(part.max_height_m),
                price(part.price),
            ]
        };
        let columns = [
            "name",
            "rate Hz",
            "at most Hz",
            "CEP m",
            "height m",
            "velocity m/s",
            "up to m/s",
            "up to m",
            "price",
        ];
        let rows: Vec<_> = self.gnss.iter().map(row).collect();
        section(f, "GNSS receivers", columns, &rows)
    }

    fn write_baros(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let row = |part: &BaroSection| {
            let range = part.range_hpa.map(|range| range.map(|end| cell(Some(end))).join("-"));
            [
                part.name.clone(),
                cell(part.rate_hz),
                cell(part.max_rate_hz),
                cell(part.bandwidth_hz),
                range.unwrap_or_else(not_stated),
                cell(part.noise_pa),
                cell(part.accuracy_pa),
                price(part.price),
            ]
        };
        let columns = [
            "name",
            "rate Hz",
            "at most Hz",
            "bandwidth Hz",
            "range hPa",
            "noise Pa",
            "accuracy Pa",
            "price",
        ];
        let rows: Vec<_> = self.baro.iter().map(row).collect();
        section(f, "Barometers", columns, &rows)
    }

    fn write_mags(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let row = |part: &MagSection| {
            [
                part.name.clone(),
                cell(part.rate_hz),
                cell(part.max_rate_hz),
                cell(part.bandwidth_hz),
                cell(part.range_ut),
                cell(part.noise_nt),
                price(part.price),
            ]
        };
        let columns = [
            "name",
            "rate Hz",
            "at most Hz",
            "bandwidth Hz",
            "range µT",
            "noise nT",
            "price",
        ];
        let rows: Vec<_> = self.mag.iter().map(row).collect();
        section(f, "Magnetometers", columns, &rows)
    }

    fn write_sources(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let imu = self.imu.iter().map(|part| (&part.name, &part.source, &part.conditions));
        let gnss = self
            .gnss
            .iter()
            .map(|part| (&part.name, &part.source, &part.conditions));
        let baro = self
            .baro
            .iter()
            .map(|part| (&part.name, &part.source, &part.conditions));
        let mag = self.mag.iter().map(|part| (&part.name, &part.source, &part.conditions));
        for (name, source, conditions) in imu.chain(gnss).chain(baro).chain(mag) {
            let conditions = conditions.as_deref().unwrap_or("conditions not stated");
            writeln!(f, "{name}: {source}\n    {conditions}")?;
        }
        Ok(())
    }
}
