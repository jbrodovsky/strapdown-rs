//! A mission over the line, item by item.
//!
//! Linux sends every item of a mission once, and waits for the [answer](crate::message::MissionAnswer). If none comes, it
//! sends them all again. That is the whole protocol: there is no beginning, no end and no answer to a single item,
//! because each [`NumberedItem`] says to which mission it belongs and how many there are.
//!
//! The vehicle puts the items in their places until none is missing. The mission that it had before stays until then.

use crc::{CRC_32_ISO_HDLC, Crc};
use strapdown_autopilot::{MOST_ITEMS, Mission};

use crate::ToVehicle;
use crate::message::{MissionItem, MissionRefusal, NumberedItem};

/// CRC-32, and not the CRC-32C of a frame. The same one would miss just the damage that the frame's has missed.
const CHECKSUM: Crc<u32> = Crc::<u32>::new(&CRC_32_ISO_HDLC);

/// The messages that bring `mission` to the vehicle. There are none for its fences.
pub fn upload(mission: &Mission) -> impl Iterator<Item = ToVehicle> {
    let checksum = mission_checksum(mission);
    let items = mission.items();
    // A mission has at most 32 items.
    let count = u8::try_from(items.len()).unwrap_or(u8::MAX);
    (1..=count).zip(items).map(move |(number, item)| {
        ToVehicle::MissionItem(NumberedItem {
            mission: checksum,
            count,
            number,
            item: item.into(),
        })
    })
}

/// The number that stands for `mission` on the line: in each of its [items](NumberedItem::mission), and in the
/// [answer](crate::message::MissionAnswer::mission).
pub fn mission_checksum(mission: &Mission) -> u32 {
    checksum(mission.items().iter().map(MissionItem::from))
}

/// The checksum over all `items`. Each one is a byte for its kind and three numbers of 8 bytes, with the lowest byte
/// first. The numbers that a kind doesn't have are zero.
fn checksum(items: impl Iterator<Item = MissionItem>) -> u32 {
    let mut digest = CHECKSUM.digest();
    for item in items {
        let (kind, numbers) = match item {
            MissionItem::TakeOff { height_m } => (0, [height_m, 0.0, 0.0]),
            MissionItem::Waypoint {
                north_m,
                east_m,
                height_m,
            } => (1, [north_m, east_m, height_m]),
            MissionItem::Loiter { duration_s, radius_m } => (2, [duration_s, radius_m, 0.0]),
            MissionItem::Return => (3, [0.0; 3]),
            MissionItem::Land => (4, [0.0; 3]),
        };
        digest.update(&[kind]);
        for number in numbers {
            digest.update(&number.to_le_bytes());
        }
    }
    digest.finalize()
}

/// Puts a mission together from its items, on the vehicle.
#[derive(Debug, Clone)]
pub struct Upload {
    /// The checksum and the count that came with the items so far.
    mission: (u32, u8),
    items: [Option<MissionItem>; MOST_ITEMS],
}

impl Upload {
    /// One that has no items yet.
    pub const fn new() -> Self {
        Self {
            mission: (0, 0),
            items: [None; MOST_ITEMS],
        }
    }

    /// Takes in one item. If that was the last missing one, this returns the mission, or why it is none.
    ///
    /// The items of one mission can come in any order and more than once. An item of another mission begins anew.
    pub fn add(&mut self, numbered: &NumberedItem) -> Option<Result<Mission, MissionRefusal>> {
        let NumberedItem {
            mission,
            count,
            number,
            item,
        } = *numbered;
        if self.mission != (mission, count) {
            *self = Self {
                mission: (mission, count),
                ..Self::new()
            };
        }
        let Some(places) = self.items.get_mut(..usize::from(count)) else {
            return Some(Err(MissionRefusal::Invalid { item: None }));
        };
        let Some(place) = usize::from(number)
            .checked_sub(1)
            .and_then(|index| places.get_mut(index))
        else {
            return Some(Err(MissionRefusal::Invalid { item: Some(number) }));
        };
        *place = Some(item);

        let mut items = [MissionItem::Land; MOST_ITEMS];
        for (item, received) in items.iter_mut().zip(places) {
            *item = (*received)?;
        }
        *self = Self::new();
        let items = items.get(..usize::from(count))?;
        Some(mission_of(items, mission))
    }
}

impl Default for Upload {
    fn default() -> Self {
        Self::new()
    }
}

/// The mission that all its `items` make, if they are those that were sent.
fn mission_of(items: &[MissionItem], sent: u32) -> Result<Mission, MissionRefusal> {
    if checksum(items.iter().copied()) != sent {
        return Err(MissionRefusal::WrongChecksum);
    }
    let mut converted = [strapdown_autopilot::MissionItem::Land; MOST_ITEMS];
    converted.iter_mut().zip(items).for_each(|(to, from)| *to = from.into());
    let converted = converted.get(..items.len()).unwrap_or_default();
    Ok(Mission::new(converted)?)
}
