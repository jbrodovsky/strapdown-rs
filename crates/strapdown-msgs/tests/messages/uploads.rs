//! Missions that arrive whole, in pieces or not at all.

use strapdown::uom::si::f64::{Length, Time};
use strapdown::uom::si::{length, time};
use strapdown_autopilot::{MOST_ITEMS, Mission, MissionItem};
use strapdown_msgs::message::{self, MissionRefusal, NumberedItem};
use strapdown_msgs::{Message, ToVehicle, Upload, mission_checksum, upload};

use crate::line::{frame, messages};

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn waypoint(north: f64) -> MissionItem {
    MissionItem::Waypoint {
        north: meters(north),
        east: meters(300.0),
        height: meters(100.0),
    }
}

/// The mission of the design's demo, with its waypoint so far to the north.
fn demo_mission(north: f64) -> Mission {
    let items = [
        MissionItem::TakeOff { height: meters(60.0) },
        waypoint(north),
        MissionItem::Loiter {
            duration: Time::new::<time::second>(60.0),
            radius: meters(120.0),
        },
        MissionItem::Return,
        MissionItem::Land,
    ];
    Mission::new(&items).unwrap()
}

/// With as many items as there can be, and with numbers that have no short form.
fn longest_mission() -> Mission {
    let mut items = vec![MissionItem::TakeOff {
        height: meters(1.0 / 3.0),
    }];
    items.extend((2..32).map(|number| waypoint(f64::from(number) * 100.0 / 7.0)));
    items.push(MissionItem::Land);
    assert_eq!(items.len(), MOST_ITEMS);
    Mission::new(&items).unwrap()
}

/// The items of `mission` after their way over the line.
fn sent(mission: &Mission) -> Vec<NumberedItem> {
    let bytes: Vec<u8> = upload(mission)
        .flat_map(|item| frame(&Message::ToVehicle(item)))
        .collect();
    let received = messages(&bytes).into_iter().map(|message| match message {
        Message::ToVehicle(ToVehicle::MissionItem(item)) => item,
        other => panic!("{other:?}"),
    });
    received.collect()
}

/// What `upload` says to each of `items`, without those to which it says nothing.
fn add_all(upload: &mut Upload, items: &[NumberedItem]) -> Vec<Result<Mission, MissionRefusal>> {
    items.iter().filter_map(|item| upload.add(item)).collect()
}

/// `items` with other numbers in one of them, but the checksum of before.
fn changed(items: &[NumberedItem], index: usize) -> Vec<NumberedItem> {
    let mut items = items.to_vec();
    items[index].item = message::MissionItem::Waypoint {
        north_m: 1.0,
        east_m: 2.0,
        height_m: 3.0,
    };
    items
}

#[test]
fn a_mission_arrives_as_it_was_sent() {
    for mission in [demo_mission(800.0), longest_mission()] {
        let items = sent(&mission);
        assert_eq!(items.len(), mission.items().len());
        let mut upload = Upload::new();
        assert_eq!(add_all(&mut upload, &items), [Ok(mission)]);
        // Once more, for the next flight.
        assert_eq!(add_all(&mut upload, &items), [Ok(mission)]);
    }
}

#[test]
fn it_counts_only_when_the_last_item_is_there() {
    let mission = demo_mission(800.0);
    let items = sent(&mission);
    for missing in 0..items.len() {
        let mut upload = Upload::new();
        let mut others = items.clone();
        let late = others.remove(missing);
        // All others may come as often as they like.
        for _ in 0..3 {
            assert_eq!(add_all(&mut upload, &others), []);
        }
        assert_eq!(upload.add(&late), Some(Ok(mission)));
    }
}

#[test]
fn items_may_come_in_any_order_and_twice() {
    let mission = demo_mission(800.0);
    let items = sent(&mission);
    let backwards: Vec<_> = items.iter().rev().copied().collect();
    assert_eq!(add_all(&mut Upload::new(), &backwards), [Ok(mission)]);

    let twice: Vec<_> = items.iter().flat_map(|item| [*item; 2]).collect();
    let mut upload = Upload::new();
    assert_eq!(add_all(&mut upload, &twice), [Ok(mission)]);
    // The second last item was too much, and is no mission by itself.
    assert_eq!(add_all(&mut upload, &items[..4]), [Ok(mission)]);
}

#[test]
fn another_mission_begins_anew() {
    let (old, new) = (demo_mission(800.0), demo_mission(900.0));
    let (old_items, new_items) = (sent(&old), sent(&new));
    let mut upload = Upload::new();
    assert_eq!(add_all(&mut upload, &old_items[..4]), []);
    assert_eq!(add_all(&mut upload, &new_items), [Ok(new)]);
    // The first items of the old one were forgotten.
    assert_eq!(add_all(&mut upload, &old_items[4..]), []);
    assert_eq!(add_all(&mut upload, &old_items[..4]), [Ok(old)]);

    // Two that are sent at the same time never get complete, and never get mixed.
    let mixed: Vec<_> = old_items
        .iter()
        .zip(&new_items)
        .flat_map(|(old, new)| [*old, *new])
        .collect();
    assert_eq!(add_all(&mut upload, &mixed), []);
}

#[test]
fn items_that_dont_belong_together_are_refused_as_a_whole() {
    let mission = demo_mission(800.0);
    let items = sent(&mission);
    for index in 0..items.len() {
        let mut upload = Upload::new();
        let refused = add_all(&mut upload, &changed(&items, index));
        assert_eq!(refused, [Err(MissionRefusal::WrongChecksum)], "{index}");
        // Nothing of it is left.
        assert_eq!(add_all(&mut upload, &items), [Ok(mission)]);
    }
    let mut wrong = items.clone();
    for item in &mut wrong {
        item.mission ^= 1;
    }
    assert_eq!(
        add_all(&mut Upload::new(), &wrong),
        [Err(MissionRefusal::WrongChecksum)]
    );
    // Two items that have changed places.
    let mut swapped = items;
    (swapped[1].item, swapped[2].item) = (swapped[2].item, swapped[1].item);
    assert_eq!(
        add_all(&mut Upload::new(), &swapped),
        [Err(MissionRefusal::WrongChecksum)]
    );
}

/// The right item comes later, but still before the mission is complete.
#[test]
fn an_item_that_comes_again_replaces_the_first() {
    let mission = demo_mission(800.0);
    let items = sent(&mission);
    let mut upload = Upload::new();
    assert_eq!(add_all(&mut upload, &changed(&items, 1)[..3]), []);
    assert_eq!(add_all(&mut upload, &items[1..]), [Ok(mission)]);
}

#[test]
fn numbers_that_cant_be_are_refused() {
    let items = sent(&demo_mission(800.0));
    let with = |count, number| NumberedItem {
        count,
        number,
        ..items[0]
    };
    let invalid = |item| Some(Err(MissionRefusal::Invalid { item }));
    for (count, number, answer) in [
        (5, 0, invalid(Some(0))),
        (5, 6, invalid(Some(6))),
        (0, 1, invalid(Some(1))),
        (33, 1, invalid(None)),
        (255, 255, invalid(None)),
        (32, 32, None),
    ] {
        assert_eq!(Upload::new().add(&with(count, number)), answer, "{number} of {count}");
    }
}

/// `Mission::new` has the last word on what a mission is, also if Linux has another version of it.
#[test]
fn a_mission_that_is_none_is_refused_with_its_item() {
    // The checksum of the way that the crate's documentation describes, for a mission that never lands.
    let mut content = vec![0];
    content.extend(60_f64.to_le_bytes());
    content.extend([0; 16]);
    let mission = crc::Crc::<u32>::new(&crc::CRC_32_ISO_HDLC).checksum(&content);
    let only_a_take_off = NumberedItem {
        mission,
        count: 1,
        number: 1,
        item: message::MissionItem::TakeOff { height_m: 60.0 },
    };
    let refused = MissionRefusal::Invalid { item: Some(1) };
    assert_eq!(Upload::new().add(&only_a_take_off), Some(Err(refused)));
}

#[test]
fn a_checksum_stands_for_one_mission() {
    let (one, other) = (demo_mission(800.0), demo_mission(800.000_000_1));
    assert_ne!(mission_checksum(&one), mission_checksum(&other));
    assert!(sent(&one).iter().all(|item| item.mission == mission_checksum(&one)));
}
