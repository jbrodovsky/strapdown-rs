# Missions and failsafes

An `Autopilot` follows one leg. A `Commander` around it takes a vehicle through a whole flight, from disarmed on the
ground to disarmed on the ground.

## The layers

Each one knows only the one below it:

```text
Request       arm, disarm, hold, continue, return, land
   |
Mode          take-off, mission, hold, return, land, descend
   |
Manoeuvre     wait, take off, line, loiter, climb, land, descend
   |          the vehicle knows how to fly it
Instruction   follow a leg, hold a command, set the actuators
   |          the autopilot
Actuators
```

A `Mission` says what and not how, so a multirotor and a fixed-wing can fly the same one. In a file:

```toml
--8<-- "examples/demo/mission.toml"
```

## From arming to disarming

1. **Disarmed.** An [alignment](../navigation/alignment.md) finds out how the vehicle stands. `Disarmed::ready` lists
   everything that still keeps it from arming.
2. **Armed.** `Request::Arm` starts the mission. The vehicle waits with its motors idle until it can trust its navigation, for some 2 to 3 s.
3. **In the air.** It can be asked to hold, go on, return or land. An answer comes at once, and a refusal has a reason.
4. **Down.** It disarms by itself and aligns again.

!!! danger "Arming is the take-off"
    There is no other request. The mission begins as soon as the navigation can be trusted.

## Failsafes

| What goes wrong | What the vehicle does |
|---|---|
| A part fails for 0.14 s, so that there is no state, no attitude or no setting for the actuators | Its actuators go off, wherever it is |
| The navigation is lost: for some seconds, the position has been uncertain by 50 m, the height by 20 m or the tilt by 5° | It comes down level, until the navigation can be trusted again |
| It can't follow its path | It comes down level |
| It loses height and can't get back to its leg | It comes down level |
| It is on the wrong side of a fence | It returns |

If several go wrong at once, the first of them in the table counts. Everything else changes nothing. In particular:

- **Without GNSS, it flies on** until its position is uncertain by 50 m. In the demo it flies for 30 s like that, drifts
  by 32 m, and returns to its line.
- **If the computer that plans falls silent, it flies on.** The mission is stored in the vehicle.

## What nothing notices

- an IMU that is wrong but goes on
- a heading that is wrong by more than the navigation says, as beside a magnet
- an empty battery, because there is none in the simulation yet

A geofence is measured from where the vehicle is armed. If you arm it elsewhere, the fence moves with it.

## In strapdown

`Commander::step` takes the same events as an autopilot, and `Commander::request` a `Request`. The link to a second computer
is in [Firmware and messages](../extending/firmware.md). To fly a mission from files, see [Fly](../tool/fly.md).

## How far this was tested

In simulation only. In 20 flights with gusts, the x500 landed within 3 m of its start at less than 1 m/s. The Aerosonde
touched down within 60 m along and 10 m across, and about one landing in some hundred was harder than 1.5 m/s.
