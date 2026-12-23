# Stage 3, Task 8: messages

Issue #460. Branch `v2-messages`, on `v2-missions`. A new crate `crates/strapdown-msgs`: `no_std`, no allocation, no panic, builds for `thumbv7em-none-eabihf`.

## Why

Later, a Linux computer plans and a microcontroller flies, with a serial line between them. In 2.0 both run in one desktop program, and every message passes through its serial form, so that the split is real before there is a board. **Linux never sends an actuator setting, and nothing that Linux does or fails to do may endanger the vehicle.**

## What to build

- **A frame:** a start that can be found again after damage, a length, the protocol version, the message, a checksum. `postcard` writes the message. If a maintained, `no_std`, permissively licensed crate already frames (for instance COBS, which `postcard` supports, or `crc`), use it and write none of your own.
- **To the vehicle:** the items of a mission one by one, with their number, the count and a checksum over all of them; requests (arm, take off, hold, go on, return, land, disarm); a position measurement from map matching, for later; a heartbeat.
- **From the vehicle:** status, solution, and an answer to each request and to each mission: accepted, or refused with the reason.
- **Its own types,** with conversions to and from those of the other crates. So a change there can't silently change what goes over the line. Units are in the field names, as in the logs.
- **Receiving a mission:** it counts only once it is complete and its checksum is right. Until then the old one stays. An upload that stops, starts again, or comes in the middle of a flight does no harm; the commander has the last word on whether it is taken.
- **The two ends,** small: bytes in, messages out, and the other way round. No threads, no ports, no timeouts beyond what the heartbeat needs. Task 6 decides what a silent Linux means.

## Tests first

1. Every message there and back, with ordinary and extreme values.
2. Each single bit of a frame flipped, for each kind of message: noticed, every time, and the next frame gets through.
3. Frames cut anywhere, doubled, out of order, with rubbish between them; a stream that begins in the middle of a frame.
4. Another protocol version: refused, with both versions in the reason.
5. A mission whose upload stops halfway, repeats an item, skips one, changes in the middle, or has a wrong checksum over all.
6. A million random bytes: no panic, no false message (say how likely one is with your checksum).
7. A mission of the design goes through the line to the commander and is flown by the stand-in vehicle of Task 3's tests.
8. The size of each message in bytes, the longest frame, and the share of a serial line of 57,600 baud at the rates that you propose, as a table in the README.

## Commit

"Send missions and status over a serial link". A README for the crate: who sends what, and what a frame looks like.

## Added after Task 3 (this wins over what is above)

- **Requests are those of the commander:** `Arm`, `Disarm`, `Hold`, `Continue`, `Return`, `Land`. There is no "take off": arming starts the mission. The answer is `Ok` or the `Refusal`, whose `NotReady` can hold several reasons. Send each reason as a kind with its numbers, not as text, and let the receiver print it.
- **A mission** is at most 32 `MissionItem`s, and `Mission::new` checks it. So a complete upload can still be refused: once by `Mission::new` (`MissionError`, with the item) and once by `Commander::load` (`Refusal::Armed`). Both go back as answers.
- **Status:** `CommanderStatus` is `Disarmed` or `Armed`, and holds much more than a slow line can take at the IMU's rate. Choose what a person or a planner on the other end needs (mode, item, on the ground or not, what is doubted and since when, what keeps it from arming, which part of the autopilot fails), say what you leave out and why, and propose a rate for each message.
- **A position from map matching** isn't taken by the estimator in 2.0. Define the message only as far as an existing type of `strapdown` carries it (a position with its covariance and the time it was measured). If there is none, leave it out and say so, instead of building for later.
- The two sides have different clocks. In 2.0 there is one. Say in the README which clock each time is from, and what is still to be done for a real line. Build nothing for it.
- The crate `strapdown` and `strapdown-autopilot` get no dependency on this one. Whether `strapdown-msgs` depends on both, or the conversions are elsewhere, is yours to choose: the smallest thing that a microcontroller needs in its memory counts.
- Fields that the failsafes (Task 6) add later must be possible without a new layout for everything: that's what the version is for. Don't build more for it.
- **Still changing in the commander** (its fix round runs while you work, on `v2-missions`; I'll tell you when to merge): one more `Refusal` for a vehicle that is in the air and can't break off now (`Progress::Committed`, for instance in a flare); `Armed::instruction` becomes `Armed::refused_leg`; `Armed` also shows what is held. Begin with the frame, the mission's upload and the requests, and do the status last.
- `load` says `Ok` to a mission that this vehicle can't fly, and `Disarmed::ready` says so one step later. The answer to an upload has to be honest about that.
