# SDD ledger — plan: docs/superpowers/plans/2026-12-23-strapdown-v2-stage-3-missions.md (still to be written)

The plan waits for the interfaces that the end of stage 2 settles. Task 1 depends on none of them, so it starts before, on James's word to keep going and to work in parallel. Rulings 1 to 54 are in stage 2's ledger; stage 3 continues with 55.
Ruling 55: Task 1 (#454, ground and launcher) is built from its brief before the stage 3 plan exists; the plan takes the brief over. Why: it needs only finished parts. Cost if wrong: one branch.
Task 1 (stage 3): implementer a46d9f35eb74f8935 dispatched on v2-ground, base 9c5224c (52cb492 + a319be9).
Task 1: implemented (bb4969c, 22acf39 on 9c5224c; gate 0: 730 + 108 + 122, same bytes, deny ok). SimulatorConfig::ground_height is gone, FlightDynamics::with_ground instead: the briefs of stage 2's Task 13 and stage 3 need the new form once v2-ground is merged. Reviewer dispatched.
Task 1: review by a67d6600a5e1da42a: spec met (one gap from my brief: "motors off" leaves the x500 without wind force), quality needs small fixes. I1, I2, M1–M9 → fix round 1/5 by a46d9f35eb74f8935, two commits.
Ruling 61: M3 (start standing on the ground) and M9 (contact visible) are built now though the brief didn't ask — alignment, take-off and landing need both — cost if wrong: two functions.
Landing notes for the plan: the Aerosonde's wing tip touches first from 8.6 degrees of bank; "wings within 10 degrees" has to be measured at first contact; it leans over within about 2 s, so touchdown detection can't ask for level wings.
Task 1: fix round 1/5 done (c370f96, 62cae8c; gate 0: 740 + 108 + 122, same bytes, deny ok). Re-review by a67d6600a5e1da42a.
Ruling 63: the angle's limit in check_that_it_stands goes from 4e-12 to 1.3e-10 rad: the old one left out 2.2e-16 rad of rounding of the attitude in each of 600,000 steps — cost if wrong: a test that finds an error of 1e-11 rad less. I make the change after the re-review.
Plan drafted: plan-draft.md. Goes to docs/superpowers/plans/2026-12-23-strapdown-v2-stage-3-missions.md on v2-ground once the re-review of Task 1 is in and the interfaces of stage 2's Task 14 are known.
Task 1: re-review 1: earlier findings addressed; I3 (on_ground accepts a vehicle that can't stand), I4 (last_touchdown hides a hard landing), M10 → fix round 2/5 by a46d9f35eb74f8935.
Ruling 63, corrected: the limit is 1.4e-10 rad (1.33e-10 for the attitude, 2e-12 for the additions); 19 of 60 runs over latitudes and headings exceeded the old one.
Ruling 64: take_touchdown() gives the first touch since the last call, instead of last_touchdown() — harder to misuse, as take_increment — cost if wrong: one function.
Task 1: fix round 2 done (b8f1669, gate 0 743 + 108 + 122, deny ok), diff read; re-review 2 dispatched to a67d6600a5e1da42a. v2-ground merged v2-fixed-wing 150a2db (19dd99e), gate running (blt9iurti). Plan committed on v2-ground.
Ruling 65: the filter starts when the vehicle arms; the commander feeds an alignment until then and makes the estimator from its result with a function it was given — at rest an INS grows sure of an unmeasured heading — cost if wrong: Task 3's constructor.
Ruling 66: the alignment states the deviation of one fix, not of the mean (real GNSS errors last for minutes); magnetometer checked against the model's strength before its heading counts. Replay's alignment option is a later step (2b), after v2-fly is merged.
Task 2: brief task-2-brief.md, worktree v2-alignment from v2-ground.
Task 2: implementer dispatched on v2-alignment, base 60a0c93.
v2-ground: gate 0 on 19dd99e (merge of v2-fixed-wing); see blt9iurti for numbers.
Task 1: re-review 2 approved. Two Minor (M11 search starts from first touch, M12 docs) → a46d9f35eb74f8935, one commit on 60a0c93. For later, left as it is: feet level with or above the centre of mass are refused.
Task 1: complete (9c5224c..f29156c, review clean; f29156c read by me: physics 214 tests, fmt, lint, docs, hashes ok). Whole gate again before the PR, after the merge of the rest of stage 2.
Ruling 67: a vehicle that comes to rest on its feet and rotors (x500 with its weight 120 mm back, 81 degrees) is accepted: it does rest like that, and there is no lean that could be justified as a limit — cost if wrong: one check.
Task 2: DONE_WITH_CONCERNS by a6bf2bceb9c24b952 (e4b1129, c836cb4, 4ca3b5b on 60a0c93; gate 0: 837 + 117 + 122, deny ok). Reviewer dispatched, diff review-task-2.diff.
Ruling 68: the alignment's check of the magnetometer leaves out the 5 uT that aren't modeled. A refusal is safe and says why; a missed disturbance starts a flight 26 degrees off. Who has a disturbed site or an uncalibrated sensor states a larger mag_bias, which widens the check and the heading's deviation alike: the docs must say so. — cost if wrong: one term.
Notes for Tasks 3/6: position and height are doubted for up to 3 s after arming (one fix's deviation); Task 6 needs a second NavHealth with looser limits; NavHealth is no watch for the IMU; Alignment::start can be wrong for 0.2 s after a movement began; a log doesn't keep StartState::biases (2b).
For James (ask first): estimate::health lacks: all components over their limit in UncertaintyLimits, FailureCounter::record(bool), NisMonitor::add_nis.
Task 3: brief written (task-3-brief.md); needs 14a's interfaces, v2-alignment reviewed, and a merge of both.
Task 2: review (a8b942d819d2bab78): needs fixes, 1 Critical (averages since standing: slow tilt, drift, late field, one far-off fix give a wrong start stated as good), 6 Important, 8 Minor → fix round 1/5 by a6bf2bceb9c24b952.
Ruling 69: the start comes from the newest 10 s and is compared with the first 10 s; what moved starts it over — cost if wrong: one module.
Ruling 70: Alignment::start(now); every needed sensor must be recent.
Ruling 71: NavHealth stays momentary and flickers (docs with numbers); the commander wants a doubt to last before it acts (Tasks 3, 6).
Task 3 note: where the field along the ground is under ~19.5 uT, NavHealth doubts the heading of the first solution too, so waiting for it needs a limit and a reason.
From 14b, for Task 6: after gaps the filter is honest up to ~100 ms in corners; start afresh above 5 degrees of tilt deviation. x500, 80 ms in a corner: 0 of 1,000 lost; 100 ms: 964 of 1,000 turn over but only 2 don't catch themselves. So the time a failsafe has is longer than the plan says: measure again. Plan finding 1 needs new numbers.
Task 2: fix round 1/5 done by the author (8e3a554, 446392d on v2-alignment, on the merge 03952f6 with f29156c; gate 0: 858 + 117 + 122, same bytes; deny ok) → re-review by a8b942d819d2bab78.
Ruling 82: the newest 5 s are held against the first 5 s (not 10 against 10, as in Ruling 69): with 10, the first start would go out unchecked.
Ruling 83: a receiver pulled away smoothly (0.3 m/s² for a minute, as a spoofer would) still gets the heading trusted in a hover without a magnetometer; documented, not fixed — v2.0 doesn't claim to detect spoofing.
For Tasks 3/6: NavHealth wants a solution after every event or 10 times a second; Doubt::Stopped after 0.5 s; how long a doubt must last is theirs to settle.
Task 2: fix round 1/5 (all addressed, 2 new Important open — N1 one fix is enough for a start, N2 docs on turns about the vertical; commits 03952f6..446392d); fix round 2/5 sent to a6bf2bceb9c24b952. Minor N3 to N6 with it.
Ruling 86: every needed sensor must have been heard over at least 5 s of the window, the span that is compared.
From 14a, for Task 6: an airspeed stuck a little too low (19 to 24 m/s) in a climb makes the Aerosonde fall behind its height by about 1 m/s, and no limit on the reading can catch that. The failsafes need a watch on the height (or on the airspeed against GNSS and wind): how far off the leg for how long.
Task 2: fix round 2/5 done by the author (3aaf367 moves the tests, 6ce44e4; gate 0: 863 + 117 + 122, same bytes; deny ok) → short re-review by a8b942d819d2bab78.
Ruling 87 (instead of 86): every needed sensor must have measured in both halves of the newest 10 s; "over at least 5 s" would refuse a good vehicle with a fix every 4 s 38 % of the time.
Open and documented: GNSS that begins late and gives no velocity hides a drift for about 1 s at 3 m/s and 9 s at 1 m/s.
Task 2: complete (commits e4b1129..6ce44e4 on v2-alignment, review clean after fix round 2/5). 3 new Minor (N7 a wild barometer sample isn't noticed, N8 texts, N9 docs) → one last commit by a6bf2bceb9c24b952; I read that one myself.
Branch v2-missions created from v2-interfaces 7ad6e1e, v2-alignment 6ce44e4 merged in by me (2cbf3c8: three small conflicts; `biases: StartBiases::default()` in five places, `Multirotor { mass, rotors, .. }` in one test). fmt, lint, docs, thumb and the tests of all four crates pass; the whole gate not run yet.
Task 3: implementer dispatched on 2cbf3c8 (BASE for its review). The last touches of v2-alignment, v2-interfaces and v2-fly get merged in later.
Merge note for v2-ground on top of stage 2: the same conflicts; git rerere has the resolutions.
Task 2: last touches N7 to N9 (b60e00f) read by me and accepted; one doc line rewrapped by amending: f62959f. Author's gate 0 (868 + 117 + 122, same bytes), deny ok.
Task 2: complete (commits f29156c..f62959f, review clean). Public names changed again: Missing::{Fixes, BaroSamples, MagSamples}(SensorProblem::{Silent, HeardFor, Disagrees}), Missing::FixesDisagree gone, Missing::Time { stood, after }.
Task 2: minor (deferred): a pressure that changes for good by < 40 m (480 Pa) can leave the bias up to 20 m off for 10 s where 3 m are stated (documented). ImuSilent and two texts of NavHealth still give clock times.
Task 7: worktree v2-planning, branch v2-planning from 2cbf3c8 (BASE). Implementer dispatched for part 1 (geofence.rs, plan/{ground,route}.rs). Part 2 (mission file, command) after v2-missions is merged into it.
Ruling 91: the geofence type goes into strapdown-autopilot in Task 7 instead of Task 6, and the issue's order (#459 needs #458) is turned round — planner and failsafe must use the same "inside" — if wrong, Task 6 changes one file.
Drafts of task-4, task-5 and task-8 briefs written; add 'Added after Task 3' to each before dispatch.
Task 3: DONE by a57d9317f1c19e9c7 (60a7ba3..5ab55ab, with 02d4ad9 = merge of v2-alignment f62959f; gate 0: 1111 + 128 + 122, same bytes; deny ok). Reviewer dispatched (task-3-review.md).
Task 3: merge of v2-stage-2-check 4f47185 into v2-missions given to its author, with new measurements of the tables for lost samples (new bridging and no torque without a state together).
Tasks 4 and 5: worktrees and branches v2-multirotor-mission and v2-fixed-wing-mission from 5ab55ab (BASE of both); implementers dispatched before Task 3's review is done (they start with parts that don't depend on it: landing on the true state). Ruling 93: this order — James wants work in parallel, and the trait looks right on my own reading — if wrong, both adapt to a changed trait.
Task 8's brief waits until some of these are done (load of the machine).
Task 8: brief extended after Task 3; to be dispatched when the machine has room (8 agents at work, load 90).
Branches that contain stage 2 (4f47185+) use scratchpad/gate-after-gaps.sh.
Task 3: review (abc648dce2f8e9552): needs fixes, 0 Critical, 4 Important (refused leg counts as flown; Memory lost with a hold; Situation lacks height deviation and heading on the launcher; no way to say "can't break off"), 6 Minor, 5 places to read twice. 18 million random steps, 10,600 flights: all rules held.
Ruling 95: what goes on after a hold keeps its Memory; a landing that was held begins anew (new Memory, elapsed 0), as a rule of the commander instead of a `resume` method in the trait — one rule in one place, right for both vehicles — if wrong, a vehicle that wants to go on in the middle of its landing can't.
Ruling 96: `Progress::Committed` (in the air, can't be broken off now), a row of "no" in the table, its own Refusal. The aircraft says it in the flare, and may say it from the launch to a safe height. Task 6 reads it too.
Ruling 97: `Situation::height_deviation: Length` and `Situation::start_heading: Angle`.
Ruling 98: a lasting doubt also ends a take-off that is still on the ground after `Wait` (launcher): the design says "give up before the launch".
Task 3: fix round 1/5 sent to a57d9317f1c19e9c7 (after its merge of stage 2); Tasks 4 and 5 told of the new interface.
For Task 6 (from this review): is_on_the_ground is old while there is no state (a multirotor lifting off when the IMU stops could be disarmed in the air); a refused leg leaves the vehicle on the old line past its end (Armed::refused_leg); what a request does during an override; how the vehicle gets back to its line after an override (straight across leaves the checked lines); the clock should tick just after the samples are due; an override = a second `Held`, ~15 lines, patch in scratchpad/stage3-task-3-review/tests/flight-trial.patch.
For Task 7: the way back follows the mission's lines raised to the return height, but the first climb goes straight up where the vehicle is (an aircraft: circles), and holds leave the lines.
For Task 8: `load` says Ok to a mission that the vehicle can't fly; `ready` says so one step later.
Task 8: worktree and branch v2-messages from 2a4cfce (BASE, merge of stage 2 in v2-missions); implementer dispatched.
Session restart at ~11:05: six agents resumed (a57d, a38c, a6df, a5f8, a56bf, a9ff). Plan of stage 3 brought up to date on v2-ground (James asked for the plan). Task 7 part 1 is ba58cd1; Ruling 99: pathfinding stays though it turns on num-traits/std in strapdown-cli (a flight's last bits may differ on another platform; docs must say so) — James wants no general algorithm of our own — if wrong, an A* of ~40 lines replaces it.
