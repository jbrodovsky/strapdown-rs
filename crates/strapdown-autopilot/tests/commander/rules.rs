//! The rules that a commander keeps, whatever it is asked and whenever.

use rand_chacha::ChaCha12Rng;
use rand_core::{Rng, SeedableRng};
use strapdown::Micros;
use strapdown_autopilot::{Armed, CommanderStatus, Manoeuvre, Mode, Request};

use crate::bench::{Bench, after, is_disarmed};
use crate::stand_in::Word;

/// In each of 40 runs of 10 s, anything is asked at any time, and GNSS fails for up to 8 s.
#[test]
fn the_rules_hold_whatever_is_asked() {
    use Request::{Arm, Continue, Disarm, Hold, Land, Return};
    let mut granted = [Arm, Disarm, Hold, Continue, Return, Land].map(|request| (request, 0_u32));
    for seed in 0..40 {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        let mut below = |limit: u32| rng.next_u32().checked_rem(limit).unwrap();
        let [fails_after, fails_for] = [10_000_000, 8_000_000].map(|limit| Micros(below(limit).into()));
        let mut watched = Watched::new(fails_after, fails_for);
        for _ in 0..2_500 {
            if below(50) == 0 {
                let (request, times) = &mut granted[usize::try_from(below(6)).unwrap()];
                *times = times.saturating_add(u32::from(watched.ask(*request)));
            }
            watched.step();
        }
        // Left to itself, every flight ends on the ground.
        watched.ask(Continue);
        let gives_up_at = after(watched.asked.time, Micros(20_000_000));
        while !is_disarmed(&watched.before) {
            assert!(watched.asked.time < gives_up_at, "{:?}", watched.before);
            watched.step();
        }
    }
    assert!(granted.iter().all(|(_, times)| *times >= 10), "{granted:?}");
}

/// Two commanders that get the same events. The second one isn't asked for what the first one refuses.
struct Watched {
    asked: Bench,
    left_alone: Bench,
    /// What the last step said.
    before: CommanderStatus,
    /// What has been granted since.
    granted: Option<Request>,
    /// For how many steps the vehicle has flown its manoeuvre, or the one that it goes on with after a hold.
    flown: u32,
}

impl Watched {
    fn new(gnss_fails_after: Micros, gnss_fails_for: Micros) -> Self {
        let (mut asked, mut left_alone) = (Bench::ready(), Bench::ready());
        let fails_at = after(asked.time, gnss_fails_after);
        asked.without_gnss = fails_at..after(fails_at, gnss_fails_for);
        left_alone.without_gnss = asked.without_gnss.clone();
        left_alone.step();
        Self {
            before: asked.step().status,
            asked,
            left_alone,
            granted: None,
            flown: 0,
        }
    }

    /// Whether the request is granted.
    fn ask(&mut self, request: Request) -> bool {
        let is_granted = self.asked.commander.request(request).is_ok();
        if is_granted {
            self.left_alone.commander.request(request).unwrap();
            self.granted = Some(request);
        }
        is_granted
    }

    fn step(&mut self) {
        let output = self.asked.step();
        assert_eq!(output, self.left_alone.step(), "a refused request changed something");
        match (self.before, output.status) {
            (CommanderStatus::Disarmed(_), CommanderStatus::Armed(_)) => assert_eq!(self.granted, Some(Request::Arm)),
            (CommanderStatus::Armed(before), CommanderStatus::Disarmed(_)) => assert!(before.is_on_the_ground),
            (CommanderStatus::Armed(before), CommanderStatus::Armed(now)) => self.fly(&before, &now),
            (CommanderStatus::Disarmed(_), CommanderStatus::Disarmed(_)) => assert_eq!(self.granted, None),
        }
        if is_disarmed(&output.status) {
            assert_eq!(output.actuators, Word("off"));
            self.flown = 0;
        }
        self.before = output.status;
        self.granted = None;
    }

    /// From one step of a flight to the next.
    fn fly(&mut self, before: &Armed, now: &Armed) {
        assert!(!before.is_committed || self.granted.is_none());
        assert_eq!(now.held.is_some(), now.stage.mode == Mode::Hold);
        // What the vehicle flies, or goes on with after a hold.
        let [was, is] = [before, now].map(|armed| armed.held.unwrap_or(armed.stage));
        let comes_home = |mode| matches!(mode, Mode::Return | Mode::Land);
        assert!(comes_home(is.mode) || !comes_home(was.mode));

        let begins_anew = match self.granted {
            Some(Request::Return | Request::Land) => true,
            Some(Request::Continue) => is.mode == Mode::Land,
            _ => false,
        };
        if was != is && !begins_anew {
            // The manoeuvre was over by itself. Each one takes a second, without its holds.
            let took_a_second = self.flown.abs_diff(250) <= 1;
            assert!(
                took_a_second || was.manoeuvre == Manoeuvre::Wait,
                "{was:?}: {}",
                self.flown
            );
        }
        if was != is || begins_anew {
            self.flown = 0;
        }
        self.flown = self.flown.saturating_add(u32::from(now.held.is_none()));
    }
}
