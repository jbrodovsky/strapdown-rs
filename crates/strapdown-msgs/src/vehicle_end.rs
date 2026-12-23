//! What the vehicle does with the bytes from Linux.

use strapdown::{Estimator, Micros, NavError, StartState};
use strapdown_autopilot::{self as autopilot, AttitudeLaw, Commander, CourseLaw, FromPath, Manoeuvres, Mission};

use crate::message::{MissionAnswer, NumberedItem, Request, RequestAnswer};
use crate::{FrameError, FromVehicle, Message, Reader, ToVehicle, Upload};

/// Who decides on what Linux asks for: a [`Commander`].
///
/// **Fences can't be sent.** The firmware has to give them to [`Commander::set_fences`] itself, before the vehicle is
/// armed.
pub trait Decides {
    /// Does what is asked, or says why not.
    ///
    /// # Errors
    ///
    /// Those of [`Commander::request`].
    fn request(&mut self, request: autopilot::Request) -> Result<(), autopilot::Refusal>;

    /// Takes `mission` for the next flight, or says why not.
    ///
    /// # Errors
    ///
    /// Those of [`Commander::load`].
    fn load(&mut self, mission: Mission) -> Result<(), autopilot::Refusal>;
}

impl<E, L, A, V, F> Decides for Commander<E, L, A, V, F>
where
    E: Estimator,
    L: CourseLaw + Clone,
    A: AttitudeLaw + Clone,
    V: Manoeuvres + Clone,
    V::Command: FromPath,
    F: Fn(&StartState) -> Result<E, NavError>,
{
    fn request(&mut self, request: autopilot::Request) -> Result<(), autopilot::Refusal> {
        Self::request(self, request)
    }

    fn load(&mut self, mission: Mission) -> Result<(), autopilot::Refusal> {
        Self::load(self, mission)
    }
}

/// The vehicle's end of the line. It passes on what Linux asks for, and has the answer.
///
/// For the other end, a [`Reader`], [`write`](crate::write()) and [`upload`](crate::upload()) are enough.
#[derive(Debug, Clone, Default)]
pub struct VehicleEnd {
    reader: Reader,
    upload: Upload,
    last_heard: Option<Micros>,
}

impl VehicleEnd {
    /// One that hasn't heard anything yet.
    pub const fn new() -> Self {
        Self {
            reader: Reader::new(),
            upload: Upload::new(),
            last_heard: None,
        }
    }

    /// Takes the next byte that came over the line, at the time `now`. If a request or a mission ends with it, this
    /// returns the answer. [Write](crate::write()) that to the line.
    ///
    /// # Errors
    ///
    /// Returns a [`FrameError`] if a frame can't be read. It changes nothing: count it or show it, and go on.
    pub fn receive(
        &mut self,
        byte: u8,
        now: Micros,
        commander: &mut impl Decides,
    ) -> Result<Option<FromVehicle>, FrameError> {
        // What the vehicle itself has sent may come back, and isn't for it.
        let Some(Message::ToVehicle(message)) = self.reader.push(byte).transpose()? else {
            return Ok(None);
        };
        self.last_heard = Some(now);
        Ok(match message {
            ToVehicle::Heartbeat => None,
            ToVehicle::Request(request) => Some(ask(commander, request)),
            ToVehicle::MissionItem(item) => self.add(&item, commander),
        })
    }

    /// When the last message from Linux came, of whatever kind.
    pub const fn last_heard(&self) -> Option<Micros> {
        self.last_heard
    }

    /// Adds an item to its mission, and loads that if no item is missing any more.
    fn add(&mut self, item: &NumberedItem, commander: &mut impl Decides) -> Option<FromVehicle> {
        let received = self.upload.add(item)?;
        Some(FromVehicle::MissionAnswer(MissionAnswer {
            mission: item.mission,
            result: received.and_then(|mission| Ok(commander.load(mission)?)),
        }))
    }
}

fn ask(commander: &mut impl Decides, request: Request) -> FromVehicle {
    let result = commander.request(request.into());
    FromVehicle::RequestAnswer(RequestAnswer {
        request,
        result: result.map_err(Into::into),
    })
}
