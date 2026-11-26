//! The bubbles game rules, with no window and no camera (so they are unit-tested with synthetic players).
//! World units: the camera frame is `aspect` wide and 1 tall, (0, 0) top left, y down. A joint [x, y, conf] (0..1 of
//! the frame) is at (x * aspect, y).
use realtime_body_tracking::native::Person;

pub const MAX_PLAYERS: usize = 4;
/// Joints below this confidence are ignored.
pub const MIN_CONF: f32 = 0.3;
/// The hand's reach, as a circle around the hand point.
pub const HAND_R: f32 = 0.04;
const SPAWN_EVERY: f32 = 0.7;
const MAX_BUBBLES: usize = 12;
/// A player who has not been seen for this long leaves (their slot and colour are free again).
const FORGET_AFTER: f32 = 5.0;
const ELBOW: [usize; 2] = [7, 8];
const WRIST: [usize; 2] = [9, 10];

#[derive(Clone, Debug, PartialEq)]
pub struct Bubble {
    pub x: f32,
    pub y: f32,
    pub r: f32,
    /// Rise speed, world units per second.
    pub speed: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Player {
    /// The tracking id from `Person::id`.
    pub id: u32,
    /// 0..MAX_PLAYERS: the player's colour.
    pub slot: usize,
    pub score: u32,
    unseen: f32,
}

/// A bubble popped this step: where, and by which player slot.
#[derive(Clone, Debug, PartialEq)]
pub struct Pop {
    pub x: f32,
    pub y: f32,
    pub slot: usize,
}

/// The hand point: the wrist pushed 30% further along the forearm (wrist + 0.3 * (wrist - elbow)), since the
/// wrist joint sits short of the palm. None when either joint is unsure.
pub fn hand(wrist: [f32; 3], elbow: [f32; 3], aspect: f32) -> Option<(f32, f32)> {
    if wrist[2] < MIN_CONF || elbow[2] < MIN_CONF {
        return None;
    }
    let (wx, wy, ex, ey) = (wrist[0] * aspect, wrist[1], elbow[0] * aspect, elbow[1]);
    Some((wx + 0.3 * (wx - ex), wy + 0.3 * (wy - ey)))
}

/// Both hands of a person (left, right), each None when unsure.
pub fn hands(p: &Person, aspect: f32) -> [Option<(f32, f32)>; 2] {
    [0, 1].map(|s| hand(p.joints[WRIST[s]], p.joints[ELBOW[s]], aspect))
}

/// Whether a hand at (hx, hy) touches the bubble.
pub fn touches(b: &Bubble, hx: f32, hy: f32) -> bool {
    let (dx, dy, r) = (b.x - hx, b.y - hy, b.r + HAND_R);
    dx * dx + dy * dy <= r * r
}

pub struct Game {
    pub aspect: f32,
    pub bubbles: Vec<Bubble>,
    pub players: Vec<Player>,
    rng: u64,
    spawn_in: f32,
}

impl Game {
    /// A new game for a camera frame of `aspect` = width / height; `seed` picks the bubble sequence.
    pub fn new(aspect: f32, seed: u64) -> Game {
        Game { aspect, bubbles: Vec::new(), players: Vec::new(), rng: seed | 1, spawn_in: 0.0 }
    }

    fn rand(&mut self, lo: f32, hi: f32) -> f32 {
        // xorshift64: tiny and the same on every platform
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        lo + (hi - lo) * ((self.rng >> 40) as f32 / (1u64 << 24) as f32)
    }

    /// The player for tracking id `id`, joining them in the lowest free slot (None when all slots are taken).
    fn player(&mut self, id: u32) -> Option<usize> {
        if let Some(i) = self.players.iter().position(|p| p.id == id) {
            return Some(i);
        }
        let slot = (0..MAX_PLAYERS).find(|s| self.players.iter().all(|p| p.slot != *s))?;
        self.players.push(Player { id, slot, score: 0, unseen: 0.0 });
        Some(self.players.len() - 1)
    }

    /// Advance `dt` seconds with this frame's people: bubbles spawn and rise, hands pop them (a point each).
    pub fn step(&mut self, dt: f32, people: &[Person]) -> Vec<Pop> {
        for p in &mut self.players {
            p.unseen += dt;
        }
        self.spawn_in -= dt;
        if self.spawn_in <= 0.0 && self.bubbles.len() < MAX_BUBBLES {
            self.spawn_in = SPAWN_EVERY;
            let r = self.rand(0.04, 0.08);
            let (x, speed) = (self.rand(r, self.aspect - r), self.rand(0.12, 0.25));
            self.bubbles.push(Bubble { x, y: 1.0 + r, r, speed });
        }
        for b in &mut self.bubbles {
            b.y -= b.speed * dt;
        }
        self.bubbles.retain(|b| b.y > -b.r);
        let mut pops = Vec::new();
        for person in people {
            let Some(i) = self.player(person.id) else { continue };
            self.players[i].unseen = 0.0;
            for (hx, hy) in hands(person, self.aspect).into_iter().flatten() {
                while let Some(k) = self.bubbles.iter().position(|b| touches(b, hx, hy)) {
                    let b = self.bubbles.swap_remove(k);
                    self.players[i].score += 1;
                    pops.push(Pop { x: b.x, y: b.y, slot: self.players[i].slot });
                }
            }
        }
        self.players.retain(|p| p.unseen < FORGET_AFTER);
        pops
    }
}
