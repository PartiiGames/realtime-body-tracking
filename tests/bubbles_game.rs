//! The bubbles example's game rules (examples/bubbles/game.rs) driven by synthetic players: no window, no camera,
//! no model. The same code the example runs each frame.
#[allow(dead_code)]
#[path = "../examples/bubbles/game.rs"]
mod game;

use game::{hand, hands, touches, Bubble, Game, HAND_R, MAX_PLAYERS};
use realtime_body_tracking::native::Person;

const L_ELBOW: usize = 7;
const R_ELBOW: usize = 8;
const L_WRIST: usize = 9;
const R_WRIST: usize = 10;

/// A standing person centred at x = cx (0..1 of the frame), all joints sure, both wrists raised above the elbows.
fn person(id: u32, cx: f32) -> Person {
    let mut joints = [[cx, 0.5, 0.9]; 17];
    joints[L_ELBOW] = [cx - 0.1, 0.45, 0.9];
    joints[R_ELBOW] = [cx + 0.1, 0.45, 0.9];
    joints[L_WRIST] = [cx - 0.1, 0.3, 0.9];
    joints[R_WRIST] = [cx + 0.1, 0.3, 0.9];
    Person { id, score: 0.9, joints }
}

/// Put one hand (left = 0, right = 1) at (x, y) in frame coords, forearm pointing up.
fn put_hand(p: &mut Person, side: usize, x: f32, y: f32) {
    p.joints[[L_WRIST, R_WRIST][side]] = [x, y, 0.9];
    p.joints[[L_ELBOW, R_ELBOW][side]] = [x, y + 0.15, 0.9];
}

#[test]
fn hand_is_wrist_plus_three_tenths_of_the_forearm() {
    let (x, y) = hand([0.5, 0.5, 0.9], [0.5, 0.7, 0.9], 1.0).unwrap();
    assert!((x - 0.5).abs() < 1e-6 && (y - 0.44).abs() < 1e-6, "{x} {y}");
    // world x is frame x times the aspect
    let (x, y) = hand([0.5, 0.5, 0.9], [0.4, 0.5, 0.9], 16.0 / 9.0).unwrap();
    assert!((x - 0.53 * 16.0 / 9.0).abs() < 1e-5 && (y - 0.5).abs() < 1e-6, "{x} {y}");
    // an unsure wrist or elbow gives no hand
    assert!(hand([0.5, 0.5, 0.1], [0.5, 0.7, 0.9], 1.0).is_none());
    assert!(hand([0.5, 0.5, 0.9], [0.5, 0.7, 0.2], 1.0).is_none());
    assert_eq!(hands(&person(1, 0.5), 1.0).iter().flatten().count(), 2);
}

#[test]
fn touch_is_bubble_radius_plus_hand_radius() {
    let b = Bubble { x: 1.0, y: 0.5, r: 0.05, speed: 0.2 };
    assert!(touches(&b, 1.0, 0.5));
    assert!(touches(&b, 1.0 + 0.05 + HAND_R - 1e-4, 0.5));
    assert!(!touches(&b, 1.0 + 0.05 + HAND_R + 1e-3, 0.5));
}

#[test]
fn a_hand_on_a_bubble_pops_it_for_that_player() {
    let mut g = Game::new(1.0, 3);
    let mut p = person(42, 0.5);
    g.step(0.016, &[p.clone()]); // spawns the first bubble, joins player 42 in slot 0
    assert_eq!(g.bubbles.len(), 1);
    let b = g.bubbles[0].clone();
    // the hand point is 0.3 of the forearm above the wrist: aim the wrist so the hand lands on the bubble
    put_hand(&mut p, 1, b.x, b.y - b.speed * 0.016 + 0.045);
    let pops = g.step(0.016, &[p]);
    assert_eq!(pops.len(), 1, "{pops:?}");
    assert_eq!((pops[0].slot, g.players[0].id, g.players[0].score), (0, 42, 1));
    assert!(g.bubbles.is_empty());
}

#[test]
fn players_take_the_lowest_free_slot_up_to_four_and_leave_after_five_seconds() {
    let mut g = Game::new(16.0 / 9.0, 1);
    let ids = [10, 20, 30, 40, 50];
    let people: Vec<Person> = ids.iter().map(|&i| person(i, 0.5)).collect();
    g.step(0.03, &people);
    assert_eq!(g.players.len(), MAX_PLAYERS);
    assert_eq!(g.players.iter().map(|p| (p.id, p.slot)).collect::<Vec<_>>(), [(10, 0), (20, 1), (30, 2), (40, 3)]);
    // 20 walks away; after 5 s the newcomer 60 gets slot 1
    let stay: Vec<Person> = [10, 30, 40, 60].iter().map(|&i| person(i, 0.5)).collect();
    g.step(0.03, &stay);
    assert!(g.players.iter().all(|p| p.id != 60), "no free slot yet");
    for _ in 0..170 {
        g.step(0.03, &stay);
    }
    let mut got: Vec<(u32, usize)> = g.players.iter().map(|p| (p.id, p.slot)).collect();
    got.sort();
    assert_eq!(got, [(10, 0), (30, 2), (40, 3), (60, 1)]);
}

#[test]
fn bubbles_rise_and_leave_and_the_seed_fixes_the_sequence() {
    let (mut a, mut b) = (Game::new(1.5, 9), Game::new(1.5, 9));
    let mut most = 0;
    for _ in 0..(60 * 30) {
        a.step(1.0 / 30.0, &[]);
        b.step(1.0 / 30.0, &[]);
        assert_eq!(a.bubbles, b.bubbles);
        most = most.max(a.bubbles.len());
        for x in &a.bubbles {
            assert!(x.x >= x.r - 1e-6 && x.x <= 1.5 - x.r + 1e-6 && x.y <= 1.0 + x.r + 1e-6);
        }
    }
    assert!((3..=12).contains(&most), "{most} bubbles at once");
    assert!(a.players.is_empty());
}

/// The headless run: two synthetic dancers for 60 s at 30 fps. The one waving both hands around scores; the one
/// whose arms the tracker is unsure of (low confidence) never does. Progress every 10 s on stdout (--nocapture).
#[test]
fn headless_two_player_dance() {
    let mut g = Game::new(16.0 / 9.0, 2026);
    let (mut waver, mut unsure) = (person(1, 0.3), person(2, 0.7));
    for j in [L_WRIST, R_WRIST, L_ELBOW, R_ELBOW] {
        unsure.joints[j][2] = 0.1;
    }
    let mut pops = 0;
    for f in 0..(60 * 30) {
        let t = f as f32 / 30.0;
        let tau = std::f32::consts::TAU;
        put_hand(&mut waver, 0, 0.5 + 0.45 * (tau * t / 1.3).sin(), 0.55 + 0.3 * (tau * t / 3.7).sin());
        put_hand(&mut waver, 1, 0.5 + 0.45 * (tau * t / 1.7).cos(), 0.55 + 0.3 * (tau * t / 2.9).cos());
        pops += g.step(1.0 / 30.0, &[waver.clone(), unsure.clone()]).len();
        if f % 300 == 299 {
            println!("t {t:.0}s: pops {pops}, scores {:?}", g.players.iter().map(|p| (p.id, p.score)).collect::<Vec<_>>());
        }
    }
    let score = |id: u32| g.players.iter().find(|p| p.id == id).map(|p| p.score).unwrap();
    assert!(score(1) >= 10, "waver scored {}", score(1));
    assert_eq!(score(2), 0);
    assert_eq!(pops as u32, score(1));
}
