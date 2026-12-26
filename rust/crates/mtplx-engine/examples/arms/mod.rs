//! The arms the timing examples rotate: which fused lanes a forward runs, and how often it launches early.

use std::error::Error;

use mtplx_mlx::FusedExperts;
use mtplx_qwen4::fused::Forced;
use mtplx_qwen4::{Fused, LaunchAhead};

/// One arm: which fused lanes run, and how many layers between launches.
#[derive(Clone)]
pub struct Arm {
    pub name: String,
    pub experts: bool,
    lanes: Vec<Fused>,
    ahead: usize,
}

/// The lanes an arm turns on or off, by the names the examples give them.
const LANES: [(&str, Fused); 4] = [
    ("reads", Fused::Reads),
    ("steps", Fused::Steps),
    ("drafts", Fused::Drafts),
    ("head", Fused::DraftHead),
];

/// The guards that hold an arm's lanes on this thread.
pub type Held = (FusedExperts, [Forced; LANES.len()], LaunchAhead);

impl Arm {
    pub fn parse(name: &str) -> Result<Self, Box<dyn Error>> {
        let (lanes, ahead) = name.split_once('+').unwrap_or((name, "0"));
        let mut arm = Self {
            name: name.to_owned(),
            experts: false,
            lanes: Vec::new(),
            ahead: ahead.parse()?,
        };
        for lane in lanes.split(',') {
            match lane {
                "none" => {}
                "experts" => arm.experts = true,
                "all" => {
                    arm.experts = true;
                    arm.lanes.extend(LANES.map(|(_, lane)| lane));
                }
                _ => {
                    let known = LANES.iter().find(|(known, _)| *known == lane);
                    let (_, lane) = known.ok_or_else(|| format!("{name}: no lane {lane}"))?;
                    arm.lanes.push(*lane);
                }
            }
        }
        Ok(arm)
    }

    pub fn enter(&self) -> Held {
        (
            FusedExperts::force(self.experts),
            LANES.map(|(_, lane)| lane.force(self.lanes.contains(&lane))),
            LaunchAhead::force(self.ahead),
        )
    }
}

pub fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let half = sorted.len() / 2;
    match (sorted.get(half.wrapping_sub(1)), sorted.get(half)) {
        (Some(low), Some(high)) if sorted.len().is_multiple_of(2) => f64::midpoint(*low, *high),
        (_, Some(middle)) => *middle,
        _ => f64::NAN,
    }
}

/// The arm of block `index`: each round runs `arms` arms in order, then in reverse.
pub const fn arm_of(index: usize, arms: usize) -> usize {
    let place = index % (2 * arms);
    if place < arms {
        place
    } else {
        2 * arms - 1 - place
    }
}

/// Print each arm of `times` (milliseconds by arm, round and run) against the first arm, paired by round.
pub fn report(names: &[String], times: &[Vec<Vec<f64>>]) {
    let per_round: Vec<Vec<f64>> = times
        .iter()
        .map(|arm| arm.iter().map(|pair| median(pair)).collect())
        .collect();
    for (name, (each, all)) in names.iter().zip(per_round.iter().zip(times)) {
        let gains: Vec<f64> = per_round[0].iter().zip(each).map(|(a, b)| a - b).collect();
        println!(
            "{name:<26} min {:7.3}   median {:7.3} ms   gain {:7.3} ms   faster in {:>3} of {}",
            all.iter().flatten().copied().fold(f64::INFINITY, f64::min),
            median(each),
            median(&gains),
            gains.iter().filter(|gain| **gain > 0.0).count(),
            gains.len(),
        );
    }
}
