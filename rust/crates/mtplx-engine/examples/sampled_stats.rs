//! Sampled block and MTP lane phase times at a chosen context length.
//!
//! ```text
//! MTPLX_PARITY_PACK=PACK cargo run --release -p mtplx-engine --example sampled_stats -- 8249 1.0 6 block
//! MTPLX_PARITY_PACK=PACK cargo run --release -p mtplx-engine --example sampled_stats -- 8249 1.0 6 mtp 2
//! ```
//!
//! Arguments: prompt tokens (default 8249), draft temperature (1.0), runs (3),
//! mode (`block` or `mtp`), the block width (4) or MTP depth (2). The prompt
//! is the synthetic id range `1000..`, so acceptance varies with the
//! sampler's seed; the per-round draft, verify and chain times are the phase
//! costs this tool reports. The sampling law is production's (`1.0`, `0.95`,
//! `20`).

use std::collections::BTreeSet;

use mtplx_engine::{Engine, LaneMode, Sampler, SamplingParams};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pack = std::env::var("MTPLX_PARITY_PACK")?;
    let args: Vec<String> = std::env::args().collect();
    let len: usize = args.get(1).map_or(Ok(8249), |s| s.parse())?;
    let temperature: f64 = args.get(2).map_or(Ok(1.0), |s| s.parse())?;
    let runs: usize = args.get(3).map_or(Ok(3), |s| s.parse())?;
    let mode = args.get(4).map_or("block", String::as_str);
    let width: Option<usize> = if mode == "block" {
        Some(args.get(5).map_or(Ok(4), |s| s.parse())?)
    } else {
        None
    };
    let depth: Option<usize> = if mode == "mtp" {
        Some(args.get(5).map_or(Ok(2), |s| s.parse())?)
    } else {
        None
    };
    let mut engine = Engine::load(std::path::Path::new(&pack))?;
    if depth.is_some() {
        engine.enable_mtp()?;
    } else {
        engine.enable_block_drafter()?;
    }
    let kind = depth.map_or_else(
        || format!("block{}", width.unwrap_or(4)),
        |depth| format!("mtp{depth}"),
    );
    let prompt: Vec<i64> = (1000..1000 + i64::try_from(len)?).collect();
    for run in 0..runs {
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            seed: Some(1234 + u64::try_from(run)?),
        };
        let mode = if let Some(depth) = depth {
            LaneMode::MtpSampled {
                depth,
                sampler: Sampler::new(params),
                draft_temperature: temperature,
            }
        } else {
            LaneMode::Block {
                width: width.unwrap_or(4),
                sampler: Some(Sampler::new(params)),
                draft_temperature: temperature,
            }
        };
        let mut lane = engine.start_lane(&prompt, 128, BTreeSet::<i64>::new(), false, mode)?;
        engine.run_lane(&mut lane, &mut |_| true, &mut |_, _| {})?;
        let generation = lane.into_generation();
        let steps = generation.tokens.len().saturating_sub(1);
        println!(
            "run {run} {kind} temp {temperature}: tokens {} decode {:.3}s ({:.3} ms/token)",
            generation.tokens.len(),
            generation.decode_seconds,
            generation.decode_seconds * 1000.0 / f64::from(u32::try_from(steps)?),
        );
        if let Some(stats) = generation.speculation {
            let calls = f64::from(u32::try_from(stats.verify_calls)?);
            println!(
                "  drafted {} accepted {} rounds {} | draft {:.2} ms verify {:.2} ms row-read {:.2} ms commit {:.2} ms chain {:.2} ms per round",
                stats.drafted_tokens,
                stats.accepted_drafts,
                stats.verify_calls,
                stats.draft_seconds * 1000.0 / calls,
                stats.verify_seconds * 1000.0 / calls,
                stats.row_read_seconds * 1000.0 / calls,
                stats.commit_seconds * 1000.0 / calls,
                stats.chain_seconds * 1000.0 / calls,
            );
        }
    }
    if let Some(report) = engine.model().replay_report() {
        println!(
            "replays: {} kinds proven, {} recorded once, {} refused, {} runs",
            report.proven,
            report.recorded,
            report.refused.len(),
            report.runs
        );
        for why in &report.refused {
            println!("  {why}");
        }
    }
    Ok(())
}
