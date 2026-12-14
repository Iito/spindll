//! Paired before/after analysis for the merge gate in `bench/run.sh`.
//!
//! run.sh starts the base and head builds side by side and sends them single
//! requests in pairs, base and head back to back in a seeded random order, so
//! heat, other programs and the time of day reach both builds alike. This
//! reads those runs, one JSON object a line:
//!
//! ```text
//! {"pair":1,"side":"base","position":1,"tok_per_sec":152.3,"ttft_ms":40.1,"total_ms":1300.2,"completion_tokens":200}
//! ```
//!
//! and prints a markdown summary. For each metric it gives the median of the
//! per-pair change from base to head with a 95% bootstrap interval, and the
//! median change in the first and in the second half of the pairs: when the
//! halves disagree by more than a point on decode speed, the machine changed
//! while the gate ran, and the result is not one to trust.
//!
//! Exit code: 0 pass, 1 regression (decode tok/s dropped by more than
//! `--threshold` percent and the whole interval is below zero), 2 rerun
//! (the halves disagree), 3 unreadable runs.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use serde::Deserialize;

/// Halves of the pairs whose median decode changes differ by more than this
/// many points mean the machine drifted while the gate ran.
const DRIFT_POINTS: f64 = 1.0;

/// Fewer pairs than this can't be split into halves worth comparing.
const MIN_PAIRS: usize = 6;

#[derive(Parser)]
#[command(about = "Paired before/after analysis for bench/run.sh")]
struct Args {
    /// The runs, one JSON object a line, as bench/run.sh writes them.
    runs: PathBuf,
    /// Decode tok/s drop, in percent, that fails the gate.
    #[arg(long, default_value_t = 5.0)]
    threshold: f64,
    /// Seed for the bootstrap resampling.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Bootstrap resamples.
    #[arg(long, default_value_t = 10_000)]
    resamples: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct Run {
    pair: u32,
    side: String,
    /// 1 when this side ran first in its pair, 2 when second.
    position: u32,
    tok_per_sec: f64,
    ttft_ms: f64,
    total_ms: f64,
    completion_tokens: u32,
}

#[derive(Debug)]
struct Pair {
    id: u32,
    base: Run,
    head: Run,
}

/// Groups the runs into pairs, in pair order, refusing anything that would
/// make a pair's comparison meaningless.
fn parse(text: &str) -> Result<Vec<Pair>, String> {
    let mut sides: BTreeMap<u32, (Option<Run>, Option<Run>)> = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let run: Run = serde_json::from_str(line).map_err(|e| format!("line {}: {e}", i + 1))?;
        let measured = run.tok_per_sec > 0.0 && run.ttft_ms > 0.0 && run.total_ms > 0.0;
        if !measured {
            return Err(format!("line {}: pair {} {} has a zero or negative time or speed", i + 1, run.pair, run.side));
        }
        let slot = sides.entry(run.pair).or_default();
        let target = match run.side.as_str() {
            "base" => &mut slot.0,
            "head" => &mut slot.1,
            other => return Err(format!("line {}: side {other:?} is neither base nor head", i + 1)),
        };
        if target.is_some() {
            return Err(format!("line {}: pair {} has two {} runs", i + 1, run.pair, run.side));
        }
        *target = Some(run);
    }
    let mut pairs = Vec::with_capacity(sides.len());
    for (id, slot) in sides {
        match slot {
            (Some(base), Some(head)) => pairs.push(Pair { id, base, head }),
            _ => return Err(format!("pair {id} is missing a side")),
        }
    }
    if pairs.len() < MIN_PAIRS {
        return Err(format!("{} complete pairs; at least {MIN_PAIRS} are needed", pairs.len()));
    }
    Ok(pairs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Metric {
    Decode,
    Ttft,
    Total,
}

impl Metric {
    fn label(self) -> &'static str {
        match self {
            Metric::Decode => "Decode tok/s",
            Metric::Ttft => "TTFT ms",
            Metric::Total => "Total ms",
        }
    }

    fn value(self, run: &Run) -> f64 {
        match self {
            Metric::Decode => run.tok_per_sec,
            Metric::Ttft => run.ttft_ms,
            Metric::Total => run.total_ms,
        }
    }

    /// Whether a positive change means head did better.
    fn higher_is_better(self) -> bool {
        self == Metric::Decode
    }
}

#[derive(Debug)]
struct Summary {
    base_median: f64,
    head_median: f64,
    /// Median over the pairs of head's change against base, in percent.
    change: f64,
    /// 95% bootstrap interval of `change`.
    low: f64,
    high: f64,
    head_better: usize,
    base_better: usize,
    first_half: f64,
    second_half: f64,
}

impl Summary {
    fn drift(&self) -> f64 {
        (self.first_half - self.second_half).abs()
    }
}

fn summarize(pairs: &[Pair], metric: Metric, resamples: usize, seed: u64) -> Summary {
    let base: Vec<f64> = pairs.iter().map(|p| metric.value(&p.base)).collect();
    let head: Vec<f64> = pairs.iter().map(|p| metric.value(&p.head)).collect();
    let changes: Vec<f64> = base.iter().zip(&head).map(|(b, h)| (h - b) / b * 100.0).collect();
    let (low, high) = bootstrap_median(&changes, resamples, seed);
    let better = |c: f64| if metric.higher_is_better() { c > 0.0 } else { c < 0.0 };
    let half = changes.len() / 2;
    Summary {
        base_median: median(&base),
        head_median: median(&head),
        change: median(&changes),
        low,
        high,
        head_better: changes.iter().filter(|&&c| better(c)).count(),
        base_better: changes.iter().filter(|&&c| c != 0.0 && !better(c)).count(),
        first_half: median(&changes[..half]),
        second_half: median(&changes[half..]),
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        f64::NAN
    } else if n.is_multiple_of(2) {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    }
}

/// 95% percentile bootstrap interval of the median, the same for a seed.
fn bootstrap_median(values: &[f64], resamples: usize, seed: u64) -> (f64, f64) {
    let mut rng = SplitMix64(seed);
    let n = values.len() as u64;
    let mut sample = vec![0.0; values.len()];
    let mut medians: Vec<f64> = (0..resamples.max(1))
        .map(|_| {
            for slot in sample.iter_mut() {
                *slot = values[(rng.next_u64() % n) as usize];
            }
            median(&sample)
        })
        .collect();
    medians.sort_by(f64::total_cmp);
    let at = |q: f64| medians[((q * medians.len() as f64) as usize).min(medians.len() - 1)];
    (at(0.025), at(0.975))
}

/// Small seeded generator, so the interval comes out the same on every
/// machine without a dependency.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    Pass,
    Regression,
    Rerun,
}

/// The gate looks at decode speed only, as it did before pairing.
fn verdict(decode: &Summary, threshold: f64) -> Verdict {
    if decode.drift() > DRIFT_POINTS {
        Verdict::Rerun
    } else if decode.change < -threshold && decode.high < 0.0 {
        Verdict::Regression
    } else {
        Verdict::Pass
    }
}

fn pct(v: f64) -> String {
    format!("{v:+.1}%")
}

fn report(pairs: &[Pair], args: &Args) -> (String, Verdict) {
    let n = pairs.len();
    let half = n / 2;
    let base_first = pairs.iter().filter(|p| p.base.position == 1).count();
    let mean_tokens = |side: fn(&Pair) -> &Run| {
        pairs.iter().map(|p| f64::from(side(p).completion_tokens)).sum::<f64>() / n as f64
    };
    let summaries: Vec<(Metric, Summary)> = [Metric::Decode, Metric::Ttft, Metric::Total]
        .into_iter()
        .map(|m| (m, summarize(pairs, m, args.resamples, args.seed)))
        .collect();
    let decode = &summaries[0].1;
    let outcome = verdict(decode, args.threshold);

    let mut out = String::new();
    let _ = writeln!(out, "## Paired before / after\n");
    let _ = writeln!(
        out,
        "{n} pairs after the warm-ups, base and head back to back in a seeded random order; \
         base went first in {base_first} of them. Replies averaged {:.1} tokens on base and {:.1} on head.\n",
        mean_tokens(|p| &p.base),
        mean_tokens(|p| &p.head),
    );
    let _ = writeln!(
        out,
        "Change is head against base: the median over the pairs, with its 95% bootstrap interval \
         ({} resamples, seed {}). Halves are the median change in pairs {}-{} and {}-{}.\n",
        args.resamples,
        args.seed,
        pairs[0].id,
        pairs[half - 1].id,
        pairs[half].id,
        pairs[n - 1].id,
    );
    let _ = writeln!(out, "| Metric | Base | Head | Change | 95% interval | Head better / worse | Halves |");
    let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|");
    for (metric, s) in &summaries {
        let _ = writeln!(
            out,
            "| {} | {:.1} | {:.1} | {} | {} to {} | {} / {} | {} / {} |",
            metric.label(),
            s.base_median,
            s.head_median,
            pct(s.change),
            pct(s.low),
            pct(s.high),
            s.head_better,
            s.base_better,
            pct(s.first_half),
            pct(s.second_half),
        );
    }
    let _ = writeln!(out);
    let line = match outcome {
        Verdict::Pass => format!(
            "**PASS.** Decode changed by {} (95% interval {} to {}). The gate fails only on a drop past {}% whose whole interval is below zero.",
            pct(decode.change),
            pct(decode.low),
            pct(decode.high),
            args.threshold,
        ),
        Verdict::Regression => format!(
            "**REGRESSION.** Decode dropped by {:.1}% (95% interval {} to {}), past the {}% threshold, and the whole interval is below zero.",
            -decode.change,
            pct(decode.low),
            pct(decode.high),
            args.threshold,
        ),
        Verdict::Rerun => format!(
            "**RERUN.** The halves disagree by {:.1} points on decode speed ({} against {}), so the machine changed while the gate ran. Run it again.",
            decode.drift(),
            pct(decode.first_half),
            pct(decode.second_half),
        ),
    };
    let _ = writeln!(out, "{line}");
    (out, outcome)
}

fn main() -> ExitCode {
    let args = Args::parse();
    let pairs = match std::fs::read_to_string(&args.runs)
        .map_err(|e| e.to_string())
        .and_then(|text| parse(&text))
    {
        Ok(pairs) => pairs,
        Err(e) => {
            eprintln!("error: {}: {e}", args.runs.display());
            return ExitCode::from(3);
        }
    };
    let (text, outcome) = report(&pairs, &args);
    print!("{text}");
    match outcome {
        Verdict::Pass => ExitCode::SUCCESS,
        Verdict::Regression => ExitCode::from(1),
        Verdict::Rerun => ExitCode::from(2),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(pair: u32, side: &str, position: u32, tok: f64, ttft: f64) -> String {
        format!(
            r#"{{"pair":{pair},"side":"{side}","position":{position},"tok_per_sec":{tok},"ttft_ms":{ttft},"total_ms":1300.0,"completion_tokens":200}}"#
        )
    }

    /// Pairs whose head decodes `changes[i]` percent faster than a base at 100 tok/s.
    fn pairs_with(changes: &[f64]) -> Vec<Pair> {
        let text: Vec<String> = changes
            .iter()
            .enumerate()
            .flat_map(|(i, c)| {
                let id = i as u32 + 1;
                let base_first = !i.is_multiple_of(3);
                [
                    line(id, "base", if base_first { 1 } else { 2 }, 100.0, 40.0),
                    line(id, "head", if base_first { 2 } else { 1 }, 100.0 + c, 40.0),
                ]
            })
            .collect();
        parse(&text.join("\n")).unwrap()
    }

    fn args(threshold: f64) -> Args {
        Args { runs: PathBuf::new(), threshold, seed: 42, resamples: 2_000 }
    }

    fn decode_verdict(changes: &[f64], threshold: f64) -> Verdict {
        let pairs = pairs_with(changes);
        report(&pairs, &args(threshold)).1
    }

    #[test]
    fn median_of_odd_and_even_counts() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        assert!(median(&[]).is_nan());
    }

    #[test]
    fn the_interval_is_the_same_for_the_same_seed() {
        let values = [-3.0, 1.0, 0.5, -1.2, 2.2, 0.1, -0.4, 1.7, -2.5, 0.9];
        assert_eq!(bootstrap_median(&values, 1_000, 7), bootstrap_median(&values, 1_000, 7));
        let (low, high) = bootstrap_median(&values, 1_000, 7);
        let m = median(&values);
        assert!(low <= m && m <= high, "{low} <= {m} <= {high}");
    }

    #[test]
    fn a_steady_drop_past_the_threshold_fails() {
        let changes: Vec<f64> = (0..20).map(|i| -8.0 + if i % 2 == 0 { 0.4 } else { -0.4 }).collect();
        assert_eq!(decode_verdict(&changes, 5.0), Verdict::Regression);
    }

    #[test]
    fn a_drop_within_the_threshold_passes() {
        let changes: Vec<f64> = (0..20).map(|i| -2.0 + if i % 2 == 0 { 0.3 } else { -0.3 }).collect();
        assert_eq!(decode_verdict(&changes, 5.0), Verdict::Pass);
    }

    #[test]
    fn a_drop_whose_interval_reaches_zero_passes() {
        // The median pair lost 10%, but 9 pairs of 20 gained as much: the
        // interval reaches zero, so this is noise, not a regression.
        let changes: Vec<f64> = (0..20).map(|i| if i < 11 { -10.0 } else { 10.0 }).collect();
        let (low, high) = bootstrap_median(&changes, 2_000, 42);
        assert!(median(&changes) < -5.0 && low < 0.0 && high >= 0.0, "{low} to {high}");
        let s = Summary {
            base_median: 100.0,
            head_median: 90.0,
            change: median(&changes),
            low,
            high,
            head_better: 9,
            base_better: 11,
            first_half: -10.0,
            second_half: -10.0,
        };
        assert_eq!(verdict(&s, 5.0), Verdict::Pass);
    }

    #[test]
    fn halves_that_disagree_ask_for_a_rerun() {
        let changes: Vec<f64> = (0..20).map(|i| if i < 10 { 0.0 } else { -3.0 }).collect();
        assert_eq!(decode_verdict(&changes, 5.0), Verdict::Rerun);
    }

    #[test]
    fn the_same_build_twice_passes() {
        let changes: Vec<f64> = (0..20).map(|i| [0.4, -0.3, 0.1, -0.2, 0.0][i % 5]).collect();
        assert_eq!(decode_verdict(&changes, 5.0), Verdict::Pass);
    }

    #[test]
    fn a_lower_time_to_first_token_counts_for_head() {
        let text: Vec<String> = (1..=6)
            .flat_map(|id| [line(id, "base", 1, 100.0, 50.0), line(id, "head", 2, 100.0, 40.0)])
            .collect();
        let pairs = parse(&text.join("\n")).unwrap();
        let s = summarize(&pairs, Metric::Ttft, 500, 1);
        assert_eq!((s.head_better, s.base_better), (6, 0));
        assert!((s.change + 20.0).abs() < 1e-9);
    }

    #[test]
    fn a_pair_missing_a_side_is_refused() {
        let mut text: Vec<String> =
            (1..=6).flat_map(|id| [line(id, "base", 1, 100.0, 40.0), line(id, "head", 2, 100.0, 40.0)]).collect();
        text.push(line(7, "base", 1, 100.0, 40.0));
        assert_eq!(parse(&text.join("\n")).unwrap_err(), "pair 7 is missing a side");
    }

    #[test]
    fn two_runs_of_one_side_in_a_pair_are_refused() {
        let text = [line(1, "base", 1, 100.0, 40.0), line(1, "base", 2, 100.0, 40.0)].join("\n");
        assert!(parse(&text).unwrap_err().contains("pair 1 has two base runs"));
    }

    #[test]
    fn too_few_pairs_are_refused() {
        let text: Vec<String> =
            (1..=3).flat_map(|id| [line(id, "base", 1, 100.0, 40.0), line(id, "head", 2, 100.0, 40.0)]).collect();
        assert!(parse(&text.join("\n")).unwrap_err().contains("at least 6"));
    }
}
