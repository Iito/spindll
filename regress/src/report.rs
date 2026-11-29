// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! Results: a table on screen, `report.json` for tools, `summary.md` for people.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Pass,
    Fail,
    Skip,
}

impl Outcome {
    pub fn label(self) -> &'static str {
        match self {
            Outcome::Pass => "PASS",
            Outcome::Fail => "FAIL",
            Outcome::Skip => "SKIP",
        }
    }
}

pub struct Check {
    pub id: String,
    pub title: String,
    pub outcome: Outcome,
    /// One line: what was seen, or why it failed or was skipped.
    pub detail: String,
    pub seconds: f64,
    pub logs: Vec<PathBuf>,
    /// Numbers worth comparing between runs, such as tokens/s.
    pub metrics: Value,
}

/// About the run as a whole.
pub struct Run {
    pub profile: String,
    pub device: String,
    pub binary: String,
    pub version: String,
    pub host: String,
    pub started: String,
    pub out: PathBuf,
}

pub fn counts(checks: &[Check]) -> (usize, usize, usize) {
    let n = |o| checks.iter().filter(|c| c.outcome == o).count();
    (n(Outcome::Pass), n(Outcome::Fail), n(Outcome::Skip))
}

pub fn print_table(run: &Run, checks: &[Check]) {
    let id_width = checks.iter().map(|c| c.id.len()).max().unwrap_or(0);
    println!();
    for c in checks {
        println!("{}  {:id_width$}  {:>6.1}s  {}", c.outcome.label(), c.id, c.seconds, c.detail);
    }
    let (pass, fail, skip) = counts(checks);
    println!();
    println!("{pass} passed, {fail} failed, {skip} skipped: {} on {}", run.version, run.profile);
    println!("report: {}", run.out.join("summary.md").display());
}

pub fn write(run: &Run, checks: &[Check]) -> Result<()> {
    let (pass, fail, skip) = counts(checks);
    let report = json!({
        "profile": run.profile,
        "device": run.device,
        "binary": run.binary,
        "version": run.version,
        "host": run.host,
        "started": run.started,
        "passed": pass,
        "failed": fail,
        "skipped": skip,
        "checks": checks.iter().map(|c| json!({
            "id": c.id,
            "title": c.title,
            "outcome": c.outcome.label(),
            "detail": c.detail,
            "seconds": (c.seconds * 10.0).round() / 10.0,
            "logs": c.logs.iter().map(|p| relative(&run.out, p)).collect::<Vec<_>>(),
            "metrics": c.metrics,
        })).collect::<Vec<_>>(),
    });
    fs::write(run.out.join("report.json"), serde_json::to_string_pretty(&report)? + "\n")?;

    let mut md = format!(
        "# spindll regression run\n\n{} ({}), profile `{}`, models on {}, {}. Started {}.\n\n**{pass} passed, {fail} failed, {skip} skipped.**\n\n| | Check | Detail |\n|---|---|---|\n",
        run.version, run.binary, run.profile, run.device, run.host, run.started
    );
    for c in checks {
        md.push_str(&format!(
            "| {} | `{}` {} | {} |\n",
            c.outcome.label(),
            c.id,
            c.title,
            c.detail.replace('|', "\\|")
        ));
    }
    md.push_str("\nFull logs are in `logs/`, numbered in the order the commands ran; `logs/commands.txt` has each command line.\n");
    fs::write(run.out.join("summary.md"), md)?;
    Ok(())
}

fn relative(base: &Path, path: &Path) -> String {
    path.strip_prefix(base).unwrap_or(path).display().to_string()
}
