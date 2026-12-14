// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! `regress`: end-to-end regression checks for spindll.
//!
//! It drives a built `spindll` binary the way a user does: it pulls small
//! models, runs them, starts the server and calls its APIs, each in a
//! throwaway home so the real store is never touched. README.md says how to
//! run it on each machine.

mod checks;
mod http;
mod png;
mod proc;
mod profile;
mod report;
mod sandbox;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use serde_json::json;

use crate::checks::{Settings, Suite};
use crate::report::{Check, Outcome};
use crate::sandbox::RealState;

#[derive(Parser)]
#[command(about = "End-to-end regression checks for spindll", version)]
struct Args {
    /// The machine setup under test.
    #[arg(long, value_enum)]
    profile: profile::Profile,

    /// The spindll binary to test [default: target/release/spindll in this workspace]
    #[arg(long)]
    bin: Option<PathBuf>,

    /// Where GGUF models should run, when not where the profile says.
    #[arg(long, value_enum)]
    device: Option<profile::Device>,

    /// Text the GPU's name must contain, such as "RTX 3080".
    #[arg(long)]
    gpu: Option<String>,

    /// The lowest acceptable speed for the small text model, in tokens/s
    /// [default: 40 on Metal, 150 on Vulkan and CUDA, 5 on the CPU]
    #[arg(long)]
    min_tok_s: Option<f64>,

    /// Run only these groups: store, run, vision, server, mlx, cleanup, and
    /// gpu, which downloads 8 GB of models and runs only when named.
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,

    /// Where to write the report and logs [default: target/regress/<time>-<profile>]
    #[arg(long)]
    out: Option<PathBuf>,

    /// The HuggingFace cache whose downloads pulls reuse [default: $HF_HOME, or ~/.cache/huggingface]
    #[arg(long)]
    hf_home: Option<PathBuf>,

    /// Keep the throwaway homes, to look inside them afterwards.
    #[arg(long)]
    keep: bool,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("regress: {e:#}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode> {
    let args = Args::parse();
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).parent().context("regress/ sits in the workspace")?;
    let target = std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| workspace.join("target"), PathBuf::from);
    let bin = args
        .bin
        .unwrap_or_else(|| target.join("release").join(format!("spindll{}", std::env::consts::EXE_SUFFIX)));
    ensure!(
        bin.is_file(),
        "no spindll binary at {}: build one (cargo build --release --features cli,http,vision, plus mlx on a Mac) or pass --bin",
        bin.display()
    );
    let bin = fs::canonicalize(&bin)?;

    let groups: Vec<String> = if args.only.is_empty() {
        checks::DEFAULT_GROUPS.iter().map(|g| g.to_string()).collect()
    } else {
        for g in &args.only {
            if !checks::GROUPS.contains(&g.as_str()) {
                bail!("no group {g:?}: pick from {}", checks::GROUPS.join(", "));
            }
        }
        args.only.clone()
    };

    let real_home = real_home()?;
    let hf_home = args
        .hf_home
        .or_else(|| std::env::var_os("HF_HOME").filter(|v| !v.is_empty()).map(PathBuf::from))
        .unwrap_or_else(|| real_home.join(".cache").join("huggingface"));
    let (stamp, started) = utc_now();
    let out = args.out.unwrap_or_else(|| target.join("regress").join(format!("{stamp}-{}", args.profile.name())));
    fs::create_dir_all(&out)?;
    let out = fs::canonicalize(&out)?;

    let version = version_of(&bin);
    let device = args.device.unwrap_or_else(|| args.profile.device());
    let min_tok_s = args.min_tok_s.unwrap_or_else(|| device.default_min_tok_s());
    println!(
        "{version} ({}), profile {}, GGUF models on {}\nlogs and report: {}\n",
        bin.display(),
        args.profile.name(),
        device.name(),
        out.display()
    );

    let before = RealState::capture(&real_home);
    let spindll = proc::Spindll::new(bin.clone(), out.join("logs"))?;
    let settings = Settings {
        profile: args.profile,
        device,
        gpu: args.gpu,
        min_tok_s,
        hf_home,
        out: out.clone(),
        keep: args.keep,
    };
    let mut suite = Suite::new(settings, spindll)?;
    let names: Vec<&str> = groups.iter().map(String::as_str).collect();
    suite.run_groups(&names);
    suite.finish()?;

    let after = RealState::capture(&real_home);
    let changed = before.changed(&after);
    suite.checks.push(Check {
        id: "safety.real-store".into(),
        title: "the real store and lockfile are untouched".into(),
        outcome: if changed.is_empty() { Outcome::Pass } else { Outcome::Fail },
        detail: if changed.is_empty() {
            format!("unchanged: {}", after.describe())
        } else {
            format!("changed during the run: {}", changed.join(", "))
        },
        seconds: 0.0,
        logs: vec![],
        metrics: json!({}),
    });

    let run = report::Run {
        profile: args.profile.name().into(),
        device: device.name().into(),
        binary: bin.display().to_string(),
        version,
        host: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        started,
        out: out.clone(),
    };
    report::write(&run, &suite.checks)?;
    report::print_table(&run, &suite.checks);
    let (_, failed, _) = report::counts(&suite.checks);
    Ok(if failed == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

/// The user's real home, which the sandboxes stand in for.
fn real_home() -> Result<PathBuf> {
    ["HOME", "USERPROFILE"]
        .iter()
        .filter_map(std::env::var_os)
        .find(|v| !v.is_empty())
        .map(PathBuf::from)
        .context("neither HOME nor USERPROFILE is set")
}

fn version_of(bin: &Path) -> String {
    Command::new(bin)
        .arg("--version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "spindll (version unknown)".into())
}

/// The time now in UTC, as `20261129-143012` for file names and
/// `2026-11-29T14:30:12Z` for the report.
fn utc_now() -> (String, String) {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (y, mo, d) = civil_from_days((secs / 86_400) as i64);
    let (h, mi, s) = (secs % 86_400 / 3_600, secs % 3_600 / 60, secs % 60);
    (
        format!("{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}"),
        format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z"),
    )
}

/// Days since 1970-01-01 to a calendar date (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::civil_from_days;

    #[test]
    fn converts_days_to_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        assert_eq!(civil_from_days(20_786), (2026, 11, 29));
    }
}
