// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! Running the spindll binary and reading what it printed.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::sandbox::Sandbox;

pub struct Spindll {
    pub bin: PathBuf,
    logs: PathBuf,
    count: std::cell::Cell<usize>,
}

/// One finished spindll command. Its full output stays in `out` and `err`.
pub struct Ran {
    pub command: String,
    /// `None` when it ran past its time limit and was killed.
    pub status: Option<ExitStatus>,
    pub stdout: String,
    pub stderr: String,
    pub out: PathBuf,
    pub err: PathBuf,
    pub elapsed: Duration,
}

impl Ran {
    pub fn ok(&self) -> bool {
        self.status.is_some_and(|s| s.success())
    }

    /// Both streams, for searching.
    pub fn text(&self) -> String {
        format!("{}\n{}", self.stdout, self.stderr)
    }

    pub fn logs(&self) -> Vec<PathBuf> {
        vec![self.out.clone(), self.err.clone()]
    }

    /// Why it failed, in one line: the command, its exit status, and its last
    /// error line (or its last line, when none says "error").
    pub fn failure(&self) -> String {
        let status = match self.status {
            None => format!("timed out after {:.0} s", self.elapsed.as_secs_f64()),
            Some(s) => format!("exit {}", s.code().map_or("by signal".into(), |c| c.to_string())),
        };
        let text = self.text();
        let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let said = lines
            .iter()
            .rfind(|l| l.to_lowercase().contains("error"))
            .or(lines.last())
            .map_or(String::new(), |l| l.chars().take(200).collect());
        // The subcommand and the model are enough to tell commands apart; the
        // full command lines are in logs/commands.txt.
        let short: Vec<&str> = self.command.split_whitespace().take(3).collect();
        format!("`{} ...`: {status}: {said}", short.join(" "))
    }
}

impl Spindll {
    pub fn new(bin: PathBuf, logs: PathBuf) -> Result<Spindll> {
        fs::create_dir_all(&logs)?;
        Ok(Spindll { bin, logs, count: std::cell::Cell::new(0) })
    }

    /// Log files named after the step, numbered in the order they ran, with
    /// the full command line noted in `commands.txt`.
    fn log_paths(&self, label: &str, args: &[&str]) -> Result<(PathBuf, PathBuf)> {
        use std::io::Write;
        let n = self.count.get() + 1;
        self.count.set(n);
        let stem = format!("{n:03}-{label}");
        let mut index = fs::OpenOptions::new().create(true).append(true).open(self.logs.join("commands.txt"))?;
        writeln!(index, "{stem}: spindll {}", args.join(" "))?;
        Ok((self.logs.join(format!("{stem}.out")), self.logs.join(format!("{stem}.err"))))
    }

    fn command(&self, sandbox: &Sandbox, args: &[&str], out: &Path, err: &Path) -> Result<Command> {
        let mut cmd = Command::new(&self.bin);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(File::create(out)?)
            .stderr(File::create(err)?);
        sandbox.apply(&mut cmd);
        Ok(cmd)
    }

    /// Run `spindll <args>` in `sandbox` and wait for it, at most `limit`.
    pub fn run(&self, sandbox: &Sandbox, label: &str, args: &[&str], limit: Duration) -> Result<Ran> {
        let (out, err) = self.log_paths(label, args)?;
        let command = format!("spindll {}", args.join(" "));
        let started = Instant::now();
        let mut child = self
            .command(sandbox, args, &out, &err)?
            .spawn()
            .with_context(|| format!("starting {}", self.bin.display()))?;
        let status = wait_at_most(&mut child, limit)?;
        Ok(Ran {
            command,
            status,
            stdout: read_lossy(&out),
            stderr: read_lossy(&err),
            out,
            err,
            elapsed: started.elapsed(),
        })
    }

    /// Start `spindll serve <model>` in `sandbox`, on the given ports, with
    /// `extra` flags after the ports.
    pub fn serve(&self, sandbox: &Sandbox, label: &str, model: &str, http: u16, grpc: u16, extra: &[&str]) -> Result<Server> {
        let (http_port, grpc_port) = (http.to_string(), grpc.to_string());
        let mut args = vec!["serve", model, "--port", &grpc_port, "--http-port", &http_port];
        args.extend_from_slice(extra);
        let (out, err) = self.log_paths(label, &args)?;
        let child = self
            .command(sandbox, &args, &out, &err)?
            .spawn()
            .with_context(|| format!("starting {}", self.bin.display()))?;
        Ok(Server { child: Some(child), http, out, err, started: Instant::now() })
    }
}

/// Wait for `child`, killing it after `limit`. `None` means it was killed.
fn wait_at_most(child: &mut Child, limit: Duration) -> Result<Option<ExitStatus>> {
    let started = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        if started.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn read_lossy(path: &Path) -> String {
    strip_ansi(&String::from_utf8_lossy(&fs::read(path).unwrap_or_default()))
}

/// A running `spindll serve`. Dropping it kills the process.
pub struct Server {
    child: Option<Child>,
    pub http: u16,
    pub out: PathBuf,
    pub err: PathBuf,
    started: Instant,
}

impl Server {
    pub fn base(&self) -> String {
        format!("http://127.0.0.1:{}", self.http)
    }

    pub fn logs(&self) -> Vec<PathBuf> {
        vec![self.out.clone(), self.err.clone()]
    }

    /// Wait until `/health` answers 200, at most `limit`. Fails early if the
    /// server exits.
    pub fn wait_ready(&mut self, client: &reqwest::blocking::Client, limit: Duration) -> Result<Duration> {
        let url = format!("{}/health", self.base());
        loop {
            if let Some(child) = self.child.as_mut()
                && let Some(status) = child.try_wait()?
            {
                bail!("the server exited ({status}) before it was ready");
            }
            if let Ok(resp) = client.get(&url).timeout(Duration::from_secs(2)).send()
                && resp.status().is_success()
            {
                return Ok(self.started.elapsed());
            }
            if self.started.elapsed() > limit {
                bail!("not ready after {:.0} s", limit.as_secs_f64());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }

    /// Ask the server to stop as Ctrl-C would, and wait at most `limit`.
    /// `Ok(None)` means it didn't stop and was killed. Unix only: Windows has
    /// no signal a console program can be sent from outside.
    pub fn interrupt(&mut self, limit: Duration) -> Result<Option<ExitStatus>> {
        let Some(mut child) = self.child.take() else { bail!("the server is already stopped") };
        let sent = Command::new("kill").arg("-TERM").arg(child.id().to_string()).status()?;
        if !sent.success() {
            let _ = child.kill();
            bail!("kill -TERM failed");
        }
        wait_at_most(&mut child, limit)
    }

    pub fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Drop terminal colour codes.
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' && chars.peek() == Some(&'[') {
            chars.next();
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Where a tracing log line starts in `line`: its `YYYY-MM-DDTHH:MM:SS`
/// timestamp, which can follow a reply's last line with no newline between.
fn log_start(line: &str) -> Option<usize> {
    let b = line.as_bytes();
    let shape = b"0000-00-00T00:00:00";
    if b.len() < shape.len() {
        return None;
    }
    (0..=b.len() - shape.len()).find(|&i| {
        shape.iter().enumerate().all(|(j, &s)| {
            let c = b[i + j];
            if s == b'0' { c.is_ascii_digit() } else { c == s }
        })
    })
}

/// What `spindll run` printed as the reply: its stdout without log lines.
pub fn answer(stdout: &str) -> String {
    stdout
        .lines()
        .filter_map(|line| match log_start(line) {
            Some(0) => None,
            Some(i) => Some(&line[..i]),
            None => Some(line),
        })
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

/// The numbers from a "generation complete" line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Generation {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub elapsed_ms: u64,
}

impl Generation {
    /// Tokens per second over the whole generation, prompt included. With
    /// the short prompts here, the prompt adds little.
    pub fn tok_s(&self) -> f64 {
        self.completion_tokens as f64 * 1000.0 / self.elapsed_ms.max(1) as f64
    }
}

/// The last "generation complete" line in `text`.
pub fn generation(text: &str) -> Option<Generation> {
    let line = text.lines().rfind(|l| l.contains("generation complete"))?;
    Some(Generation {
        prompt_tokens: field(line, "prompt_tokens")?,
        completion_tokens: field(line, "completion_tokens")?,
        elapsed_ms: field(line, "elapsed_ms")?,
    })
}

/// The number after `key=` in a tracing line.
fn field(line: &str, key: &str) -> Option<u64> {
    let at = line.find(&format!("{key}="))? + key.len() + 1;
    let digits: String = line[at..].chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Where llama.cpp put a model, from the lines spindll passes on: one
/// "using device" line per device, and the "offloaded N/M layers" count.
#[derive(Debug, Default, PartialEq)]
pub struct Placement {
    /// (name, description), as in ("Vulkan1", "NVIDIA GeForce RTX 3080").
    pub devices: Vec<(String, String)>,
    pub offloaded: Option<(u32, u32)>,
    /// The line saying an integrated GPU was hidden from Vulkan, if any.
    pub hidden_note: Option<String>,
}

impl Placement {
    /// spindll before 0.10.0-rc.5 printed none of these lines.
    pub fn logged(&self) -> bool {
        !self.devices.is_empty() || self.offloaded.is_some()
    }

    pub fn describe(&self) -> String {
        let devices = if self.devices.is_empty() {
            "no GPU device".to_string()
        } else {
            self.devices.iter().map(|(n, d)| format!("{n} ({d})")).collect::<Vec<_>>().join(", ")
        };
        match self.offloaded {
            Some((a, b)) => format!("{devices}, {a}/{b} layers on the GPU"),
            None => devices,
        }
    }
}

pub fn placement(text: &str) -> Placement {
    let mut p = Placement::default();
    for line in text.lines() {
        if let Some(at) = line.find("using device ") {
            let rest = &line[at + "using device ".len()..];
            let name = rest.split_whitespace().next().unwrap_or("").to_string();
            p.devices.push((name, first_parenthesised(rest).unwrap_or_default()));
        } else if let Some(at) = line.find("offloaded ")
            && line.contains(" layers to GPU")
        {
            let counts = line[at + "offloaded ".len()..].split_whitespace().next().unwrap_or("");
            if let Some((a, b)) = counts.split_once('/')
                && let (Ok(a), Ok(b)) = (a.parse(), b.parse())
            {
                p.offloaded = Some((a, b));
            }
        } else if let Some(at) = line.find("Vulkan: using ") {
            p.hidden_note = Some(line[at..].trim().to_string());
        }
    }
    p
}

/// The text inside the first balanced parentheses: "Intel(R) UHD Graphics
/// 770" out of "Vulkan0 (Intel(R) UHD Graphics 770) (...)".
fn first_parenthesised(s: &str) -> Option<String> {
    let open = s.find('(')?;
    let mut depth = 0usize;
    for (i, c) in s[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(s[open + 1..open + i].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

/// The backend mtmd put the image encoder on, from "CLIP using X backend".
pub fn clip_backend(text: &str) -> Option<String> {
    let line = text.lines().rfind(|l| l.contains("CLIP using "))?;
    let rest = &line[line.find("CLIP using ")? + "CLIP using ".len()..];
    Some(rest.trim_end_matches(" backend").trim().to_string())
}

/// The MODEL column of `spindll list`.
pub fn listed_models(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .skip_while(|l| !l.starts_with("---"))
        .skip(1)
        .filter_map(|l| {
            let name = l.split("  ").next()?.trim();
            (!name.is_empty()).then(|| name.to_string())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_a_reply_from_the_log_line_glued_to_it() {
        let stdout = "2026-11-29T14:21:28.1Z  INFO spindll: model loaded layers=24\n\
                      Blue, yellow, red.2026-11-29T14:21:29.434771Z  INFO spindll::engine::manager: generation complete prompt_tokens=30 completion_tokens=5 elapsed_ms=40\n";
        assert_eq!(answer(stdout), "Blue, yellow, red.");
        assert_eq!(answer("\nHi\n\n"), "Hi");
        let g = generation(stdout).unwrap();
        assert_eq!(g, Generation { prompt_tokens: 30, completion_tokens: 5, elapsed_ms: 40 });
        assert_eq!(g.tok_s(), 125.0);
    }

    #[test]
    fn reads_where_llama_cpp_put_the_model() {
        let log = "INFO spindll::llama_cpp: llama_prepare_model_devices: using device Vulkan1 (NVIDIA GeForce RTX 3080) (0000:01:00.0) - 9216 MiB free\n\
                   INFO spindll::llama_cpp: load_tensors: offloaded 35/35 layers to GPU\n\
                   INFO spindll: Vulkan: using NVIDIA GeForce RTX 3080 and hiding the integrated GPU Intel(R) UHD Graphics 770 (GGML_VK_VISIBLE_DEVICES=1; ...)\n";
        let p = placement(log);
        assert_eq!(p.devices, vec![("Vulkan1".into(), "NVIDIA GeForce RTX 3080".into())]);
        assert_eq!(p.offloaded, Some((35, 35)));
        assert!(p.hidden_note.unwrap().starts_with("Vulkan: using NVIDIA"));
        let nested = placement("using device Vulkan0 (Intel(R) UHD Graphics 770) (unknown id) - 1 MiB free");
        assert_eq!(nested.devices[0].1, "Intel(R) UHD Graphics 770");
        assert!(!placement("model loaded layers=24").logged());
    }

    #[test]
    fn reads_the_list_table_and_the_clip_backend() {
        let list = "MODEL                                      FMT         SIZE  ARCH     DESCRIPTION\n\
                    ---------------------------------------------------------------------------------\n\
                    Qwen/Qwen2.5-0.5B-Instruct-GGUF (q4_k_m)   gguf    468.6 MB  qwen2    qwen2.5-0.5b-instruct\n";
        assert_eq!(listed_models(list), vec!["Qwen/Qwen2.5-0.5B-Instruct-GGUF (q4_k_m)"]);
        assert_eq!(clip_backend("clip_ctx: CLIP using Vulkan0 backend"), Some("Vulkan0".into()));
        assert_eq!(strip_ansi("\u{1b}[2m2026\u{1b}[0m INFO"), "2026 INFO");
    }
}
