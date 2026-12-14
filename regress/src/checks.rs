// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! The checks, in groups that each set up what they need.
//!
//! Every check is something a user does or a bug that came back to bite. A
//! check that needs a step before it (a pull, a running server) is skipped,
//! not failed, when that step failed: the step's own check says what broke.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::Result;
use reqwest::blocking::Client;
use serde_json::{Value, json};

use crate::http;
use crate::proc::{self, Ran, Server, Spindll};
use crate::profile::{self, Device, Profile};
use crate::report::{Check, Outcome};
use crate::sandbox::Sandbox;

const PULL_LIMIT: Duration = Duration::from_secs(30 * 60);
const RUN_LIMIT: Duration = Duration::from_secs(5 * 60);
const QUICK_LIMIT: Duration = Duration::from_secs(60);
const SERVER_READY_LIMIT: Duration = Duration::from_secs(5 * 60);

pub const GROUPS: [&str; 7] = ["store", "run", "vision", "server", "mlx", "cleanup", "gpu"];
/// `gpu` downloads 8 GB of models, so it runs only when named.
pub const DEFAULT_GROUPS: [&str; 6] = ["store", "run", "vision", "server", "mlx", "cleanup"];

pub struct Settings {
    pub profile: Profile,
    pub device: Device,
    pub gpu: Option<String>,
    pub min_tok_s: f64,
    pub hf_home: PathBuf,
    pub out: PathBuf,
    pub keep: bool,
}

/// What a check found.
pub struct Found {
    outcome: Outcome,
    detail: String,
    logs: Vec<PathBuf>,
    metrics: Value,
}

impl Found {
    fn pass(detail: impl Into<String>) -> Found {
        Found { outcome: Outcome::Pass, detail: detail.into(), logs: vec![], metrics: json!({}) }
    }
    fn fail(detail: impl Into<String>) -> Found {
        Found { outcome: Outcome::Fail, detail: detail.into(), logs: vec![], metrics: json!({}) }
    }
    fn skip(detail: impl Into<String>) -> Found {
        Found { outcome: Outcome::Skip, detail: detail.into(), logs: vec![], metrics: json!({}) }
    }
    fn logs(mut self, logs: impl IntoIterator<Item = PathBuf>) -> Found {
        self.logs.extend(logs);
        self
    }
    fn metrics(mut self, metrics: Value) -> Found {
        self.metrics = metrics;
        self
    }
}

pub struct Suite {
    pub settings: Settings,
    spindll: Spindll,
    client: Client,
    pub checks: Vec<Check>,
    main: Option<Sandbox>,
    /// The text model's file in the HuggingFace cache, to show `rm` leaves
    /// the cache alone.
    text_blob: Option<PathBuf>,
    text_pulled: bool,
}

impl Suite {
    pub fn new(settings: Settings, spindll: Spindll) -> Result<Suite> {
        Ok(Suite {
            settings,
            spindll,
            client: http::client()?,
            checks: Vec::new(),
            main: None,
            text_blob: None,
            text_pulled: false,
        })
    }

    fn check(&mut self, id: &str, title: &str, f: impl FnOnce(&mut Suite) -> Result<Found>) -> bool {
        let started = Instant::now();
        println!("..  {id}: {title}");
        // A bug in a check fails that check, rather than ending the run with
        // its sandboxes left behind.
        let found = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut *self))) {
            Ok(Ok(found)) => found,
            Ok(Err(e)) => Found::fail(format!("{e:#}")),
            Err(panic) => Found::fail(format!(
                "the check itself panicked: {}",
                panic.downcast_ref::<String>().map(String::as_str).or(panic.downcast_ref::<&str>().copied()).unwrap_or("?")
            )),
        };
        let check = Check {
            id: id.to_string(),
            title: title.to_string(),
            outcome: found.outcome,
            detail: found.detail,
            seconds: started.elapsed().as_secs_f64(),
            logs: found.logs,
            metrics: found.metrics,
        };
        println!("{}  {id}: {}", check.outcome.label(), check.detail);
        let passed = check.outcome == Outcome::Pass;
        self.checks.push(check);
        passed
    }

    fn passed(&self, id: &str) -> bool {
        self.checks.iter().any(|c| c.id == id && c.outcome == Outcome::Pass)
    }

    /// The sandbox most checks share. Its HuggingFace cache is the real one.
    fn main(&mut self) -> Result<&Sandbox> {
        if self.main.is_none() {
            self.main = Some(Sandbox::create(&self.settings.out, "main", Some(&self.settings.hf_home))?);
        }
        Ok(self.main.as_ref().expect("just created"))
    }

    fn run_main(&mut self, label: &str, args: &[&str], limit: Duration) -> Result<Ran> {
        self.main()?;
        let sandbox = self.main.as_ref().expect("created above");
        self.spindll.run(sandbox, label, args, limit)
    }

    pub fn run_groups(&mut self, groups: &[&str]) {
        for group in groups {
            match *group {
                "store" => self.store(),
                "run" => self.run_text(),
                "vision" => self.vision(),
                "server" => self.server(),
                "mlx" => self.mlx(),
                "cleanup" => self.cleanup(),
                "gpu" => self.gpu(),
                _ => {}
            }
        }
    }

    /// Delete the sandboxes unless asked to keep them.
    pub fn finish(&mut self) -> Result<()> {
        if let Some(sandbox) = self.main.take()
            && !self.settings.keep
        {
            sandbox.remove(&self.settings.out)?;
        }
        Ok(())
    }

    // ---- store -------------------------------------------------------------

    /// Pull the text model into the main sandbox, once, as a check.
    fn ensure_text(&mut self) -> bool {
        if !self.text_pulled {
            self.text_pulled = true;
            self.check("store.pull", "pull a GGUF from HuggingFace", |s| s.pull_text());
        }
        self.passed("store.pull")
    }

    fn text_entry(&mut self) -> Result<PathBuf> {
        let t = &profile::TEXT;
        let models = self.main()?.store().join("models");
        Ok(t.repo.split('/').fold(models, |p, part| p.join(part)).join(t.file))
    }

    fn pull_text(&mut self) -> Result<Found> {
        let t = &profile::TEXT;
        let ran = self.run_main("pull-text", &["pull", t.repo, "--gguf", "--quant", t.quant], PULL_LIMIT)?;
        if !ran.ok() {
            return Ok(Found::fail(ran.failure()).logs(ran.logs()));
        }
        let entry = self.text_entry()?;
        if let Err(why) = opens_as_gguf(&entry) {
            return Ok(Found::fail(why).logs(ran.logs()));
        }
        self.text_blob = self.cached_file(t.repo, t.file);
        let size = fs::metadata(&entry).map(|m| m.len()).unwrap_or(0);
        let revision = self.revision(t.repo);
        let mut detail = format!("{} ({}), {:.0} MB, {}", t.repo, t.quant, size as f64 / 1e6, link_kind(&entry));
        if revision.as_deref() != Some(t.revision) {
            detail.push_str(&format!("; revision {} instead of {}", revision.as_deref().unwrap_or("?"), &t.revision[..8]));
        }
        Ok(Found::pass(detail).logs(ran.logs()))
    }

    fn hub_dir(&self, repo: &str) -> PathBuf {
        self.settings.hf_home.join("hub").join(format!("models--{}", repo.replace('/', "--")))
    }

    /// The revision the HuggingFace cache holds for `repo`.
    fn revision(&self, repo: &str) -> Option<String> {
        fs::read_to_string(self.hub_dir(repo).join("refs").join("main")).ok().map(|s| s.trim().to_string())
    }

    /// `file`'s data in the HuggingFace cache: the blob the snapshot links to,
    /// or the snapshot's own file where the cache holds no links. Not the store
    /// entry canonicalized: on Windows that's a hard link, which canonicalizes
    /// to itself. Not the snapshot's link either: `store.import` hard-links this
    /// into a private cache, where a link's relative target leads nowhere.
    fn cached_file(&self, repo: &str, file: &str) -> Option<PathBuf> {
        let path = self.hub_dir(repo).join("snapshots").join(self.revision(repo)?).join(file);
        fs::canonicalize(path).ok().filter(|p| p.is_file())
    }

    fn store(&mut self) {
        if !self.ensure_text() {
            return;
        }
        self.check("store.list", "list shows what was pulled", |s| {
            let ran = s.run_main("list", &["list"], QUICK_LIMIT)?;
            let listed = proc::listed_models(&ran.stdout);
            let want = format!("{} ({})", profile::TEXT.repo, profile::TEXT.quant);
            Ok(if listed.contains(&want) {
                Found::pass(format!("{want} listed"))
            } else {
                Found::fail(format!("{want} missing from: {listed:?}"))
            }
            .logs(ran.logs()))
        });
        let mut broken = None;
        self.check("store.repair", "a re-pull repairs a broken store entry", |s| s.repair(&mut broken));
        if let Some(broken) = &broken {
            let t = &profile::TEXT;
            let pull = format!("spindll pull {} --gguf --quant {}", t.repo, t.quant);
            self.check("store.repair-hint", "a broken entry's error names the commands that fix it", |_| {
                Ok(verdict(names_the_fix(broken.run.ok(), &broken.run.text(), &pull), broken.run.logs()))
            });
            let name = format!("{} ({})", t.repo, t.quant);
            self.check("store.list-missing", "list marks a model whose files are gone", |_| {
                Ok(verdict(marks_missing(&broken.list.stdout, &broken.list.stderr, &name), broken.list.logs()))
            });
        }
        self.check("store.ollama", "pull and run a model from Ollama", |s| s.ollama());
        self.check("store.import", "import --from-hf finds a cached model", |s| s.import());
    }

    /// Leaves in `broken` what `run` and `list` said about the broken entry,
    /// for the checks after this one.
    fn repair(&mut self, broken: &mut Option<Broken>) -> Result<Found> {
        let entry = self.text_entry()?;
        let t = &profile::TEXT;
        // Break it the way a failed Windows pull did in 0.10.0-rc.2: a link to
        // nothing. Windows, where that needs a privilege, gets no file at all.
        // Only the store's own link goes, never the file in the cache.
        fs::remove_file(&entry)?;
        #[cfg(unix)]
        std::os::unix::fs::symlink(entry.with_file_name("gone.gguf"), &entry)?;
        let run = self.run_main("run-broken", &["run", t.repo, profile::CAPITAL_PROMPT, "--max-tokens", "4"], RUN_LIMIT)?;
        let list = self.run_main("list-broken", &["list"], QUICK_LIMIT)?;
        let repulled = self.run_main("repull-text", &["pull", t.repo, "--gguf", "--quant", t.quant], PULL_LIMIT)?;
        let mut logs = run.logs();
        logs.extend(list.logs());
        logs.extend(repulled.logs());
        let (ran_ok, said, failure) = (run.ok(), run.text().to_lowercase(), run.failure());
        *broken = Some(Broken { run, list });
        if ran_ok {
            return Ok(Found::fail("a run on the broken entry succeeded").logs(logs));
        }
        // rc.5 and earlier said the file was "missing"; later ones say the files "are gone".
        if !["missing", "not found", "are gone"].iter().any(|w| said.contains(w)) {
            return Ok(Found::fail(format!("the broken entry failed without saying why: {failure}")).logs(logs));
        }
        if !repulled.ok() {
            return Ok(Found::fail(format!("the re-pull failed: {}", repulled.failure())).logs(logs));
        }
        if let Err(why) = opens_as_gguf(&entry) {
            return Ok(Found::fail(format!("still broken after the re-pull: {why}")).logs(logs));
        }
        Ok(Found::pass("the broken entry failed cleanly, and a re-pull fixed it").logs(logs))
    }

    fn ollama(&mut self) -> Result<Found> {
        let m = profile::OLLAMA_TEXT;
        let pulled = self.run_main("pull-ollama", &["pull", m], PULL_LIMIT)?;
        if !pulled.ok() {
            return Ok(Found::fail(pulled.failure()).logs(pulled.logs()));
        }
        let ran = self.run_main("run-ollama", &["run", m, "Say hello.", "--max-tokens", "16"], RUN_LIMIT)?;
        let mut logs = pulled.logs();
        logs.extend(ran.logs());
        if !ran.ok() {
            return Ok(Found::fail(ran.failure()).logs(logs));
        }
        let reply = proc::answer(&ran.stdout);
        if reply.is_empty() {
            return Ok(Found::fail("the reply was empty").logs(logs));
        }
        let removed = self.run_main("rm-ollama", &["rm", m], QUICK_LIMIT)?;
        logs.extend(removed.logs());
        if !removed.ok() {
            return Ok(Found::fail(format!("rm failed: {}", removed.failure())).logs(logs));
        }
        let listed = self.run_main("list-after-rm", &["list"], QUICK_LIMIT)?;
        logs.extend(listed.logs());
        if proc::listed_models(&listed.stdout).iter().any(|n| n.starts_with("smollm")) {
            return Ok(Found::fail("still listed after rm").logs(logs));
        }
        Ok(Found::pass(format!("{m} answered {:?}, then rm removed it", short(&reply))).logs(logs))
    }

    /// `import --from-hf` scans the whole HuggingFace cache and hashes what it
    /// imports, so it gets a private cache holding only the text model, as a
    /// hard link: the real cache can't be touched, and nothing is copied.
    fn import(&mut self) -> Result<Found> {
        let Some(blob) = self.text_blob.clone() else {
            return Ok(Found::skip("the text model's file wasn't found after the pull"));
        };
        let t = &profile::TEXT;
        let sandbox = Sandbox::create(&self.settings.out, "import", None)?;
        let snapshot = sandbox
            .hub()
            .join(format!("models--{}", t.repo.replace('/', "--")))
            .join("snapshots")
            .join(t.revision);
        fs::create_dir_all(&snapshot)?;
        let file = snapshot.join(t.file);
        let how = if fs::hard_link(&blob, &file).is_ok() {
            "hard link"
        } else {
            fs::copy(&blob, &file)?;
            "copy"
        };
        let imported = self.spindll.run(&sandbox, "import-hf", &["import", "--from-hf"], RUN_LIMIT)?;
        let listed = self.spindll.run(&sandbox, "list-imported", &["list"], QUICK_LIMIT)?;
        let mut logs = imported.logs();
        logs.extend(listed.logs());
        let found = if !imported.ok() {
            Found::fail(imported.failure())
        } else if !proc::listed_models(&listed.stdout).iter().any(|n| n.starts_with(t.repo)) {
            Found::fail(format!("imported, but list doesn't show {}", t.repo))
        } else if let Err(why) = opens_as_gguf(&file) {
            Found::fail(format!("the cache file no longer opens: {why}"))
        } else {
            Found::pass(format!("imported {} from a private cache ({how})", t.repo))
        };
        if !self.settings.keep {
            sandbox.remove(&self.settings.out)?;
        }
        Ok(found.logs(logs))
    }

    // ---- run ---------------------------------------------------------------

    fn run_text(&mut self) {
        if !self.ensure_text() {
            return;
        }
        let mut answer_run = None;
        self.check("run.answer", "a one-shot run answers correctly", |s| {
            let ran = s.run_main("run-text", &["run", profile::TEXT.repo, profile::CAPITAL_PROMPT, "--max-tokens", "16"], RUN_LIMIT)?;
            let found = expect_answer(&ran, profile::CAPITAL_ANSWER);
            answer_run = Some(ran);
            Ok(found)
        });
        let device = self.settings.device;
        let gpu = self.settings.gpu.clone();
        self.check("run.device", &format!("the model runs on {}", device.name()), |_| {
            Ok(match &answer_run {
                Some(ran) => check_placement(ran, device, gpu.as_deref()),
                None => Found::skip("no run to read"),
            })
        });
    }

    // ---- vision ------------------------------------------------------------

    /// The red circle the vision checks ask about, written to the run's folder.
    fn red_circle(&self) -> std::io::Result<String> {
        let image = self.settings.out.join("red-circle.png");
        fs::write(&image, crate::png::red_circle(256))?;
        Ok(image.display().to_string())
    }

    fn vision(&mut self) {
        let image = match self.red_circle() {
            Ok(image) => image,
            Err(e) => {
                self.check("vision.image", "a vision model names the colour in an image", |_| Ok(Found::fail(format!("writing the image: {e}"))));
                return;
            }
        };
        let repo = profile::VISION_REPO;
        let pulled = self.check("vision.pull", "pull a vision model and its projector", |s| {
            let ran = s.run_main("pull-vision", &["pull", repo, "--gguf", "--quant", profile::VISION_KEPT], PULL_LIMIT)?;
            if !ran.ok() {
                return Ok(Found::fail(ran.failure()).logs(ran.logs()));
            }
            let dir = s.main()?.store().join("models").join("ggml-org").join("SmolVLM-256M-Instruct-GGUF");
            let projectors = files_starting(&dir, "mmproj");
            let revision = s.revision(repo);
            let mut detail = format!("{repo} ({}) with {}", profile::VISION_KEPT, projectors.join(", "));
            if revision.as_deref() != Some(profile::VISION_REVISION) {
                detail.push_str(&format!("; revision {}", revision.as_deref().unwrap_or("?")));
            }
            Ok(if projectors.is_empty() { Found::fail(format!("no projector in {}", dir.display())) } else { Found::pass(detail) }.logs(ran.logs()))
        });
        if !pulled {
            return;
        }
        let device = self.settings.device;
        let ask = |s: &mut Suite, label: &str, model: &str| -> Result<Found> {
            let ran = s.run_main(label, &["run", model, profile::IMAGE_PROMPT, "--image", &image, "--max-tokens", "8"], RUN_LIMIT)?;
            let mut found = expect_answer(&ran, profile::IMAGE_ANSWER);
            if found.outcome == Outcome::Pass {
                found = check_clip(&ran, device).unwrap_or(found);
            }
            Ok(found)
        };
        let sees = self.check("vision.image", "a vision model names the colour in an image", |s| ask(s, "run-vision", repo));
        let mut listed_quants: Vec<String> = Vec::new();
        self.check("vision.quant-case", "--quant matches a quant whatever its case", |s| {
            // Already downloaded by the pull above, so this costs no download.
            let lower = profile::VISION_KEPT.to_lowercase();
            let ran = s.run_main("pull-vision-lowercase", &["pull", repo, "--gguf", "--quant", &lower], PULL_LIMIT)?;
            Ok(if ran.ok() {
                Found::pass(format!("--quant {lower} found the {} file", profile::VISION_KEPT))
            } else {
                Found::fail(ran.failure())
            }
            .logs(ran.logs()))
        });
        let both = self.check("vision.ambiguous-rm", "rm refuses a repo name that matches two quants", |s| {
            let ran = s.run_main("pull-vision-2", &["pull", repo, "--gguf", "--quant", profile::VISION_REMOVED], PULL_LIMIT)?;
            if !ran.ok() {
                return Ok(Found::fail(format!("pulling the second quant: {}", ran.failure())).logs(ran.logs()));
            }
            let rm = s.run_main("rm-ambiguous", &["rm", repo], QUICK_LIMIT)?;
            let listed = s.run_main("list-two-quants", &["list"], QUICK_LIMIT)?;
            let mut logs = ran.logs();
            logs.extend(rm.logs());
            logs.extend(listed.logs());
            listed_quants = proc::listed_models(&listed.stdout).into_iter().filter(|n| n.starts_with(repo)).collect();
            Ok(if rm.ok() {
                Found::fail("rm deleted a model for an ambiguous name")
            } else if listed_quants.len() != 2 {
                Found::fail(format!("{} of the 2 quants are still listed", listed_quants.len()))
            } else {
                Found::pass("rm refused, and both quants are still there")
            }
            .logs(logs))
        });
        if both {
            // 0.9.2 made rm take the names list prints. A quant listed under
            // the bare repo name can't be named that way: rm finds it ambiguous.
            self.check("vision.list-names", "list gives each quant a name rm accepts", |_| {
                Ok(if listed_quants.iter().any(|n| n == repo) {
                    Found::fail(format!("one quant is listed as the bare repo name, which rm refuses as ambiguous: {listed_quants:?}"))
                } else {
                    Found::pass(format!("listed as {listed_quants:?}"))
                })
            });
            self.check("vision.rm-keeps-projector", "removing one quant leaves vision working for the other", |s| {
                let dir = s.main()?.store().join("models").join("ggml-org").join("SmolVLM-256M-Instruct-GGUF");
                let before = files_starting(&dir, "mmproj");
                let removed = format!("{repo}/{}", profile::VISION_REMOVED_FILE);
                let rm = s.run_main("rm-one-quant", &["rm", &removed], QUICK_LIMIT)?;
                if !rm.ok() {
                    return Ok(Found::fail(format!("rm {removed}: {}", rm.failure())).logs(rm.logs()));
                }
                let after = files_starting(&dir, "mmproj");
                if after.is_empty() {
                    return Ok(Found::fail(format!("rm took every projector ({}) with it", before.join(", "))).logs(rm.logs()));
                }
                // The image run says vision still works, when it worked before.
                if !sees {
                    return Ok(Found::pass(format!("{} kept; the image run is left to vision.image", after.join(", "))).logs(rm.logs()));
                }
                let found = ask(s, "run-vision-kept", repo)?;
                Ok(found.logs(rm.logs()))
            });
        }
    }

    // ---- gpu ---------------------------------------------------------------

    /// Pull `model` into the main sandbox.
    fn pull_gguf(&mut self, label: &str, model: &profile::Gguf) -> Result<Found> {
        let ran = self.run_main(label, &["pull", model.repo, "--gguf", "--quant", model.quant], PULL_LIMIT)?;
        if !ran.ok() {
            return Ok(Found::fail(ran.failure()).logs(ran.logs()));
        }
        let revision = self.revision(model.repo);
        let mut detail = format!("{} ({})", model.repo, model.quant);
        if revision.as_deref() != Some(model.revision) {
            detail.push_str(&format!("; revision {} instead of {}", revision.as_deref().unwrap_or("?"), &model.revision[..8]));
        }
        Ok(Found::pass(detail).logs(ran.logs()))
    }

    /// Two models that don't both fit a discrete GPU: the second evicts the
    /// first and runs as fast as it does alone, where it used to load next to
    /// it and run partly from system RAM.
    fn gpu(&mut self) {
        if !self.settings.device.is_discrete_gpu() {
            self.check("gpu.pair", "a second model that doesn't fit evicts the first", |_| {
                Ok(Found::skip("not a discrete GPU: models here budget against system RAM"))
            });
            return;
        }
        let (first, second) = (&profile::GPU_FIRST, &profile::GPU_SECOND);
        for (id, label, model) in [("gpu.pull-first", "pull-gpu-first", first), ("gpu.pull-second", "pull-gpu-second", second)] {
            if !self.check(id, &format!("pull {}", model.repo), |s| s.pull_gguf(label, model)) {
                return;
            }
        }
        let extra = ["--ctx-size", profile::GPU_CTX];
        let Some(mut server) = self.start_server_with("gpu.start-alone", &format!("serve {} alone", second.repo), second.repo, "serve-gpu-alone", &extra) else {
            return;
        };
        let (base, logs) = (server.base(), server.logs());
        let mut alone = None;
        self.check("gpu.alone", &format!("{} alone, for its speed", second.repo), |s| {
            timed_chat(&s.client, &base, second.repo)?;
            let warm = faster(timed_chat(&s.client, &base, second.repo)?, timed_chat(&s.client, &base, second.repo)?);
            let found = speed_verdict(&warm, 1.0).logs(logs.clone());
            alone = Some(warm);
            Ok(found)
        });
        server.stop();
        let Some(alone) = alone else { return };
        let Some(mut server) = self.start_server_with("gpu.start-pair", &format!("serve {}", first.repo), first.repo, "serve-gpu-pair", &extra) else {
            return;
        };
        let (base, logs) = (server.base(), server.logs());
        self.check("gpu.pair", "a second model that doesn't fit next to the first evicts it and runs as fast as alone", |s| {
            timed_chat(&s.client, &base, first.repo)?;
            timed_chat(&s.client, &base, second.repo)?;
            let warm = faster(timed_chat(&s.client, &base, second.repo)?, timed_chat(&s.client, &base, second.repo)?);
            let (_, status) = http::get_json(&s.client, &format!("{base}/v1/status"))?;
            let loaded = status["models"]["loaded_models"].to_string();
            Ok(pair_verdict(&alone, &warm, &loaded).logs(logs.clone()))
        });
        server.stop();
    }

    // ---- server ------------------------------------------------------------

    fn start_server(&mut self, id: &str, model: &str, label: &str) -> Option<Server> {
        self.start_server_with(id, &format!("serve {model} and answer /health"), model, label, &[])
    }

    /// [`Self::start_server`], with `extra` flags for `serve`.
    fn start_server_with(&mut self, id: &str, title: &str, model: &str, label: &str, extra: &[&str]) -> Option<Server> {
        let mut server = None;
        self.check(id, title, |s| {
            let (http_port, grpc_port) = (http::free_port()?, http::free_port()?);
            s.main()?;
            let sandbox = s.main.as_ref().expect("created above");
            let mut started = s.spindll.serve(sandbox, label, model, http_port, grpc_port, extra)?;
            let ready = started.wait_ready(&s.client, SERVER_READY_LIMIT);
            let logs = started.logs();
            let lockfile = sandbox.lockfile();
            let found = match ready {
                Err(e) => Found::fail(format!("{e:#}")),
                Ok(_) if !lockfile.is_file() => Found::fail(format!("no lockfile at {}", lockfile.display())),
                Ok(after) => Found::pass(format!("ready after {:.1} s on port {http_port}", after.as_secs_f64())),
            };
            if found.outcome == Outcome::Pass {
                server = Some(started);
            }
            Ok(found.logs(logs))
        });
        server
    }

    fn server(&mut self) {
        if !self.ensure_text() {
            return;
        }
        let model = profile::TEXT.repo;
        let Some(mut server) = self.start_server("server.start", model, "serve-text") else {
            return;
        };
        let base = server.base();
        let logs = server.logs();
        let http_port = server.http;
        // The first two chats, before anything else asks for one. Vulkan
        // compiles its pipelines on first use, so a server that doesn't warm
        // up pays seconds on its first request: 4.6 s against 0.36 s for
        // gemma-3-4b on an RTX 3080. One run per process can't show that.
        let floor = self.settings.min_tok_s;
        let mut warm = None;
        self.check("server.first-request", "the first chat after loading is not much slower than the next", |s| {
            let first = timed_chat(&s.client, &base, model)?;
            let second = timed_chat(&s.client, &base, model)?;
            let found = first_request_verdict(&first, &second);
            warm = Some(second);
            Ok(found.logs(logs.clone()))
        });
        self.check("server.speed", &format!("a warm chat generates {floor} tokens/s or more"), |_| {
            Ok(match &warm {
                Some(w) => speed_verdict(w, floor).logs(logs.clone()),
                None => Found::skip("no warm chat was timed"),
            })
        });
        // The API has no authentication, so `serve` without --host must keep it
        // on this machine. 0.10.0-rc.4 and older bound every interface.
        self.check("server.loopback", "serve listens on this machine only, unless --host says otherwise", |s| {
            let lockfile = s.main()?.lockfile();
            let lock: Value = serde_json::from_str(&fs::read_to_string(&lockfile).unwrap_or_default()).unwrap_or(Value::Null);
            let host = lock["host"].as_str().map(str::to_string);
            let lan = http::lan_address();
            // Best effort: a firewall can drop this even for a server bound
            // to every interface, so only an answer proves anything.
            if let Some(ip) = lan.filter(|ip| http::answers(*ip, http_port)) {
                return Ok(Found::fail(format!("answers on {ip}:{http_port}, so other machines can reach it")));
            }
            Ok(match host {
                None => Found::fail("the lockfile names no address: this binary binds every interface (0.10.0-rc.4 and older do)"),
                Some(h) if h.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback()) => Found::pass(match lan {
                    Some(ip) => format!("bound {h}; {ip}:{http_port} doesn't answer"),
                    None => format!("bound {h}"),
                }),
                Some(h) => Found::fail(format!("bound {h}, which isn't loopback")),
            })
        });
        // Any web page open in a browser here could call a server that
        // allows every origin, and a site pointing its own name at 127.0.0.1
        // (DNS rebinding) gets around origins altogether. 0.10.0-rc.4 and
        // older allowed both.
        self.check("server.cors", "only pages and host names on this machine are answered", |s| {
            let url = format!("{base}/health");
            let status = |headers: &[(&str, &str)]| -> Result<(u16, Option<String>)> {
                let mut req = s.client.get(&url);
                for (name, value) in headers {
                    req = req.header(*name, *value);
                }
                let resp = req.send()?;
                let allowed = resp
                    .headers()
                    .get("access-control-allow-origin")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                Ok((resp.status().as_u16(), allowed))
            };
            let (foreign, _) = status(&[("origin", "https://evil.example")])?;
            let (local, allowed) = status(&[("origin", "http://localhost:3000")])?;
            let (rebound, _) = status(&[("host", &format!("evil.example:{http_port}"))])?;
            Ok(match (foreign, local, allowed.as_deref(), rebound) {
                (403, 200, Some("http://localhost:3000"), 403) => {
                    Found::pass("another site's page: 403; a local page: 200 with CORS; a foreign Host: 403")
                }
                (f, l, a, r) => Found::fail(format!(
                    "another site's page: {f} (want 403); a local page: {l}, CORS {a:?} (want 200, its origin); a foreign Host: {r} (want 403)"
                )),
            })
        });
        self.check("server.models", "/v1/models lists the model once", |s| {
            let (status, reply) = http::get_json(&s.client, &format!("{base}/v1/models"))?;
            let ids: Vec<&str> = reply["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str()).collect();
            let matching = ids.iter().filter(|id| id.starts_with(model)).count();
            Ok(match (status, matching) {
                (200, 1) => Found::pass(format!("{model} once, among {} listed", ids.len())),
                (200, n) => Found::fail(format!("{model} listed {n} times: {ids:?}")),
                (code, _) => Found::fail(format!("HTTP {code}")),
            })
        });
        self.chat_checks("server", &base, model, &logs);
        self.prefix_checks(&base, model, &logs);
        self.check("server.load-unload", "/models/{id}/unload and /load swap the model out and back", |s| {
            let loaded = |s: &Suite| -> Result<Vec<String>> {
                let (_, status) = http::get_json(&s.client, &format!("{base}/v1/status"))?;
                Ok(status["models"]["loaded_models"].as_array().into_iter().flatten().filter_map(|m| m.as_str().map(str::to_string)).collect())
            };
            let resident = |names: &[String]| names.iter().any(|n| n.starts_with(model));
            if !resident(&loaded(s)?) {
                return Ok(Found::fail("serve didn't preload the model").logs(logs.clone()));
            }
            // One path segment: the repo's slash goes encoded.
            let unload = format!("{base}/models/{}/unload", model.replace('/', "%2F"));
            let (code, _) = http::post_json(&s.client, &unload, &json!({}))?;
            if code != 200 {
                return Ok(Found::fail(format!("unload answered HTTP {code}")).logs(logs.clone()));
            }
            if resident(&loaded(s)?) {
                return Ok(Found::fail("unload answered 200, but the model is still loaded").logs(logs.clone()));
            }
            let (code, reply) = http::post_json(&s.client, &format!("{base}/load"), &json!({"model": model}))?;
            if code != 200 || !resident(&loaded(s)?) {
                return Ok(Found::fail(format!("load answered HTTP {code} {reply}")).logs(logs.clone()));
            }
            let body = json!({"model": model, "messages": [{"role": "user", "content": profile::CAPITAL_PROMPT}], "temperature": 0, "max_tokens": 16});
            let (code, reply) = http::post_json(&s.client, &format!("{base}/v1/chat/completions"), &body)?;
            Ok(match expect_text(code, http::chat_text(&reply), profile::CAPITAL_ANSWER) {
                found if found.outcome == Outcome::Pass => Found::pass(format!("unloaded, loaded again, and the next chat {}", found.detail)),
                found => found,
            }
            .logs(logs.clone()))
        });
        self.check("server.shutdown", "the server stops cleanly on a signal", |s| {
            if cfg!(windows) {
                return Ok(Found::skip("no Ctrl-C signal can be sent to a console program from outside on Windows"));
            }
            let lockfile = s.main()?.lockfile();
            Ok(match server.interrupt(Duration::from_secs(30))? {
                None => Found::fail("still running 30 s after SIGTERM"),
                Some(status) if !status.success() => Found::fail(format!("exited with {status}")),
                Some(_) if lockfile.exists() => Found::fail("the lockfile outlived the server"),
                Some(_) => Found::pass("exited 0 and removed its lockfile"),
            }
            .logs(server.logs()))
        });
        server.stop();
        self.batch_checks();
        self.disk_switch_checks();
    }

    /// `serve --batch-slots 2`. 0.10.0 gave its batch context one llama.cpp
    /// sequence, so two chats at once both failed with HTTP 500, and the
    /// server aborted on a signal (exit 134 on a Mac).
    fn batch_checks(&mut self) {
        let model = profile::TEXT.repo;
        let title = "serve with --batch-slots 2 and answer /health";
        let Some(mut server) = self.start_server_with("server.batch-start", title, model, "serve-batch", &["--batch-slots", "2"]) else {
            return;
        };
        let url = format!("{}/v1/chat/completions", server.base());
        self.check("server.batch-overlap", "two chats at once on two batch slots both answer", |s| {
            let ask = |prompt: &str| {
                let body = json!({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 32});
                http::post_json(&s.client, &url, &body)
            };
            let (a, b) = std::thread::scope(|scope| {
                let a = scope.spawn(|| ask(profile::LONG_PROMPT));
                let b = scope.spawn(|| ask("Name the planets of the solar system in order."));
                (a.join().expect("request thread"), b.join().expect("request thread"))
            });
            Ok(verdict(overlap_verdict(a?, b?), server.logs()))
        });
        self.check("server.batch-shutdown", "a server with batch slots stops cleanly on a signal", |_| {
            if cfg!(windows) {
                return Ok(Found::skip("no Ctrl-C signal can be sent to a console program from outside on Windows"));
            }
            Ok(match server.interrupt(Duration::from_secs(30))? {
                None => Found::fail("still running 30 s after SIGTERM"),
                Some(status) if !status.success() => Found::fail(format!("exited with {status}")),
                Some(_) => Found::pass("exited 0"),
            }
            .logs(server.logs()))
        });
        server.stop();
    }

    /// `serve --kv-ram-cache 1M`: an in-memory KV cache too small for any of
    /// these chats, so each one set aside goes straight to the disk tier. Up
    /// to 0.10.2, a chat the in-memory cache couldn't hold was gone, and one
    /// that came back read its whole prompt again.
    fn disk_switch_checks(&mut self) {
        let model = profile::TEXT.repo;
        let title = "serve with a 1 MB in-memory KV cache and answer /health";
        let Some(mut server) = self.start_server_with("server.disk-start", title, model, "serve-disk", &["--kv-ram-cache", "1M"]) else {
            return;
        };
        let url = format!("{}/v1/chat/completions", server.base());
        let system = long_system_prompt();
        let send = |s: &Suite, messages: Value| -> Result<Asked> {
            let body = json!({"model": model, "messages": messages, "temperature": 0, "max_tokens": 16});
            let started = Instant::now();
            let (status, reply) = http::post_json(&s.client, &url, &body)?;
            Ok(Asked { status, reply, elapsed: started.elapsed() })
        };
        self.check("server.disk-switch", "a chat pushed out of memory picks up where it left off, from disk", |s| {
            let first = send(s, json!([{"role": "system", "content": system}, {"role": "user", "content": profile::CAPITAL_PROMPT}]))?;
            let other = send(s, json!([
                {"role": "system", "content": other_system_prompt()},
                {"role": "user", "content": "Name a metal. Answer with one word."},
            ]))?;
            if other.status != 200 {
                return Ok(Found::fail(format!("the other chat got HTTP {}", other.status)).logs(server.logs()));
            }
            // The first chat goes to disk on a thread of its own once the other
            // one replaces it; give that thread a moment.
            std::thread::sleep(Duration::from_secs(2));
            let back = send(s, json!([
                {"role": "system", "content": system},
                {"role": "user", "content": profile::CAPITAL_PROMPT},
                {"role": "assistant", "content": first.text()},
                {"role": "user", "content": "What is the capital of Japan? Answer with one word."},
            ]))?;
            let metrics = json!({"back_ms": back.elapsed.as_millis() as u64});
            Ok(verdict(reuse_verdict(&back, "tokyo"), server.logs()).metrics(metrics))
        });
        server.stop();
    }

    /// The chat checks that run against any served model, ids prefixed `group`.
    /// GGUF prompt prefix reuse. A second question under the same long
    /// system prompt should read only what it adds, and an exact repeat only
    /// its last token, with the reply it gave before. A chat that another
    /// chat replaced should pick up where it left off.
    fn prefix_checks(&mut self, base: &str, model: &str, logs: &[PathBuf]) {
        let url = format!("{base}/v1/chat/completions");
        let system = long_system_prompt();
        let send = |s: &Suite, messages: Value| -> Result<Asked> {
            let body = json!({"model": model, "messages": messages, "temperature": 0, "max_tokens": 16});
            let started = Instant::now();
            let (status, reply) = http::post_json(&s.client, &url, &body)?;
            Ok(Asked { status, reply, elapsed: started.elapsed() })
        };
        let ask = |s: &Suite, question: &str| -> Result<Asked> {
            send(s, json!([{"role": "system", "content": system}, {"role": "user", "content": question}]))
        };
        self.check("server.prefix-reuse", "a second question under the same system prompt reads only what it adds", |s| {
            let first = ask(s, profile::CAPITAL_PROMPT)?;
            let second = ask(s, "What is the capital of Japan? Answer with one word.")?;
            let metrics = json!({"first_ms": first.elapsed.as_millis() as u64, "second_ms": second.elapsed.as_millis() as u64});
            Ok(verdict(reuse_verdict(&second, "tokyo"), logs.to_vec()).metrics(metrics))
        });
        self.check("server.prefix-same", "an exact repeat reads one token and gives the same reply", |s| {
            let before = ask(s, profile::CAPITAL_PROMPT)?;
            let again = ask(s, profile::CAPITAL_PROMPT)?;
            Ok(verdict(repeat_verdict(&before, &again), logs.to_vec()))
        });
        self.check("server.prefix-switch", "a chat that another chat replaced picks up where it left off", |s| {
            let first = ask(s, profile::CAPITAL_PROMPT)?;
            let other = send(s, json!([
                {"role": "system", "content": other_system_prompt()},
                {"role": "user", "content": "Name a metal. Answer with one word."},
            ]))?;
            if other.status != 200 {
                return Ok(Found::fail(format!("the other chat got HTTP {}", other.status)).logs(logs.to_vec()));
            }
            let back = send(s, json!([
                {"role": "system", "content": system},
                {"role": "user", "content": profile::CAPITAL_PROMPT},
                {"role": "assistant", "content": first.text()},
                {"role": "user", "content": "What is the capital of Japan? Answer with one word."},
            ]))?;
            let metrics = json!({"other_ms": other.elapsed.as_millis() as u64, "back_ms": back.elapsed.as_millis() as u64});
            Ok(verdict(reuse_verdict(&back, "tokyo"), logs.to_vec()).metrics(metrics))
        });
    }

    fn chat_checks(&mut self, group: &str, base: &str, model: &str, logs: &[PathBuf]) {
        let chat = format!("{base}/v1/chat/completions");
        let question = json!([{"role": "user", "content": profile::CAPITAL_PROMPT}]);
        self.check(&format!("{group}.chat"), "/v1/chat/completions answers", |s| {
            let (status, reply) = http::post_json(&s.client, &chat, &json!({"model": model, "messages": question, "temperature": 0, "max_tokens": 16}))?;
            Ok(expect_text(status, http::chat_text(&reply), profile::CAPITAL_ANSWER).logs(logs.to_vec()))
        });
        self.check(&format!("{group}.stream"), "/v1/chat/completions streams", |s| {
            let (status, events) = http::post_sse(&s.client, &chat, &json!({"model": model, "messages": question, "temperature": 0, "max_tokens": 16, "stream": true}))?;
            let found = expect_text(status, Some(http::streamed_text(&events)), profile::CAPITAL_ANSWER);
            Ok(if found.outcome == Outcome::Pass && events.last().map(String::as_str) != Some("[DONE]") {
                Found::fail("the stream didn't end with [DONE]")
            } else {
                found
            }
            .logs(logs.to_vec()))
        });
        self.check(&format!("{group}.length"), "a reply cut at max_tokens says so and counts every token", |s| {
            let body = json!({"model": model, "messages": [{"role": "user", "content": profile::LONG_PROMPT}], "temperature": 0, "max_tokens": 8});
            let (status, reply) = http::post_json(&s.client, &chat, &body)?;
            let finish = reply["choices"][0]["finish_reason"].as_str().unwrap_or("?").to_string();
            let tokens = reply["usage"]["completion_tokens"].as_u64();
            Ok(match (status, finish.as_str(), tokens) {
                (200, "length", Some(8)) => Found::pass("finish_reason length, completion_tokens 8"),
                (200, _, _) => Found::fail(format!("finish_reason {finish}, completion_tokens {tokens:?}; expected length and 8")),
                (code, _, _) => Found::fail(format!("HTTP {code}")),
            }
            .logs(logs.to_vec()))
        });
        self.check(&format!("{group}.messages"), "/v1/messages (Anthropic) answers", |s| {
            let body = json!({"model": model, "max_tokens": 16, "temperature": 0, "messages": question});
            let (status, reply) = http::post_json(&s.client, &format!("{base}/v1/messages"), &body)?;
            Ok(expect_text(status, http::messages_text(&reply), profile::CAPITAL_ANSWER).logs(logs.to_vec()))
        });
        self.check(&format!("{group}.responses"), "/v1/responses (OpenAI Responses) answers", |s| {
            let body = json!({"model": model, "input": profile::CAPITAL_PROMPT, "max_output_tokens": 16, "temperature": 0});
            let (status, reply) = http::post_json(&s.client, &format!("{base}/v1/responses"), &body)?;
            Ok(expect_text(status, http::responses_text(&reply), profile::CAPITAL_ANSWER).logs(logs.to_vec()))
        });
    }

    // ---- mlx ---------------------------------------------------------------

    fn mlx(&mut self) {
        if !self.settings.profile.has_mlx() {
            return;
        }
        let model = profile::MLX_TEXT;
        if !self.pull_mlx("mlx.pull", "pull an MLX model", model, profile::MLX_REVISION, "pull-mlx") {
            return;
        }
        self.check("mlx.answer", "a one-shot MLX run answers correctly", |s| {
            let ran = s.run_main("run-mlx", &["run", model, profile::CAPITAL_PROMPT, "--max-tokens", "16"], RUN_LIMIT)?;
            let found = expect_answer(&ran, profile::CAPITAL_ANSWER);
            Ok(if found.outcome == Outcome::Pass && !ran.text().contains("MLX model loaded") {
                Found::fail("answered, but not through MLX: no \"MLX model loaded\" line").logs(ran.logs())
            } else {
                found
            })
        });
        let Some(mut server) = self.start_server("mlx.serve", model, "serve-mlx") else {
            return;
        };
        let base = server.base();
        let logs = server.logs();
        self.check("mlx.cache-hit", "a prompt-cache hit gives the same reply as a cold run", |s| {
            // Long enough to clear the 16-token floor for prefix reuse.
            let body = json!({
                "model": model,
                "messages": [{"role": "user", "content": "List the planets of the solar system in order from the Sun, separated by commas."}],
                "temperature": 0,
                "max_tokens": 32,
            });
            let url = format!("{base}/v1/chat/completions");
            let (s1, cold) = http::post_json(&s.client, &url, &body)?;
            let (s2, warm) = http::post_json(&s.client, &url, &body)?;
            let (cold, warm) = (http::chat_text(&cold), http::chat_text(&warm));
            Ok(match (s1, s2, cold, warm) {
                (200, 200, Some(c), Some(w)) if c == w && !c.is_empty() => Found::pass(format!("both said {:?}", short(&c))),
                (200, 200, Some(c), Some(w)) => Found::fail(format!("cold {:?}, warm {:?}", short(&c), short(&w))),
                (a, b, _, _) => Found::fail(format!("HTTP {a} and {b}")),
            }
            .logs(logs.clone()))
        });
        self.chat_checks("mlx", &base, model, &logs);
        server.stop();

        let mut broken = None;
        self.check("mlx.repair", "a re-pull repairs an MLX model whose files are gone", |s| s.mlx_repair(&mut broken));
        if let Some(broken) = &broken {
            let pull = format!("spindll pull {model} --mlx");
            self.check("mlx.repair-hint", "an MLX model whose files are gone says what fixes it, in run and list", |_| {
                let mut logs = broken.run.logs();
                logs.extend(broken.list.logs());
                Ok(verdict(
                    names_the_fix(broken.run.ok(), &broken.run.text(), &pull)
                        .and_then(|_| marks_missing(&broken.list.stdout, &broken.list.stderr, model))
                        .map(|_| format!("run names `{pull}` and `spindll rm`, and list marks it missing")),
                    logs,
                ))
            });
        }

        self.mlx_vision();
        self.mlx_stop_token();
    }

    /// Pull MLX `model` as check `id`, noting a revision other than the one
    /// the suite was written against.
    fn pull_mlx(&mut self, id: &str, title: &str, model: &str, revision: &str, label: &str) -> bool {
        self.check(id, title, |s| {
            let ran = s.run_main(label, &["pull", model, "--mlx"], PULL_LIMIT)?;
            if !ran.ok() {
                return Ok(Found::fail(ran.failure()).logs(ran.logs()));
            }
            let mut detail = format!("{model} pulled");
            if s.revision(model).as_deref() != Some(revision) {
                detail.push_str(&format!("; revision {}", s.revision(model).as_deref().unwrap_or("?")));
            }
            Ok(Found::pass(detail).logs(ran.logs()))
        })
    }

    /// The MLX copy of SmolVLM. 0.10.0 resized its images to the wrong size,
    /// and MLX's shape error killed the process; its text chats went to the
    /// model as empty turns.
    fn mlx_vision(&mut self) {
        let model = profile::MLX_VISION;
        if !self.pull_mlx("mlx.vision-pull", "pull an MLX vision model", model, profile::MLX_VISION_REVISION, "pull-mlx-vision") {
            return;
        }
        self.check("mlx.vision-image", "an MLX vision model names the colour in an image", |s| {
            let image = s.red_circle()?;
            let ran = s.run_main("run-mlx-vision", &["run", model, profile::IMAGE_PROMPT, "--image", &image, "--max-tokens", "8"], RUN_LIMIT)?;
            Ok(expect_answer(&ran, profile::IMAGE_ANSWER))
        });
        self.check("mlx.vision-text", "an MLX vision model answers a text chat", |s| {
            let ran = s.run_main("run-mlx-vision-text", &["run", model, profile::CAPITAL_PROMPT, "--max-tokens", "8"], RUN_LIMIT)?;
            Ok(expect_answer(&ran, profile::CAPITAL_ANSWER))
        });
    }

    /// gemma-3 ends its turn with `<end_of_turn>`, which its MLX config.json
    /// doesn't name as a stop token. 0.10.0 printed it and talked on to
    /// max_tokens.
    fn mlx_stop_token(&mut self) {
        let model = profile::MLX_STOP;
        if !self.pull_mlx("mlx.stop-pull", "pull an MLX model whose turn ends in its own token", model, profile::MLX_STOP_REVISION, "pull-mlx-stop") {
            return;
        }
        self.check("mlx.stop-token", "an MLX chat stops at the end of its turn", |s| {
            let max = STOP_MAX.to_string();
            let ran = s.run_main("run-mlx-stop", &["run", model, profile::CAPITAL_PROMPT, "--max-tokens", &max], RUN_LIMIT)?;
            if !ran.ok() {
                return Ok(Found::fail(ran.failure()).logs(ran.logs()));
            }
            Ok(verdict(stop_verdict(&proc::answer(&ran.stdout), proc::generation(&ran.text()), STOP_MAX), ran.logs()))
        });
    }

    /// Leaves in `broken` what `run` and `list` said about the broken model.
    fn mlx_repair(&mut self, broken: &mut Option<Broken>) -> Result<Found> {
        let model = profile::MLX_TEXT;
        let dir = model.split('/').fold(self.main()?.store().join("models"), |p, part| p.join(part));
        // Leave every link pointing at nothing, as emptying the HuggingFace
        // cache does. Only the store's links change: the cache keeps its files.
        let mut links = 0;
        for item in fs::read_dir(&dir)? {
            let path = item?.path();
            if !fs::symlink_metadata(&path)?.file_type().is_symlink() {
                continue;
            }
            fs::remove_file(&path)?;
            #[cfg(unix)]
            std::os::unix::fs::symlink(dir.join(".gone").join(path.file_name().unwrap_or_default()), &path)?;
            links += 1;
        }
        if links == 0 {
            return Ok(Found::skip(format!("{} holds no links to break", dir.display())));
        }
        let run = self.run_main("run-mlx-broken", &["run", model, profile::CAPITAL_PROMPT, "--max-tokens", "4"], RUN_LIMIT)?;
        let list = self.run_main("list-mlx-broken", &["list"], QUICK_LIMIT)?;
        let repulled = self.run_main("repull-mlx", &["pull", model, "--mlx"], PULL_LIMIT)?;
        let answer = self.run_main("run-mlx-repaired", &["run", model, profile::CAPITAL_PROMPT, "--max-tokens", "16"], RUN_LIMIT)?;
        let mut logs = run.logs();
        logs.extend(list.logs());
        logs.extend(repulled.logs());
        let ran_ok = run.ok();
        *broken = Some(Broken { run, list });
        if ran_ok {
            return Ok(Found::fail("a run on the broken model succeeded").logs(logs));
        }
        if !repulled.ok() {
            return Ok(Found::fail(format!("the re-pull failed: {}", repulled.failure())).logs(logs));
        }
        let answered = expect_answer(&answer, profile::CAPITAL_ANSWER);
        Ok(if answered.outcome == Outcome::Pass {
            Found::pass(format!("with {links} links left dangling the run failed, and `pull --mlx` fixed it")).logs(logs).logs(answer.logs())
        } else {
            answered.logs(logs)
        })
    }

    // ---- cleanup -----------------------------------------------------------

    fn cleanup(&mut self) {
        if !self.passed("store.pull") {
            return;
        }
        self.check("store.rm", "rm deletes the store entry and keeps the HuggingFace download", |s| {
            let Some(blob) = s.text_blob.clone() else {
                return Ok(Found::skip("the pulled file's cache path is unknown"));
            };
            let name = format!("{} ({})", profile::TEXT.repo, profile::TEXT.quant);
            let rm = s.run_main("rm-text", &["rm", &name], QUICK_LIMIT)?;
            let entry = s.text_entry()?;
            Ok(if !rm.ok() {
                Found::fail(rm.failure())
            } else if fs::symlink_metadata(&entry).is_ok() {
                Found::fail(format!("{} is still there", entry.display()))
            } else if !blob.is_file() {
                Found::fail(format!("rm deleted the HuggingFace cache's file {}", blob.display()))
            } else {
                Found::pass("the entry is gone, the cached download kept")
            }
            .logs(rm.logs()))
        });
    }
}

/// What `run` and `list` said about a model whose files were gone, kept for
/// the checks that read it after the re-pull has fixed the model.
struct Broken {
    run: Ran,
    list: Ran,
}

fn verdict(result: std::result::Result<String, String>, logs: Vec<PathBuf>) -> Found {
    match result {
        Ok(detail) => Found::pass(detail),
        Err(why) => Found::fail(why),
    }
    .logs(logs)
}

/// `Ok` when a failed command's output names both fixes: `pull`, the exact
/// command that downloads the files again, and a `spindll rm`.
fn names_the_fix(succeeded: bool, said: &str, pull: &str) -> std::result::Result<String, String> {
    let lines: Vec<&str> = said.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let quoted = lines.iter().rfind(|l| l.to_lowercase().contains("error")).or(lines.last()).map_or("", |l| l);
    let quoted: String = quoted.chars().take(300).collect();
    if succeeded {
        Err("the command succeeded".into())
    } else if !said.contains(pull) {
        Err(format!("no `{pull}` in: {quoted}"))
    } else if !said.contains("spindll rm ") {
        Err(format!("no `spindll rm` in: {quoted}"))
    } else {
        Ok(format!("it names `{pull}` and `spindll rm`"))
    }
}

/// `Ok` when `spindll list` shows `name` with "missing" for its size and says
/// on stderr what to do about it.
fn marks_missing(stdout: &str, stderr: &str, name: &str) -> std::result::Result<String, String> {
    match stdout.lines().find(|l| l.split("  ").next().map(str::trim) == Some(name)) {
        None => Err(format!("{name} isn't listed")),
        Some(row) if !row.split_whitespace().any(|w| w == "missing") => {
            Err(format!("listed as if nothing had happened: {}", row.trim_end()))
        }
        Some(_) if !stderr.contains("spindll rm") => Err("marked missing, with no line saying what to do".into()),
        Some(_) => Ok(format!("{name} marked missing, with the fix on stderr")),
    }
}

/// One timed chat request.
struct Timed {
    status: u16,
    tokens: u64,
    elapsed: Duration,
}

fn timed_chat(client: &Client, base: &str, model: &str) -> Result<Timed> {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": profile::LONG_PROMPT}],
        "max_tokens": 64,
        "temperature": 0,
    });
    let started = Instant::now();
    let (status, reply) = http::post_json(client, &format!("{base}/v1/chat/completions"), &body)?;
    let elapsed = started.elapsed();
    let tokens = reply["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    Ok(Timed { status, tokens, elapsed })
}

/// The faster of two timed chats: one 64-token chat varies by a fifth from
/// run to run on an RTX 3080.
fn faster(a: Timed, b: Timed) -> Timed {
    let rate = |t: &Timed| t.tokens as f64 / t.elapsed.as_secs_f64().max(f64::MIN_POSITIVE);
    if b.status == 200 && (a.status != 200 || rate(&b) > rate(&a)) { b } else { a }
}

/// The second model next to the first must keep 70% of its speed alone. On
/// an RTX 3080, spilling into system RAM left gemma2:9b 13 to 61% of it, and
/// timing noise alone went down to 77%.
fn pair_verdict(alone: &Timed, paired: &Timed, loaded: &str) -> Found {
    if alone.status != 200 || paired.status != 200 {
        return Found::fail(format!("HTTP {} alone, {} next to the first model", alone.status, paired.status));
    }
    let tok_s = |t: &Timed| t.tokens as f64 / t.elapsed.as_secs_f64();
    let (a, p) = (tok_s(alone), tok_s(paired));
    let detail = format!("{p:.0} tokens/s next to the first model, {a:.0} alone; loaded after: {loaded}");
    let metrics = json!({"alone_tok_s": (a * 10.0).round() / 10.0, "paired_tok_s": (p * 10.0).round() / 10.0});
    if p >= 0.7 * a { Found::pass(detail) } else { Found::fail(detail) }.metrics(metrics)
}

/// Fails only when the first chat took both three times the second and over
/// a second more, which is what compiling on first use looks like.
fn first_request_verdict(first: &Timed, second: &Timed) -> Found {
    if first.status != 200 || second.status != 200 {
        return Found::fail(format!("HTTP {} and {}", first.status, second.status));
    }
    let (a, b) = (first.elapsed.as_millis() as u64, second.elapsed.as_millis() as u64);
    let detail = format!("first {a} ms, then {b} ms");
    let metrics = json!({"first_ms": a, "second_ms": b});
    if a > 3 * b && a > b + 1000 { Found::fail(detail) } else { Found::pass(detail) }.metrics(metrics)
}

/// Tokens per second over the whole request, as a client sees it.
fn speed_verdict(warm: &Timed, floor: f64) -> Found {
    if warm.status != 200 || warm.tokens == 0 {
        return Found::fail(format!("HTTP {}, {} tokens", warm.status, warm.tokens));
    }
    let tok_s = warm.tokens as f64 / warm.elapsed.as_secs_f64();
    let ms = warm.elapsed.as_millis() as u64;
    let detail = format!("{tok_s:.0} tokens/s ({} tokens in {ms} ms), floor {floor}", warm.tokens);
    let metrics = json!({"tok_s": (tok_s * 10.0).round() / 10.0, "completion_tokens": warm.tokens, "elapsed_ms": ms});
    if tok_s >= floor { Found::pass(detail) } else { Found::fail(detail) }.metrics(metrics)
}

/// Two replies that both came back 200 with text.
fn overlap_verdict(a: (u16, Value), b: (u16, Value)) -> std::result::Result<String, String> {
    let said = |(status, reply): &(u16, Value)| match (status, http::chat_text(reply)) {
        (200, Some(text)) if !text.is_empty() => Ok(text),
        (200, _) => Err("HTTP 200 with no text".to_string()),
        (code, _) => Err(format!("HTTP {code}: {}", short(reply["error"]["message"].as_str().unwrap_or("")))),
    };
    match (said(&a), said(&b)) {
        (Ok(x), Ok(y)) => Ok(format!("both answered: {:?} and {:?}", short(&x), short(&y))),
        (x, y) => Err(format!("first: {}; second: {}", x.unwrap_or_else(|e| e), y.unwrap_or_else(|e| e))),
    }
}

/// Room for the one-word answer many times over, so a reply that reaches it
/// didn't stop at the end of its turn.
const STOP_MAX: u64 = 32;

/// A reply that ended its turn: it answers, prints no end-of-turn marker, and
/// stops short of `max` tokens.
fn stop_verdict(reply: &str, generation: Option<proc::Generation>, max: u64) -> std::result::Result<String, String> {
    if reply.contains("<end_of_turn>") {
        return Err(format!("printed <end_of_turn>: {:?}", short(reply)));
    }
    if !reply.to_lowercase().contains(profile::CAPITAL_ANSWER) {
        return Err(format!("expected {:?}, got {:?}", profile::CAPITAL_ANSWER, short(reply)));
    }
    match generation {
        None => Err("no \"generation complete\" line".into()),
        Some(g) if g.completion_tokens >= max => Err(format!("ran to max_tokens ({max}): {:?}", short(reply))),
        Some(g) => Ok(format!("said {:?} in {} tokens", short(reply), g.completion_tokens)),
    }
}

/// `Err` with the reason when `path` isn't a readable GGUF.
fn opens_as_gguf(path: &Path) -> std::result::Result<(), String> {
    use std::io::Read;
    let mut magic = [0u8; 4];
    fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .map_err(|e| format!("{} doesn't open: {e}", path.display()))?;
    if &magic != b"GGUF" {
        return Err(format!("{} isn't a GGUF", path.display()));
    }
    Ok(())
}

/// How the store holds a file: its own copy, or a link into the cache.
fn link_kind(path: &Path) -> &'static str {
    match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_symlink() => "symlink",
        Ok(m) if hard_links(&m) > 1 => "hard link",
        Ok(_) => "file",
        Err(_) => "missing",
    }
}

#[cfg(unix)]
fn hard_links(meta: &fs::Metadata) -> u64 {
    std::os::unix::fs::MetadataExt::nlink(meta)
}

#[cfg(not(unix))]
fn hard_links(_meta: &fs::Metadata) -> u64 {
    1
}

fn files_starting(dir: &Path, prefix: &str) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(prefix))
        .collect();
    names.sort();
    names
}

/// A one-shot run that must succeed with `want` in its reply.
fn expect_answer(ran: &Ran, want: &str) -> Found {
    if !ran.ok() {
        return Found::fail(ran.failure()).logs(ran.logs());
    }
    let reply = proc::answer(&ran.stdout);
    let metrics = proc::generation(&ran.stdout).map_or(json!({}), |g| json!({"tok_s": (g.tok_s() * 10.0).round() / 10.0}));
    if reply.to_lowercase().contains(want) {
        Found::pass(format!("said {:?}", short(&reply))).logs(ran.logs()).metrics(metrics)
    } else {
        Found::fail(format!("expected {want:?}, got {:?}", short(&reply))).logs(ran.logs()).metrics(metrics)
    }
}

/// An HTTP reply that must be 200 with `want` in its text.
fn expect_text(status: u16, text: Option<String>, want: &str) -> Found {
    match (status, text) {
        (200, Some(t)) if t.to_lowercase().contains(want) => Found::pass(format!("said {:?}", short(&t))),
        (200, Some(t)) => Found::fail(format!("expected {want:?}, got {:?}", short(&t))),
        (200, None) => Found::fail("no text in the reply"),
        (code, _) => Found::fail(format!("HTTP {code}")),
    }
}

/// Whether llama.cpp put the model where the profile says it should go.
fn check_placement(ran: &Ran, device: Device, gpu: Option<&str>) -> Found {
    let p = proc::placement(&ran.text());
    let logs = ran.logs();
    if !p.logged() {
        return Found::skip("this binary doesn't log llama.cpp's device lines (spindll 0.10.0-rc.5 and later do)").logs(logs);
    }
    let mut detail = p.describe();
    if let Some(note) = &p.hidden_note {
        detail.push_str(&format!("; {note}"));
    }
    let metrics = json!({"devices": p.devices.iter().map(|(n, d)| format!("{n} ({d})")).collect::<Vec<_>>(), "offloaded": p.offloaded.map(|(a, b)| format!("{a}/{b}"))});
    let wrong = match device.prefix() {
        // On the CPU, llama.cpp may still list a device, but loads no layer on it.
        None => p.offloaded.is_some_and(|(a, _)| a > 0).then(|| "layers went to a GPU".to_string()),
        Some(prefix) => {
            if p.devices.is_empty() {
                Some("no GPU device was used".into())
            } else if let Some((name, _)) = p.devices.iter().find(|(n, _)| !n.starts_with(prefix)) {
                Some(format!("{name} isn't a {} device", device.name()))
            } else if let Some((a, b)) = p.offloaded.filter(|(a, b)| a < b) {
                Some(format!("only {a} of {b} layers went to the GPU"))
            } else {
                gpu.filter(|w| !p.devices.iter().any(|(_, d)| d.contains(w)))
                    .map(|want| format!("no device named {want:?}"))
            }
        }
    };
    match wrong {
        Some(why) => Found::fail(format!("{why}: {detail}")),
        None => Found::pass(detail),
    }
    .logs(logs)
    .metrics(metrics)
}

/// A failed vision check when the image encoder ran somewhere unexpected,
/// else `None`.
fn check_clip(ran: &Ran, device: Device) -> Option<Found> {
    let backend = proc::clip_backend(&ran.text())?;
    let expected = match device {
        Device::Metal => ["mtl", "metal"].iter().any(|p| backend.to_lowercase().starts_with(p)),
        Device::Vulkan => backend.starts_with("Vulkan"),
        Device::Cuda => backend.starts_with("CUDA"),
        Device::Cpu => backend.eq_ignore_ascii_case("cpu"),
    };
    (!expected).then(|| Found::fail(format!("the image encoder ran on {backend}")).logs(ran.logs()))
}

/// The first 60 characters of a reply, on one line.
fn short(text: &str) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() > 60 { flat.chars().take(57).collect::<String>() + "..." } else { flat }
}

/// One chat request, as the prefix checks send it.
struct Asked {
    status: u16,
    reply: Value,
    elapsed: Duration,
}

impl Asked {
    fn tokens(&self) -> (u64, u64) {
        let usage = &self.reply["usage"];
        (usage["prompt_tokens"].as_u64().unwrap_or(0), usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0))
    }

    fn text(&self) -> String {
        http::chat_text(&self.reply).unwrap_or_default()
    }
}

/// About 1,200 tokens of notes that every prefix check sends first.
fn long_system_prompt() -> String {
    let mut prompt = String::from("You are a quiz assistant. Answer with one word. Background notes:\n");
    for i in 1..=40 {
        prompt.push_str(&format!(
            "Note {i}: card {i} in the archive lists a city, a river and a year, and was checked twice before filing.\n"
        ));
    }
    prompt
}

/// About 1,200 tokens of other notes, for a chat that shares nothing with
/// [`long_system_prompt`]'s past the chat template's opening.
fn other_system_prompt() -> String {
    let mut prompt = String::from("Reply with the name of one metal. Inventory sheet:\n");
    for i in 1..=40 {
        prompt.push_str(&format!("Shelf {i}: bin {i} holds bolts, washers and a spare hinge, counted every Monday.\n"));
    }
    prompt
}

/// A reply that answers with `want` and reused at least 80% of its prompt,
/// which the shared system prompt makes up.
fn reuse_verdict(asked: &Asked, want: &str) -> std::result::Result<String, String> {
    if asked.status != 200 {
        return Err(format!("HTTP {}", asked.status));
    }
    let (prompt, cached) = asked.tokens();
    let text = asked.text();
    if !text.to_lowercase().contains(want) {
        return Err(format!("expected {want:?}, got {:?}", short(&text)));
    }
    if cached * 10 < prompt * 8 {
        return Err(format!("reused {cached} of {prompt} prompt tokens"));
    }
    Ok(format!("reused {cached} of {prompt} prompt tokens, said {:?}", short(&text)))
}

/// A repeat that reused all its prompt but the last token and said what the
/// request before it said.
fn repeat_verdict(before: &Asked, again: &Asked) -> std::result::Result<String, String> {
    if before.status != 200 || again.status != 200 {
        return Err(format!("HTTP {} and {}", before.status, again.status));
    }
    let (prompt, cached) = again.tokens();
    if cached + 1 != prompt {
        return Err(format!("reused {cached} of {prompt} prompt tokens, not all but one"));
    }
    if again.text() != before.text() || again.text().is_empty() {
        return Err(format!("said {:?}, then {:?}", short(&before.text()), short(&again.text())));
    }
    Ok(format!("reused {cached} of {prompt} prompt tokens, said {:?} both times", short(&again.text())))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIST: &str = "\
MODEL                                      FMT         SIZE  ARCH     DESCRIPTION
--------------------------------------------------------------------------------
Qwen/Qwen2.5-0.5B-Instruct-GGUF (q4_k_m)   gguf     missing  qwen2    Qwen2.5 0.5B Instruct
smollm:135m                                gguf     91.7 MB  llama    SmolLM 135M
";

    #[test]
    fn reads_a_missing_mark_and_its_hint() {
        let qwen = "Qwen/Qwen2.5-0.5B-Instruct-GGUF (q4_k_m)";
        let hint = "\nmissing: the files are gone. `spindll run <name>` prints the command that \
                    downloads them again; `spindll rm <name>` drops the model.\n";
        assert!(marks_missing(LIST, hint, qwen).is_ok());
        assert!(marks_missing(LIST, "", qwen).unwrap_err().contains("no line saying what to do"));
        assert!(marks_missing(LIST, hint, "smollm:135m").unwrap_err().contains("as if nothing had happened"));
        assert!(marks_missing(LIST, hint, "other:1b").unwrap_err().contains("isn't listed"));
    }

    fn timed(ms: u64, tokens: u64) -> Timed {
        Timed { status: 200, tokens, elapsed: Duration::from_millis(ms) }
    }

    #[test]
    fn a_first_chat_that_compiles_fails_and_noise_passes() {
        // rc.6 on an RTX 3080 with gemma-3-4b: compiling on first use.
        assert_eq!(first_request_verdict(&timed(4608, 43), &timed(362, 43)).outcome, Outcome::Fail);
        // Metal: a little slower first, not a compile.
        assert_eq!(first_request_verdict(&timed(454, 49), &timed(406, 49)).outcome, Outcome::Pass);
        // Three times as slow, but under a second more.
        assert_eq!(first_request_verdict(&timed(900, 64), &timed(250, 64)).outcome, Outcome::Pass);
    }

    #[test]
    fn speed_is_warm_tokens_over_the_whole_request() {
        assert_eq!(speed_verdict(&timed(400, 64), 150.0).outcome, Outcome::Pass); // 160 tokens/s
        assert_eq!(speed_verdict(&timed(500, 64), 150.0).outcome, Outcome::Fail); // 128 tokens/s
        assert_eq!(speed_verdict(&timed(100, 0), 5.0).outcome, Outcome::Fail);
    }

    #[test]
    fn a_second_model_keeps_most_of_its_speed_alone() {
        let alone = timed(700, 64); // 91 tokens/s
        assert_eq!(pair_verdict(&alone, &timed(800, 64), "[]").outcome, Outcome::Pass); // 80 tokens/s
        assert_eq!(pair_verdict(&alone, &timed(950, 64), "[]").outcome, Outcome::Pass); // 67 tokens/s, 74%
        assert_eq!(pair_verdict(&alone, &timed(1200, 64), "[]").outcome, Outcome::Fail); // 53 tokens/s
        let refused = Timed { status: 500, ..timed(10, 0) };
        assert_eq!(pair_verdict(&alone, &refused, "[]").outcome, Outcome::Fail);
    }

    #[test]
    fn the_faster_of_two_chats_counts() {
        assert_eq!(faster(timed(700, 64), timed(600, 64)).elapsed, timed(600, 64).elapsed);
        assert_eq!(faster(timed(600, 64), timed(700, 64)).elapsed, timed(600, 64).elapsed);
        // A failed chat never counts as the faster one.
        let refused = Timed { status: 500, ..timed(10, 64) };
        assert_eq!(faster(timed(700, 64), refused).status, 200);
    }

    #[test]
    fn both_overlapping_chats_must_answer() {
        let ok = (200, json!({"choices": [{"message": {"content": "1, 2, 3"}}]}));
        let refused = (500, json!({"error": {"message": "decode error: Decode Error -1: n_tokens == 0"}}));
        assert!(overlap_verdict(ok.clone(), ok.clone()).is_ok());
        let why = overlap_verdict(ok, refused.clone()).unwrap_err();
        assert!(why.contains("HTTP 500") && why.contains("n_tokens == 0"), "{why}");
        assert!(overlap_verdict(refused.clone(), refused).is_err());
    }

    #[test]
    fn a_reply_that_talks_past_its_turn_fails() {
        let tokens = |n| Some(proc::Generation { prompt_tokens: 0, completion_tokens: n, elapsed_ms: 100 });
        assert!(stop_verdict("Paris", tokens(1), STOP_MAX).is_ok());
        // 0.10.0 with gemma-3-1b on MLX.
        let printed = "Paris<end_of_turn><end_of_turn>people tried and true.<end_of_turn>";
        assert!(stop_verdict(printed, tokens(32), STOP_MAX).unwrap_err().contains("<end_of_turn>"));
        assert!(stop_verdict("Paris, and then more words", tokens(32), STOP_MAX).unwrap_err().contains("max_tokens"));
        assert!(stop_verdict("London", tokens(2), STOP_MAX).unwrap_err().contains("expected"));
        assert!(stop_verdict("Paris", None, STOP_MAX).is_err());
    }

    #[test]
    fn wants_both_fixes_named() {
        let pull = "spindll pull Qwen/Qwen2.5-0.5B-Instruct-GGUF --gguf --quant q4_k_m";
        let said = format!(
            "Error: the files for Qwen/Qwen2.5-0.5B-Instruct-GGUF (q4_k_m) are gone (/x): run `{pull}` to download \
             them again, or `spindll rm \"Qwen/Qwen2.5-0.5B-Instruct-GGUF (q4_k_m)\"` to drop the model"
        );
        assert!(names_the_fix(false, &said, pull).is_ok());
        assert_eq!(names_the_fix(true, &said, pull).unwrap_err(), "the command succeeded");
        let rc5 = "Error: model file missing: /x/qwen2.5-0.5b-instruct-q4_k_m.gguf";
        assert!(names_the_fix(false, rc5, pull).unwrap_err().contains("model file missing"));
    }

    fn asked(prompt: u64, cached: Option<u64>, text: &str) -> Asked {
        let mut usage = json!({"prompt_tokens": prompt});
        if let Some(cached) = cached {
            usage["prompt_tokens_details"] = json!({"cached_tokens": cached});
        }
        Asked {
            status: 200,
            reply: json!({"choices": [{"message": {"content": text}}], "usage": usage}),
            elapsed: Duration::from_millis(30),
        }
    }

    #[test]
    fn a_second_question_must_reuse_the_shared_system_prompt() {
        assert!(reuse_verdict(&asked(1210, Some(1190), "Tokyo"), "tokyo").is_ok());
        // 0.10.0: no reuse, no details.
        assert!(reuse_verdict(&asked(1210, None, "Tokyo"), "tokyo").unwrap_err().contains("reused 0 of 1210"));
        assert!(reuse_verdict(&asked(1210, Some(1190), "Kyoto"), "tokyo").unwrap_err().contains("expected"));
    }

    #[test]
    fn a_repeat_must_reuse_all_but_one_token_and_say_the_same() {
        let before = asked(1205, Some(1180), "Paris");
        assert!(repeat_verdict(&before, &asked(1205, Some(1204), "Paris")).is_ok());
        assert!(repeat_verdict(&before, &asked(1205, Some(1180), "Paris")).unwrap_err().contains("not all but one"));
        assert!(repeat_verdict(&before, &asked(1205, Some(1204), "Lyon")).unwrap_err().contains("then"));
    }
}
