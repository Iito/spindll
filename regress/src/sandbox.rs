// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! Throwaway homes, so a run never reads or writes the real store.
//!
//! spindll keeps its store in `~/.spindll` and finds the HuggingFace cache at
//! `~/.cache/huggingface`, both from HOME (or USERPROFILE), and its server
//! lockfile in the temp dir. A sandbox points all three somewhere new. Its
//! HuggingFace cache is a link to the real one, so a pull reuses what is
//! already downloaded and caches anything new where the user's own pulls will
//! find it; or a private, empty cache, for checks that scan the whole cache.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use anyhow::{Context, Result, bail, ensure};

/// Written into every sandbox; removal refuses a directory without it.
const MARKER: &str = ".regress-sandbox";

pub struct Sandbox {
    pub root: PathBuf,
    pub home: PathBuf,
    pub tmp: PathBuf,
    pub hf_home: PathBuf,
    /// The link to the real HuggingFace cache, removed before anything else.
    hf_link: Option<PathBuf>,
}

impl Sandbox {
    /// A fresh sandbox named `name` under `out`, its HuggingFace cache linked
    /// to `shared_hf`, or private and empty when that is `None`.
    pub fn create(out: &Path, name: &str, shared_hf: Option<&Path>) -> Result<Sandbox> {
        let root = out.join(format!("sandbox-{name}"));
        if root.exists() {
            remove_tree(out, &root)?;
        }
        let home = root.join("home");
        let tmp = root.join("tmp");
        fs::create_dir_all(home.join(".cache"))?;
        fs::create_dir_all(&tmp)?;
        fs::write(root.join(MARKER), "a regress sandbox: safe to delete\n")?;
        let hf_home = home.join(".cache").join("huggingface");
        let hf_link = match shared_hf {
            Some(real) => {
                fs::create_dir_all(real.join("hub"))
                    .with_context(|| format!("creating {}", real.display()))?;
                link_dir(real, &hf_home)?;
                Some(hf_home.clone())
            }
            None => {
                fs::create_dir_all(hf_home.join("hub"))?;
                None
            }
        };
        Ok(Sandbox { root, home, tmp, hf_home, hf_link })
    }

    pub fn store(&self) -> PathBuf {
        self.home.join(".spindll")
    }

    pub fn hub(&self) -> PathBuf {
        self.hf_home.join("hub")
    }

    pub fn lockfile(&self) -> PathBuf {
        self.tmp.join("spindll.lock")
    }

    /// Point a spindll process at this sandbox.
    pub fn apply(&self, cmd: &mut Command) {
        cmd.env("HOME", &self.home)
            .env("USERPROFILE", &self.home)
            // The server's lockfile lives in the temp dir: without these, a
            // sandboxed server would overwrite the lockfile of a real one.
            .env("TMPDIR", &self.tmp)
            .env("TMP", &self.tmp)
            .env("TEMP", &self.tmp)
            // hf-hub finds its cache by itself, and on Windows not from
            // USERPROFILE: name it, so downloads land where spindll looks.
            .env("HF_HOME", &self.hf_home)
            // The checks read spindll's INFO lines, whatever RUST_LOG says.
            .env("RUST_LOG", "spindll=info")
            .env("NO_COLOR", "1");
    }

    /// Delete the sandbox. The link to the real HuggingFace cache goes first,
    /// so nothing below it is ever touched.
    pub fn remove(self, out: &Path) -> Result<()> {
        if let Some(link) = &self.hf_link {
            unlink_dir(link)?;
        }
        remove_tree(out, &self.root)
    }
}

/// `remove_dir_all`, only for a sandbox under `out`. It doesn't follow
/// symlinks or junctions: the store's links into the cache are removed, not
/// what they point to.
fn remove_tree(out: &Path, root: &Path) -> Result<()> {
    ensure!(
        root.starts_with(out) && root.join(MARKER).is_file(),
        "refusing to delete {}: not a regress sandbox",
        root.display()
    );
    let link = root.join("home").join(".cache").join("huggingface");
    if is_link(&link) {
        unlink_dir(&link)?;
    }
    fs::remove_dir_all(root).with_context(|| format!("deleting {}", root.display()))
}

fn is_link(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink() || is_junction(path))
}

#[cfg(unix)]
fn link_dir(target: &Path, link: &Path) -> Result<()> {
    std::os::unix::fs::symlink(target, link)
        .with_context(|| format!("linking {} to {}", link.display(), target.display()))
}

#[cfg(windows)]
fn link_dir(target: &Path, link: &Path) -> Result<()> {
    junction(target, link)
}

/// A directory junction: unlike a directory symlink, it needs no privilege.
#[cfg_attr(not(windows), allow(dead_code))]
fn junction(target: &Path, link: &Path) -> Result<()> {
    let status = Command::new("cmd")
        .arg("/C")
        .arg("mklink")
        .arg("/J")
        .arg(backslashed(link))
        .arg(backslashed(target))
        .stdout(std::process::Stdio::null())
        .status()
        .context("running mklink")?;
    if !status.success() {
        bail!("mklink /J {} {} failed", link.display(), target.display());
    }
    Ok(())
}

/// `path` with each `/` turned into `\`. Windows takes either separator, but
/// cmd reads `/` as the start of a switch: given `--hf-home C:/Users/me/...`,
/// mklink stopped at `Invalid switch - "Users".` A path that isn't Unicode
/// is passed on as it is.
#[cfg_attr(not(windows), allow(dead_code))]
fn backslashed(path: &Path) -> OsString {
    match path.to_str() {
        Some(s) => s.replace('/', "\\").into(),
        None => path.as_os_str().to_owned(),
    }
}

/// Whether `path` is a Windows junction. `symlink_metadata` reports a
/// junction as a directory, so ask `read_link`, which only answers for links.
fn is_junction(path: &Path) -> bool {
    cfg!(windows) && fs::read_link(path).is_ok()
}

/// Remove a directory link without touching what it points to: a symlink is
/// a file on Unix, a junction is an empty directory to Windows.
fn unlink_dir(link: &Path) -> Result<()> {
    let removed = if cfg!(windows) { fs::remove_dir(link) } else { fs::remove_file(link) };
    removed.with_context(|| format!("removing the link {}", link.display()))
}

/// The real store and lockfile as the run found them, to show the run left
/// them alone.
pub struct RealState {
    files: Vec<(PathBuf, Option<(u64, SystemTime)>)>,
}

impl RealState {
    pub fn capture(real_home: &Path) -> RealState {
        let files = [
            real_home.join(".spindll").join("registry.json"),
            std::env::temp_dir().join("spindll.lock"),
        ]
        .into_iter()
        .map(|path| {
            let seen = fs::metadata(&path).ok().and_then(|m| Some((m.len(), m.modified().ok()?)));
            (path, seen)
        })
        .collect();
        RealState { files }
    }

    /// The real files that changed between `self` and `later`.
    pub fn changed(&self, later: &RealState) -> Vec<String> {
        self.files
            .iter()
            .zip(&later.files)
            .filter(|((_, before), (_, after))| before != after)
            .map(|((path, _), _)| path.display().to_string())
            .collect()
    }

    pub fn describe(&self) -> String {
        self.files
            .iter()
            .map(|(path, seen)| match seen {
                Some((len, _)) => format!("{} ({len} bytes)", path.display()),
                None => format!("{} (absent)", path.display()),
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::Sandbox;

    #[test]
    fn removal_keeps_what_the_cache_link_points_to() {
        let out = std::env::temp_dir().join(format!("regress-sandbox-test-{}", std::process::id()));
        let real = out.join("real-hf");
        std::fs::create_dir_all(real.join("hub")).unwrap();
        std::fs::write(real.join("hub").join("blob"), b"keep me").unwrap();
        let sandbox = Sandbox::create(&out, "t", Some(&real)).unwrap();
        // Through the link, as a pull would.
        assert!(sandbox.hub().join("blob").is_file());
        // A store file linking into the cache, as spindll makes them.
        std::fs::create_dir_all(sandbox.store()).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(real.join("hub").join("blob"), sandbox.store().join("entry")).unwrap();
        sandbox.remove(&out).unwrap();
        assert_eq!(std::fs::read(real.join("hub").join("blob")).unwrap(), b"keep me");
        assert!(!out.join("sandbox-t").exists());
        std::fs::remove_dir_all(&out).unwrap();
    }

    #[test]
    fn mklink_gets_backslashes() {
        assert_eq!(super::backslashed(Path::new("C:/Users/me/.cache/huggingface")), r"C:\Users\me\.cache\huggingface");
        assert_eq!(super::backslashed(Path::new(r"C:/out\sandbox-main\home")), r"C:\out\sandbox-main\home");
        assert_eq!(super::backslashed(Path::new(r"C:\Users\me")), r"C:\Users\me");
    }

    /// The cache given as `--hf-home C:/...`, which stopped every check on
    /// Windows.
    #[cfg(windows)]
    #[test]
    fn links_a_cache_written_with_forward_slashes() {
        let out = std::env::temp_dir().join(format!("regress-slash-test-{}", std::process::id()));
        let real = out.join("real-hf");
        std::fs::create_dir_all(real.join("hub")).unwrap();
        std::fs::write(real.join("hub").join("blob"), b"keep me").unwrap();
        let slashed = std::path::PathBuf::from(real.to_str().unwrap().replace('\\', "/"));
        let sandbox = Sandbox::create(&out, "s", Some(&slashed)).unwrap();
        assert!(sandbox.hub().join("blob").is_file());
        sandbox.remove(&out).unwrap();
        assert_eq!(std::fs::read(real.join("hub").join("blob")).unwrap(), b"keep me");
        std::fs::remove_dir_all(&out).unwrap();
    }

    #[test]
    fn refuses_to_delete_what_it_did_not_create() {
        let out = std::env::temp_dir().join(format!("regress-refuse-test-{}", std::process::id()));
        let stranger = out.join("sandbox-x");
        std::fs::create_dir_all(&stranger).unwrap();
        assert!(super::remove_tree(&out, &stranger).is_err());
        assert!(stranger.exists());
        std::fs::remove_dir_all(&out).unwrap();
    }
}
