//! Private web search: SearXNG, installed on request into Scoobert's data folder with uv and a Python of its own.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use tokio_util::sync::CancellationToken;

use crate::i18n::{tr, trf};
use crate::llama::cuda::{Asset, fetch, unpack};
use crate::paths;
use crate::util::{Cancelled, random_hex};

const UV_VERSION: &str = "0.13.15";
const SEARXNG_COMMIT: &str = "24d2ed53d4df3d2693700beae5c2db3a610e67e3";
const SEARXNG_DATE: &str = "2026.12.12";
/// GitHub publishes no checksum for a commit's archive, so the one Scoobert was tested with is kept here.
const SEARXNG_SHA256: &str = "cdc14424cdec78e624d4e2cd3748d147630c110073f6ad678af0a2435549415a";
const PYTHON_VERSION: &str = "3.12";
/// The steps `install` reports progress over.
pub const STEPS: u32 = 4;
/// About what uv, Python, SearXNG and its packages download together.
pub const DOWNLOAD_BYTES: u64 = 70_000_000;
const DISK_BYTES: u64 = 400_000_000;
const START_TIMEOUT: Duration = Duration::from_secs(60);
/// The running server, its address, and the contact it started with.
static RUNNING: LazyLock<tokio::sync::Mutex<Option<(tokio::process::Child, String, String)>>> = LazyLock::new(|| tokio::sync::Mutex::new(None));

/// The contact as SearXNG takes it: a web address, or an email address as a mailto link.
pub fn contact_url(contact: &str) -> Option<String> {
    let contact = contact.trim();
    if contact.is_empty() || contact.chars().any(char::is_control) {
        return None;
    }
    if contact.starts_with("http://") || contact.starts_with("https://") || contact.starts_with("mailto:") {
        Some(contact.to_string())
    } else if contact.contains('@') && !contact.contains(char::is_whitespace) {
        Some(format!("mailto:{contact}"))
    } else {
        None
    }
}

/// SearXNG's own defaults with JSON results on, listening only on this computer, without the engines that need Tor, and with the user's contact.
fn settings(contact_url: &str) -> String {
    // A JSON string is also a valid YAML string, so the contact cannot break out of its field.
    let contact = serde_json::to_string(contact_url).unwrap_or_default();
    format!(
        "use_default_settings:\n  engines:\n    remove:\n      - ahmia\n      - torch\ngeneral:\n  instance_name: \"Scoobert\"\n  contact_url: {contact}\nsearch:\n  formats: [html, json]\nserver:\n  bind_address: \"127.0.0.1\"\n  limiter: false\n  public_instance: false\n  image_proxy: false\n"
    )
}

fn dir() -> PathBuf {
    paths::get().data.join("searxng")
}

fn pid_file() -> PathBuf {
    dir().join("searxng.pid")
}

fn python() -> PathBuf {
    dir().join("venv").join("bin").join("python")
}

/// The uv build for this system; SearXNG does not support Windows, so it has none here.
fn uv_asset() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Some("uv-x86_64-unknown-linux-gnu.tar.gz"),
        ("linux", "aarch64") => Some("uv-aarch64-unknown-linux-gnu.tar.gz"),
        ("macos", "aarch64") => Some("uv-aarch64-apple-darwin.tar.gz"),
        ("macos", "x86_64") => Some("uv-x86_64-apple-darwin.tar.gz"),
        _ => None,
    }
}

/// Whether Scoobert can install private search on this system.
pub fn supported() -> bool {
    uv_asset().is_some()
}

/// Whether private search finished installing.
pub fn installed() -> bool {
    dir().join("READY").is_file()
}

/// Installs private search, replacing any earlier copy, and reports the steps done out of `STEPS`.
pub async fn install(cancel: &CancellationToken, on_progress: impl Fn(u32)) -> anyhow::Result<()> {
    let Some(uv_name) = uv_asset() else { bail!(tr("Private search does not run on this system.")) };
    if let Some(free) = crate::sys::free_space(&paths::get().data)
        && free < DISK_BYTES
    {
        bail!(trf(
            "Private search needs about {need} of disk space, and {free} is free.",
            &[("need", &crate::util::gb(DISK_BYTES)), ("free", &crate::util::gb(free))]
        ));
    }
    stop().await;
    remove()?;
    // The Python environment records its folder, so it is built in place and removed whole if any step fails.
    let result = install_into(&dir(), uv_name, cancel, on_progress).await;
    if result.is_err() {
        let _ = remove();
    }
    result
}

async fn install_into(dir: &Path, uv_name: &str, cancel: &CancellationToken, on_progress: impl Fn(u32)) -> anyhow::Result<()> {
    let downloads = dir.join("download");
    std::fs::create_dir_all(&downloads)?;
    let http = reqwest::Client::builder().user_agent(concat!("Scoobert/", env!("CARGO_PKG_VERSION"))).build()?;
    let release: serde_json::Value = http
        .get(format!("https://api.github.com/repos/astral-sh/uv/releases/tags/{UV_VERSION}"))
        .send()
        .await
        .context(tr("Could not reach GitHub."))?
        .error_for_status()?
        .json()
        .await?;
    let found = release["assets"].as_array().into_iter().flatten().find(|a| a["name"] == uv_name).context("uv has no download for this system")?;
    let uv = Asset {
        name: uv_name.to_string(),
        url: found["browser_download_url"].as_str().filter(|u| u.starts_with("https://github.com/")).context("The download has no address")?.to_string(),
        size: found["size"].as_u64().unwrap_or(0),
        sha256: Some(found["digest"].as_str().and_then(|d| d.strip_prefix("sha256:")).context("uv's download has no published checksum")?.to_lowercase()),
    };
    let archive = downloads.join(uv_name);
    fetch(&http, &uv, &archive, cancel, |_| {}).await?;
    unpack(&archive, &downloads)?;
    let uv_exe = find_file(&downloads, "uv").context("The download holds no uv")?;
    on_progress(1);

    let source = Asset {
        name: "searxng.tar.gz".into(),
        url: format!("https://codeload.github.com/searxng/searxng/tar.gz/{SEARXNG_COMMIT}"),
        size: 0,
        sha256: Some(SEARXNG_SHA256.into()),
    };
    let archive = downloads.join(&source.name);
    fetch(&http, &source, &archive, cancel, |_| {}).await?;
    let unpacked = downloads.join("searxng");
    std::fs::create_dir_all(&unpacked)?;
    unpack(&archive, &unpacked)?;
    let top = std::fs::read_dir(&unpacked)?.flatten().map(|e| e.path()).find(|p| p.join("searx").is_dir()).context("The download holds no SearXNG")?;
    std::fs::rename(&top, dir.join("src"))?;
    // SearXNG reads its version from git, which an archive lacks, so it gets the file SearXNG's own packaging writes.
    std::fs::write(
        dir.join("src").join("searx").join("version_frozen.py"),
        format!(
            "VERSION_STRING = \"{SEARXNG_DATE}+{short}\"\nVERSION_TAG = \"{SEARXNG_DATE}+{short}\"\nDOCKER_TAG = \"{SEARXNG_DATE}-{short}\"\nGIT_URL = \"https://github.com/searxng/searxng\"\nGIT_BRANCH = \"master\"\n",
            short = &SEARXNG_COMMIT[..8]
        ),
    )?;
    on_progress(2);

    let mut venv = uv_command(&uv_exe, dir);
    venv.args(["venv", "--quiet", "--python", PYTHON_VERSION, "--python-preference", "only-managed"]).arg(dir.join("venv"));
    run(venv, cancel).await.context(tr("Could not install Python for private search."))?;
    on_progress(3);

    let mut packages = uv_command(&uv_exe, dir);
    packages.args(["pip", "install", "--quiet", "--python"]).arg(python()).arg("-r").arg(dir.join("src").join("requirements.txt"));
    run(packages, cancel).await.context(tr("Could not install SearXNG's packages."))?;
    let _ = std::fs::remove_dir_all(&downloads);
    let _ = std::fs::remove_dir_all(dir.join("cache"));
    std::fs::write(dir.join("READY"), format!("SearXNG {SEARXNG_COMMIT} with uv {UV_VERSION}\n"))?;
    on_progress(4);
    Ok(())
}

/// uv keeps its Python, its cache and its settings inside `dir`, so nothing lands elsewhere on the computer.
fn uv_command(uv: &Path, dir: &Path) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(uv);
    cmd.env("UV_PYTHON_INSTALL_DIR", dir.join("python"))
        .env("UV_CACHE_DIR", dir.join("cache"))
        .env("UV_NO_CONFIG", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    cmd
}

async fn run(mut cmd: tokio::process::Command, cancel: &CancellationToken) -> anyhow::Result<()> {
    let child = cmd.spawn().context("Could not start uv")?;
    let out = tokio::select! {
        out = child.wait_with_output() => out?,
        _ = cancel.cancelled() => return Err(Cancelled.into()),
    };
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let lines: Vec<&str> = err.lines().filter(|l| !l.trim().is_empty()).collect();
        bail!("{}", lines[lines.len().saturating_sub(3)..].join("\n"));
    }
    Ok(())
}

fn find_file(root: &Path, name: &str) -> Option<PathBuf> {
    for entry in std::fs::read_dir(root).ok()?.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_file(&path, name) {
                return Some(found);
            }
        } else if entry.file_name() == name {
            return Some(path);
        }
    }
    None
}

/// The address of the running private search, which starts on the first search with the user's contact and runs until Scoobert closes.
pub async fn address(contact: &str) -> anyhow::Result<String> {
    let Some(contact) = contact_url(contact) else {
        bail!("private search needs the user's contact, an email or web address they set in Scoobert's settings");
    };
    let mut running = RUNNING.lock().await;
    if let Some((child, url, started_with)) = running.as_mut()
        && matches!(child.try_wait(), Ok(None))
    {
        if *started_with == contact {
            return Ok(url.clone());
        }
        let _ = child.kill().await;
    }
    *running = None;
    kill_orphan();
    let dir = dir();
    std::fs::write(dir.join("settings.yml"), settings(&contact))?;
    let port = std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    let log = std::fs::File::create(dir.join("searxng.log"))?;
    let mut cmd = tokio::process::Command::new(python());
    cmd.args(["-m", "searx.webapp"])
        .current_dir(dir.join("src"))
        .env("SEARXNG_SETTINGS_PATH", dir.join("settings.yml"))
        .env("SEARXNG_SECRET", random_hex(32))
        .env("SEARXNG_PORT", port.to_string())
        .env("SEARXNG_BIND_ADDRESS", "127.0.0.1")
        .stdin(Stdio::null())
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log))
        .kill_on_drop(true);
    let mut child = cmd.spawn().context("Could not start private search")?;
    if let Some(pid) = child.id() {
        let _ = std::fs::write(pid_file(), pid.to_string());
    }
    let url = format!("http://127.0.0.1:{port}");
    let http = reqwest::Client::new();
    let start = Instant::now();
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            bail!("private search stopped while it started ({status}): {}", last_log_lines());
        }
        if http.get(format!("{url}/healthz")).timeout(Duration::from_secs(2)).send().await.is_ok_and(|r| r.status().is_success()) {
            break;
        }
        if start.elapsed() > START_TIMEOUT {
            let _ = child.kill().await;
            bail!("private search did not start within {} seconds", START_TIMEOUT.as_secs());
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    *running = Some((child, url.clone(), contact));
    Ok(url)
}

/// Stops private search, as Scoobert does when it closes.
pub async fn stop() {
    if let Some((mut child, _, _)) = RUNNING.lock().await.take() {
        let _ = child.kill().await;
    }
    let _ = std::fs::remove_file(pid_file());
}

/// Removes private search; the caller stops it first.
pub fn remove() -> anyhow::Result<()> {
    let dir = dir();
    if dir.exists() {
        std::fs::remove_dir_all(&dir).with_context(|| trf("Could not remove {path}", &[("path", &dir.display())]))?;
    }
    Ok(())
}

/// Stops a private search left running by a Scoobert that crashed.
fn kill_orphan() {
    let Ok(text) = std::fs::read_to_string(pid_file()) else { return };
    let _ = std::fs::remove_file(pid_file());
    if text.trim().parse::<u32>().is_ok_and(|pid| crate::sys::kill_if_named(pid, "python")) {
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn last_log_lines() -> String {
    let text = std::fs::read_to_string(dir().join("searxng.log")).unwrap_or_default();
    let lines: Vec<&str> = text.lines().filter(|l| l.contains("ERROR") || l.contains("Error")).collect();
    lines[lines.len().saturating_sub(3)..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_contact_becomes_a_web_or_mailto_address() {
        assert_eq!(contact_url(" me@example.com ").as_deref(), Some("mailto:me@example.com"));
        assert_eq!(contact_url("https://example.com/me").as_deref(), Some("https://example.com/me"));
        assert_eq!(contact_url("mailto:me@example.com").as_deref(), Some("mailto:me@example.com"));
        for bad in ["", "   ", "just a name", "me @example.com", "me@example.com\nserver:\n  limiter: true"] {
            assert_eq!(contact_url(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn the_contact_stays_inside_its_settings_field() {
        let yaml = settings("https://example.com/\"a\": b");
        assert!(yaml.contains("  contact_url: \"https://example.com/\\\"a\\\": b\"\n"));
        assert!(yaml.contains("  formats: [html, json]\n") && yaml.contains("  bind_address: \"127.0.0.1\"\n"));
    }
}
