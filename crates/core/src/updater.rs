use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const GITHUB_REPO: &str = "dhyey2075/lynx";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateInfo {
    pub current_version: String,
    pub latest_version: String,
    pub update_available: bool,
    pub asset_name: Option<String>,
    pub download_url: Option<String>,
    pub asset_size_bytes: u64,
    pub release_url: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateDownloadProgress {
    pub downloaded: u64,
    pub total: u64,
    pub stage: String, // "downloading" | "installing" | "error"
    pub message: String,
}

#[derive(Deserialize)]
struct GhRelease {
    tag_name: String,
    html_url: String,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

fn tls_agent(timeout_secs: u64) -> ureq::Agent {
    let tls_config = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::NativeTls)
        .root_certs(ureq::tls::RootCerts::WebPki)
        .build();
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .http_status_as_error(true)
        .tls_config(tls_config)
        .build()
        .new_agent()
}

/// Parse a version string like `"v0.1.3"` or `"0.1.3"` into `(major, minor, patch)`.
pub fn parse_semver(raw: &str) -> Option<(u64, u64, u64)> {
    let s = raw.trim().trim_start_matches(['v', 'V']);
    let core = s.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    Some((major, minor, patch))
}

pub fn is_newer_version(current: &str, latest: &str) -> bool {
    match (parse_semver(current), parse_semver(latest)) {
        (Some(c), Some(l)) => l > c,
        _ => false,
    }
}

/// Query GitHub Releases for the latest stable Lynx release.
pub fn check_for_update() -> Result<UpdateInfo> {
    let url = format!("https://api.github.com/repos/{GITHUB_REPO}/releases/latest");
    let agent = tls_agent(10);
    let resp = agent
        .get(&url)
        .header("Accept", "application/vnd.github+json")
        .header("User-Agent", format!("lynx/{CURRENT_VERSION}"))
        .call()
        .map_err(|e| anyhow!("Failed to check for updates: {e}"))?;

    let body = resp
        .into_body()
        .read_to_string()
        .context("Failed to read GitHub release response")?;
    let release: GhRelease =
        serde_json::from_str(&body).context("Failed to parse GitHub release JSON")?;

    let latest_clean = release.tag_name.trim_start_matches(['v', 'V']).to_string();
    let update_available = is_newer_version(CURRENT_VERSION, &latest_clean);

    // Pick the platform-appropriate installer asset (.exe on Windows, .dmg on macOS).
    let asset = if cfg!(target_os = "macos") {
        let arch_match = if cfg!(target_arch = "aarch64") {
            "arm64"
        } else {
            "x64"
        };
        release
            .assets
            .iter()
            .find(|a| {
                let low = a.name.to_ascii_lowercase();
                low.ends_with(".dmg")
                    && (low.contains(arch_match)
                        || (arch_match == "arm64" && low.contains("aarch64"))
                        || (arch_match == "x64" && low.contains("x86_64")))
            })
            .or_else(|| {
                release
                    .assets
                    .iter()
                    .find(|a| a.name.to_ascii_lowercase().ends_with(".dmg"))
            })
    } else {
        release
            .assets
            .iter()
            .find(|a| {
                let low = a.name.to_ascii_lowercase();
                low.ends_with(".exe") && low.contains("setup")
            })
            .or_else(|| {
                release
                    .assets
                    .iter()
                    .find(|a| a.name.to_ascii_lowercase().ends_with(".exe"))
            })
    };

    Ok(UpdateInfo {
        current_version: CURRENT_VERSION.to_string(),
        latest_version: latest_clean,
        update_available,
        asset_name: asset.map(|a| a.name.clone()),
        download_url: asset.map(|a| a.browser_download_url.clone()),
        asset_size_bytes: asset.map(|a| a.size).unwrap_or(0),
        release_url: release.html_url,
    })
}

/// Stream-download the installer executable to `dest_path`, reporting progress.
pub fn download_update<F>(
    url: &str,
    expected_size: u64,
    dest_path: &Path,
    mut on_progress: F,
) -> Result<()>
where
    F: FnMut(UpdateDownloadProgress),
{
    if url.trim().is_empty() {
        bail!("Update download URL is empty");
    }
    if let Some(parent) = dest_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let agent = tls_agent(300);
    let resp = agent
        .get(url)
        .header("User-Agent", format!("lynx/{CURRENT_VERSION}"))
        .call()
        .map_err(|e| anyhow!("Failed to download update: {e}"))?;

    let total = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(expected_size);

    let tmp_path = PathBuf::from(format!("{}.part", dest_path.display()));
    let mut reader = resp.into_body().into_reader();
    let mut file = File::create(&tmp_path)
        .with_context(|| format!("Failed to create temp installer {}", tmp_path.display()))?;

    let mut buf = vec![0u8; 128 * 1024];
    let mut downloaded: u64 = 0;
    let mut last_report: u64 = 0;

    on_progress(UpdateDownloadProgress {
        downloaded: 0,
        total,
        stage: "downloading".to_string(),
        message: "Downloading update...".to_string(),
    });

    loop {
        let n = reader
            .read(&mut buf)
            .context("Network error while downloading update")?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .context("Failed writing downloaded update")?;
        downloaded += n as u64;
        if downloaded - last_report >= 512 * 1024 || (total > 0 && downloaded == total) {
            last_report = downloaded;
            let pct = if total > 0 {
                (downloaded * 100 / total).min(100)
            } else {
                0
            };
            on_progress(UpdateDownloadProgress {
                downloaded,
                total,
                stage: "downloading".to_string(),
                message: format!("Downloading update ({pct}%)..."),
            });
        }
    }
    file.flush()?;
    drop(file);

    if downloaded < 1024 * 1024 {
        let _ = std::fs::remove_file(&tmp_path);
        bail!("Downloaded update looks incomplete ({downloaded} bytes)");
    }

    if dest_path.exists() {
        let _ = std::fs::remove_file(dest_path);
    }
    std::fs::rename(&tmp_path, dest_path)
        .with_context(|| format!("Failed to finalize installer {}", dest_path.display()))?;

    on_progress(UpdateDownloadProgress {
        downloaded,
        total: total.max(downloaded),
        stage: "installing".to_string(),
        message: "Installing update and restarting Lynx...".to_string(),
    });
    Ok(())
}
