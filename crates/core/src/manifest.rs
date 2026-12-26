use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

const DEFAULT_MANIFEST_JSON: &str = include_str!("../../../models/manifest.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFileEntry {
    pub filename: String,
    #[serde(default)]
    pub url: String,
    pub sha256: String,
    #[serde(default)]
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFiles {
    pub vision: ModelFileEntry,
    pub text: ModelFileEntry,
    pub tokenizer: ModelFileEntry,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub model_id: String,
    #[serde(default)]
    pub hf_repo: String,
    pub dim: usize,
    pub image_size: usize,
    pub preprocess_version: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub max_seq_len: usize,
    pub pad_token_id: u32,
    pub eos_token_id: u32,
    #[serde(default = "default_true")]
    pub lowercase: bool,
    #[serde(default = "default_logit_scale")]
    pub logit_scale: f32,
    #[serde(default = "default_logit_bias")]
    pub logit_bias: f32,
    pub files: ModelFiles,
}

fn default_true() -> bool {
    true
}

fn default_logit_scale() -> f32 {
    4.7265129
}

fn default_logit_bias() -> f32 {
    -16.771803
}

#[derive(Debug, Clone)]
pub struct DownloadProgress {
    pub file: String,
    pub downloaded: u64,
    pub total: u64,
    pub stage: &'static str,
}

impl Manifest {
    pub fn load_default() -> Result<Self> {
        // Prefer models/manifest.json next to executable or in cwd if present,
        // otherwise use the embedded manifest.
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            for candidate in [
                dir.join("models").join("manifest.json"),
                dir.join("manifest.json"),
            ] {
                if candidate.is_file() {
                    return Self::load_from_path(&candidate);
                }
            }
        }
        let cwd_candidate = Path::new("models").join("manifest.json");
        if cwd_candidate.is_file() {
            return Self::load_from_path(&cwd_candidate);
        }
        Self::from_json(DEFAULT_MANIFEST_JSON)
    }

    pub fn load_from_path(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("Failed to read manifest {}", path.display()))?;
        Self::from_json(&text)
            .with_context(|| format!("Failed to parse manifest {}", path.display()))
    }

    pub fn from_json(json: &str) -> Result<Self> {
        let m: Self = serde_json::from_str(json)?;
        if m.dim == 0 || m.image_size == 0 || m.max_seq_len == 0 {
            bail!("Invalid manifest: dim, image_size, and max_seq_len must be > 0");
        }
        Ok(m)
    }

    /// Stable hash representing model weights + preprocessing configuration.
    /// Changing any of these requires `--rebuild`.
    pub fn model_hash(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.model_id.as_bytes());
        h.update(b"|");
        h.update(self.dim.to_le_bytes());
        h.update(self.image_size.to_le_bytes());
        h.update(self.preprocess_version.to_le_bytes());
        for v in self.mean {
            h.update(v.to_bits().to_le_bytes());
        }
        for v in self.std {
            h.update(v.to_bits().to_le_bytes());
        }
        h.update(self.max_seq_len.to_le_bytes());
        h.update(self.files.vision.sha256.as_bytes());
        h.update(b"|");
        h.update(self.files.text.sha256.as_bytes());
        h.update(b"|");
        h.update(self.files.tokenizer.sha256.as_bytes());
        hex_lower(&h.finalize())
    }

    /// Calibrated SigLIP 2 sigmoid probability in `[0.0, 1.0]` for an L2-normalized cosine score.
    pub fn match_probability(&self, cosine: f32) -> f32 {
        let logit = self.logit_scale.exp() * cosine + self.logit_bias;
        1.0 / (1.0 + (-logit).exp())
    }

    pub fn vision_path(&self, models_dir: &Path) -> PathBuf {
        models_dir.join(&self.files.vision.filename)
    }

    pub fn text_path(&self, models_dir: &Path) -> PathBuf {
        models_dir.join(&self.files.text.filename)
    }

    pub fn tokenizer_path(&self, models_dir: &Path) -> PathBuf {
        models_dir.join(&self.files.tokenizer.filename)
    }

    pub fn all_files_present(&self, models_dir: &Path) -> bool {
        self.vision_path(models_dir).is_file()
            && self.text_path(models_dir).is_file()
            && self.tokenizer_path(models_dir).is_file()
    }

    pub fn text_files_present(&self, models_dir: &Path) -> bool {
        self.text_path(models_dir).is_file() && self.tokenizer_path(models_dir).is_file()
    }

    pub fn missing_files(&self, models_dir: &Path) -> Vec<String> {
        let mut missing = Vec::new();
        for entry in [&self.files.vision, &self.files.text, &self.files.tokenizer] {
            if !models_dir.join(&entry.filename).is_file() {
                missing.push(entry.filename.clone());
            }
        }
        missing
    }

    pub fn ensure_all_files<F>(&self, models_dir: &Path, mut on_progress: F) -> Result<()>
    where
        F: FnMut(DownloadProgress),
    {
        fs::create_dir_all(models_dir)
            .with_context(|| format!("Failed to create models dir {}", models_dir.display()))?;
        for entry in [&self.files.vision, &self.files.text, &self.files.tokenizer] {
            ensure_file(models_dir, entry, &mut on_progress)?;
        }
        Ok(())
    }

    pub fn ensure_text_files<F>(&self, models_dir: &Path, mut on_progress: F) -> Result<()>
    where
        F: FnMut(DownloadProgress),
    {
        fs::create_dir_all(models_dir)
            .with_context(|| format!("Failed to create models dir {}", models_dir.display()))?;
        for entry in [&self.files.text, &self.files.tokenizer] {
            ensure_file(models_dir, entry, &mut on_progress)?;
        }
        Ok(())
    }

    pub fn ensure_vision_files<F>(&self, models_dir: &Path, mut on_progress: F) -> Result<()>
    where
        F: FnMut(DownloadProgress),
    {
        fs::create_dir_all(models_dir)
            .with_context(|| format!("Failed to create models dir {}", models_dir.display()))?;
        ensure_file(models_dir, &self.files.vision, &mut on_progress)
    }
}

fn ensure_file<F>(models_dir: &Path, entry: &ModelFileEntry, on_progress: &mut F) -> Result<()>
where
    F: FnMut(DownloadProgress),
{
    let dest = models_dir.join(&entry.filename);
    if dest.is_file() {
        on_progress(DownloadProgress {
            file: entry.filename.clone(),
            downloaded: entry.size_bytes,
            total: entry.size_bytes,
            stage: "verifying",
        });
        let actual = sha256_file(&dest)?;
        if actual.eq_ignore_ascii_case(&entry.sha256) {
            return Ok(());
        }
        if entry.url.is_empty() {
            bail!(
                "Checksum mismatch for {}: expected {}, got {}",
                dest.display(),
                entry.sha256,
                actual
            );
        }
        tracing::warn!(
            "Checksum mismatch for {} (got {}, expected {}); re-downloading",
            entry.filename,
            actual,
            entry.sha256
        );
        let _ = fs::remove_file(&dest);
    }

    if entry.url.is_empty() {
        bail!(
            "Model file {} is missing and manifest has no download URL",
            dest.display()
        );
    }

    let tmp = models_dir.join(format!("{}.part", entry.filename));
    download_with_sha256(&entry.url, &tmp, entry, on_progress)?;
    fs::rename(&tmp, &dest)
        .with_context(|| format!("Failed to rename {} to {}", tmp.display(), dest.display()))?;
    Ok(())
}

fn download_with_sha256<F>(
    url: &str,
    tmp_path: &Path,
    entry: &ModelFileEntry,
    on_progress: &mut F,
) -> Result<()>
where
    F: FnMut(DownloadProgress),
{
    let tls_config = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::NativeTls)
        .root_certs(ureq::tls::RootCerts::WebPki)
        .build();
    let agent = ureq::Agent::config_builder()
        .http_status_as_error(true)
        .tls_config(tls_config)
        .build()
        .new_agent();

    let resp = agent
        .get(url)
        .call()
        .map_err(|e| anyhow!("Failed to download {}: {}", url, e))?;

    let content_len = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(entry.size_bytes);

    let mut reader = resp.into_body().into_reader();
    let mut file = File::create(tmp_path)
        .with_context(|| format!("Failed to create temp file {}", tmp_path.display()))?;

    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut downloaded: u64 = 0;
    let mut last_report: u64 = 0;

    on_progress(DownloadProgress {
        file: entry.filename.clone(),
        downloaded: 0,
        total: content_len,
        stage: "downloading",
    });

    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("Network read error while downloading {}", entry.filename))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .with_context(|| format!("Failed to write {}", tmp_path.display()))?;
        hasher.update(&buf[..n]);
        downloaded += n as u64;
        if downloaded - last_report >= 2 * 1024 * 1024 || downloaded == content_len {
            last_report = downloaded;
            on_progress(DownloadProgress {
                file: entry.filename.clone(),
                downloaded,
                total: content_len,
                stage: "downloading",
            });
        }
    }
    file.flush()?;
    drop(file);

    let actual = hex_lower(&hasher.finalize());
    if !actual.eq_ignore_ascii_case(&entry.sha256) {
        let _ = fs::remove_file(tmp_path);
        bail!(
            "SHA-256 verification failed for {}: expected {}, got {}",
            entry.filename,
            entry.sha256,
            actual
        );
    }

    on_progress(DownloadProgress {
        file: entry.filename.clone(),
        downloaded,
        total: content_len,
        stage: "done",
    });
    Ok(())
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let f = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, f);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}
