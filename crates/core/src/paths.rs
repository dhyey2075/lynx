use anyhow::{Context, Result, anyhow};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct IndexPaths {
    pub root: PathBuf,
    pub db: PathBuf,
    pub thumbs_dir: PathBuf,
    pub models_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub lock_file: PathBuf,
}

impl IndexPaths {
    pub fn from_root(root: PathBuf) -> Self {
        let db = root.join("catalog.db");
        let thumbs_dir = root.join("thumbs");
        let models_dir = root.join("models");
        let logs_dir = root.join("logs");
        let lock_file = root.join("catalog.lock");
        Self {
            root,
            db,
            thumbs_dir,
            models_dir,
            logs_dir,
            lock_file,
        }
    }

    pub fn default_root() -> Result<PathBuf> {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            let base = PathBuf::from(local);
            let legacy = base.join("imgsearch");
            if legacy.is_dir() {
                return Ok(legacy);
            }
            return Ok(base.join("lynx"));
        }
        if let Some(home) = std::env::var_os("HOME") {
            let base = if cfg!(target_os = "macos") {
                PathBuf::from(home).join("Library/Application Support")
            } else {
                PathBuf::from(home).join(".local/share")
            };
            let legacy = base.join("imgsearch");
            if legacy.is_dir() {
                return Ok(legacy);
            }
            return Ok(base.join("lynx"));
        }
        Err(anyhow!("Could not determine application data directory"))
    }

    pub fn default_paths() -> Result<Self> {
        Ok(Self::from_root(Self::default_root()?))
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        fs::create_dir_all(&self.root)
            .with_context(|| format!("Failed to create index dir {}", self.root.display()))?;
        fs::create_dir_all(&self.thumbs_dir)
            .with_context(|| format!("Failed to create thumbs dir {}", self.thumbs_dir.display()))?;
        fs::create_dir_all(&self.models_dir)
            .with_context(|| format!("Failed to create models dir {}", self.models_dir.display()))?;
        fs::create_dir_all(&self.logs_dir)
            .with_context(|| format!("Failed to create logs dir {}", self.logs_dir.display()))?;
        Ok(())
    }

    pub fn thumb_path(&self, id: i64) -> PathBuf {
        let bucket = id.rem_euclid(256);
        self.thumbs_dir
            .join(bucket.to_string())
            .join(format!("{id}.jpg"))
    }

    pub fn remove_thumbnail(&self, id: i64) {
        let path = self.thumb_path(id);
        let _ = fs::remove_file(path);
    }

    /// Total bytes used by the SQLite catalog (including WAL/SHM files).
    pub fn db_storage_bytes(&self) -> u64 {
        let mut total = 0u64;
        for name in ["catalog.db", "catalog.db-wal", "catalog.db-shm"] {
            if let Ok(m) = fs::metadata(self.root.join(name)) {
                total = total.saturating_add(m.len());
            }
        }
        total
    }

    /// Total bytes used by cached thumbnails under `thumbs/`.
    pub fn thumbs_storage_bytes(&self) -> u64 {
        fn dir_bytes(dir: &Path) -> u64 {
            let Ok(entries) = fs::read_dir(dir) else {
                return 0;
            };
            let mut sum = 0u64;
            for entry in entries.flatten() {
                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                if meta.is_file() {
                    sum = sum.saturating_add(meta.len());
                } else if meta.is_dir() {
                    sum = sum.saturating_add(dir_bytes(&entry.path()));
                }
            }
            sum
        }
        dir_bytes(&self.thumbs_dir)
    }

    /// Combined bytes used by the index (`catalog.db` + WAL/SHM + `thumbs/`).
    pub fn index_storage_bytes(&self) -> u64 {
        self.db_storage_bytes()
            .saturating_add(self.thumbs_storage_bytes())
    }
}

/// Canonicalize a path without Windows `\\?\` verbatim prefixes, ensuring valid UTF-8.
pub fn normalize_path(path: &Path) -> Result<String> {
    let canonical = dunce::canonicalize(path)
        .with_context(|| format!("Failed to canonicalize path: {}", path.display()))?;
    let s = canonical
        .to_str()
        .ok_or_else(|| anyhow!("Path is not valid Unicode: {}", canonical.display()))?;
    Ok(s.to_string())
}

/// Normalize a path string without requiring the path to currently exist.
pub fn normalize_path_lexical(path: &Path) -> Result<String> {
    let s = path
        .to_str()
        .ok_or_else(|| anyhow!("Path is not valid Unicode: {}", path.display()))?;
    Ok(s.trim_end_matches(['\\', '/']).to_string())
}

/// Normalize a path string for comparison (lowercase and unified separator on Windows).
fn comparison_key(path: &str) -> String {
    let trimmed = path.trim_end_matches(['\\', '/']);
    if cfg!(windows) {
        trimmed.replace('/', "\\").to_lowercase()
    } else {
        trimmed.to_string()
    }
}

/// Returns true if `a` and `b` are equal or one is a strict ancestor directory of the other.
pub fn paths_overlap(a: &str, b: &str) -> bool {
    let ka = comparison_key(a);
    let kb = comparison_key(b);
    if ka == kb {
        return true;
    }
    let sep = if cfg!(windows) { '\\' } else { '/' };
    let a_prefix = if ka.ends_with(sep) {
        ka.clone()
    } else {
        format!("{ka}{sep}")
    };
    let b_prefix = if kb.ends_with(sep) {
        kb.clone()
    } else {
        format!("{kb}{sep}")
    };
    kb.starts_with(&a_prefix) || ka.starts_with(&b_prefix)
}

/// Returns true if `path` is inside `dir` (or equal to `dir`).
pub fn is_under_dir(path: &str, dir: &str) -> bool {
    let kp = comparison_key(path);
    let kd = comparison_key(dir);
    if kp == kd {
        return true;
    }
    let sep = if cfg!(windows) { '\\' } else { '/' };
    let prefix = if kd.ends_with(sep) {
        kd
    } else {
        format!("{kd}{sep}")
    };
    kp.starts_with(&prefix)
}

/// Detect symlinks and Windows junctions / reparse points.
pub fn is_symlink_or_junction(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}
