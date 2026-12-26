use anyhow::{Context, Result, bail};
use fs2::FileExt;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::path::Path;

use crate::llm_filter::ExtractedFilters;
use crate::manifest::Manifest;
use crate::metadata::{ImageMetadata, parse_date_filter_to_ts};
use crate::paths::{IndexPaths, is_under_dir};

pub const SCHEMA_VERSION: &str = "2";

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS roots (
  id   INTEGER PRIMARY KEY,
  path TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS images (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  root_id        INTEGER NOT NULL REFERENCES roots(id) ON DELETE CASCADE,
  path           TEXT NOT NULL UNIQUE,
  mtime_ns       INTEGER NOT NULL,
  size_bytes     INTEGER NOT NULL,
  embedding      BLOB,
  error          TEXT,
  taken_at       TEXT,
  taken_ts       INTEGER,
  lat            REAL,
  lon            REAL,
  location_name  TEXT,
  camera_make    TEXT,
  camera_model   TEXT,
  width          INTEGER,
  height         INTEGER,
  meta_extracted INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_images_root_id ON images(root_id);
"#;

pub struct WriterLock {
    _file: File,
}

impl WriterLock {
    pub fn acquire(paths: &IndexPaths) -> Result<Self> {
        paths.ensure_dirs()?;
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&paths.lock_file)
            .with_context(|| format!("Failed to open lock file {}", paths.lock_file.display()))?;
        file.try_lock_exclusive().map_err(|_| {
            anyhow::anyhow!(
                "Another imgsearch indexer is already running (lock held: {}). Wait for it to finish and try again.",
                paths.lock_file.display()
            )
        })?;
        Ok(Self { _file: file })
    }
}

#[derive(Debug, Clone)]
pub struct CatalogEntry {
    pub id: i64,
    pub mtime_ns: i64,
    pub size_bytes: i64,
    pub has_embedding: bool,
    pub has_error: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RootInfo {
    pub id: i64,
    pub path: String,
    pub indexed_count: i64,
    pub failed_count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStats {
    pub indexed_count: i64,
    pub failed_count: i64,
    pub total_rows: i64,
    pub model_id: Option<String>,
    pub model_hash: Option<String>,
    pub dim: Option<usize>,
    pub preprocess_version: Option<u32>,
    pub roots: Vec<RootInfo>,
    pub db_size_bytes: u64,
}

pub struct UpsertRecord {
    pub path: String,
    pub mtime_ns: i64,
    pub size_bytes: i64,
    pub embedding: Option<Vec<u8>>,
    pub error: Option<String>,
    pub metadata: ImageMetadata,
}

pub struct Store {
    conn: Connection,
}

impl Store {
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)
            .with_context(|| format!("Failed to open SQLite database {}", db_path.display()))?;
        Self::configure(&conn, false)?;
        Ok(Self { conn })
    }

    pub fn open_for_write(db_path: &Path) -> Result<Self> {
        let store = Self::open(db_path)?;
        store.init_schema()?;
        Ok(store)
    }

    pub fn open_read_only(db_path: &Path) -> Result<Self> {
        let conn = Connection::open_with_flags(
            db_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("Failed to open SQLite database {}", db_path.display()))?;
        Self::configure(&conn, true)?;
        Ok(Self { conn })
    }

    fn configure(conn: &Connection, read_only: bool) -> Result<()> {
        conn.busy_timeout(std::time::Duration::from_millis(5000))?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        if !read_only {
            conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;")?;
        }
        Ok(())
    }

    pub fn init_schema(&self) -> Result<()> {
        self.conn
            .execute_batch(SCHEMA_SQL)
            .context("Failed to initialize SQLite schema")?;
        self.ensure_metadata_columns()?;
        self.conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_images_taken_ts ON images(taken_ts);
             CREATE INDEX IF NOT EXISTS idx_images_location ON images(location_name);",
        )?;
        let current: Option<String> = self.get_meta("schema_version")?;
        match current.as_deref() {
            None | Some("1") | Some(SCHEMA_VERSION) => {
                self.set_meta("schema_version", SCHEMA_VERSION)?;
            }
            Some(other) => {
                bail!("Unsupported database schema_version={other} (expected {SCHEMA_VERSION})");
            }
        }
        Ok(())
    }

    fn ensure_metadata_columns(&self) -> Result<()> {
        let mut stmt = self.conn.prepare("PRAGMA table_info(images)")?;
        let existing: HashSet<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .collect();
        drop(stmt);

        let columns = [
            ("taken_at", "TEXT"),
            ("taken_ts", "INTEGER"),
            ("lat", "REAL"),
            ("lon", "REAL"),
            ("location_name", "TEXT"),
            ("camera_make", "TEXT"),
            ("camera_model", "TEXT"),
            ("width", "INTEGER"),
            ("height", "INTEGER"),
            ("meta_extracted", "INTEGER NOT NULL DEFAULT 0"),
        ];
        for (col, ty) in columns {
            if !existing.contains(col) {
                self.conn
                    .execute(&format!("ALTER TABLE images ADD COLUMN {col} {ty}"), [])
                    .with_context(|| format!("Failed to migrate column images.{col}"))?;
            }
        }
        Ok(())
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>> {
        let val = self
            .conn
            .query_row("SELECT value FROM meta WHERE key = ?1", [key], |row| {
                row.get(0)
            })
            .optional()?;
        Ok(val)
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    /// Persistent monotonically increasing revision counter incremented inside every write
    /// transaction that modifies images/embeddings. Unlike `PRAGMA data_version` (which resets
    /// per connection), this works reliably across freshly opened connections and processes.
    pub fn catalog_rev(&self) -> Result<i64> {
        let val = self.get_meta("catalog_rev")?;
        Ok(val.and_then(|s| s.parse::<i64>().ok()).unwrap_or(0))
    }

    fn bump_catalog_rev_tx(tx: &rusqlite::Transaction<'_>) -> Result<()> {
        tx.execute(
            "INSERT INTO meta (key, value) VALUES ('catalog_rev', '1')
             ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)",
            [],
        )?;
        Ok(())
    }

    pub fn data_version(&self) -> Result<i64> {
        let v: i64 = self
            .conn
            .query_row("PRAGMA data_version", [], |row| row.get(0))?;
        Ok(v)
    }

    /// Ensure database meta matches the manifest model/preprocessing, unless `rebuild` is true.
    /// Returns true if a model/preprocess change triggered clearing old embeddings.
    pub fn check_or_init_meta(&mut self, manifest: &Manifest, rebuild: bool) -> Result<bool> {
        let expected_hash = manifest.model_hash();
        let existing_model = self.get_meta("model_id")?;
        let existing_hash = self.get_meta("model_hash")?;
        let existing_dim = self.get_meta("dim")?;
        let existing_pp = self.get_meta("preprocess_version")?;

        let matches = existing_model.as_deref() == Some(manifest.model_id.as_str())
            && existing_hash.as_deref() == Some(expected_hash.as_str())
            && existing_dim.as_deref() == Some(manifest.dim.to_string().as_str())
            && existing_pp.as_deref() == Some(manifest.preprocess_version.to_string().as_str());

        if existing_model.is_some() && !matches && !rebuild {
            bail!(
                "Index was built with a different model or preprocessing configuration (model={}, preprocess_version={}). Re-run with --rebuild to re-embed all roots.",
                existing_model.unwrap_or_default(),
                existing_pp.unwrap_or_default()
            );
        }

        if rebuild {
            let tx = self.conn.transaction()?;
            tx.execute("UPDATE images SET embedding = NULL, error = NULL", [])?;
            Self::bump_catalog_rev_tx(&tx)?;
            tx.commit()?;
        }

        self.set_meta("model_id", &manifest.model_id)?;
        self.set_meta("model_hash", &expected_hash)?;
        self.set_meta("dim", &manifest.dim.to_string())?;
        self.set_meta(
            "preprocess_version",
            &manifest.preprocess_version.to_string(),
        )?;
        Ok(rebuild || (!matches && existing_model.is_some()))
    }

    pub fn list_roots(&self) -> Result<Vec<RootInfo>> {
        let mut stmt = self.conn.prepare(
            "SELECT r.id, r.path,
                    COALESCE(SUM(CASE WHEN i.embedding IS NOT NULL THEN 1 ELSE 0 END), 0) AS indexed_count,
                    COALESCE(SUM(CASE WHEN i.error IS NOT NULL THEN 1 ELSE 0 END), 0) AS failed_count
             FROM roots r
             LEFT JOIN images i ON i.root_id = r.id
             GROUP BY r.id, r.path
             ORDER BY r.id",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(RootInfo {
                id: row.get(0)?,
                path: row.get(1)?,
                indexed_count: row.get(2)?,
                failed_count: row.get(3)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Ensure a root exists for `canonical_root`:
    /// - If equal to or inside an existing ancestor root, reuses that root's ID (no duplicates).
    /// - If it encloses existing child root(s), promotes them cleanly into the new parent root.
    /// - Otherwise inserts a new root row.
    pub fn ensure_root(&mut self, canonical_root: &str) -> Result<i64> {
        let existing = self.list_roots()?;

        // 1. Exact match or subfolder of an existing root -> reuse ancestor root ID.
        for r in &existing {
            if is_under_dir(canonical_root, &r.path) {
                return Ok(r.id);
            }
        }

        // 2. Parent of one or more existing child roots -> promote cleanly.
        let children: Vec<i64> = existing
            .iter()
            .filter(|r| is_under_dir(&r.path, canonical_root))
            .map(|r| r.id)
            .collect();

        let tx = self.conn.transaction()?;
        tx.execute("INSERT INTO roots (path) VALUES (?1)", [canonical_root])?;
        let new_id = tx.last_insert_rowid();
        for child_id in children {
            tx.execute(
                "UPDATE images SET root_id = ?1 WHERE root_id = ?2",
                params![new_id, child_id],
            )?;
            tx.execute("DELETE FROM roots WHERE id = ?1", [child_id])?;
        }
        tx.commit()?;
        Ok(new_id)
    }

    /// Remove a root and return the IDs of all images removed via cascade (for thumbnail cleanup).
    pub fn remove_root(&mut self, root_path: &str) -> Result<(usize, Vec<i64>)> {
        let tx = self.conn.transaction()?;
        let root_id: Option<i64> = {
            let mut stmt = tx.prepare("SELECT id, path FROM roots")?;
            let rows = stmt.query_map([], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
            })?;
            let mut found = None;
            for r in rows {
                let (id, p) = r?;
                if (cfg!(windows) && p.eq_ignore_ascii_case(root_path)) || p == root_path {
                    found = Some(id);
                    break;
                }
            }
            found
        };

        let Some(root_id) = root_id else {
            return Ok((0, Vec::new()));
        };

        let ids: Vec<i64> = {
            let mut stmt = tx.prepare("SELECT id FROM images WHERE root_id = ?1")?;
            let rows = stmt.query_map([root_id], |row| row.get(0))?;
            let mut v = Vec::new();
            for r in rows {
                v.push(r?);
            }
            v
        };

        tx.execute("DELETE FROM roots WHERE id = ?1", [root_id])?;
        Self::bump_catalog_rev_tx(&tx)?;
        tx.commit()?;
        Ok((ids.len(), ids))
    }

    pub fn load_root_entries(&self, root_id: i64) -> Result<HashMap<String, CatalogEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, path, mtime_ns, size_bytes, embedding IS NOT NULL, error IS NOT NULL
             FROM images WHERE root_id = ?1",
        )?;
        let mut map = HashMap::new();
        let rows = stmt.query_map([root_id], |row| {
            Ok((
                row.get::<_, String>(1)?,
                CatalogEntry {
                    id: row.get(0)?,
                    mtime_ns: row.get(2)?,
                    size_bytes: row.get(3)?,
                    has_embedding: row.get(4)?,
                    has_error: row.get(5)?,
                },
            ))
        })?;
        for r in rows {
            let (path, entry) = r?;
            map.insert(path, entry);
        }
        Ok(map)
    }

    /// Upsert a batch of records inside a single transaction.
    /// Returns `(id, path)` for each record so thumbnails can be saved under `<id>.jpg`.
    pub fn upsert_batch(
        &mut self,
        root_id: i64,
        records: &[UpsertRecord],
    ) -> Result<Vec<(i64, String)>> {
        if records.is_empty() {
            return Ok(Vec::new());
        }
        let tx = self.conn.transaction()?;
        let mut ids = Vec::with_capacity(records.len());
        {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO images (
                    root_id, path, mtime_ns, size_bytes, embedding, error,
                    taken_at, taken_ts, lat, lon, location_name, camera_make, camera_model, width, height, meta_extracted
                 )
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, 1)
                 ON CONFLICT(path) DO UPDATE SET
                   root_id = excluded.root_id,
                   mtime_ns = excluded.mtime_ns,
                   size_bytes = excluded.size_bytes,
                   embedding = excluded.embedding,
                   error = excluded.error,
                   taken_at = excluded.taken_at,
                   taken_ts = excluded.taken_ts,
                   lat = excluded.lat,
                   lon = excluded.lon,
                   location_name = excluded.location_name,
                   camera_make = excluded.camera_make,
                   camera_model = excluded.camera_model,
                   width = excluded.width,
                   height = excluded.height,
                   meta_extracted = 1
                 RETURNING id",
            )?;
            for rec in records {
                let id: i64 = stmt.query_row(
                    params![
                        root_id,
                        rec.path,
                        rec.mtime_ns,
                        rec.size_bytes,
                        rec.embedding.as_deref(),
                        rec.error.as_deref(),
                        rec.metadata.taken_at.as_deref(),
                        rec.metadata.taken_ts,
                        rec.metadata.lat,
                        rec.metadata.lon,
                        rec.metadata.location_name.as_deref(),
                        rec.metadata.camera_make.as_deref(),
                        rec.metadata.camera_model.as_deref(),
                        rec.metadata.width.map(|v| v as i64),
                        rec.metadata.height.map(|v| v as i64),
                    ],
                    |row| row.get(0),
                )?;
                ids.push((id, rec.path.clone()));
            }
        }
        Self::bump_catalog_rev_tx(&tx)?;
        tx.commit()?;
        Ok(ids)
    }

    pub fn delete_by_ids(&mut self, ids: &[i64]) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        let tx = self.conn.transaction()?;
        let mut deleted = 0usize;
        {
            let mut stmt = tx.prepare_cached("DELETE FROM images WHERE id = ?1")?;
            for id in ids {
                deleted += stmt.execute([id])?;
            }
        }
        if deleted > 0 {
            Self::bump_catalog_rev_tx(&tx)?;
        }
        tx.commit()?;
        Ok(deleted)
    }

    pub fn get_image_path_by_id(&self, id: i64) -> Result<Option<String>> {
        let p = self
            .conn
            .query_row("SELECT path FROM images WHERE id = ?1", [id], |row| {
                row.get(0)
            })
            .optional()?;
        Ok(p)
    }

    pub fn get_image_info_by_id(
        &self,
        id: i64,
    ) -> Result<Option<(String, Option<String>, Option<String>, Option<String>)>> {
        let row = self
            .conn
            .query_row(
                "SELECT path, taken_at, location_name, camera_model FROM images WHERE id = ?1",
                [id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .optional()
            .unwrap_or_else(|_| {
                self.get_image_path_by_id(id)
                    .ok()
                    .flatten()
                    .map(|p| (p, None, None, None))
            });
        Ok(row)
    }

    /// Fetch the stored L2-normalized embedding for an indexed image as f32.
    /// Returns `Ok(None)` if the image does not exist or has no embedding.
    pub fn get_embedding_by_id(&self, id: i64, expected_dim: usize) -> Result<Option<Vec<f32>>> {
        let blob: Option<Vec<u8>> = self
            .conn
            .query_row(
                "SELECT embedding FROM images WHERE id = ?1 AND embedding IS NOT NULL",
                [id],
                |row| row.get(0),
            )
            .optional()?;
        let Some(bytes) = blob else {
            return Ok(None);
        };
        let expected_bytes = expected_dim * 2;
        if bytes.len() != expected_bytes {
            bail!(
                "Image id={id} has unexpected embedding size {} (expected {expected_bytes})",
                bytes.len()
            );
        }
        let mut out = Vec::with_capacity(expected_dim);
        for chunk in bytes.chunks_exact(2) {
            out.push(half::f16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
        }
        crate::preprocess::l2_normalize(&mut out);
        Ok(Some(out))
    }

    /// Query deterministic SQL candidate IDs matching extracted metadata filters.
    /// Returns `Ok(None)` when no metadata filters are active (search entire vector index).
    pub fn query_candidate_ids(
        &self,
        filters: &ExtractedFilters,
    ) -> Result<Option<HashSet<i64>>> {
        if !filters.has_metadata_filters() {
            return Ok(None);
        }

        let mut clauses: Vec<String> = vec!["embedding IS NOT NULL".to_string()];
        let mut bind_vals: Vec<rusqlite::types::Value> = Vec::new();

        if let Some(df) = &filters.date_from
            && let Some(ts) = parse_date_filter_to_ts(df, false)
        {
            clauses.push("taken_ts >= ?".to_string());
            bind_vals.push(rusqlite::types::Value::Integer(ts));
        }
        if let Some(dt) = &filters.date_to
            && let Some(ts) = parse_date_filter_to_ts(dt, true)
        {
            clauses.push("taken_ts <= ?".to_string());
            bind_vals.push(rusqlite::types::Value::Integer(ts));
        }
        if let Some(loc) = &filters.location {
            let pattern = format!("%{}%", loc.trim().to_lowercase());
            clauses.push("(LOWER(COALESCE(location_name, '')) LIKE ? OR LOWER(path) LIKE ?)".to_string());
            bind_vals.push(rusqlite::types::Value::Text(pattern.clone()));
            bind_vals.push(rusqlite::types::Value::Text(pattern));
        }
        if let Some(cam) = &filters.camera {
            let pattern = format!("%{}%", cam.trim().to_lowercase());
            clauses.push(
                "(LOWER(COALESCE(camera_make, '')) LIKE ? OR LOWER(COALESCE(camera_model, '')) LIKE ?)"
                    .to_string(),
            );
            bind_vals.push(rusqlite::types::Value::Text(pattern.clone()));
            bind_vals.push(rusqlite::types::Value::Text(pattern));
        }

        if bind_vals.is_empty() {
            return Ok(None);
        }

        let sql = format!("SELECT id FROM images WHERE {}", clauses.join(" AND "));
        let mut stmt = self.conn.prepare(&sql)?;
        let params_iter = rusqlite::params_from_iter(bind_vals.iter());
        let rows = stmt.query_map(params_iter, |row| row.get::<_, i64>(0))?;
        let mut set = HashSet::new();
        for r in rows {
            set.insert(r?);
        }
        Ok(Some(set))
    }

    /// Return filtered image IDs ordered by date taken (newest first) for metadata-only queries.
    pub fn list_filtered_ids_by_date(
        &self,
        ids: &HashSet<i64>,
        limit: usize,
    ) -> Result<Vec<(i64, f32)>> {
        if ids.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut out: Vec<(i64, Option<i64>)> = Vec::with_capacity(ids.len());
        let mut stmt = self
            .conn
            .prepare_cached("SELECT taken_ts FROM images WHERE id = ?1")?;
        for &id in ids {
            let ts: Option<i64> = stmt.query_row([id], |row| row.get(0)).optional()?.flatten();
            out.push((id, ts));
        }
        out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
        out.truncate(limit);
        Ok(out.into_iter().map(|(id, _)| (id, 1.0f32)).collect())
    }

    pub fn list_distinct_location_tokens(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT location_name FROM images WHERE location_name IS NOT NULL AND location_name != ''",
        )?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for r in rows {
            let full = r?;
            for part in full.split(',') {
                let p = part.trim();
                if p.len() >= 3 && seen.insert(p.to_ascii_lowercase()) {
                    out.push(p.to_string());
                }
            }
        }
        Ok(out)
    }

    pub fn list_images_needing_metadata(&self) -> Result<Vec<(i64, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, path FROM images WHERE embedding IS NOT NULL AND meta_extracted = 0",
        )?;
        let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn update_metadata_batch(&mut self, rows: &[(i64, ImageMetadata)]) -> Result<usize> {
        if rows.is_empty() {
            return Ok(0);
        }
        let tx = self.conn.transaction()?;
        let mut updated = 0usize;
        {
            let mut stmt = tx.prepare_cached(
                "UPDATE images SET
                   taken_at = ?2,
                   taken_ts = ?3,
                   lat = ?4,
                   lon = ?5,
                   location_name = ?6,
                   camera_make = ?7,
                   camera_model = ?8,
                   width = ?9,
                   height = ?10,
                   meta_extracted = 1
                 WHERE id = ?1",
            )?;
            for (id, meta) in rows {
                updated += stmt.execute(params![
                    id,
                    meta.taken_at.as_deref(),
                    meta.taken_ts,
                    meta.lat,
                    meta.lon,
                    meta.location_name.as_deref(),
                    meta.camera_make.as_deref(),
                    meta.camera_model.as_deref(),
                    meta.width.map(|v| v as i64),
                    meta.height.map(|v| v as i64),
                ])?;
            }
        }
        tx.commit()?;
        Ok(updated)
    }

    pub fn stats(&self, db_path: &Path) -> Result<IndexStats> {
        let (indexed_count, failed_count, total_rows): (i64, i64, i64) = self.conn.query_row(
            "SELECT
               COALESCE(SUM(CASE WHEN embedding IS NOT NULL THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END), 0),
               COUNT(*)
             FROM images",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )?;
        let model_id = self.get_meta("model_id")?;
        let model_hash = self.get_meta("model_hash")?;
        let dim = self
            .get_meta("dim")?
            .and_then(|s| s.parse::<usize>().ok());
        let preprocess_version = self
            .get_meta("preprocess_version")?
            .and_then(|s| s.parse::<u32>().ok());
        let roots = self.list_roots()?;
        let db_size_bytes = std::fs::metadata(db_path).map(|m| m.len()).unwrap_or(0);
        Ok(IndexStats {
            indexed_count,
            failed_count,
            total_rows,
            model_id,
            model_hash,
            dim,
            preprocess_version,
            roots,
            db_size_bytes,
        })
    }
}
