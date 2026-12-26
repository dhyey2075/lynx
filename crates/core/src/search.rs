use anyhow::{Context, Result, bail};
use half::f16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::HashSet;

use crate::manifest::Manifest;
use crate::model::VisionEncoder;
use crate::preprocess::decode_and_preprocess;
use crate::store::Store;

/// Decode, preprocess, and encode a single external image file into an L2-normalized embedding
/// plus its 320 px JPEG preview thumbnail bytes. Shared across CLI, MCP, and Desktop UI.
pub fn encode_query_image(
    path: &std::path::Path,
    manifest: &Manifest,
    vision: &mut VisionEncoder,
) -> Result<(Vec<f32>, Vec<u8>)> {
    if !path.is_file() {
        bail!("Query image not found: {}", path.display());
    }
    let decoded = decode_and_preprocess(path, manifest)?;
    let emb = vision.encode_batch(&decoded.tensor_nchw, 1)?;
    Ok((emb, decoded.thumbnail_jpeg))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub id: i64,
    pub path: String,
    pub filename: String,
    pub score: f32,
    pub taken_at: Option<String>,
    pub location_name: Option<String>,
    pub camera_model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub hits: Vec<SearchHit>,
    pub query_ms: f64,
    pub encode_ms: f64,
    pub search_ms: f64,
    pub indexed_count: usize,
    pub provider: String,
}

/// In-memory exact dot-product vector index stored as contiguous f16 values.
/// Automatically reloads whenever the catalog revision changes (across connections/processes).
pub struct VectorIndex {
    ids: Vec<i64>,
    vectors_f16: Vec<f16>,
    dim: usize,
    catalog_rev: Option<i64>,
    indexed_count_snapshot: Option<usize>,
}

impl VectorIndex {
    pub fn empty(dim: usize) -> Self {
        Self {
            ids: Vec::new(),
            vectors_f16: Vec::new(),
            dim,
            catalog_rev: None,
            indexed_count_snapshot: None,
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn load(store: &Store) -> Result<Self> {
        let dim: usize = store
            .get_meta("dim")?
            .ok_or_else(|| anyhow::anyhow!("Index has no 'dim' metadata"))?
            .parse()
            .context("Invalid 'dim' metadata")?;

        let catalog_rev = store.catalog_rev()?;

        let expected_rows: usize = store.conn().query_row(
            "SELECT COUNT(*) FROM images WHERE embedding IS NOT NULL",
            [],
            |row| row.get::<_, i64>(0),
        )? as usize;

        let mut ids = Vec::with_capacity(expected_rows);
        let mut vectors_f16 = Vec::with_capacity(expected_rows.saturating_mul(dim));

        let expected_bytes = dim * 2;
        let mut stmt = store
            .conn()
            .prepare("SELECT id, embedding FROM images WHERE embedding IS NOT NULL")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            let blob: Vec<u8> = row.get(1)?;
            if blob.len() != expected_bytes {
                tracing::warn!(
                    "Skipping image id={id} with unexpected embedding blob size {} (expected {expected_bytes})",
                    blob.len()
                );
                continue;
            }
            ids.push(id);
            for chunk in blob.chunks_exact(2) {
                vectors_f16.push(f16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }

        let loaded_count = ids.len();
        tracing::info!(
            "Loaded {} vectors (dim={}, catalog_rev={}) into RAM ({:.1} MB)",
            loaded_count,
            dim,
            catalog_rev,
            (vectors_f16.len() * 2) as f64 / (1024.0 * 1024.0)
        );

        Ok(Self {
            ids,
            vectors_f16,
            dim,
            catalog_rev: Some(catalog_rev),
            indexed_count_snapshot: Some(loaded_count),
        })
    }

    pub fn reload_if_changed(&mut self, store: &Store) -> Result<bool> {
        let current_rev = store.catalog_rev()?;
        let current_count: usize = store.conn().query_row(
            "SELECT COUNT(*) FROM images WHERE embedding IS NOT NULL",
            [],
            |row| row.get::<_, i64>(0),
        )? as usize;

        if self.catalog_rev == Some(current_rev)
            && self.indexed_count_snapshot == Some(current_count)
        {
            return Ok(false);
        }
        *self = Self::load(store)?;
        Ok(true)
    }

    /// Retrieve a stored vector by image ID from RAM without hitting SQLite.
    pub fn get_vector_by_id(&self, id: i64) -> Option<Vec<f32>> {
        let idx = self.ids.iter().position(|&x| x == id)?;
        let start = idx.checked_mul(self.dim)?;
        let slice = self.vectors_f16.get(start..start + self.dim)?;
        let mut out: Vec<f32> = slice.iter().map(|v| v.to_f32()).collect();
        crate::preprocess::l2_normalize(&mut out);
        Some(out)
    }

    /// Exact parallel dot-product top-K search.
    pub fn search_top_k(&self, query: &[f32], top_k: usize) -> Result<Vec<(i64, f32)>> {
        self.search_top_k_filtered_excluding(query, top_k, None, None)
    }

    /// Exact parallel dot-product top-K search restricted to an optional candidate ID set
    /// produced by deterministic SQL metadata filters.
    pub fn search_top_k_filtered(
        &self,
        query: &[f32],
        top_k: usize,
        allowed_ids: Option<&HashSet<i64>>,
    ) -> Result<Vec<(i64, f32)>> {
        self.search_top_k_filtered_excluding(query, top_k, allowed_ids, None)
    }

    /// Exact parallel dot-product top-K search with optional candidate ID allowlist
    /// and optional single image ID exclusion (used by image-to-image search).
    pub fn search_top_k_filtered_excluding(
        &self,
        query: &[f32],
        top_k: usize,
        allowed_ids: Option<&HashSet<i64>>,
        exclude_id: Option<i64>,
    ) -> Result<Vec<(i64, f32)>> {
        if self.dim == 0 || self.ids.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        if let Some(allowed) = allowed_ids
            && allowed.is_empty()
        {
            return Ok(Vec::new());
        }
        if query.len() != self.dim {
            bail!(
                "Query vector dim {} does not match index dim {}",
                query.len(),
                self.dim
            );
        }

        let dim = self.dim;
        let ids = &self.ids;
        let mut scores: Vec<(usize, f32)> = self
            .vectors_f16
            .par_chunks_exact(dim)
            .enumerate()
            .filter_map(|(idx, vec_f16)| {
                let id = ids[idx];
                if exclude_id == Some(id) {
                    return None;
                }
                if let Some(allowed) = allowed_ids
                    && !allowed.contains(&id)
                {
                    return None;
                }
                let mut acc = 0.0f32;
                for (a, &b) in vec_f16.iter().zip(query.iter()) {
                    acc += a.to_f32() * b;
                }
                Some((idx, acc))
            })
            .collect();

        if scores.is_empty() {
            return Ok(Vec::new());
        }
        let k = top_k.min(scores.len());
        if k < scores.len() {
            scores.select_nth_unstable_by(k - 1, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
            });
            scores.truncate(k);
        }
        scores.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));

        Ok(scores
            .into_iter()
            .map(|(idx, score)| (self.ids[idx], score))
            .collect())
    }

    /// Populate paths, filenames, and metadata for ranked `(id, score)` pairs.
    pub fn resolve_hits(store: &Store, ranked: Vec<(i64, f32)>) -> Result<Vec<SearchHit>> {
        let mut hits = Vec::with_capacity(ranked.len());
        for (id, score) in ranked {
            let Some((path, taken_at, location_name, camera_model)) =
                store.get_image_info_by_id(id)?
            else {
                continue;
            };
            let filename = std::path::Path::new(&path)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.clone());
            hits.push(SearchHit {
                id,
                path,
                filename,
                score,
                taken_at,
                location_name,
                camera_model,
            });
        }
        Ok(hits)
    }
}
