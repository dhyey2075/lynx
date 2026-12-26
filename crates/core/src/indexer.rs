use anyhow::{Result, bail};
use crossbeam_channel::{bounded, Sender};
use rayon::prelude::*;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant, UNIX_EPOCH};
use walkdir::WalkDir;

use crate::manifest::Manifest;
use crate::metadata::{ImageMetadata, extract_metadata_from_path};
use crate::model::{VisionEncoder, is_oom_error};
use crate::paths::{IndexPaths, is_symlink_or_junction, is_under_dir, normalize_path};
use crate::preprocess::{
    DecodedImage, decode_and_preprocess, f32_to_f16_le_bytes, is_supported_image, write_thumbnail,
};
use crate::store::{Store, UpsertRecord, WriterLock};

const CHECKPOINT_MAX_ITEMS: usize = 500;
const CHECKPOINT_MAX_SECS: u64 = 10;

#[derive(Debug, Clone)]
pub struct IndexOptions {
    pub root: PathBuf,
    pub batch_size: usize,
    pub rebuild: bool,
    pub use_cpu: bool,
    pub retry_failed: bool,
    pub decode_workers: Option<usize>,
    pub cancel: Option<Arc<AtomicBool>>,
}

#[derive(Debug, Clone, Default)]
pub struct IndexSummary {
    pub added: usize,
    pub updated: usize,
    pub removed: usize,
    pub skipped: usize,
    pub failed: usize,
    pub provider: String,
    pub walk_secs: f64,
    pub decode_secs: f64,
    pub embed_secs: f64,
    pub write_secs: f64,
    pub total_secs: f64,
    pub unreadable_dirs: usize,
    pub non_unicode_skipped: usize,
}

#[derive(Debug, Clone)]
struct WorkItem {
    path: String,
    mtime_ns: i64,
    size_bytes: i64,
    is_update: bool,
}

enum DecodeResult {
    Ok {
        item: WorkItem,
        decoded: DecodedImage,
        decode_ms: f64,
    },
    Err {
        item: WorkItem,
        error: String,
    },
}

pub enum IndexEvent {
    ScanFinished {
        to_process: usize,
        skipped: usize,
        unreadable_dirs: usize,
    },
    Progress {
        done: usize,
        total: usize,
        failed: usize,
    },
    BatchBackoff {
        old_size: usize,
        new_size: usize,
    },
    Message(String),
}

pub fn index_root<F>(
    paths: &IndexPaths,
    manifest: &Manifest,
    opts: &IndexOptions,
    mut on_event: F,
) -> Result<IndexSummary>
where
    F: FnMut(IndexEvent),
{
    let total_start = Instant::now();
    let _lock = WriterLock::acquire(paths)?;

    // Validate root exists (abort without deleting if drive is unplugged).
    if !opts.root.exists() {
        bail!(
            "Root folder does not exist or is unavailable: {}. Aborting without deleting any indexed entries.",
            opts.root.display()
        );
    }
    if !opts.root.is_dir() {
        bail!("Root path is not a directory: {}", opts.root.display());
    }

    let canonical_root = normalize_path(&opts.root)?;

    let mut store = Store::open_for_write(&paths.db)?;
    let _rebuilt = store.check_or_init_meta(manifest, opts.rebuild)?;
    let root_id = store.ensure_root(&canonical_root)?;
    let catalog = store.load_root_entries(root_id)?;

    // Load vision encoder (no silent CPU fallback!).
    let mut vision = VisionEncoder::load(&paths.models_dir, manifest, opts.use_cpu)?;
    let mut summary = IndexSummary {
        provider: vision.provider().to_string(),
        ..Default::default()
    };

    on_event(IndexEvent::Message(format!(
        "Scanning {} (provider={})...",
        canonical_root, summary.provider
    )));

    // 1. Walk directory without following symlinks or junctions.
    let walk_start = Instant::now();
    let mut work_items = Vec::new();
    let mut seen_paths = HashSet::with_capacity(catalog.len());
    let mut unreadable_dirs: Vec<String> = Vec::new();
    let mut scan_complete = true;

    let walker = WalkDir::new(&canonical_root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| {
            let Ok(meta) = entry.path().symlink_metadata() else {
                return true; // Let WalkDir report the error in the loop.
            };
            if entry.depth() > 0 && is_symlink_or_junction(&meta) {
                return false;
            }
            true
        });

    for entry_res in walker {
        if is_cancelled(&opts.cancel) {
            scan_complete = false;
            break;
        }
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                if let Some(p) = err.path()
                    && let Some(s) = p.to_str()
                {
                    unreadable_dirs.push(s.to_string());
                    tracing::warn!("Unreadable path during scan: {s} ({err})");
                } else {
                    tracing::warn!("Scan error: {err}");
                }
                continue;
            }
        };

        let Ok(meta) = entry.path().symlink_metadata() else {
            if let Some(s) = entry.path().to_str() {
                unreadable_dirs.push(s.to_string());
            }
            continue;
        };

        if entry.depth() > 0 && is_symlink_or_junction(&meta) {
            continue;
        }
        if meta.is_dir() {
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        if !is_supported_image(entry.path()) {
            continue;
        }

        let Some(path_str) = entry.path().to_str() else {
            summary.non_unicode_skipped += 1;
            tracing::warn!("Skipping non-Unicode path: {}", entry.path().display());
            continue;
        };
        let path_owned = path_str.to_string();
        let mtime_ns = file_mtime_ns(&meta);
        let size_bytes = meta.len() as i64;

        seen_paths.insert(path_owned.clone());

        if let Some(existing) = catalog.get(&path_owned) {
            let unchanged = existing.mtime_ns == mtime_ns && existing.size_bytes == size_bytes;
            // Unchanged images are skipped; unchanged failed files are only retried when requested.
            if unchanged
                && !opts.rebuild
                && (existing.has_embedding || (existing.has_error && !opts.retry_failed))
            {
                summary.skipped += 1;
                continue;
            }
            work_items.push(WorkItem {
                path: path_owned,
                mtime_ns,
                size_bytes,
                is_update: true,
            });
        } else {
            work_items.push(WorkItem {
                path: path_owned,
                mtime_ns,
                size_bytes,
                is_update: false,
            });
        }
    }

    summary.walk_secs = walk_start.elapsed().as_secs_f64();
    summary.unreadable_dirs = unreadable_dirs.len();

    let total_work = work_items.len();
    on_event(IndexEvent::ScanFinished {
        to_process: total_work,
        skipped: summary.skipped,
        unreadable_dirs: summary.unreadable_dirs,
    });

    // 2. Pipeline: decode workers -> bounded channel -> GPU batcher -> SQLite writer
    let mut batch_size = opts.batch_size.max(1);
    let workers = opts
        .decode_workers
        .unwrap_or_else(|| (std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)).clamp(2, 16));
    let channel_cap = (batch_size * 4).clamp(32, 256);

    if total_work > 0 {
        let (tx, rx) = bounded::<DecodeResult>(channel_cap);
        let manifest_clone = manifest.clone();
        let cancel_clone = opts.cancel.clone();

        let producer = thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap_or_else(|_| rayon::ThreadPoolBuilder::new().build().unwrap());
            pool.install(|| {
                work_items.into_par_iter().for_each_with(tx, |sender, item| {
                    if is_cancelled(&cancel_clone) {
                        return;
                    }
                    let t0 = Instant::now();
                    let res = match decode_and_preprocess(Path::new(&item.path), &manifest_clone) {
                        Ok(decoded) => DecodeResult::Ok {
                            item,
                            decoded,
                            decode_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        },
                        Err(err) => DecodeResult::Err {
                            item,
                            error: format!("{err:#}"),
                        },
                    };
                    let _ = sender.send(res);
                });
            });
        });

        let mut pending_ok: Vec<(WorkItem, DecodedImage)> = Vec::with_capacity(batch_size);
        let mut pending_records: Vec<UpsertRecord> = Vec::with_capacity(CHECKPOINT_MAX_ITEMS);
        let mut pending_thumbs: Vec<(String, Vec<u8>)> = Vec::with_capacity(CHECKPOINT_MAX_ITEMS);
        let mut last_commit = Instant::now();
        let mut processed = 0usize;
        let tensor_len = 3 * manifest.image_size * manifest.image_size;
        let dim = manifest.dim;

        let flush_checkpoint = |store: &mut Store,
                                records: &mut Vec<UpsertRecord>,
                                thumbs: &mut Vec<(String, Vec<u8>)>,
                                paths: &IndexPaths,
                                write_secs: &mut f64|
         -> Result<()> {
            if records.is_empty() {
                return Ok(());
            }
            let wt = Instant::now();
            let ids = store.upsert_batch(root_id, records)?;
            // Write thumbnails after upsert returns IDs.
            let mut thumb_map = std::collections::HashMap::with_capacity(thumbs.len());
            for (p, bytes) in thumbs.drain(..) {
                thumb_map.insert(p, bytes);
            }
            for (id, p) in ids {
                if let Some(bytes) = thumb_map.remove(&p)
                    && let Err(e) = write_thumbnail(&paths.thumb_path(id), &bytes)
                {
                    tracing::warn!("Failed to write thumbnail for id={id} ({p}): {e}");
                }
            }
            records.clear();
            *write_secs += wt.elapsed().as_secs_f64();
            Ok(())
        };

        let embed_and_queue = |vision: &mut VisionEncoder,
                               batch: &mut Vec<(WorkItem, DecodedImage)>,
                               batch_size: &mut usize,
                               records: &mut Vec<UpsertRecord>,
                               thumbs: &mut Vec<(String, Vec<u8>)>,
                               summary: &mut IndexSummary,
                               on_event: &mut F|
         -> Result<()> {
            if batch.is_empty() {
                return Ok(());
            }
            let mut offset = 0usize;
            while offset < batch.len() {
                let take = (*batch_size).min(batch.len() - offset);
                let slice = &batch[offset..offset + take];
                let mut input_buf = Vec::with_capacity(take * tensor_len);
                for (_, dec) in slice {
                    input_buf.extend_from_slice(&dec.tensor_nchw);
                }

                let et = Instant::now();
                match vision.encode_batch(&input_buf, take) {
                    Ok(embs) => {
                        summary.embed_secs += et.elapsed().as_secs_f64();
                        for (i, (item, dec)) in slice.iter().enumerate() {
                            let emb_f32 = &embs[i * dim..(i + 1) * dim];
                            records.push(UpsertRecord {
                                path: item.path.clone(),
                                mtime_ns: item.mtime_ns,
                                size_bytes: item.size_bytes,
                                embedding: Some(f32_to_f16_le_bytes(emb_f32)),
                                error: None,
                                metadata: dec.metadata.clone(),
                            });
                            if item.is_update {
                                summary.updated += 1;
                            } else {
                                summary.added += 1;
                            }
                        }
                        offset += take;
                    }
                    Err(err) if is_oom_error(&err) && *batch_size > 1 => {
                        let old = *batch_size;
                        *batch_size = (*batch_size / 2).max(1);
                        tracing::warn!(
                            "GPU out-of-memory at batch_size={old}; halving to {} and retrying",
                            *batch_size
                        );
                        on_event(IndexEvent::BatchBackoff {
                            old_size: old,
                            new_size: *batch_size,
                        });
                    }
                    Err(err) => return Err(err),
                }
            }

            for (item, dec) in batch.drain(..) {
                thumbs.push((item.path, dec.thumbnail_jpeg));
            }
            Ok(())
        };

        while let Ok(msg) = rx.recv() {
            if is_cancelled(&opts.cancel) {
                scan_complete = false;
                break;
            }
            match msg {
                DecodeResult::Ok {
                    item,
                    decoded,
                    decode_ms,
                } => {
                    summary.decode_secs += decode_ms / 1000.0;
                    pending_ok.push((item, decoded));
                    if pending_ok.len() >= batch_size {
                        embed_and_queue(
                            &mut vision,
                            &mut pending_ok,
                            &mut batch_size,
                            &mut pending_records,
                            &mut pending_thumbs,
                            &mut summary,
                            &mut on_event,
                        )?;
                    }
                }
                DecodeResult::Err { item, error } => {
                    tracing::warn!("Failed {}: {error}", item.path);
                    pending_records.push(UpsertRecord {
                        path: item.path,
                        mtime_ns: item.mtime_ns,
                        size_bytes: item.size_bytes,
                        embedding: None,
                        error: Some(error),
                        metadata: ImageMetadata::default(),
                    });
                    summary.failed += 1;
                }
            }

            processed += 1;
            if pending_records.len() >= CHECKPOINT_MAX_ITEMS
                || last_commit.elapsed() >= Duration::from_secs(CHECKPOINT_MAX_SECS)
            {
                if !pending_ok.is_empty() {
                    embed_and_queue(
                        &mut vision,
                        &mut pending_ok,
                        &mut batch_size,
                        &mut pending_records,
                        &mut pending_thumbs,
                        &mut summary,
                        &mut on_event,
                    )?;
                }
                flush_checkpoint(
                    &mut store,
                    &mut pending_records,
                    &mut pending_thumbs,
                    paths,
                    &mut summary.write_secs,
                )?;
                last_commit = Instant::now();
            }

            on_event(IndexEvent::Progress {
                done: processed,
                total: total_work,
                failed: summary.failed,
            });
        }

        // Flush remaining items
        if !pending_ok.is_empty() {
            embed_and_queue(
                &mut vision,
                &mut pending_ok,
                &mut batch_size,
                &mut pending_records,
                &mut pending_thumbs,
                &mut summary,
                &mut on_event,
            )?;
        }
        flush_checkpoint(
            &mut store,
            &mut pending_records,
            &mut pending_thumbs,
            paths,
            &mut summary.write_secs,
        )?;

        let _ = producer.join();
    }

    // 3. Delete stale entries ONLY inside the scanned folder, after a complete scan,
    // and NEVER under unreadable dirs. (When indexing a subfolder of an existing root,
    // sibling folders are untouched.)
    if scan_complete && !is_cancelled(&opts.cancel) {
        let mut to_delete_ids = Vec::new();
        for (path, entry) in &catalog {
            if !is_under_dir(path, &canonical_root) {
                continue;
            }
            if seen_paths.contains(path) {
                continue;
            }
            let under_unreadable = unreadable_dirs.iter().any(|dir| is_under_dir(path, dir));
            if under_unreadable {
                tracing::info!("Not pruning {path} because its directory was unreadable");
                continue;
            }
            to_delete_ids.push(entry.id);
        }
        if !to_delete_ids.is_empty() {
            let wt = Instant::now();
            let deleted = store.delete_by_ids(&to_delete_ids)?;
            for id in &to_delete_ids {
                paths.remove_thumbnail(*id);
            }
            summary.removed = deleted;
            summary.write_secs += wt.elapsed().as_secs_f64();
        }
    }

    summary.total_secs = total_start.elapsed().as_secs_f64();
    Ok(summary)
}

fn file_mtime_ns(meta: &std::fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}

fn is_cancelled(flag: &Option<Arc<AtomicBool>>) -> bool {
    flag.as_ref()
        .map(|f| f.load(Ordering::Relaxed))
        .unwrap_or(false)
}

/// Index an explicit list of image files without pruning any other indexed files.
/// Files already under an existing root are associated with that root; otherwise
/// their parent directory is registered as a root.
pub fn index_files<F>(
    paths: &IndexPaths,
    manifest: &Manifest,
    files: &[PathBuf],
    batch_size: usize,
    use_cpu: bool,
    decode_workers: Option<usize>,
    cancel: Option<Arc<AtomicBool>>,
    mut on_event: F,
) -> Result<IndexSummary>
where
    F: FnMut(IndexEvent),
{
    let total_start = Instant::now();
    let _lock = WriterLock::acquire(paths)?;

    let mut store = Store::open_for_write(&paths.db)?;
    let _rebuilt = store.check_or_init_meta(manifest, false)?;
    let mut vision = VisionEncoder::load(&paths.models_dir, manifest, use_cpu)?;

    let mut summary = IndexSummary {
        provider: vision.provider().to_string(),
        ..Default::default()
    };

    let existing_roots = store.list_roots()?;
    let mut root_id_by_path: std::collections::HashMap<String, i64> = existing_roots
        .iter()
        .map(|r| (r.path.clone(), r.id))
        .collect();
    let mut root_entries: std::collections::HashMap<i64, std::collections::HashMap<String, crate::store::CatalogEntry>> =
        std::collections::HashMap::new();

    // Resolve each file to `(root_id, WorkItem)`
    let mut grouped: std::collections::BTreeMap<i64, Vec<WorkItem>> = std::collections::BTreeMap::new();
    let mut seen = HashSet::new();

    for raw in files {
        if !raw.is_file() {
            summary.failed += 1;
            on_event(IndexEvent::Message(format!("Skipping missing file: {}", raw.display())));
            continue;
        }
        if !is_supported_image(raw) {
            summary.skipped += 1;
            continue;
        }
        let canonical = match normalize_path(raw) {
            Ok(p) => p,
            Err(err) => {
                summary.non_unicode_skipped += 1;
                tracing::warn!("Skipping {}: {err}", raw.display());
                continue;
            }
        };
        if !seen.insert(canonical.clone()) {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&canonical) else {
            summary.failed += 1;
            continue;
        };
        if is_symlink_or_junction(&meta) {
            summary.skipped += 1;
            continue;
        }

        // Find existing containing root or register the file's parent directory.
        let root_id = if let Some((_rp, rid)) = root_id_by_path
            .iter()
            .find(|(rp, _)| is_under_dir(&canonical, rp))
            .map(|(rp, &rid)| (rp.clone(), rid))
        {
            rid
        } else {
            let Some(parent) = Path::new(&canonical).parent() else {
                summary.failed += 1;
                continue;
            };
            let parent_str = parent.to_string_lossy().into_owned();
            if let Some(&rid) = root_id_by_path.get(&parent_str) {
                rid
            } else {
                match store.ensure_root(&parent_str) {
                    Ok(rid) => {
                        root_id_by_path.insert(parent_str, rid);
                        rid
                    }
                    Err(err) => {
                        summary.failed += 1;
                        tracing::warn!("Skipping {canonical}: {err}");
                        on_event(IndexEvent::Message(format!("Skipping {canonical}: {err}")));
                        continue;
                    }
                }
            }
        };

        let catalog = match root_entries.entry(root_id) {
            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => v.insert(store.load_root_entries(root_id)?),
        };

        let mtime_ns = file_mtime_ns(&meta);
        let size_bytes = meta.len() as i64;
        if let Some(existing) = catalog.get(&canonical) {
            let unchanged = existing.mtime_ns == mtime_ns && existing.size_bytes == size_bytes;
            if unchanged && existing.has_embedding {
                summary.skipped += 1;
                continue;
            }
            grouped.entry(root_id).or_default().push(WorkItem {
                path: canonical,
                mtime_ns,
                size_bytes,
                is_update: true,
            });
        } else {
            grouped.entry(root_id).or_default().push(WorkItem {
                path: canonical,
                mtime_ns,
                size_bytes,
                is_update: false,
            });
        }
    }

    let total_work: usize = grouped.values().map(|v| v.len()).sum();
    on_event(IndexEvent::ScanFinished {
        to_process: total_work,
        skipped: summary.skipped,
        unreadable_dirs: 0,
    });

    let mut cur_batch = batch_size.max(1);
    let workers = decode_workers
        .unwrap_or_else(|| (std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)).clamp(2, 8));
    let tensor_len = 3 * manifest.image_size * manifest.image_size;
    let dim = manifest.dim;
    let mut processed = 0usize;

    for (root_id, items) in grouped {
        if is_cancelled(&cancel) {
            break;
        }
        let (tx, rx) = bounded::<DecodeResult>((cur_batch * 4).clamp(16, 128));
        let manifest_clone = manifest.clone();
        let cancel_clone = cancel.clone();

        let producer = thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap_or_else(|_| rayon::ThreadPoolBuilder::new().build().unwrap());
            pool.install(|| {
                items.into_par_iter().for_each_with(tx, |sender, item| {
                    if is_cancelled(&cancel_clone) {
                        return;
                    }
                    let t0 = Instant::now();
                    let res = match decode_and_preprocess(Path::new(&item.path), &manifest_clone) {
                        Ok(decoded) => DecodeResult::Ok {
                            item,
                            decoded,
                            decode_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        },
                        Err(err) => DecodeResult::Err {
                            item,
                            error: format!("{err:#}"),
                        },
                    };
                    let _ = sender.send(res);
                });
            });
        });

        let mut pending_ok: Vec<(WorkItem, DecodedImage)> = Vec::with_capacity(cur_batch);
        let mut pending_records: Vec<UpsertRecord> = Vec::new();
        let mut pending_thumbs: Vec<(String, Vec<u8>)> = Vec::new();

        let flush_group = |store: &mut Store,
                           vision: &mut VisionEncoder,
                           pending_ok: &mut Vec<(WorkItem, DecodedImage)>,
                           cur_batch: &mut usize,
                           pending_records: &mut Vec<UpsertRecord>,
                           pending_thumbs: &mut Vec<(String, Vec<u8>)>,
                           summary: &mut IndexSummary,
                           on_event: &mut F|
         -> Result<()> {
            let mut offset = 0usize;
            while offset < pending_ok.len() {
                let take = (*cur_batch).min(pending_ok.len() - offset);
                let slice = &pending_ok[offset..offset + take];
                let mut input_buf = Vec::with_capacity(take * tensor_len);
                for (_, dec) in slice {
                    input_buf.extend_from_slice(&dec.tensor_nchw);
                }
                let et = Instant::now();
                match vision.encode_batch(&input_buf, take) {
                    Ok(embs) => {
                        summary.embed_secs += et.elapsed().as_secs_f64();
                        for (i, (item, dec)) in slice.iter().enumerate() {
                            let emb_f32 = &embs[i * dim..(i + 1) * dim];
                            pending_records.push(UpsertRecord {
                                path: item.path.clone(),
                                mtime_ns: item.mtime_ns,
                                size_bytes: item.size_bytes,
                                embedding: Some(f32_to_f16_le_bytes(emb_f32)),
                                error: None,
                                metadata: dec.metadata.clone(),
                            });
                            if item.is_update {
                                summary.updated += 1;
                            } else {
                                summary.added += 1;
                            }
                        }
                        offset += take;
                    }
                    Err(err) if is_oom_error(&err) && *cur_batch > 1 => {
                        let old = *cur_batch;
                        *cur_batch = (*cur_batch / 2).max(1);
                        on_event(IndexEvent::BatchBackoff {
                            old_size: old,
                            new_size: *cur_batch,
                        });
                    }
                    Err(err) => return Err(err),
                }
            }
            for (item, dec) in pending_ok.drain(..) {
                pending_thumbs.push((item.path, dec.thumbnail_jpeg));
            }
            if !pending_records.is_empty() {
                let wt = Instant::now();
                let ids = store.upsert_batch(root_id, pending_records)?;
                let mut thumb_map = std::collections::HashMap::with_capacity(pending_thumbs.len());
                for (p, bytes) in pending_thumbs.drain(..) {
                    thumb_map.insert(p, bytes);
                }
                for (id, p) in ids {
                    if let Some(bytes) = thumb_map.remove(&p)
                        && let Err(e) = write_thumbnail(&paths.thumb_path(id), &bytes)
                    {
                        tracing::warn!("Failed to write thumbnail for id={id} ({p}): {e}");
                    }
                }
                pending_records.clear();
                summary.write_secs += wt.elapsed().as_secs_f64();
            }
            Ok(())
        };

        while let Ok(msg) = rx.recv() {
            if is_cancelled(&cancel) {
                break;
            }
            match msg {
                DecodeResult::Ok {
                    item,
                    decoded,
                    decode_ms,
                } => {
                    summary.decode_secs += decode_ms / 1000.0;
                    pending_ok.push((item, decoded));
                    if pending_ok.len() >= cur_batch {
                        flush_group(
                            &mut store,
                            &mut vision,
                            &mut pending_ok,
                            &mut cur_batch,
                            &mut pending_records,
                            &mut pending_thumbs,
                            &mut summary,
                            &mut on_event,
                        )?;
                    }
                }
                DecodeResult::Err { item, error } => {
                    tracing::warn!("Failed {}: {error}", item.path);
                    pending_records.push(UpsertRecord {
                        path: item.path,
                        mtime_ns: item.mtime_ns,
                        size_bytes: item.size_bytes,
                        embedding: None,
                        error: Some(error),
                        metadata: ImageMetadata::default(),
                    });
                    summary.failed += 1;
                }
            }
            processed += 1;
            on_event(IndexEvent::Progress {
                done: processed,
                total: total_work,
                failed: summary.failed,
            });
        }

        flush_group(
            &mut store,
            &mut vision,
            &mut pending_ok,
            &mut cur_batch,
            &mut pending_records,
            &mut pending_thumbs,
            &mut summary,
            &mut on_event,
        )?;
        let _ = producer.join();
    }

    summary.total_secs = total_start.elapsed().as_secs_f64();
    Ok(summary)
}

/// Backfill EXIF date, GPS/location, camera, and dimensions for already-indexed rows
/// without re-embedding them. Safe to run repeatedly.
pub fn backfill_missing_metadata(paths: &IndexPaths) -> Result<usize> {
    if !paths.db.is_file() {
        return Ok(0);
    }
    let _lock = WriterLock::acquire(paths)?;
    let mut store = Store::open_for_write(&paths.db)?;
    let todo = store.list_images_needing_metadata()?;
    if todo.is_empty() {
        return Ok(0);
    }
    let extracted: Vec<(i64, ImageMetadata)> = todo
        .into_par_iter()
        .map(|(id, p)| (id, extract_metadata_from_path(Path::new(&p))))
        .collect();
    let updated = store.update_metadata_batch(&extracted)?;
    tracing::info!("Backfilled metadata for {updated} indexed image(s)");
    Ok(updated)
}

#[allow(dead_code)]
fn _send_bound(_: Sender<DecodeResult>) {}
