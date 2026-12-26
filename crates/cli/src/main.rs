mod mcp;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use imgsearch_core::indexer::IndexEvent;
use imgsearch_core::paths::{normalize_path, normalize_path_lexical};
use imgsearch_core::{
    DownloadProgress, IndexOptions, IndexPaths, IndexSummary, Manifest, Store, TextEncoder,
    VectorIndex, VisionEncoder, WriterLock, backfill_missing_metadata, check_for_update,
    encode_query_image, index_files, index_root,
};

#[derive(Parser)]
#[command(
    name = "lynx-cli",
    version,
    about = "Lynx — local semantic image search indexer and CLI"
)]
struct Cli {
    /// Override index directory (default: %LOCALAPPDATA%\imgsearch)
    #[arg(long, global = true)]
    index_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Index a folder of images (incremental by default)
    Index {
        /// Folder path to index
        folder: PathBuf,

        /// Vision encoder batch size (halves automatically on GPU OOM)
        #[arg(long, default_value_t = 32)]
        batch_size: usize,

        /// Re-embed all images (required after model or preprocessing change)
        #[arg(long)]
        rebuild: bool,

        /// Allow CPU indexing explicitly (default requires CUDA)
        #[arg(long)]
        cpu: bool,

        /// Retry previously failed files even if unchanged
        #[arg(long)]
        retry_failed: bool,

        /// Number of CPU decode worker threads
        #[arg(long)]
        workers: Option<usize>,

        /// Emit progress events as JSON lines (used by the desktop app)
        #[arg(long, hide = true)]
        json_events: bool,
    },

    /// Index specific image files without pruning other indexed files
    IndexFiles {
        /// Image file paths to index
        files: Vec<PathBuf>,

        /// Read image file paths (one per line, UTF-8) from a file
        #[arg(long)]
        files_from: Option<PathBuf>,

        /// Vision encoder batch size (halves automatically on GPU OOM)
        #[arg(long, default_value_t = 32)]
        batch_size: usize,

        /// Allow CPU indexing explicitly (default requires CUDA)
        #[arg(long)]
        cpu: bool,

        /// Retry previously failed files even if unchanged
        #[arg(long)]
        retry_failed: bool,

        /// Number of CPU decode worker threads
        #[arg(long)]
        workers: Option<usize>,

        /// Emit progress events as JSON lines (used by the desktop app)
        #[arg(long, hide = true)]
        json_events: bool,
    },

    /// Search indexed images with a natural-language query
    Search {
        /// Natural-language search query
        query: String,

        /// Number of results to return
        #[arg(long, default_value_t = 10)]
        top: usize,
    },

    /// Find visually similar indexed images using a photo file or an indexed photo ID
    SearchImage {
        /// Path to a query image file on disk
        file: Option<PathBuf>,

        /// Numeric ID of an already-indexed photo (instant lookup, no model load)
        #[arg(long)]
        id: Option<i64>,

        /// Number of results to return
        #[arg(long, default_value_t = 10)]
        top: usize,

        /// Encode the query image on CPU instead of CUDA
        #[arg(long)]
        cpu: bool,

        /// Include the query photo itself when searching by --id
        #[arg(long)]
        include_self: bool,

        /// Output results as JSON
        #[arg(long)]
        json: bool,
    },

    /// Show index status, roots, model info, and database size
    Status,

    /// Remove an indexed root folder and its thumbnails from the catalog
    Remove {
        /// Root folder path to remove
        folder: PathBuf,
    },

    /// Download and SHA-256 verify model files defined in manifest.json
    DownloadModel,

    /// Backfill EXIF date, location, camera, and dimensions for already-indexed images
    BackfillMeta,

    /// Check if a newer version of Lynx is available on GitHub Releases
    CheckUpdate,

    /// Run a local stdio MCP server exposing Lynx tools to AI assistants
    Mcp,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let is_mcp = matches!(cli.command, Commands::Mcp);
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_target(false)
        .with_writer(move || -> Box<dyn std::io::Write> {
            if is_mcp {
                Box::new(std::io::stderr())
            } else {
                Box::new(std::io::stdout())
            }
        })
        .init();
    let paths = match cli.index_dir {
        Some(dir) => IndexPaths::from_root(dir),
        None => IndexPaths::default_paths()?,
    };
    let manifest = Manifest::load_default().context("Failed to load model manifest")?;

    match cli.command {
        Commands::Index {
            folder,
            batch_size,
            rebuild,
            cpu,
            retry_failed,
            workers,
            json_events,
        } => {
            let res = cmd_index(
                &paths,
                &manifest,
                folder,
                batch_size,
                rebuild,
                cpu,
                retry_failed,
                workers,
                json_events,
            );
            if let Err(err) = res {
                if json_events {
                    emit_json(serde_json::json!({ "type": "error", "message": format!("{err:#}") }));
                    std::process::exit(1);
                }
                return Err(err);
            }
            Ok(())
        }
        Commands::IndexFiles {
            files,
            files_from,
            batch_size,
            cpu,
            retry_failed: _,
            workers,
            json_events,
        } => {
            let res = cmd_index_files(
                &paths,
                &manifest,
                files,
                files_from,
                batch_size,
                cpu,
                workers,
                json_events,
            );
            if let Err(err) = res {
                if json_events {
                    emit_json(serde_json::json!({ "type": "error", "message": format!("{err:#}") }));
                    std::process::exit(1);
                }
                return Err(err);
            }
            Ok(())
        }
        Commands::Search { query, top } => cmd_search(&paths, &manifest, &query, top),
        Commands::SearchImage {
            file,
            id,
            top,
            cpu,
            include_self,
            json,
        } => cmd_search_image(&paths, &manifest, file, id, top, cpu, include_self, json),
        Commands::Status => cmd_status(&paths, &manifest),
        Commands::Remove { folder } => cmd_remove(&paths, folder),
        Commands::DownloadModel => cmd_download_model(&paths, &manifest),
        Commands::BackfillMeta => {
            let updated = backfill_missing_metadata(&paths)?;
            println!("Updated metadata for {updated} indexed image(s).");
            Ok(())
        }
        Commands::CheckUpdate => {
            let info = check_for_update()?;
            if info.update_available {
                println!(
                    "Update available: v{} -> v{}",
                    info.current_version, info.latest_version
                );
                if let Some(url) = info.download_url {
                    println!("Download: {url}");
                }
                println!("Release:  {}", info.release_url);
            } else {
                println!("Lynx is up to date (v{}).", info.current_version);
            }
            Ok(())
        }
        Commands::Mcp => mcp::run_mcp_server(paths, manifest),
    }
}

fn cmd_download_model(paths: &IndexPaths, manifest: &Manifest) -> Result<()> {
    paths.ensure_dirs()?;
    println!(
        "Model: {} (dim={}, image_size={})",
        manifest.model_id, manifest.dim, manifest.image_size
    );
    download_with_progress(|cb| manifest.ensure_all_files(&paths.models_dir, |p| cb(p)))?;
    println!("All model files verified in {}", paths.models_dir.display());
    Ok(())
}

fn emit_json(value: serde_json::Value) {
    println!("{value}");
    use std::io::Write;
    let _ = std::io::stdout().flush();
}

#[allow(clippy::too_many_arguments)]
fn cmd_index(
    paths: &IndexPaths,
    manifest: &Manifest,
    folder: PathBuf,
    batch_size: usize,
    rebuild: bool,
    use_cpu: bool,
    retry_failed: bool,
    decode_workers: Option<usize>,
    json_events: bool,
) -> Result<()> {
    paths.ensure_dirs()?;

    // Ensure vision model is present and verified before starting.
    if !manifest.vision_path(&paths.models_dir).is_file() {
        if json_events {
            emit_json(serde_json::json!({
                "type": "message",
                "message": format!("Downloading {}...", manifest.files.vision.filename)
            }));
            manifest.ensure_vision_files(&paths.models_dir, |p| {
                emit_json(serde_json::json!({
                    "type": "download",
                    "file": p.file,
                    "downloaded": p.downloaded,
                    "total": p.total,
                    "stage": p.stage,
                }));
            })?;
        } else {
            println!(
                "Vision model {} missing; downloading...",
                manifest.files.vision.filename
            );
            download_with_progress(|cb| manifest.ensure_vision_files(&paths.models_dir, |p| cb(p)))?;
        }
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let opts = IndexOptions {
        root: folder,
        batch_size,
        rebuild,
        use_cpu,
        retry_failed,
        decode_workers,
        cancel: Some(cancel),
    };

    let summary = run_with_reporter(json_events, |on_event| index_root(paths, manifest, &opts, on_event))?;

    if json_events {
        emit_summary_json(&summary);
        return Ok(());
    }

    print_summary(&summary);

    if rebuild {
        let store = Store::open_read_only(&paths.db)?;
        let roots = store.list_roots()?;
        if roots.len() > 1 {
            println!(
                "  note: --rebuild cleared embeddings for all {} roots. Re-run `imgsearch-cli index <root>` on the remaining roots.",
                roots.len()
            );
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_index_files(
    paths: &IndexPaths,
    manifest: &Manifest,
    mut files: Vec<PathBuf>,
    files_from: Option<PathBuf>,
    batch_size: usize,
    use_cpu: bool,
    decode_workers: Option<usize>,
    json_events: bool,
) -> Result<()> {
    paths.ensure_dirs()?;

    if let Some(list_path) = files_from {
        let content = std::fs::read_to_string(&list_path)
            .with_context(|| format!("Failed to read file list {}", list_path.display()))?;
        for line in content.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                files.push(PathBuf::from(trimmed));
            }
        }
    }

    if files.is_empty() {
        bail!("No image files specified");
    }

    if !manifest.vision_path(&paths.models_dir).is_file() {
        if json_events {
            emit_json(serde_json::json!({
                "type": "message",
                "message": format!("Downloading {}...", manifest.files.vision.filename)
            }));
            manifest.ensure_vision_files(&paths.models_dir, |p| {
                emit_json(serde_json::json!({
                    "type": "download",
                    "file": p.file,
                    "downloaded": p.downloaded,
                    "total": p.total,
                    "stage": p.stage,
                }));
            })?;
        } else {
            println!(
                "Vision model {} missing; downloading...",
                manifest.files.vision.filename
            );
            download_with_progress(|cb| manifest.ensure_vision_files(&paths.models_dir, |p| cb(p)))?;
        }
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let summary = run_with_reporter(json_events, |on_event| {
        index_files(
            paths,
            manifest,
            &files,
            batch_size,
            use_cpu,
            decode_workers,
            Some(cancel),
            on_event,
        )
    })?;

    if json_events {
        emit_summary_json(&summary);
        return Ok(());
    }

    print_summary(&summary);
    Ok(())
}

fn run_with_reporter<F>(json_events: bool, runner: F) -> Result<IndexSummary>
where
    F: FnOnce(&mut dyn FnMut(IndexEvent)) -> Result<IndexSummary>,
{
    if json_events {
        let mut cb = |event: IndexEvent| match event {
            IndexEvent::Message(msg) => {
                emit_json(serde_json::json!({ "type": "message", "message": msg }));
            }
            IndexEvent::ScanFinished {
                to_process,
                skipped,
                unreadable_dirs,
            } => {
                emit_json(serde_json::json!({
                    "type": "scan",
                    "to_process": to_process,
                    "skipped": skipped,
                    "unreadable_dirs": unreadable_dirs,
                }));
            }
            IndexEvent::Progress {
                done,
                total,
                failed,
            } => {
                emit_json(serde_json::json!({
                    "type": "progress",
                    "done": done,
                    "total": total,
                    "failed": failed,
                }));
            }
            IndexEvent::BatchBackoff { old_size, new_size } => {
                emit_json(serde_json::json!({
                    "type": "message",
                    "message": format!("GPU OOM at batch_size={old_size}; retrying with {new_size}")
                }));
            }
        };
        return runner(&mut cb);
    }

    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::with_template("{spinner:.green} {msg}")
            .unwrap()
            .tick_chars("|/-\\ "),
    );
    pb.enable_steady_tick(std::time::Duration::from_millis(120));

    let mut cb = |event: IndexEvent| match event {
        IndexEvent::Message(msg) => pb.set_message(msg),
        IndexEvent::ScanFinished {
            to_process,
            skipped,
            unreadable_dirs,
        } => {
            if to_process == 0 {
                pb.finish_with_message(format!(
                    "Up to date ({skipped} skipped, {unreadable_dirs} unreadable dirs)"
                ));
            } else {
                pb.set_length(to_process as u64);
                pb.set_style(
                    ProgressStyle::with_template(
                        "[{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({per_sec}) ETA {eta} {msg}",
                    )
                    .unwrap()
                    .progress_chars("=>-"),
                );
                pb.set_message(format!("skipped={skipped}"));
            }
        }
        IndexEvent::Progress {
            done,
            total: _,
            failed,
        } => {
            pb.set_position(done as u64);
            if failed > 0 {
                pb.set_message(format!("failed={failed}"));
            }
        }
        IndexEvent::BatchBackoff { old_size, new_size } => {
            pb.println(format!(
                "GPU OOM at batch_size={old_size}; retrying with batch_size={new_size}"
            ));
        }
    };

    let summary = runner(&mut cb)?;
    if !pb.is_finished() {
        pb.finish_and_clear();
    }
    Ok(summary)
}

fn emit_summary_json(summary: &IndexSummary) {
    emit_json(serde_json::json!({
        "type": "done",
        "added": summary.added,
        "updated": summary.updated,
        "removed": summary.removed,
        "skipped": summary.skipped,
        "failed": summary.failed,
        "provider": summary.provider,
        "total_secs": summary.total_secs,
        "unreadable_dirs": summary.unreadable_dirs,
    }));
}

fn print_summary(summary: &IndexSummary) {
    let processed = summary.added + summary.updated + summary.failed;
    let throughput = if summary.total_secs > 0.0 && processed > 0 {
        processed as f64 / summary.total_secs
    } else {
        0.0
    };

    println!("Indexing complete (provider={})", summary.provider);
    println!(
        "  added:   {}\n  updated: {}\n  removed: {}\n  skipped: {}\n  failed:  {}",
        summary.added, summary.updated, summary.removed, summary.skipped, summary.failed
    );
    if summary.unreadable_dirs > 0 {
        println!(
            "  warning: {} unreadable directory(ies) encountered; entries under them were NOT pruned",
            summary.unreadable_dirs
        );
    }
    if summary.non_unicode_skipped > 0 {
        println!(
            "  warning: {} non-Unicode path(s) skipped",
            summary.non_unicode_skipped
        );
    }
    println!(
        "  timings: total={:.2}s walk={:.2}s decode(cpu-sum)={:.2}s embed={:.2}s write={:.2}s ({:.1} img/s)",
        summary.total_secs,
        summary.walk_secs,
        summary.decode_secs,
        summary.embed_secs,
        summary.write_secs,
        throughput
    );
}

fn cmd_search(paths: &IndexPaths, manifest: &Manifest, query: &str, top: usize) -> Result<()> {
    if !paths.db.is_file() {
        bail!(
            "No index found at {}. Run `imgsearch-cli index \"<folder>\"` first.",
            paths.db.display()
        );
    }
    if query.trim().is_empty() {
        bail!("Search query cannot be empty");
    }

    if !manifest.text_files_present(&paths.models_dir) {
        println!("Text model or tokenizer missing; downloading...");
        download_with_progress(|cb| manifest.ensure_text_files(&paths.models_dir, |p| cb(p)))?;
    }

    let store = Store::open_read_only(&paths.db)?;
    let index = VectorIndex::load(&store)?;
    if index.is_empty() {
        println!("Index is empty. Run `imgsearch-cli index \"<folder>\"` to add images.");
        return Ok(());
    }

    let mut encoder = TextEncoder::load(&paths.models_dir, manifest)?;
    let t0 = Instant::now();
    let q_vec = encoder.encode(query)?;
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let ranked = index.search_top_k(&q_vec, top)?;
    let hits = VectorIndex::resolve_hits(&store, ranked)?;
    let search_ms = t1.elapsed().as_secs_f64() * 1000.0;

    println!(
        "{} result(s) from {} indexed images (encode={:.1}ms, search={:.1}ms, provider={})",
        hits.len(),
        index.len(),
        encode_ms,
        search_ms,
        encoder.provider()
    );
    for (i, hit) in hits.iter().enumerate() {
        println!("{:>3}. [{:.4}] {}", i + 1, hit.score, hit.path);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_search_image(
    paths: &IndexPaths,
    manifest: &Manifest,
    file: Option<PathBuf>,
    photo_id: Option<i64>,
    top: usize,
    use_cpu: bool,
    include_self: bool,
    json_out: bool,
) -> Result<()> {
    if !paths.db.is_file() {
        bail!(
            "No index found at {}. Run `lynx-cli index \"<folder>\"` first.",
            paths.db.display()
        );
    }
    if file.is_some() == photo_id.is_some() {
        bail!("Provide either an image file path OR --id <PHOTO_ID> (not both or neither).");
    }

    let store = Store::open_read_only(&paths.db)?;
    let index = VectorIndex::load(&store)?;
    if index.is_empty() {
        if json_out {
            emit_json(serde_json::json!({ "hits": [], "indexed_count": 0 }));
        } else {
            println!("Index is empty. Run `lynx-cli index \"<folder>\"` to add images.");
        }
        return Ok(());
    }

    let total_t0 = Instant::now();
    let (q_vec, encode_ms, provider, exclude_id, mode, query_label) = match (photo_id, file) {
        (Some(id), None) => {
            let e_t0 = Instant::now();
            let vec = index
                .get_vector_by_id(id)
                .or_else(|| store.get_embedding_by_id(id, manifest.dim).ok().flatten())
                .ok_or_else(|| anyhow::anyhow!("Indexed photo id={id} not found or has no embedding."))?;
            let enc_ms = e_t0.elapsed().as_secs_f64() * 1000.0;
            let ex = if include_self { None } else { Some(id) };
            let label = store
                .get_image_path_by_id(id)?
                .unwrap_or_else(|| format!("id:{id}"));
            (vec, enc_ms, "index".to_string(), ex, "image_id", label)
        }
        (None, Some(img_path)) => {
            if !img_path.is_file() {
                bail!("Query image not found: {}", img_path.display());
            }
            if !manifest.vision_path(&paths.models_dir).is_file() {
                if !json_out {
                    println!(
                        "Vision model {} missing; downloading...",
                        manifest.files.vision.filename
                    );
                    download_with_progress(|cb| manifest.ensure_vision_files(&paths.models_dir, |p| cb(p)))?;
                } else {
                    manifest.ensure_vision_files(&paths.models_dir, |_| {})?;
                }
            }
            let mut vision = VisionEncoder::load(&paths.models_dir, manifest, use_cpu)?;
            let prov = vision.provider().to_string();
            let e_t0 = Instant::now();
            let (vec, _thumb) = encode_query_image(&img_path, manifest, &mut vision)?;
            let enc_ms = e_t0.elapsed().as_secs_f64() * 1000.0;
            let label = img_path.display().to_string();
            (vec, enc_ms, prov, None, "image_file", label)
        }
        _ => unreachable!(),
    };

    let s_t0 = Instant::now();
    let ranked = index.search_top_k_filtered_excluding(&q_vec, top, None, exclude_id)?;
    let hits = VectorIndex::resolve_hits(&store, ranked)?;
    let search_ms = s_t0.elapsed().as_secs_f64() * 1000.0;
    let query_ms = total_t0.elapsed().as_secs_f64() * 1000.0;

    if json_out {
        emit_json(serde_json::json!({
            "mode": mode,
            "query": query_label,
            "hits": hits,
            "indexed_count": index.len(),
            "query_ms": query_ms,
            "encode_ms": encode_ms,
            "search_ms": search_ms,
            "provider": provider,
        }));
        return Ok(());
    }

    println!(
        "{} similar result(s) from {} indexed images (mode={}, encode={:.1}ms, search={:.1}ms, provider={})",
        hits.len(),
        index.len(),
        mode,
        encode_ms,
        search_ms,
        provider
    );
    for (i, hit) in hits.iter().enumerate() {
        println!("{:>3}. [{:.4}] {}", i + 1, hit.score, hit.path);
    }
    Ok(())
}

fn cmd_status(paths: &IndexPaths, manifest: &Manifest) -> Result<()> {
    println!("Index directory: {}", paths.root.display());
    println!(
        "Manifest model:  {} (dim={}, image_size={}, pp_ver={})",
        manifest.model_id, manifest.dim, manifest.image_size, manifest.preprocess_version
    );
    let missing = manifest.missing_files(&paths.models_dir);
    if missing.is_empty() {
        println!("Models:          ready ({})", paths.models_dir.display());
    } else {
        println!(
            "Models:          missing {:?} (run `imgsearch-cli download-model`)",
            missing
        );
    }

    if !paths.db.is_file() {
        println!("Catalog:         not created yet");
        return Ok(());
    }

    let store = Store::open_read_only(&paths.db)?;
    let stats = store.stats(&paths.db)?;
    let db_bytes = paths.db_storage_bytes();
    let thumbs_bytes = paths.thumbs_storage_bytes();
    let total_index_bytes = db_bytes.saturating_add(thumbs_bytes);
    println!(
        "Catalog DB:      {} ({:.2} MB)",
        paths.db.display(),
        stats.db_size_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "Index storage:   {:.2} MB (DB {:.2} MB + thumbnails {:.2} MB)",
        total_index_bytes as f64 / (1024.0 * 1024.0),
        db_bytes as f64 / (1024.0 * 1024.0),
        thumbs_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "DB model:        {} (dim={}, pp_ver={})",
        stats.model_id.as_deref().unwrap_or("<unset>"),
        stats.dim.map(|d| d.to_string()).unwrap_or_else(|| "?".into()),
        stats
            .preprocess_version
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".into())
    );
    println!(
        "Images:          {} indexed, {} failed, {} total rows",
        stats.indexed_count, stats.failed_count, stats.total_rows
    );
    println!("Roots ({}):", stats.roots.len());
    for root in &stats.roots {
        println!(
            "  - {} ({} indexed, {} failed)",
            root.path, root.indexed_count, root.failed_count
        );
    }
    Ok(())
}

fn cmd_remove(paths: &IndexPaths, folder: PathBuf) -> Result<()> {
    if !paths.db.is_file() {
        bail!("No index found at {}", paths.db.display());
    }
    let _lock = WriterLock::acquire(paths)?;
    let target = normalize_path(&folder)
        .or_else(|_| normalize_path_lexical(&folder))
        .context("Invalid folder path")?;

    let mut store = Store::open_for_write(&paths.db)?;
    let (removed, ids) = store.remove_root(&target)?;
    if removed == 0 && ids.is_empty() {
        // Check if root itself existed with 0 images
        let exists = store.list_roots()?.iter().any(|r| {
            (cfg!(windows) && r.path.eq_ignore_ascii_case(&target)) || r.path == target
        });
        if !exists {
            println!("Root not found in index: {target}");
            return Ok(());
        }
    }
    for id in &ids {
        paths.remove_thumbnail(*id);
    }
    println!("Removed root '{target}' and {removed} indexed image(s) (with thumbnails).");
    Ok(())
}

fn download_with_progress<F>(f: F) -> Result<()>
where
    F: FnOnce(&mut dyn FnMut(DownloadProgress)) -> Result<()>,
{
    let mut current_file = String::new();
    let mut pb: Option<ProgressBar> = None;
    let mut cb = |prog: DownloadProgress| {
        if prog.file != current_file {
            if let Some(old) = pb.take() {
                old.finish_and_clear();
            }
            current_file = prog.file.clone();
            let bar = if prog.total > 0 {
                let b = ProgressBar::new(prog.total);
                b.set_style(
                    ProgressStyle::with_template(
                        "{msg} [{bar:35.green/white}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})",
                    )
                    .unwrap()
                    .progress_chars("=>-"),
                );
                b
            } else {
                ProgressBar::new_spinner()
            };
            pb = Some(bar);
        }
        if let Some(bar) = &pb {
            bar.set_message(format!("{} {}", prog.stage, prog.file));
            if prog.total > 0 {
                bar.set_position(prog.downloaded.min(prog.total));
            }
            if prog.stage == "done" {
                bar.finish_with_message(format!("Verified {}", prog.file));
            }
        }
    };
    f(&mut cb)?;
    if let Some(bar) = pb {
        bar.finish_and_clear();
    }
    Ok(())
}
