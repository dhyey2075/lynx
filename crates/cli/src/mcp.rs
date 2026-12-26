use anyhow::{Context, Result};
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{CallToolResult, ContentBlock, ServerCapabilities, ServerConfig};
use rmcp::{ErrorData as McpError, ServerHandler, ServiceExt, tool, tool_handler, tool_router, transport::stdio};
use schemars::JsonSchema;
use serde::Deserialize;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use imgsearch_core::paths::{normalize_path, normalize_path_lexical};
use imgsearch_core::{
    ExtractedFilters, IndexOptions, IndexPaths, Manifest, Store, TextEncoder, VectorIndex,
    VisionEncoder, WriterLock, backfill_missing_metadata, check_for_update, detect_gemma_model,
    encode_query_image, extract_filters_with_gemma, ground_filters_with_catalog, index_files,
    index_root,
};

struct SearchEngine {
    encoder: TextEncoder,
    vectors: VectorIndex,
}

#[derive(Clone)]
pub struct LynxMcp {
    paths: IndexPaths,
    manifest: Manifest,
    engine: Arc<Mutex<Option<SearchEngine>>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchPhotosArgs {
    /// Natural-language photo search query (e.g. "red car on a rainy street").
    pub query: String,
    /// Maximum number of results to return (default 20, max 100).
    pub top: Option<usize>,
    /// Optional start date filter (YYYY-MM-DD or YYYY).
    pub date_from: Option<String>,
    /// Optional end date filter (YYYY-MM-DD or YYYY).
    pub date_to: Option<String>,
    /// Optional city, state, or country filter (e.g. "Ankleshwar", "Gujarat").
    pub location: Option<String>,
    /// Optional camera brand or model filter (e.g. "Redmi", "Pixel").
    pub camera: Option<String>,
    /// Set true to extract date/location/camera filters via local Ollama Gemma (requires GPU/Ollama). Default false for instant search.
    pub use_llm_filters: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SearchSimilarImagesArgs {
    /// Absolute path to a query image file on disk. Provide either image_path or photo_id.
    pub image_path: Option<String>,
    /// Numeric ID of an already-indexed photo to find similar images for (instant lookup).
    pub photo_id: Option<i64>,
    /// Maximum number of results to return (default 20, max 100).
    pub top: Option<usize>,
    /// Optional start date filter (YYYY-MM-DD or YYYY).
    pub date_from: Option<String>,
    /// Optional end date filter (YYYY-MM-DD or YYYY).
    pub date_to: Option<String>,
    /// Optional city, state, or country filter.
    pub location: Option<String>,
    /// Optional camera brand or model filter.
    pub camera: Option<String>,
    /// Include the query photo itself when searching by photo_id (default false).
    pub include_self: Option<bool>,
    /// Explicitly run image encoding on CPU instead of CUDA (for image_path mode).
    pub cpu: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct IndexFolderArgs {
    /// Absolute path of the folder containing images to index.
    pub folder: String,
    /// Vision encoder batch size (default 32; auto-halves on GPU OOM).
    pub batch_size: Option<usize>,
    /// Re-embed all images (required after model or preprocessing changes).
    pub rebuild: Option<bool>,
    /// Explicitly run vision indexing on CPU instead of CUDA.
    pub cpu: Option<bool>,
    /// Retry previously failed files even if unchanged.
    pub retry_failed: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct IndexFilesArgs {
    /// List of absolute image file paths to index without pruning other files.
    pub files: Vec<String>,
    /// Vision encoder batch size (default 32).
    pub batch_size: Option<usize>,
    /// Explicitly run vision indexing on CPU instead of CUDA.
    pub cpu: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct FolderArg {
    /// Folder path to remove from the index.
    pub folder: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct PhotoIdArg {
    /// Numeric photo ID returned by search_photos.
    pub id: i64,
}

fn json_ok(val: serde_json::Value) -> Result<CallToolResult, McpError> {
    Ok(CallToolResult::success(vec![ContentBlock::text(
        serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string()),
    )]))
}

fn mcp_err(msg: impl Into<String>) -> McpError {
    McpError::internal_error(msg.into(), None)
}

#[tool_router]
impl LynxMcp {
    pub fn new(paths: IndexPaths, manifest: Manifest) -> Self {
        Self {
            paths,
            manifest,
            engine: Arc::new(Mutex::new(None)),
        }
    }

    #[tool(description = "Search indexed local photos with a plain-English query and optional date, location, or camera filters.")]
    async fn search_photos(
        &self,
        Parameters(args): Parameters<SearchPhotosArgs>,
    ) -> Result<CallToolResult, McpError> {
        let paths = self.paths.clone();
        let manifest = self.manifest.clone();
        let engine_arc = self.engine.clone();

        let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
            let trimmed = args.query.trim().to_string();
            let top_k = args.top.unwrap_or(20).clamp(1, 100);
            if !paths.db.is_file() {
                anyhow::bail!("No index found at {}. Run index_folder first.", paths.db.display());
            }
            if !manifest.text_files_present(&paths.models_dir) {
                anyhow::bail!("Text model files are missing. Run download_models first.");
            }

            let total_t0 = Instant::now();
            let store = Store::open_read_only(&paths.db)?;

            let mut filters = ExtractedFilters {
                date_from: args.date_from.filter(|s| !s.trim().is_empty()),
                date_to: args.date_to.filter(|s| !s.trim().is_empty()),
                location: args.location.filter(|s| !s.trim().is_empty()),
                camera: args.camera.filter(|s| !s.trim().is_empty()),
                semantic_query: trimmed.clone(),
                llm_model: None,
            };

            let mut filter_warning: Option<String> = None;
            let filter_t0 = Instant::now();
            if args.use_llm_filters.unwrap_or(false) && !trimmed.is_empty() {
                let loc_tokens = store.list_distinct_location_tokens().unwrap_or_default();
                match detect_gemma_model() {
                    Ok(Some(model_name)) => match extract_filters_with_gemma(&trimmed, &model_name) {
                        Ok(mut llm_f) => {
                            ground_filters_with_catalog(&mut llm_f, &trimmed, &loc_tokens);
                            if filters.date_from.is_none() {
                                filters.date_from = llm_f.date_from;
                            }
                            if filters.date_to.is_none() {
                                filters.date_to = llm_f.date_to;
                            }
                            if filters.location.is_none() {
                                filters.location = llm_f.location;
                            }
                            if filters.camera.is_none() {
                                filters.camera = llm_f.camera;
                            }
                            filters.semantic_query = llm_f.semantic_query;
                            filters.llm_model = llm_f.llm_model;
                        }
                        Err(e) => {
                            ground_filters_with_catalog(&mut filters, &trimmed, &loc_tokens);
                            filter_warning = Some(format!("Gemma failed: {e:#}"));
                        }
                    },
                    Ok(None) => {
                        ground_filters_with_catalog(&mut filters, &trimmed, &loc_tokens);
                        filter_warning = Some("No Gemma model found in Ollama.".to_string());
                    }
                    Err(e) => {
                        ground_filters_with_catalog(&mut filters, &trimmed, &loc_tokens);
                        filter_warning = Some(format!("Ollama unavailable: {e:#}"));
                    }
                }
            }
            let filter_ms = if args.use_llm_filters.unwrap_or(false) {
                filter_t0.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let candidate_ids = store.query_candidate_ids(&filters)?;
            let candidate_count = candidate_ids.as_ref().map(|s| s.len());

            if trimmed.is_empty() && candidate_ids.is_none() {
                anyhow::bail!("Provide a query or at least one filter (date_from, date_to, location, camera).");
            }

            let semantic = filters.semantic_query.trim().to_string();
            let (ranked, encode_ms, search_ms, indexed_count) =
                if let Some(ref ids) = candidate_ids && semantic.is_empty() {
                    let s_t0 = Instant::now();
                    let r = store.list_filtered_ids_by_date(ids, top_k)?;
                    let s_ms = s_t0.elapsed().as_secs_f64() * 1000.0;
                    let count = store.stats(&paths.db).map(|s| s.indexed_count as usize).unwrap_or(0);
                    (r, 0.0, s_ms, count)
                } else {
                    let mut guard = engine_arc
                        .lock()
                        .map_err(|_| anyhow::anyhow!("Engine lock poisoned"))?;
                    if guard.is_none() {
                        let vectors = VectorIndex::load(&store)?;
                        let encoder = TextEncoder::load(&paths.models_dir, &manifest)?;
                        *guard = Some(SearchEngine { encoder, vectors });
                    }
                    let eng = guard.as_mut().unwrap();
                    let _ = eng.vectors.reload_if_changed(&store);

                    let q_text = if semantic.is_empty() { &trimmed } else { &semantic };
                    let e_t0 = Instant::now();
                    let q_vec = eng.encoder.encode(q_text)?;
                    let e_ms = e_t0.elapsed().as_secs_f64() * 1000.0;

                    let s_t0 = Instant::now();
                    let r = eng
                        .vectors
                        .search_top_k_filtered(&q_vec, top_k, candidate_ids.as_ref())?;
                    let s_ms = s_t0.elapsed().as_secs_f64() * 1000.0;
                    (r, e_ms, s_ms, eng.vectors.len())
                };

            let is_metadata_only = candidate_ids.is_some() && semantic.is_empty();
            let hits: Vec<serde_json::Value> = VectorIndex::resolve_hits(&store, ranked)?
                .into_iter()
                .map(|h| {
                    let match_pct = if is_metadata_only {
                        None
                    } else {
                        Some((manifest.match_probability(h.score) * 100.0).round())
                    };
                    serde_json::json!({
                        "id": h.id,
                        "path": h.path,
                        "filename": h.filename,
                        "score": h.score,
                        "match_pct": match_pct,
                        "taken_at": h.taken_at,
                        "location_name": h.location_name,
                        "camera_model": h.camera_model,
                    })
                })
                .collect();
            Ok(serde_json::json!({
                "hits": hits,
                "indexed_count": indexed_count,
                "candidate_count": candidate_count,
                "applied_filters": if filters.has_metadata_filters() { Some(&filters) } else { None },
                "filter_warning": filter_warning,
                "query_ms": total_t0.elapsed().as_secs_f64() * 1000.0,
                "filter_ms": filter_ms,
                "encode_ms": encode_ms,
                "search_ms": search_ms,
            }))
        })
        .await
        .map_err(|e| mcp_err(format!("Task join error: {e}")))?
        .map_err(|e| mcp_err(format!("{e:#}")))?;

        json_ok(result)
    }

    #[tool(description = "Find visually similar indexed photos using either an external image file path or an already-indexed photo ID, with optional date, location, or camera filters.")]
    async fn search_similar_images(
        &self,
        Parameters(args): Parameters<SearchSimilarImagesArgs>,
    ) -> Result<CallToolResult, McpError> {
        let paths = self.paths.clone();
        let manifest = self.manifest.clone();
        let engine_arc = self.engine.clone();

        let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
            let img_path = args.image_path.as_deref().map(str::trim).filter(|s| !s.is_empty());
            if img_path.is_some() == args.photo_id.is_some() {
                anyhow::bail!("Provide either image_path or photo_id (not both or neither).");
            }
            if !paths.db.is_file() {
                anyhow::bail!("No index found at {}. Run index_folder first.", paths.db.display());
            }

            let top_k = args.top.unwrap_or(20).clamp(1, 100);
            let total_t0 = Instant::now();
            let store = Store::open_read_only(&paths.db)?;

            let filters = ExtractedFilters {
                date_from: args.date_from.filter(|s| !s.trim().is_empty()),
                date_to: args.date_to.filter(|s| !s.trim().is_empty()),
                location: args.location.filter(|s| !s.trim().is_empty()),
                camera: args.camera.filter(|s| !s.trim().is_empty()),
                semantic_query: String::new(),
                llm_model: None,
            };
            let candidate_ids = store.query_candidate_ids(&filters)?;
            let candidate_count = candidate_ids.as_ref().map(|s| s.len());

            let (q_vec, encode_ms, provider, exclude_id, mode, query_label) =
                match (args.photo_id, img_path) {
                    (Some(id), None) => {
                        let e_t0 = Instant::now();
                        let vec = store
                            .get_embedding_by_id(id, manifest.dim)?
                            .ok_or_else(|| {
                                anyhow::anyhow!("Indexed photo id={id} not found or has no embedding.")
                            })?;
                        let enc_ms = e_t0.elapsed().as_secs_f64() * 1000.0;
                        let ex = if args.include_self.unwrap_or(false) {
                            None
                        } else {
                            Some(id)
                        };
                        let label = store
                            .get_image_path_by_id(id)?
                            .unwrap_or_else(|| format!("id:{id}"));
                        (vec, enc_ms, "index".to_string(), ex, "image_id", label)
                    }
                    (None, Some(path_str)) => {
                        let path = std::path::Path::new(path_str);
                        if !path.is_file() {
                            anyhow::bail!("Query image not found: {}", path.display());
                        }
                        if !manifest.vision_path(&paths.models_dir).is_file() {
                            manifest.ensure_vision_files(&paths.models_dir, |_| {})?;
                        }
                        let mut vision =
                            VisionEncoder::load(&paths.models_dir, &manifest, args.cpu.unwrap_or(false))?;
                        let prov = vision.provider().to_string();
                        let e_t0 = Instant::now();
                        let (vec, _thumb) = encode_query_image(path, &manifest, &mut vision)?;
                        let enc_ms = e_t0.elapsed().as_secs_f64() * 1000.0;
                        (vec, enc_ms, prov, None, "image_file", path_str.to_string())
                    }
                    _ => unreachable!(),
                };

            let (ranked, search_ms, indexed_count) = {
                let mut guard = engine_arc
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Engine lock poisoned"))?;
                if guard.is_none() {
                    let vectors = VectorIndex::load(&store)?;
                    let encoder = TextEncoder::load(&paths.models_dir, &manifest)?;
                    *guard = Some(SearchEngine { encoder, vectors });
                }
                let eng = guard.as_mut().unwrap();
                let _ = eng.vectors.reload_if_changed(&store);
                let s_t0 = Instant::now();
                let r = eng.vectors.search_top_k_filtered_excluding(
                    &q_vec,
                    top_k,
                    candidate_ids.as_ref(),
                    exclude_id,
                )?;
                let s_ms = s_t0.elapsed().as_secs_f64() * 1000.0;
                (r, s_ms, eng.vectors.len())
            };

            let hits: Vec<serde_json::Value> = VectorIndex::resolve_hits(&store, ranked)?
                .into_iter()
                .map(|h| {
                    serde_json::json!({
                        "id": h.id,
                        "path": h.path,
                        "filename": h.filename,
                        "score": h.score,
                        "taken_at": h.taken_at,
                        "location_name": h.location_name,
                        "camera_model": h.camera_model,
                    })
                })
                .collect();

            Ok(serde_json::json!({
                "mode": mode,
                "query": query_label,
                "hits": hits,
                "indexed_count": indexed_count,
                "candidate_count": candidate_count,
                "applied_filters": if filters.has_metadata_filters() { Some(&filters) } else { None },
                "query_ms": total_t0.elapsed().as_secs_f64() * 1000.0,
                "encode_ms": encode_ms,
                "search_ms": search_ms,
                "provider": provider,
            }))
        })
        .await
        .map_err(|e| mcp_err(format!("Task join error: {e}")))?
        .map_err(|e| mcp_err(format!("{e:#}")))?;

        json_ok(result)
    }

    #[tool(description = "Get Lynx index status, model availability, indexed roots, counts, and database size.")]
    async fn get_status(&self) -> Result<CallToolResult, McpError> {
        let paths = self.paths.clone();
        let manifest = self.manifest.clone();

        let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
            let missing = manifest.missing_files(&paths.models_dir);
            if !paths.db.is_file() {
                return Ok(serde_json::json!({
                    "index_dir": paths.root.display().to_string(),
                    "model_id": manifest.model_id,
                    "models_ready": missing.is_empty(),
                    "missing_models": missing,
                    "catalog_exists": false,
                    "indexed_count": 0,
                    "failed_count": 0,
                    "roots": [],
                }));
            }
            let store = Store::open_read_only(&paths.db)?;
            let stats = store.stats(&paths.db)?;
            let db_bytes = paths.db_storage_bytes();
            let thumbs_bytes = paths.thumbs_storage_bytes();
            let index_bytes = db_bytes.saturating_add(thumbs_bytes);
            Ok(serde_json::json!({
                "index_dir": paths.root.display().to_string(),
                "model_id": manifest.model_id,
                "models_ready": missing.is_empty(),
                "missing_models": missing,
                "catalog_exists": true,
                "indexed_count": stats.indexed_count,
                "failed_count": stats.failed_count,
                "total_rows": stats.total_rows,
                "db_size_bytes": db_bytes,
                "thumbs_size_bytes": thumbs_bytes,
                "index_size_bytes": index_bytes,
                "roots": stats.roots,
            }))
        })
        .await
        .map_err(|e| mcp_err(format!("Task join error: {e}")))?
        .map_err(|e| mcp_err(format!("{e:#}")))?;

        json_ok(result)
    }

    #[tool(description = "List distinct city, state, and country names found in indexed photos' location metadata.")]
    async fn list_locations(&self) -> Result<CallToolResult, McpError> {
        let paths = self.paths.clone();
        let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
            if !paths.db.is_file() {
                return Ok(serde_json::json!({ "locations": [] }));
            }
            let store = Store::open_read_only(&paths.db)?;
            let locations = store.list_distinct_location_tokens()?;
            Ok(serde_json::json!({ "locations": locations }))
        })
        .await
        .map_err(|e| mcp_err(format!("Task join error: {e}")))?
        .map_err(|e| mcp_err(format!("{e:#}")))?;

        json_ok(result)
    }

    #[tool(description = "Index a folder of images into the Lynx catalog (incremental by default; unchanged files are skipped).")]
    async fn index_folder(
        &self,
        Parameters(args): Parameters<IndexFolderArgs>,
    ) -> Result<CallToolResult, McpError> {
        let paths = self.paths.clone();
        let manifest = self.manifest.clone();

        let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
            paths.ensure_dirs()?;
            if !manifest.vision_path(&paths.models_dir).is_file() {
                manifest.ensure_vision_files(&paths.models_dir, |_| {})?;
            }
            let opts = IndexOptions {
                root: PathBuf::from(&args.folder),
                batch_size: args.batch_size.unwrap_or(32),
                rebuild: args.rebuild.unwrap_or(false),
                use_cpu: args.cpu.unwrap_or(false),
                retry_failed: args.retry_failed.unwrap_or(false),
                decode_workers: None,
                cancel: None,
            };
            let summary = index_root(&paths, &manifest, &opts, |_| {})?;
            Ok(serde_json::json!({
                "added": summary.added,
                "updated": summary.updated,
                "removed": summary.removed,
                "skipped": summary.skipped,
                "failed": summary.failed,
                "provider": summary.provider,
                "total_secs": summary.total_secs,
                "unreadable_dirs": summary.unreadable_dirs,
            }))
        })
        .await
        .map_err(|e| mcp_err(format!("Task join error: {e}")))?
        .map_err(|e| mcp_err(format!("{e:#}")))?;

        json_ok(result)
    }

    #[tool(description = "Index specific image files without pruning any other indexed files.")]
    async fn index_files(
        &self,
        Parameters(args): Parameters<IndexFilesArgs>,
    ) -> Result<CallToolResult, McpError> {
        let paths = self.paths.clone();
        let manifest = self.manifest.clone();

        let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
            paths.ensure_dirs()?;
            if !manifest.vision_path(&paths.models_dir).is_file() {
                manifest.ensure_vision_files(&paths.models_dir, |_| {})?;
            }
            let files: Vec<PathBuf> = args.files.into_iter().map(PathBuf::from).collect();
            let summary = index_files(
                &paths,
                &manifest,
                &files,
                args.batch_size.unwrap_or(32),
                args.cpu.unwrap_or(false),
                None,
                None,
                |_| {},
            )?;
            Ok(serde_json::json!({
                "added": summary.added,
                "updated": summary.updated,
                "skipped": summary.skipped,
                "failed": summary.failed,
                "provider": summary.provider,
                "total_secs": summary.total_secs,
            }))
        })
        .await
        .map_err(|e| mcp_err(format!("Task join error: {e}")))?
        .map_err(|e| mcp_err(format!("{e:#}")))?;

        json_ok(result)
    }

    #[tool(description = "Remove an indexed root folder and its thumbnails from the Lynx catalog.")]
    async fn remove_root(
        &self,
        Parameters(args): Parameters<FolderArg>,
    ) -> Result<CallToolResult, McpError> {
        let paths = self.paths.clone();
        let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
            if !paths.db.is_file() {
                anyhow::bail!("No index found at {}", paths.db.display());
            }
            let _lock = WriterLock::acquire(&paths)?;
            let folder = PathBuf::from(&args.folder);
            let target = normalize_path(&folder)
                .or_else(|_| normalize_path_lexical(&folder))
                .context("Invalid folder path")?;
            let mut store = Store::open_for_write(&paths.db)?;
            let (removed, ids) = store.remove_root(&target)?;
            for id in &ids {
                paths.remove_thumbnail(*id);
            }
            Ok(serde_json::json!({
                "root": target,
                "removed_count": removed,
            }))
        })
        .await
        .map_err(|e| mcp_err(format!("Task join error: {e}")))?
        .map_err(|e| mcp_err(format!("{e:#}")))?;

        json_ok(result)
    }

    #[tool(description = "Backfill date, location, camera, and dimension metadata for already-indexed photos without re-embedding.")]
    async fn backfill_metadata(&self) -> Result<CallToolResult, McpError> {
        let paths = self.paths.clone();
        let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
            let updated = backfill_missing_metadata(&paths)?;
            Ok(serde_json::json!({ "updated": updated }))
        })
        .await
        .map_err(|e| mcp_err(format!("Task join error: {e}")))?
        .map_err(|e| mcp_err(format!("{e:#}")))?;

        json_ok(result)
    }

    #[tool(description = "Download and SHA-256 verify required local model files defined in manifest.json.")]
    async fn download_models(&self) -> Result<CallToolResult, McpError> {
        let paths = self.paths.clone();
        let manifest = self.manifest.clone();
        let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
            paths.ensure_dirs()?;
            manifest.ensure_all_files(&paths.models_dir, |_| {})?;
            Ok(serde_json::json!({
                "models_dir": paths.models_dir.display().to_string(),
                "model_id": manifest.model_id,
                "status": "ready",
            }))
        })
        .await
        .map_err(|e| mcp_err(format!("Task join error: {e}")))?
        .map_err(|e| mcp_err(format!("{e:#}")))?;

        json_ok(result)
    }

    #[tool(description = "Check whether a newer version of Lynx is available on GitHub Releases.")]
    async fn check_update(&self) -> Result<CallToolResult, McpError> {
        let result = tokio::task::spawn_blocking(check_for_update)
            .await
            .map_err(|e| mcp_err(format!("Task join error: {e}")))?
            .map_err(|e| mcp_err(format!("{e:#}")))?;
        json_ok(serde_json::to_value(result).unwrap_or_default())
    }

    #[tool(description = "Open an indexed photo by ID in the system default image viewer.")]
    async fn open_photo(
        &self,
        Parameters(args): Parameters<PhotoIdArg>,
    ) -> Result<CallToolResult, McpError> {
        let paths = self.paths.clone();
        let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
            let store = Store::open_read_only(&paths.db)?;
            let path = store
                .get_image_path_by_id(args.id)?
                .ok_or_else(|| anyhow::anyhow!("Image id {} not found", args.id))?;
            if !std::path::Path::new(&path).is_file() {
                anyhow::bail!("File no longer exists on disk: {path}");
            }
            #[cfg(windows)]
            Command::new("cmd").args(["/C", "start", "", &path]).spawn()?;
            #[cfg(target_os = "macos")]
            Command::new("open").arg(&path).spawn()?;
            #[cfg(all(not(windows), not(target_os = "macos")))]
            Command::new("xdg-open").arg(&path).spawn()?;
            Ok(serde_json::json!({ "opened": path }))
        })
        .await
        .map_err(|e| mcp_err(format!("Task join error: {e}")))?
        .map_err(|e| mcp_err(format!("{e:#}")))?;

        json_ok(result)
    }

    #[tool(description = "Reveal an indexed photo by ID in Windows File Explorer.")]
    async fn reveal_photo(
        &self,
        Parameters(args): Parameters<PhotoIdArg>,
    ) -> Result<CallToolResult, McpError> {
        let paths = self.paths.clone();
        let result = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
            let store = Store::open_read_only(&paths.db)?;
            let path = store
                .get_image_path_by_id(args.id)?
                .ok_or_else(|| anyhow::anyhow!("Image id {} not found", args.id))?;
            if !std::path::Path::new(&path).exists() {
                anyhow::bail!("File no longer exists on disk: {path}");
            }
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                let escaped = path.replace('"', "\"\"");
                Command::new("explorer.exe")
                    .raw_arg(format!("/select,\"{escaped}\""))
                    .spawn()?;
            }
            #[cfg(target_os = "macos")]
            {
                Command::new("open").args(["-R", &path]).spawn()?;
            }
            #[cfg(all(not(windows), not(target_os = "macos")))]
            {
                let parent = std::path::Path::new(&path)
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."));
                Command::new("xdg-open").arg(parent).spawn()?;
            }
            Ok(serde_json::json!({ "revealed": path }))
        })
        .await
        .map_err(|e| mcp_err(format!("Task join error: {e}")))?
        .map_err(|e| mcp_err(format!("{e:#}")))?;

        json_ok(result)
    }
}

#[tool_handler]
impl ServerHandler for LynxMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "Local semantic photo search over your personal image folders on Windows. \
Use get_status to check the library, list_locations to see available places, \
search_photos to find photos by natural language or metadata filters, \
and search_similar_images to find visually similar photos from an image file or indexed photo ID.",
        )
    }
}

pub fn run_mcp_server(paths: IndexPaths, manifest: Manifest) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("Failed to start Tokio runtime for MCP server")?;

    rt.block_on(async move {
        let server = LynxMcp::new(paths, manifest);
        let service = server
            .serve(stdio())
            .await
            .map_err(|e| anyhow::anyhow!("MCP server failed to start: {e}"))?;
        service
            .waiting()
            .await
            .map_err(|e| anyhow::anyhow!("MCP server error: {e}"))?;
        Ok(())
    })
}
