use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tauri::http::{Response, StatusCode, header};
use tauri::{Emitter, Manager, State};

use imgsearch_core::{
    ExtractedFilters, IndexPaths, Manifest, Store, TextEncoder, UpdateDownloadProgress, UpdateInfo,
    VectorIndex, VisionEncoder, backfill_missing_metadata, check_for_update, detect_gemma_model,
    download_update, encode_query_image, extract_filters_with_gemma, ground_filters_with_catalog,
    warmup_gemma_model,
};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct AppSettings {
    gpu_mode: bool,
    #[serde(default)]
    llm_filters: bool,
    #[serde(default)]
    onboarding_completed: bool,
}

impl AppSettings {
    fn path(paths: &IndexPaths) -> PathBuf {
        paths.root.join("settings.json")
    }

    fn load(paths: &IndexPaths) -> Self {
        let p = Self::path(paths);
        std::fs::read_to_string(p)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    fn save(&self, paths: &IndexPaths) -> Result<(), String> {
        paths.ensure_dirs().map_err(|e| format!("{e:#}"))?;
        let text = serde_json::to_string_pretty(self).map_err(|e| format!("{e}"))?;
        std::fs::write(Self::path(paths), text).map_err(|e| format!("{e}"))
    }
}

/// Discover CUDA 13 / cuDNN 9 DLL directories (env var, NVIDIA toolkit, or PyTorch torch\lib)
/// so the user doesn't have to manually prepend PATH when launching `imgsearch.exe`.
fn discover_cuda_dll_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_if_dir = |p: PathBuf| {
        if p.is_dir() && !dirs.contains(&p) {
            dirs.push(p);
        }
    };

    if let Some(custom) = std::env::var_os("IMGSEARCH_CUDA_DIR") {
        push_if_dir(PathBuf::from(custom));
    }
    if let Some(cuda_path) = std::env::var_os("CUDA_PATH") {
        push_if_dir(PathBuf::from(cuda_path).join("bin"));
    }
    #[cfg(windows)]
    {
        if let Ok(entries) = std::fs::read_dir(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA") {
            for e in entries.flatten() {
                push_if_dir(e.path().join("bin"));
            }
        }
        if let Ok(entries) = std::fs::read_dir(r"C:\Program Files\NVIDIA\CUDNN") {
            for e in entries.flatten() {
                push_if_dir(e.path().join("bin"));
            }
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            let py_dir = PathBuf::from(local).join("Programs").join("Python");
            if let Ok(entries) = std::fs::read_dir(py_dir) {
                for e in entries.flatten() {
                    let torch_lib = e.path().join("Lib").join("site-packages").join("torch").join("lib");
                    if torch_lib.join("cudnn64_9.dll").is_file() {
                        push_if_dir(torch_lib);
                    }
                }
            }
        }
    }
    dirs
}

#[derive(Debug, Clone, Serialize)]
pub struct AppStatus {
    pub state: String, // "loading" | "no_index" | "model_missing" | "ready" | "error"
    pub message: Option<String>,
    pub index_dir: String,
    pub indexed_count: usize,
    pub index_size_bytes: u64,
    pub failed_count: i64,
    pub provider: String,
    pub model_id: String,
    pub missing_files: Vec<String>,
    pub model_present: bool,
    pub index_present: bool,
    pub download_file: Option<String>,
    pub download_bytes: u64,
    pub download_total: u64,
    pub gpu_mode: bool,
    pub llm_filters: bool,
    pub llm_model: Option<String>,
    pub onboarding_completed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct UiSearchHit {
    pub id: i64,
    pub filename: String,
    pub exists: bool,
    pub taken_at: Option<String>,
    pub location_name: Option<String>,
    pub camera_model: Option<String>,
    pub score: f32,
    pub match_pct: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UiSearchResponse {
    pub hits: Vec<UiSearchHit>,
    pub query_ms: f64,
    pub encode_ms: f64,
    pub search_ms: f64,
    pub filter_ms: f64,
    pub indexed_count: usize,
    pub candidate_count: Option<usize>,
    pub provider: String,
    pub applied_filters: Option<ExtractedFilters>,
    pub filter_warning: Option<String>,
}

struct LoadedEngine {
    encoder: TextEncoder,
    vectors: VectorIndex,
    vision: Option<VisionEncoder>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UiImageSearchResponse {
    pub hits: Vec<UiSearchHit>,
    pub query_ms: f64,
    pub encode_ms: f64,
    pub search_ms: f64,
    pub indexed_count: usize,
    pub provider: String,
    pub query_label: String,
    pub query_photo_id: Option<i64>,
    pub query_thumb_data_url: Option<String>,
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
    }
    out
}

#[derive(Debug, Clone, Serialize)]
pub struct IndexJobProgress {
    pub active: bool,
    pub mode: String, // "folder" | "files"
    pub target: String,
    pub stage: String, // "starting" | "downloading" | "scanning" | "indexing" | "done" | "error" | "cancelled"
    pub message: String,
    pub done: usize,
    pub total: usize,
    pub skipped: usize,
    pub failed: usize,
    pub added: usize,
    pub updated: usize,
    pub removed: usize,
    pub provider: Option<String>,
    pub can_retry_cpu: bool,
    pub last_folder: Option<String>,
    pub last_files: Vec<String>,
    pub last_use_cpu: bool,
}

struct InnerState {
    status: AppStatus,
    engine: Option<LoadedEngine>,
    index_child: Option<Arc<Mutex<Option<Child>>>>,
    indexing_active: bool,
    cancel_requested: bool,
    settings: AppSettings,
}

struct AppState {
    paths: IndexPaths,
    manifest: Manifest,
    inner: Arc<Mutex<InnerState>>,
}

fn resolve_index_paths() -> Result<IndexPaths, String> {
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--index-dir"
            && let Some(val) = args.get(i + 1)
        {
            return Ok(IndexPaths::from_root(PathBuf::from(val)));
        }
        if let Some(val) = args[i].strip_prefix("--index-dir=") {
            return Ok(IndexPaths::from_root(PathBuf::from(val)));
        }
        i += 1;
    }
    if let Some(env_dir) = std::env::var_os("IMGSEARCH_INDEX_DIR") {
        return Ok(IndexPaths::from_root(PathBuf::from(env_dir)));
    }
    IndexPaths::default_paths().map_err(|e| format!("{e:#}"))
}

fn spawn_loader(app_handle: tauri::AppHandle, state_inner: Arc<Mutex<InnerState>>, paths: IndexPaths, manifest: Manifest) {
    std::thread::spawn(move || {
        let model_present = manifest.text_files_present(&paths.models_dir);
        let index_present = paths.db.is_file();
        let missing_files = manifest
            .missing_files(&paths.models_dir)
            .into_iter()
            .filter(|f| f == &manifest.files.text.filename || f == &manifest.files.tokenizer.filename)
            .collect::<Vec<_>>();

        if !index_present {
            let mut st = state_inner.lock().unwrap();
            st.status.state = "no_index".to_string();
            st.status.index_present = false;
            st.status.model_present = model_present;
            st.status.missing_files = missing_files;
            st.status.message = Some("No index found yet. Choose a photos folder to start indexing.".to_string());
            let snapshot = st.status.clone();
            drop(st);
            let _ = app_handle.emit("app-status", snapshot);
            return;
        }

        if !model_present {
            let mut st = state_inner.lock().unwrap();
            st.status.state = "model_missing".to_string();
            st.status.index_present = true;
            st.status.model_present = false;
            st.status.missing_files = missing_files;
            st.status.message = Some("Text model files are missing.".to_string());
            if let Ok(store) = Store::open_read_only(&paths.db)
                && let Ok(stats) = store.stats(&paths.db)
            {
                st.status.indexed_count = stats.indexed_count as usize;
                st.status.failed_count = stats.failed_count;
            }
            let snapshot = st.status.clone();
            drop(st);
            let _ = app_handle.emit("app-status", snapshot);
            return;
        }

        // Load vectors and text encoder in background
        let result: anyhow::Result<(LoadedEngine, i64)> = (|| {
            // Upgrade schema v1->v2 and backfill EXIF metadata for existing rows quietly.
            if let Ok(store_w) = Store::open_for_write(&paths.db) {
                drop(store_w);
                let _ = backfill_missing_metadata(&paths);
            }
            let store = Store::open_read_only(&paths.db)?;
            let vectors = VectorIndex::load(&store)?;
            let failed = store.stats(&paths.db).map(|s| s.failed_count).unwrap_or(0);
            let encoder = TextEncoder::load(&paths.models_dir, &manifest)?;
            Ok((LoadedEngine { encoder, vectors, vision: None }, failed))
        })();

        let llm_model = detect_gemma_model().ok().flatten();

        let mut st = state_inner.lock().unwrap();
        match result {
            Ok((engine, failed_count)) => {
                let count = engine.vectors.len();
                let provider = engine.encoder.provider().to_string();
                st.status.state = "ready".to_string();
                st.status.message = None;
                st.status.index_present = true;
                st.status.model_present = true;
                st.status.missing_files.clear();
                st.status.indexed_count = count;
                st.status.index_size_bytes = paths.index_storage_bytes();
                st.status.failed_count = failed_count;
                st.status.provider = provider;
                st.status.llm_model = llm_model;
                st.status.download_file = None;
                st.status.onboarding_completed = true;
                if !st.settings.onboarding_completed {
                    st.settings.onboarding_completed = true;
                    let _ = st.settings.save(&paths);
                }
                st.engine = Some(engine);
            }
            Err(err) => {
                st.status.state = "error".to_string();
                st.status.message = Some(format!("{err:#}"));
            }
        }
        let snapshot = st.status.clone();
        drop(st);
        let _ = app_handle.emit("app-status", snapshot);
    });
}

#[tauri::command]
fn status(state: State<'_, AppState>) -> Result<AppStatus, String> {
    let mut st = state.inner.lock().map_err(|_| "State lock poisoned".to_string())?;
    // Refresh DB stats lightly if index exists and we're ready.
    if st.status.index_present
        && state.paths.db.is_file()
        && let Ok(store) = Store::open_read_only(&state.paths.db)
        && let Ok(stats) = store.stats(&state.paths.db)
    {
        st.status.indexed_count = stats.indexed_count as usize;
        st.status.index_size_bytes = state.paths.index_storage_bytes();
        st.status.failed_count = stats.failed_count;
    }
    Ok(st.status.clone())
}

fn spawn_warmup(model: String) {
    std::thread::spawn(move || {
        let _ = warmup_gemma_model(&model);
    });
}

#[tauri::command]
fn mark_onboarding_completed(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
) -> Result<AppStatus, String> {
    let paths = state.paths.clone();
    let mut st = state.inner.lock().map_err(|_| "State lock poisoned".to_string())?;
    st.settings.onboarding_completed = true;
    st.settings.save(&paths)?;
    st.status.onboarding_completed = true;
    let snapshot = st.status.clone();
    drop(st);
    let _ = app.emit("app-status", snapshot.clone());
    Ok(snapshot)
}

#[tauri::command]
fn set_gpu_mode(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    enabled: bool,
) -> Result<AppStatus, String> {
    let paths = state.paths.clone();
    let llm_model = if enabled {
        detect_gemma_model().ok().flatten()
    } else {
        None
    };
    let should_warm = {
        let mut st = state.inner.lock().map_err(|_| "State lock poisoned".to_string())?;
        st.settings.gpu_mode = enabled;
        if !enabled {
            st.settings.llm_filters = false;
            st.status.llm_filters = false;
        }
        st.settings.save(&paths)?;
        st.status.gpu_mode = enabled;
        if enabled {
            st.status.llm_model = llm_model.clone();
        } else {
            st.status.llm_model = None;
        }
        let snapshot = st.status.clone();
        let warm = enabled && st.settings.llm_filters;
        drop(st);
        let _ = app.emit("app-status", snapshot.clone());
        (warm, snapshot)
    };
    if should_warm.0
        && let Some(m) = llm_model
    {
        spawn_warmup(m);
    }
    Ok(should_warm.1)
}

#[tauri::command]
fn set_llm_filters(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    enabled: bool,
) -> Result<AppStatus, String> {
    let paths = state.paths.clone();
    let llm_model = if enabled {
        detect_gemma_model().ok().flatten()
    } else {
        None
    };
    let mut st = state.inner.lock().map_err(|_| "State lock poisoned".to_string())?;
    let effective = enabled && st.settings.gpu_mode;
    st.settings.llm_filters = effective;
    st.settings.save(&paths)?;
    st.status.llm_filters = effective;
    if effective {
        st.status.llm_model = llm_model.clone();
    }
    let snapshot = st.status.clone();
    drop(st);
    let _ = app.emit("app-status", snapshot.clone());
    if effective
        && let Some(m) = llm_model
    {
        spawn_warmup(m);
    }
    Ok(snapshot)
}

#[tauri::command]
async fn search(
    state: State<'_, AppState>,
    query: String,
    top: Option<usize>,
) -> Result<UiSearchResponse, String> {
    let trimmed = query.trim().to_string();
    if trimmed.is_empty() {
        return Err("Query cannot be empty".to_string());
    }
    let top_k = top.unwrap_or(50).clamp(1, 200);
    let paths = state.paths.clone();
    let manifest = state.manifest.clone();
    let inner = state.inner.clone();

    tauri::async_runtime::spawn_blocking(move || {
        let total_t0 = Instant::now();
        let (gpu_mode, llm_filters, cached_llm) = {
            let st = inner.lock().map_err(|_| "State lock poisoned".to_string())?;
            (
                st.settings.gpu_mode,
                st.settings.llm_filters,
                st.status.llm_model.clone(),
            )
        };

        let store = Store::open_read_only(&paths.db).map_err(|e| format!("{e:#}"))?;

        // Step 1: ONLY when GPU mode AND the Filters switch are both ON, run on-device
        // Google Gemma (via Ollama on GPU) + deterministic catalog grounding.
        let use_llm = gpu_mode && llm_filters;
        let mut applied_filters: Option<ExtractedFilters> = None;
        let mut filter_warning: Option<String> = None;
        let filter_t0 = Instant::now();
        if use_llm {
            let model_opt = match cached_llm {
                Some(m) => Some(m),
                None => match detect_gemma_model() {
                    Ok(m) => {
                        if let Ok(mut st) = inner.lock() {
                            st.status.llm_model = m.clone();
                        }
                        m
                    }
                    Err(err) => {
                        filter_warning = Some(format!(
                            "Ollama not running; skipped filter extraction ({err})"
                        ));
                        None
                    }
                },
            };

            let loc_tokens = store.list_distinct_location_tokens().unwrap_or_default();

            if let Some(model_name) = model_opt {
                match extract_filters_with_gemma(&trimmed, &model_name) {
                    Ok(mut f) => {
                        ground_filters_with_catalog(&mut f, &trimmed, &loc_tokens);
                        applied_filters = Some(f);
                    }
                    Err(err) => {
                        let mut f = ExtractedFilters {
                            semantic_query: trimmed.clone(),
                            llm_model: Some("fallback".to_string()),
                            ..Default::default()
                        };
                        ground_filters_with_catalog(&mut f, &trimmed, &loc_tokens);
                        if f.has_metadata_filters() {
                            applied_filters = Some(f);
                        } else {
                            filter_warning = Some(format!(
                                "Gemma filter extraction failed; using semantic search only ({err:#})"
                            ));
                        }
                    }
                }
            } else {
                let mut f = ExtractedFilters {
                    semantic_query: trimmed.clone(),
                    llm_model: None,
                    ..Default::default()
                };
                ground_filters_with_catalog(&mut f, &trimmed, &loc_tokens);
                if f.has_metadata_filters() {
                    applied_filters = Some(f);
                } else if filter_warning.is_none() {
                    filter_warning = Some(
                        "No Gemma model found in Ollama (run e.g. `ollama pull gemma3:1b`)."
                            .to_string(),
                    );
                }
            }
        }
        let filter_ms = if use_llm {
            filter_t0.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };

        let candidate_ids = match &applied_filters {
            Some(f) => store.query_candidate_ids(f).map_err(|e| format!("{e:#}"))?,
            None => None,
        };
        let candidate_count = candidate_ids.as_ref().map(|s| s.len());

        let semantic_query = match &applied_filters {
            Some(f) => f.semantic_query.clone(),
            None => trimmed.clone(),
        };

        let (ranked, encode_ms, search_ms, indexed_count, provider) =
            if let Some(ref ids) = candidate_ids && semantic_query.trim().is_empty() {
                // Metadata-only query (e.g. "photos from 2023 in Goa"): sort matches by date taken.
                let st = inner.lock().map_err(|_| "State lock poisoned".to_string())?;
                let count = st.status.indexed_count;
                let prov = st.status.provider.clone();
                drop(st);
                let s_t0 = Instant::now();
                let r = store
                    .list_filtered_ids_by_date(ids, top_k)
                    .map_err(|e| format!("{e:#}"))?;
                let s_ms = s_t0.elapsed().as_secs_f64() * 1000.0;
                (r, 0.0, s_ms, count, prov)
            } else {
                let mut st = inner.lock().map_err(|_| "State lock poisoned".to_string())?;
                let Some(engine) = st.engine.as_mut() else {
                    return Err("Search engine is not ready yet".to_string());
                };

                let reloaded_count = match engine.vectors.reload_if_changed(&store) {
                    Ok(true) => Some(engine.vectors.len()),
                    _ => None,
                };

                let text_to_encode = if semantic_query.trim().is_empty() {
                    trimmed.as_str()
                } else {
                    semantic_query.as_str()
                };

                let encode_t0 = Instant::now();
                let q_vec = engine
                    .encoder
                    .encode(text_to_encode)
                    .map_err(|e| format!("{e:#}"))?;
                let enc_ms = encode_t0.elapsed().as_secs_f64() * 1000.0;

                let search_t0 = Instant::now();
                let r = engine
                    .vectors
                    .search_top_k_filtered(&q_vec, top_k, candidate_ids.as_ref())
                    .map_err(|e| format!("{e:#}"))?;
                let s_ms = search_t0.elapsed().as_secs_f64() * 1000.0;

                let count = engine.vectors.len();
                let prov = engine.encoder.provider().to_string();
                if let Some(rc) = reloaded_count {
                    st.status.indexed_count = rc;
                }
                drop(st);
                (r, enc_ms, s_ms, count, prov)
            };

        let hits = VectorIndex::resolve_hits(&store, ranked).map_err(|e| format!("{e:#}"))?;

        let is_metadata_only =
            candidate_ids.is_some() && semantic_query.trim().is_empty();
        let ui_hits = hits
            .into_iter()
            .map(|h| UiSearchHit {
                id: h.id,
                filename: h.filename,
                exists: std::path::Path::new(&h.path).is_file(),
                taken_at: h.taken_at,
                location_name: h.location_name,
                camera_model: h.camera_model,
                score: h.score,
                match_pct: if is_metadata_only {
                    None
                } else {
                    Some((manifest.match_probability(h.score) * 100.0).round())
                },
            })
            .collect();

        Ok(UiSearchResponse {
            hits: ui_hits,
            query_ms: total_t0.elapsed().as_secs_f64() * 1000.0,
            encode_ms,
            search_ms,
            filter_ms,
            indexed_count,
            candidate_count,
            provider,
            applied_filters,
            filter_warning,
        })
    })
    .await
    .map_err(|e| format!("Search task failed: {e}"))?
}

#[tauri::command]
async fn search_by_image_id(
    state: State<'_, AppState>,
    id: i64,
    top: Option<usize>,
    include_self: Option<bool>,
) -> Result<UiImageSearchResponse, String> {
    let top_k = top.unwrap_or(50).clamp(1, 200);
    let paths = state.paths.clone();
    let manifest = state.manifest.clone();
    let inner = state.inner.clone();

    tauri::async_runtime::spawn_blocking(move || {
        let total_t0 = Instant::now();
        let store = Store::open_read_only(&paths.db).map_err(|e| format!("{e:#}"))?;
        let label = store
            .get_image_path_by_id(id)
            .map_err(|e| format!("{e:#}"))?
            .map(|p| {
                std::path::Path::new(&p)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or(p)
            })
            .unwrap_or_else(|| format!("Photo #{id}"));

        let mut st = inner.lock().map_err(|_| "State lock poisoned".to_string())?;
        let Some(engine) = st.engine.as_mut() else {
            return Err("Search engine is not ready yet".to_string());
        };
        let reloaded_count = match engine.vectors.reload_if_changed(&store) {
            Ok(true) => Some(engine.vectors.len()),
            _ => None,
        };

        let e_t0 = Instant::now();
        let q_vec = engine
            .vectors
            .get_vector_by_id(id)
            .or_else(|| store.get_embedding_by_id(id, manifest.dim).ok().flatten())
            .ok_or_else(|| "Selected photo has no indexed embedding.".to_string())?;
        let encode_ms = e_t0.elapsed().as_secs_f64() * 1000.0;

        let exclude = if include_self.unwrap_or(false) { None } else { Some(id) };
        let s_t0 = Instant::now();
        let ranked = engine
            .vectors
            .search_top_k_filtered_excluding(&q_vec, top_k, None, exclude)
            .map_err(|e| format!("{e:#}"))?;
        let search_ms = s_t0.elapsed().as_secs_f64() * 1000.0;
        let indexed_count = engine.vectors.len();
        if let Some(rc) = reloaded_count {
            st.status.indexed_count = rc;
        }
        drop(st);

        let hits = VectorIndex::resolve_hits(&store, ranked).map_err(|e| format!("{e:#}"))?;
        let ui_hits = hits
            .into_iter()
            .map(|h| UiSearchHit {
                id: h.id,
                filename: h.filename,
                exists: std::path::Path::new(&h.path).is_file(),
                taken_at: h.taken_at,
                location_name: h.location_name,
                camera_model: h.camera_model,
                score: h.score,
                match_pct: None,
            })
            .collect();

        Ok(UiImageSearchResponse {
            hits: ui_hits,
            query_ms: total_t0.elapsed().as_secs_f64() * 1000.0,
            encode_ms,
            search_ms,
            indexed_count,
            provider: "Index".to_string(),
            query_label: label,
            query_photo_id: Some(id),
            query_thumb_data_url: None,
        })
    })
    .await
    .map_err(|e| format!("Image search failed: {e}"))?
}

async fn run_image_file_search(
    app: tauri::AppHandle,
    paths: IndexPaths,
    manifest: Manifest,
    inner: Arc<Mutex<InnerState>>,
    img_path: PathBuf,
    top_k: usize,
) -> Result<UiImageSearchResponse, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let total_t0 = Instant::now();
        if !img_path.is_file() {
            return Err(format!("Image file not found: {}", img_path.display()));
        }
        let label = img_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| img_path.display().to_string());

        // Download vision model on first external-image search if not already present.
        if !manifest.vision_path(&paths.models_dir).is_file() {
            let app_cb = app.clone();
            manifest
                .ensure_vision_files(&paths.models_dir, |prog| {
                    let _ = app_cb.emit(
                        "vision-download",
                        serde_json::json!({
                            "file": prog.file,
                            "downloaded": prog.downloaded,
                            "total": prog.total,
                            "stage": prog.stage,
                        }),
                    );
                })
                .map_err(|e| format!("Failed to download vision model: {e:#}"))?;
        }

        let store = Store::open_read_only(&paths.db).map_err(|e| format!("{e:#}"))?;

        let mut st = inner.lock().map_err(|_| "State lock poisoned".to_string())?;
        let Some(engine) = st.engine.as_mut() else {
            return Err("Search engine is not ready yet".to_string());
        };
        let reloaded_count = match engine.vectors.reload_if_changed(&store) {
            Ok(true) => Some(engine.vectors.len()),
            _ => None,
        };
        if engine.vision.is_none() {
            let v = VisionEncoder::load(&paths.models_dir, &manifest, true)
                .map_err(|e| format!("Failed to load vision model: {e:#}"))?;
            engine.vision = Some(v);
        }

        let e_t0 = Instant::now();
        let vision = engine.vision.as_mut().unwrap();
        let (q_vec, thumb_bytes) =
            encode_query_image(&img_path, &manifest, vision).map_err(|e| format!("{e:#}"))?;
        let encode_ms = e_t0.elapsed().as_secs_f64() * 1000.0;
        let provider = vision.provider().to_string();

        let s_t0 = Instant::now();
        let ranked = engine
            .vectors
            .search_top_k_filtered_excluding(&q_vec, top_k, None, None)
            .map_err(|e| format!("{e:#}"))?;
        let search_ms = s_t0.elapsed().as_secs_f64() * 1000.0;
        let indexed_count = engine.vectors.len();
        if let Some(rc) = reloaded_count {
            st.status.indexed_count = rc;
        }
        drop(st);

        let hits = VectorIndex::resolve_hits(&store, ranked).map_err(|e| format!("{e:#}"))?;
        let ui_hits = hits
            .into_iter()
            .map(|h| UiSearchHit {
                id: h.id,
                filename: h.filename,
                exists: std::path::Path::new(&h.path).is_file(),
                taken_at: h.taken_at,
                location_name: h.location_name,
                camera_model: h.camera_model,
                score: h.score,
                match_pct: None,
            })
            .collect();

        let thumb_url = format!("data:image/jpeg;base64,{}", encode_base64(&thumb_bytes));
        Ok(UiImageSearchResponse {
            hits: ui_hits,
            query_ms: total_t0.elapsed().as_secs_f64() * 1000.0,
            encode_ms,
            search_ms,
            indexed_count,
            provider,
            query_label: label,
            query_photo_id: None,
            query_thumb_data_url: Some(thumb_url),
        })
    })
    .await
    .map_err(|e| format!("Image search failed: {e}"))?
}

#[tauri::command]
async fn search_by_image_path(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    path: String,
    top: Option<usize>,
) -> Result<UiImageSearchResponse, String> {
    let img_path = PathBuf::from(path.trim());
    let top_k = top.unwrap_or(50).clamp(1, 200);
    run_image_file_search(
        app,
        state.paths.clone(),
        state.manifest.clone(),
        state.inner.clone(),
        img_path,
        top_k,
    )
    .await
}

#[tauri::command]
async fn pick_and_search_image(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    top: Option<usize>,
) -> Result<Option<UiImageSearchResponse>, String> {
    let picked = tauri::async_runtime::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("Choose an image to find similar photos")
            .add_filter("Images", &["jpg", "jpeg", "png", "webp", "bmp", "gif"])
            .pick_file()
    })
    .await
    .map_err(|e| format!("Dialog failed: {e}"))?;

    let Some(img_path) = picked else {
        return Ok(None);
    };

    let top_k = top.unwrap_or(50).clamp(1, 200);
    run_image_file_search(
        app,
        state.paths.clone(),
        state.manifest.clone(),
        state.inner.clone(),
        img_path,
        top_k,
    )
    .await
    .map(Some)
}

#[tauri::command]
fn open_image(state: State<'_, AppState>, id: i64) -> Result<(), String> {
    let store = Store::open_read_only(&state.paths.db).map_err(|e| format!("{e:#}"))?;
    let path = store
        .get_image_path_by_id(id)
        .map_err(|e| format!("{e:#}"))?
        .ok_or_else(|| "Image entry no longer exists in the index.".to_string())?;
    if !std::path::Path::new(&path).is_file() {
        return Err(format!("File no longer exists on disk: {path}"));
    }

    #[cfg(windows)]
    {
        Command::new("cmd")
            .args(["/C", "start", "", &path])
            .spawn()
            .map_err(|e| format!("Failed to open image: {e}"))?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(&path)
            .spawn()
            .map_err(|e| format!("Failed to open image: {e}"))?;
    }
    #[cfg(all(not(windows), not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(&path)
            .spawn()
            .map_err(|e| format!("Failed to open image: {e}"))?;
    }
    Ok(())
}

#[tauri::command]
fn reveal_image(state: State<'_, AppState>, id: i64) -> Result<(), String> {
    let store = Store::open_read_only(&state.paths.db).map_err(|e| format!("{e:#}"))?;
    let path = store
        .get_image_path_by_id(id)
        .map_err(|e| format!("{e:#}"))?
        .ok_or_else(|| "Image entry no longer exists in the index.".to_string())?;
    if !std::path::Path::new(&path).exists() {
        return Err(format!("File no longer exists on disk: {path}"));
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let escaped = path.replace('"', "\"\"");
        Command::new("explorer.exe")
            .raw_arg(format!("/select,\"{escaped}\""))
            .spawn()
            .map_err(|e| format!("Failed to reveal file in Explorer: {e}"))?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .args(["-R", &path])
            .spawn()
            .map_err(|e| format!("Failed to reveal file in Finder: {e}"))?;
    }
    #[cfg(all(not(windows), not(target_os = "macos")))]
    {
        let parent = std::path::Path::new(&path)
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."));
        Command::new("xdg-open")
            .arg(parent)
            .spawn()
            .map_err(|e| format!("Failed to reveal file: {e}"))?;
    }
    Ok(())
}

fn find_cli_exe() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let mut candidates = Vec::new();
        if cfg!(windows) {
            candidates.push(dir.join("resources").join("lynx-cli.exe"));
            candidates.push(dir.join("lynx-cli.exe"));
            candidates.push(dir.join("imgsearch-cli.exe"));
        } else {
            if cfg!(target_os = "macos")
                && let Some(contents_dir) = dir.parent()
            {
                candidates.push(contents_dir.join("Resources").join("resources").join("lynx-cli"));
                candidates.push(contents_dir.join("Resources").join("lynx-cli"));
            }
            candidates.push(dir.join("resources").join("lynx-cli"));
            candidates.push(dir.join("lynx-cli"));
            candidates.push(dir.join("imgsearch-cli"));
        }
        for candidate in candidates {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn spawn_index_job(
    app: tauri::AppHandle,
    paths: IndexPaths,
    manifest: Manifest,
    inner: Arc<Mutex<InnerState>>,
    mode: String,
    target_label: String,
    args: Vec<String>,
    use_cpu: bool,
    last_folder: Option<String>,
    last_files: Vec<String>,
    temp_list_file: Option<PathBuf>,
) -> Result<(), String> {
    let cli_path = find_cli_exe().unwrap_or_else(|| {
        PathBuf::from(if cfg!(windows) {
            "lynx-cli.exe"
        } else {
            "lynx-cli"
        })
    });

    {
        let mut st = inner.lock().map_err(|_| "State lock poisoned".to_string())?;
        if st.indexing_active {
            return Err("An indexing job is already running.".to_string());
        }
        st.indexing_active = true;
        st.cancel_requested = false;
    }

    let mut prog = IndexJobProgress {
        active: true,
        mode,
        target: target_label,
        stage: "starting".to_string(),
        message: "Starting indexer...".to_string(),
        done: 0,
        total: 0,
        skipped: 0,
        failed: 0,
        added: 0,
        updated: 0,
        removed: 0,
        provider: None,
        can_retry_cpu: false,
        last_folder,
        last_files,
        last_use_cpu: use_cpu,
    };
    let _ = app.emit("index-progress", prog.clone());

    let child_slot: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
    if let Ok(mut st) = inner.lock() {
        st.index_child = Some(child_slot.clone());
    }

    std::thread::spawn(move || {
        let mut cmd = Command::new(&cli_path);
        cmd.args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if !use_cpu {
            let cuda_dirs = discover_cuda_dll_dirs();
            if !cuda_dirs.is_empty() {
                let mut new_path = cuda_dirs
                    .into_iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join(";");
                if let Some(existing) = std::env::var_os("PATH") {
                    new_path.push(';');
                    new_path.push_str(&existing.to_string_lossy());
                }
                cmd.env("PATH", new_path);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let spawned = cmd.spawn();
        let mut child = match spawned {
            Ok(c) => c,
            Err(err) => {
                prog.active = false;
                prog.stage = "error".to_string();
                prog.message = format!(
                    "Could not start {} ({err}). Make sure lynx-cli.exe is next to lynx.exe.",
                    cli_path.display()
                );
                if let Some(tmp) = temp_list_file {
                    let _ = std::fs::remove_file(tmp);
                }
                if let Ok(mut st) = inner.lock() {
                    st.indexing_active = false;
                    st.index_child = None;
                }
                let _ = app.emit("index-progress", prog);
                return;
            }
        };

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        if let Ok(mut slot) = child_slot.lock() {
            *slot = Some(child);
        }

        let stderr_handle = std::thread::spawn(move || {
            let mut buf = String::new();
            if let Some(err_stream) = stderr {
                let reader = BufReader::new(err_stream);
                for line in reader.lines().map_while(Result::ok) {
                    if !buf.is_empty() {
                        buf.push('\n');
                    }
                    buf.push_str(&line);
                }
            }
            buf
        });

        let mut saw_done = false;
        let mut saw_error = false;
        if let Some(out_stream) = stdout {
            let reader = BufReader::new(out_stream);
            for line in reader.lines().map_while(Result::ok) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                    match val.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                        "download" => {
                            let file = val.get("file").and_then(|v| v.as_str()).unwrap_or("");
                            let dl = val.get("downloaded").and_then(|v| v.as_u64()).unwrap_or(0);
                            let total = val.get("total").and_then(|v| v.as_u64()).unwrap_or(0);
                            let pct = if total > 0 { (dl * 100 / total).min(100) } else { 0 };
                            prog.stage = "downloading".to_string();
                            prog.message = format!(
                                "Downloading {file}: {:.1} / {:.1} MB ({pct}%)",
                                dl as f64 / (1024.0 * 1024.0),
                                total as f64 / (1024.0 * 1024.0)
                            );
                            let _ = app.emit("index-progress", prog.clone());
                        }
                        "message" => {
                            if let Some(msg) = val.get("message").and_then(|v| v.as_str()) {
                                prog.message = msg.to_string();
                                let _ = app.emit("index-progress", prog.clone());
                            }
                        }
                        "scan" => {
                            prog.stage = "indexing".to_string();
                            prog.total = val.get("to_process").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            prog.skipped = val.get("skipped").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            prog.message = if prog.total == 0 {
                                format!("All files up to date ({} skipped)", prog.skipped)
                            } else {
                                format!("Processing 0 / {} ({} skipped)...", prog.total, prog.skipped)
                            };
                            let _ = app.emit("index-progress", prog.clone());
                        }
                        "progress" => {
                            prog.stage = "indexing".to_string();
                            prog.done = val.get("done").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            prog.total = val.get("total").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            prog.failed = val.get("failed").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            prog.message = format!("Indexed {} / {}...", prog.done, prog.total);
                            let _ = app.emit("index-progress", prog.clone());
                        }
                        "done" => {
                            saw_done = true;
                            prog.stage = "done".to_string();
                            prog.added = val.get("added").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            prog.updated = val.get("updated").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            prog.removed = val.get("removed").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            prog.skipped = val.get("skipped").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            prog.failed = val.get("failed").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            prog.provider = val.get("provider").and_then(|v| v.as_str()).map(|s| s.to_string());
                            let secs = val.get("total_secs").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            prog.message = format!(
                                "Done ({}, {:.1}s): +{} added, {} updated, {} skipped, {} failed",
                                prog.provider.as_deref().unwrap_or("?"),
                                secs,
                                prog.added,
                                prog.updated,
                                prog.skipped,
                                prog.failed
                            );
                        }
                        "error" => {
                            saw_error = true;
                            prog.stage = "error".to_string();
                            let msg = val
                                .get("message")
                                .and_then(|v| v.as_str())
                                .unwrap_or("Indexing failed");
                            prog.message = msg.to_string();
                            let low = msg.to_ascii_lowercase();
                            prog.can_retry_cpu = !use_cpu
                                && (low.contains("cuda")
                                    || low.contains("coreml")
                                    || low.contains("metal"));
                        }
                        _ => {}
                    }
                }
            }
        }

        let exit_ok = child_slot
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
            .and_then(|mut c| c.wait().ok())
            .map(|s| s.success())
            .unwrap_or(false);

        let stderr_text = stderr_handle.join().unwrap_or_default();

        if let Some(tmp) = temp_list_file {
            let _ = std::fs::remove_file(tmp);
        }

        let (cancelled, need_reload) = {
            let mut st = inner.lock().unwrap();
            let c = st.cancel_requested;
            st.indexing_active = false;
            st.cancel_requested = false;
            st.index_child = None;
            let nr = st.engine.is_none();
            (c, nr)
        };

        prog.active = false;
        if cancelled {
            prog.stage = "cancelled".to_string();
            prog.message = "Indexing cancelled (committed progress was saved).".to_string();
        } else if !saw_done && !saw_error {
            if exit_ok {
                prog.stage = "done".to_string();
                prog.message = "Indexing completed.".to_string();
            } else {
                prog.stage = "error".to_string();
                prog.message = if stderr_text.trim().is_empty() {
                    "Indexer exited unexpectedly.".to_string()
                } else {
                    stderr_text.trim().to_string()
                };
                let low = prog.message.to_ascii_lowercase();
                prog.can_retry_cpu = !use_cpu
                    && (low.contains("cuda") || low.contains("coreml") || low.contains("metal"));
            }
        }

        let _ = app.emit("index-progress", prog);

        // Refresh app status, reload vectors immediately if already loaded, or start engine loader.
        if paths.db.is_file() {
            if need_reload {
                spawn_loader(app, inner, paths, manifest);
            } else if let Ok(mut st) = inner.lock() {
                st.status.index_present = true;
                if let Ok(store) = Store::open_read_only(&paths.db) {
                    if let Some(eng) = st.engine.as_mut() {
                        let _ = eng.vectors.reload_if_changed(&store);
                    }
                    if let Ok(stats) = store.stats(&paths.db) {
                        st.status.indexed_count = stats.indexed_count as usize;
                        st.status.index_size_bytes = paths.index_storage_bytes();
                        st.status.failed_count = stats.failed_count;
                    }
                }
                let snap = st.status.clone();
                drop(st);
                let _ = app.emit("app-status", snap);
            }
        }
    });

    Ok(())
}

#[tauri::command]
async fn pick_and_index_folder(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    use_cpu: Option<bool>,
) -> Result<bool, String> {
    let picked = tauri::async_runtime::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("Select folder to index")
            .pick_folder()
    })
    .await
    .map_err(|e| format!("Dialog failed: {e}"))?;

    let Some(folder) = picked else {
        return Ok(false);
    };

    let folder_str = folder.to_string_lossy().into_owned();
    if let Ok(mut st) = state.inner.lock()
        && !st.settings.onboarding_completed
    {
        st.settings.onboarding_completed = true;
        let _ = st.settings.save(&state.paths);
        st.status.onboarding_completed = true;
    }
    let use_cpu_effective = match use_cpu {
        Some(v) => v,
        None => !state
            .inner
            .lock()
            .map(|st| st.settings.gpu_mode)
            .unwrap_or(false),
    };
    start_folder_index(
        app,
        state.paths.clone(),
        state.manifest.clone(),
        state.inner.clone(),
        folder_str,
        use_cpu_effective,
    )?;
    Ok(true)
}

#[tauri::command]
fn retry_index_folder_cpu(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    folder: String,
) -> Result<(), String> {
    start_folder_index(
        app,
        state.paths.clone(),
        state.manifest.clone(),
        state.inner.clone(),
        folder,
        true,
    )
}

fn start_folder_index(
    app: tauri::AppHandle,
    paths: IndexPaths,
    manifest: Manifest,
    inner: Arc<Mutex<InnerState>>,
    folder_str: String,
    use_cpu: bool,
) -> Result<(), String> {
    let mut args = vec![
        "--index-dir".to_string(),
        paths.root.to_string_lossy().into_owned(),
        "index".to_string(),
        folder_str.clone(),
        "--json-events".to_string(),
    ];
    if use_cpu {
        args.push("--cpu".to_string());
    }
    spawn_index_job(
        app,
        paths,
        manifest,
        inner,
        "folder".to_string(),
        folder_str.clone(),
        args,
        use_cpu,
        Some(folder_str),
        Vec::new(),
        None,
    )
}

#[tauri::command]
async fn pick_and_index_images(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    use_cpu: Option<bool>,
) -> Result<bool, String> {
    let picked = tauri::async_runtime::spawn_blocking(|| {
        rfd::FileDialog::new()
            .set_title("Select images to index")
            .add_filter("Images", &["jpg", "jpeg", "png", "webp", "bmp", "gif"])
            .pick_files()
    })
    .await
    .map_err(|e| format!("Dialog failed: {e}"))?;

    let Some(files) = picked else {
        return Ok(false);
    };
    if files.is_empty() {
        return Ok(false);
    }

    let file_strs: Vec<String> = files
        .into_iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    if let Ok(mut st) = state.inner.lock()
        && !st.settings.onboarding_completed
    {
        st.settings.onboarding_completed = true;
        let _ = st.settings.save(&state.paths);
        st.status.onboarding_completed = true;
    }
    let use_cpu_effective = match use_cpu {
        Some(v) => v,
        None => !state
            .inner
            .lock()
            .map(|st| st.settings.gpu_mode)
            .unwrap_or(false),
    };
    start_files_index(
        app,
        state.paths.clone(),
        state.manifest.clone(),
        state.inner.clone(),
        file_strs,
        use_cpu_effective,
    )?;
    Ok(true)
}

#[tauri::command]
fn retry_index_files_cpu(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    files: Vec<String>,
) -> Result<(), String> {
    start_files_index(
        app,
        state.paths.clone(),
        state.manifest.clone(),
        state.inner.clone(),
        files,
        true,
    )
}

fn start_files_index(
    app: tauri::AppHandle,
    paths: IndexPaths,
    manifest: Manifest,
    inner: Arc<Mutex<InnerState>>,
    files: Vec<String>,
    use_cpu: bool,
) -> Result<(), String> {
    paths.ensure_dirs().map_err(|e| format!("{e:#}"))?;
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = std::env::temp_dir().join(format!("imgsearch_files_{ts}.txt"));
    std::fs::write(&tmp_path, files.join("\n"))
        .map_err(|e| format!("Failed to write temp file list: {e}"))?;

    let label = if files.len() == 1 {
        std::path::Path::new(&files[0])
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| files[0].clone())
    } else {
        format!("{} selected images", files.len())
    };

    let mut args = vec![
        "--index-dir".to_string(),
        paths.root.to_string_lossy().into_owned(),
        "index-files".to_string(),
        "--files-from".to_string(),
        tmp_path.to_string_lossy().into_owned(),
        "--json-events".to_string(),
    ];
    if use_cpu {
        args.push("--cpu".to_string());
    }

    spawn_index_job(
        app,
        paths,
        manifest,
        inner,
        "files".to_string(),
        label,
        args,
        use_cpu,
        None,
        files,
        Some(tmp_path),
    )
}

#[tauri::command]
async fn check_app_update() -> Result<UpdateInfo, String> {
    tauri::async_runtime::spawn_blocking(check_for_update)
        .await
        .map_err(|e| format!("Update check failed: {e}"))?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn install_app_update(
    app: tauri::AppHandle,
    download_url: String,
    latest_version: String,
    expected_size: Option<u64>,
) -> Result<(), String> {
    let app_for_emit = app.clone();
    let ext = if cfg!(target_os = "macos") { "dmg" } else { "exe" };
    let dest = std::env::temp_dir().join(format!("Lynx-update-v{latest_version}.{ext}"));
    let dest_for_dl = dest.clone();

    let dl_res = tauri::async_runtime::spawn_blocking(move || {
        download_update(&download_url, expected_size.unwrap_or(0), &dest_for_dl, |prog| {
            let _ = app_for_emit.emit("update-progress", prog);
        })
    })
    .await
    .map_err(|e| format!("Update download task failed: {e}"))?;

    if let Err(err) = dl_res {
        let _ = app.emit(
            "update-progress",
            UpdateDownloadProgress {
                downloaded: 0,
                total: expected_size.unwrap_or(0),
                stage: "error".to_string(),
                message: format!("{err:#}"),
            },
        );
        return Err(format!("{err:#}"));
    }

    // Spawn a hidden detached PowerShell script that waits for this Lynx process to exit,
    // runs the NSIS installer silently (/S - no setup wizard!), cleans up the temp installer,
    // and automatically relaunches the updated Lynx binary.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const DETACHED_PROCESS: u32 = 0x0000_0008;

        let pid = std::process::id();
        let current_exe = std::env::current_exe()
            .ok()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let install_dir = std::env::var_os("LOCALAPPDATA")
            .map(|l| PathBuf::from(l).join("Lynx").to_string_lossy().into_owned())
            .unwrap_or_default();

        let escape_ps = |s: &str| s.replace('\'', "''");
        let ps_script = format!(
            "$ErrorActionPreference='SilentlyContinue'; \
             while (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ Start-Sleep -Milliseconds 250 }}; \
             $installer = '{inst}'; \
             $currentExe = '{curr}'; \
             $installedExe = Join-Path '{inst_dir}' 'lynx.exe'; \
             $args = @('/S'); \
             Start-Process -FilePath $installer -ArgumentList $args -Wait -WindowStyle Hidden; \
             Remove-Item -Path $installer -Force -ErrorAction SilentlyContinue; \
             if (Test-Path $installedExe) {{ Start-Process -FilePath $installedExe }} \
             elseif ($currentExe -and (Test-Path $currentExe)) {{ Start-Process -FilePath $currentExe }}; \
             Remove-Item -Path $PSCommandPath -Force -ErrorAction SilentlyContinue",
            pid = pid,
            inst = escape_ps(&dest.to_string_lossy()),
            curr = escape_ps(&current_exe),
            inst_dir = escape_ps(&install_dir),
        );

        let script_path = std::env::temp_dir().join(format!("lynx_apply_update_{pid}.ps1"));
        let _ = std::fs::write(&script_path, ps_script);

        Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-WindowStyle",
                "Hidden",
                "-File",
                &script_path.to_string_lossy(),
            ])
            .creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS)
            .spawn()
            .map_err(|e| format!("Failed to launch silent updater: {e}"))?;

        app.exit(0);
    }

    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(&dest)
            .spawn()
            .map_err(|e| format!("Failed to open downloaded DMG: {e}"))?;
        app.exit(0);
    }

    #[cfg(all(not(windows), not(target_os = "macos")))]
    {
        return Err("Automatic install is only supported on Windows and macOS.".to_string());
    }

    #[allow(unreachable_code)]
    Ok(())
}

#[tauri::command]
fn cancel_indexing(state: State<'_, AppState>) -> Result<(), String> {
    let child_opt = {
        let mut st = state.inner.lock().map_err(|_| "State lock poisoned".to_string())?;
        st.cancel_requested = true;
        st.index_child.clone()
    };
    if let Some(slot) = child_opt
        && let Ok(mut guard) = slot.lock()
        && let Some(child) = guard.as_mut()
    {
        let _ = child.kill();
    }
    Ok(())
}

#[tauri::command]
fn download_model(app: tauri::AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    let paths = state.paths.clone();
    let manifest = state.manifest.clone();
    let inner = state.inner.clone();

    {
        let mut st = inner.lock().map_err(|_| "State lock poisoned".to_string())?;
        st.status.state = "loading".to_string();
        st.status.message = Some("Downloading model files...".to_string());
        let snapshot = st.status.clone();
        drop(st);
        let _ = app.emit("app-status", snapshot);
    }

    std::thread::spawn(move || {
        let app_for_cb = app.clone();
        let inner_for_cb = inner.clone();
        let res = manifest.ensure_text_files(&paths.models_dir, |prog| {
            if let Ok(mut st) = inner_for_cb.lock() {
                st.status.download_file = Some(prog.file.clone());
                st.status.download_bytes = prog.downloaded;
                st.status.download_total = prog.total;
                st.status.message = Some(format!("{} {}", prog.stage, prog.file));
                let snap = st.status.clone();
                drop(st);
                let _ = app_for_cb.emit("app-status", snap);
            }
        });

        match res {
            Ok(()) => {
                spawn_loader(app, inner, paths, manifest);
            }
            Err(err) => {
                if let Ok(mut st) = inner.lock() {
                    st.status.state = "error".to_string();
                    st.status.message = Some(format!("Download failed: {err:#}"));
                    let snap = st.status.clone();
                    drop(st);
                    let _ = app.emit("app-status", snap);
                }
            }
        }
    });

    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let paths = resolve_index_paths().expect("Failed to resolve index directory");
    let manifest = Manifest::load_default().expect("Failed to load model manifest");
    let settings = AppSettings::load(&paths);
    let index_present_init = paths.db.is_file();
    let initial_status = AppStatus {
        state: "loading".to_string(),
        message: Some("Loading model and vectors...".to_string()),
        index_dir: paths.root.display().to_string(),
        indexed_count: 0,
        index_size_bytes: 0,
        failed_count: 0,
        provider: "CPU".to_string(),
        model_id: manifest.model_id.clone(),
        missing_files: Vec::new(),
        model_present: manifest.text_files_present(&paths.models_dir),
        index_present: index_present_init,
        download_file: None,
        download_bytes: 0,
        download_total: 0,
        gpu_mode: settings.gpu_mode,
        llm_filters: settings.gpu_mode && settings.llm_filters,
        llm_model: None,
        onboarding_completed: settings.onboarding_completed || index_present_init,
    };

    let inner = Arc::new(Mutex::new(InnerState {
        status: initial_status,
        engine: None,
        index_child: None,
        indexing_active: false,
        cancel_requested: false,
        settings,
    }));

    let state = AppState {
        paths: paths.clone(),
        manifest: manifest.clone(),
        inner: inner.clone(),
    };

    tauri::Builder::default()
        .manage(state)
        .register_uri_scheme_protocol("thumb", move |_ctx, request| {
            // Serve ONLY files inside <index_dir>/thumbs/<id % 256>/<id>.jpg by integer ID.
            let raw_path = request.uri().path().trim_start_matches('/');
            let id_str = raw_path.trim_end_matches(".jpg");
            let Ok(id) = id_str.parse::<i64>() else {
                return Response::builder()
                    .status(StatusCode::BAD_REQUEST)
                    .body(b"Invalid thumbnail ID".to_vec())
                    .unwrap();
            };
            let thumb = paths.thumb_path(id);
            match std::fs::read(&thumb) {
                Ok(bytes) => Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "image/jpeg")
                    .header(header::CACHE_CONTROL, "public, max-age=86400")
                    .body(bytes)
                    .unwrap(),
                Err(_) => Response::builder()
                    .status(StatusCode::NOT_FOUND)
                    .body(Vec::new())
                    .unwrap(),
            }
        })
        .setup(move |app| {
            let handle = app.handle().clone();
            let app_state = app.state::<AppState>();
            spawn_loader(
                handle,
                app_state.inner.clone(),
                app_state.paths.clone(),
                app_state.manifest.clone(),
            );
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            status,
            mark_onboarding_completed,
            set_gpu_mode,
            set_llm_filters,
            search,
            search_by_image_id,
            search_by_image_path,
            pick_and_search_image,
            open_image,
            reveal_image,
            download_model,
            check_app_update,
            install_app_update,
            pick_and_index_folder,
            pick_and_index_images,
            retry_index_folder_cpu,
            retry_index_files_cpu,
            cancel_indexing,
        ])
        .run(tauri::generate_context!())
        .expect("error while running imgsearch desktop app");
}
