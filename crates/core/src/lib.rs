pub mod indexer;
pub mod llm_filter;
pub mod manifest;
pub mod metadata;
pub mod model;
pub mod paths;
pub mod preprocess;
pub mod search;
pub mod store;
pub mod updater;

pub use indexer::{IndexEvent, IndexOptions, IndexSummary, backfill_missing_metadata, index_files, index_root};
pub use llm_filter::{
    ExtractedFilters, detect_gemma_model, extract_filters_with_gemma, ground_filters_with_catalog,
    warmup_gemma_model,
};
pub use manifest::{DownloadProgress, Manifest, ModelFileEntry, ModelFiles};
pub use metadata::ImageMetadata;
pub use model::{TextEncoder, VisionEncoder};
pub use paths::IndexPaths;
pub use search::{SearchHit, SearchResult, VectorIndex, encode_query_image};
pub use store::{IndexStats, RootInfo, Store, WriterLock};
pub use updater::{
    UpdateDownloadProgress, UpdateInfo, check_for_update, download_update, is_newer_version,
};
