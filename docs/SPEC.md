# SPEC v2: imgsearch, local semantic image search (Windows + RTX 5060)

## 1. Goal and scope

Search 10k to 250k local images with a natural-language query. Everything runs on the machine; the only network use is the one-time model download.

**In scope**
- One-shot, incremental CLI indexer (GPU)
- Windows desktop app: text query, thumbnail grid, open file, show in Explorer
- Multiple indexed root folders
- Formats: JPEG, PNG, WebP, BMP, GIF (first frame)

**Out of scope (v1)**
- Image-to-image search, live folder watching, video
- Metadata filters, tags, duplicate detection
- HEIC and RAW
- Indexing from inside the app
- ANN index (see section 7)

## 2. Architecture

```text
imgsearch/
├── Cargo.toml
├── models/manifest.json     # model files, URLs, SHA-256, dim, preprocessing
├── eval/                    # query set and expected results
├── tools/export_model.py    # dev-time only; users never need Python
└── crates/
    ├── core/                # model, preprocessing, store, search
    ├── cli/                 # imgsearch-cli.exe
    └── app/                 # Tauri v2 + Svelte
```

`core` exposes an optional `cuda` feature. Only `cli` enables it. Build the binaries separately (`cargo build -p cli`, `-p app`) so Cargo feature unification does not pull CUDA into the app.

**Indexing:** walk → compare with catalog → decode, orient, resize (CPU) → embed (GPU) → normalize → write thumbnail → commit to SQLite.

**Search:** query → tokenize → text encoder (CPU) → normalize → exact dot product over all vectors → top K → paths and thumbnails.

## 3. Stack

| Component | Choice |
|---|---|
| Rust | Edition 2024, toolchain 1.92 or newer |
| Inference | `ort = "=2.0.0-rc.15"` |
| GPU | CUDA 13 + matching cuDNN and a recent NVIDIA driver (indexer only) |
| Tokenizer | `tokenizers` |
| Decode | `turbojpeg` for JPEG (scaled decode), `image` for the rest |
| Resize | `fast_image_resize` |
| Parallelism | `rayon`, bounded channels |
| Store | `rusqlite` (bundled), WAL mode |
| Vectors | `half` for f16 |
| Paths | `dunce` (avoids `\\?\` prefixes) |
| CLI | `clap`, `indicatif`, `walkdir` |

`turbojpeg` builds native code, so check its build prerequisites on Windows early.

## 4. Model

- Family: **SigLIP 2**, separate vision and text ONNX files.
- Candidates: Base 256, Base 384 (768-d), So400m 384 (1152-d). Pick one with the evaluation in section 10. Ship only one.
- Vision: FP16 on CUDA. Text: FP32 on CPU (test a quantized version if memory or latency is too high).
- Image input: apply EXIF orientation, resize to a square (aspect ratio not kept), bilinear with antialiasing, scale pixels to [-1, 1], NCHW.
- Text input: lowercase, Gemma tokenizer, append `<eos>`, pad with id 0 to exactly 64 tokens. Truncation must keep `<eos>`.
- L2-normalize all embeddings.
- Dimension and input size come from `manifest.json`, never hard-coded.
- Verify every downloaded file by SHA-256.

**No silent CPU fallback:** the indexer exits with an error if the CUDA provider cannot be registered. `--cpu` allows CPU indexing explicitly.

## 5. Storage

Default: `%LOCALAPPDATA%\imgsearch\` (`--index-dir` overrides; the app has the same setting). Contents: `catalog.db`, `thumbs\`, `models\`, `logs\`.

```sql
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
-- schema_version, model_id, model_hash, dim, preprocess_version

CREATE TABLE roots (
  id   INTEGER PRIMARY KEY,
  path TEXT NOT NULL UNIQUE
);

CREATE TABLE images (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  root_id    INTEGER NOT NULL REFERENCES roots(id) ON DELETE CASCADE,
  path       TEXT NOT NULL UNIQUE,
  mtime_ns   INTEGER NOT NULL,
  size_bytes INTEGER NOT NULL,
  embedding  BLOB,      -- f16, little-endian; NULL if failed
  error      TEXT
);
```

Turn on `PRAGMA foreign_keys`. Vectors and metadata share one database, so they cannot drift apart.

Thumbnails: JPEG, 320 px long edge, `thumbs\<id % 256>\<id>.jpg`. Expect a few GB at 250k images.

## 6. Indexing rules

1. **Unchanged** means same path, `mtime_ns` and size. No content hashing.
2. **Modified** files are re-embedded and get a new thumbnail.
3. **Deleted** files are removed, along with their thumbnails, only after a complete scan. If the root is missing (unplugged drive), abort without deleting. Never prune under a folder that could not be read.
4. **Failed** files are recorded with the error and retried only when they change.
5. **Checkpoint:** commit every 500 images or 10 seconds. An interrupted run resumes.
6. **Single writer:** a second indexer exits with a message.
7. **Model or preprocessing change:** refuse to mix. Require `--rebuild`, which re-embeds every root.
8. Do not follow symlinks or junctions. Reject overlapping roots. Log and skip paths that are not valid Unicode.
9. Set a maximum decoded pixel count so one huge file cannot exhaust memory.
10. Start at batch size 32. On GPU out-of-memory, halve and retry.

## 7. Search

- Load all vectors into RAM at app start; search by exact dot product across CPU cores.
- Raw vectors at 250k × 768: about 384 MB as f16, 768 MB if held as f32. Benchmark both.
- Reload when `PRAGMA data_version` changes, checked before each query.
- Add an HNSW index (USearch) only if exact search misses the target below.

## 8. CLI

```powershell
imgsearch-cli index "D:\Photos" [--batch-size 32] [--rebuild] [--cpu]
imgsearch-cli search "red car on a rainy street" --top 10
imgsearch-cli status
imgsearch-cli remove "D:\Photos"
```

`index` prints counts of added, updated, removed, skipped and failed files.

## 9. Desktop app

- Search on Enter. Result count: 20, 50 or 100.
- Uniform virtualized grid, filename on hover, no score badge.
- Double-click opens the default viewer. Right-click offers **Show in Explorer**.
- Footer: indexed count, last query time, text encoder provider.
- States: no index yet (show the CLI command), model missing (offer download), loading, file no longer exists.
- The UI sends image IDs, not paths, to open or reveal commands.
- The webview may read only the thumbnail folder.

## 10. Acceptance criteria

These are proposed targets to confirm by measurement, not benchmarks.

| Area | Target |
|---|---|
| Quality | A relevant image in the top 10 for at least 45 of 50 test queries |
| Indexing (Base 256, large JPEGs) | 100 images/s or better |
| Text encoding (CPU, warm) | under 100 ms |
| Vector search (250k) | under 30 ms |
| Query to thumbnails visible | under 200 ms |
| App cold start (250k) | under 5 s |
| Re-scan with no changes (50k, local SSD) | under 30 s |
| Robustness | Killing the indexer mid-run never corrupts the index |
