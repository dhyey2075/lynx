# imgsearch: Plan of Action

Companion to `SPEC.md`. Day figures are rough estimates of focused work for one developer, not commitments. Total: about 12 to 18 days.

**Rule:** do not start a phase until the previous one passes its exit check.

## Phase 0: De-risk (2–3 days)

The riskiest parts are CUDA setup, model export and preprocessing, so prove them first.

- [ ] Install Rust, MSVC build tools, CUDA 13, cuDNN, driver, CMake and NASM
- [ ] Spike: a small Rust program that loads any ONNX model on CUDA with no fallback
- [ ] Write `tools/export_model.py` for SigLIP 2 Base 256 (vision FP16, text FP32)
- [ ] Save reference embeddings from the Python model for 10 images and 10 queries
- [ ] Run the same inputs in Rust and compare
- [ ] Build a trivial `turbojpeg` program

**Exit:** CUDA is confirmed active. Text embeddings and Rust-preprocessed image embeddings have cosine ≥ 0.99 against the reference; investigate anything lower.

## Phase 1: Core and model choice (2–3 days)

- [ ] Workspace, `core` crate, `manifest.json`, checksum-verified model loading
- [ ] Preprocessing (EXIF orientation, resize, scaling) and tokenizer, with unit tests
- [ ] Evaluation set: about 500 of your own images and 50 queries with expected matches
- [ ] Export Base 384 and So400m 384; compare quality, images/s and peak VRAM

**Exit:** one model is chosen, with the numbers recorded in `eval/results.md`.

## Phase 2: Indexer (3–4 days)

- [ ] SQLite schema, migrations, WAL, single-writer lock
- [ ] Pipeline: walker → decode workers → bounded channel → GPU batcher → writer
- [ ] Thumbnails
- [ ] Incremental add, modify and delete; checkpoints; error recording
- [ ] CLI commands and progress bar
- [ ] Tests: unplugged root, unreadable folder, corrupt file, rotated photo, non-ASCII path, kill mid-run

**Exit:** a 50k-image folder indexes fully, a second run changes nothing, and every test passes.

## Phase 3: Search (1–2 days)

- [ ] Load vectors, parallel exact top-K, reload on change
- [ ] `search` and `status` commands
- [ ] Benchmark at 250k synthetic vectors, f16 against f32

**Exit:** search meets the target and the quality bar holds. If search is too slow, add USearch here.

## Phase 4: Desktop app (3–4 days)

- [ ] Tauri v2 + Svelte shell, model loaded once in the background
- [ ] Commands: `search`, `status`, `open_image`, `reveal_image`
- [ ] Virtualized thumbnail grid with scoped file access
- [ ] All empty, loading and error states

**Exit:** queries feel instant and scrolling 100 results is smooth.

## Phase 5: Hardening and packaging (1–3 days)

- [ ] Run every acceptance criterion on your real library
- [ ] Tune batch size and decode threads using per-stage timings
- [ ] Installer for the app; document or bundle the CUDA DLLs for the CLI after checking NVIDIA's redistribution terms
- [ ] README: setup, usage, troubleshooting

**Exit:** a clean Windows user account can install, index and search by following the README.

## Risks

| Risk | Response |
|---|---|
| CUDA DLL or version mismatch | Settle in Phase 0; log loaded provider and versions |
| Rust preprocessing differs from reference | Parity test kept in the test suite |
| Out of memory on the 8 GB card | Batch back-off; smaller model |
| Slow decoding starves the GPU | Time each stage; tune workers and scaled decode |
| `ort` release-candidate API changes | Exact version pin; upgrade deliberately |

## If you use a coding agent

Give it one phase at a time with both files. Ask it to stop at the exit check and show the test output before continuing.
