# Contributing to Lynx

Thanks for your interest in contributing!

## Project Layout

```text
├── crates/
│   ├── core/          # Shared library (models, preprocessing, catalog, search)
│   ├── cli/           # Command-line indexer and search tool (CUDA enabled)
│   └── app/           # Desktop app (Svelte 5 frontend + Tauri v2 shell, CPU only)
├── models/            # Model manifest with checksums and preprocessing settings
├── tools/             # Optional dev script for exporting ONNX models
├── scripts/           # Build helper scripts for Windows
├── eval/              # Evaluation query format
└── docs/              # Design spec and roadmap
```

## Development Prerequisites (Windows)

- Rust 1.92+ (Edition 2024)
- Visual Studio 2022 Build Tools (C++ workload + Windows SDK)
- CMake and NASM
- Node.js 20+ and npm

## Building Locally

Build the CLI and desktop app separately so GPU dependencies stay isolated to the CLI:

```powershell
# Using the helper script
.\scripts\build.ps1 -Target all
```

Or manually:

```powershell
# CLI (CUDA)
cargo build -p cli --release

# Desktop app frontend
cd crates\app
npm.cmd ci
npm.cmd run build
cd ..\..

# Desktop app (CPU only)
cargo build -p app --release
```

## Pull Requests

- Keep changes focused and small.
- Never commit local photo catalogs, `.onnx` model weights, or personal paths.
- Run `cargo build -p cli --release` and `cargo build -p app --release` (plus `npm.cmd run build` in `crates/app`) before opening a PR.
