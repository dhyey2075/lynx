# Agent Guidelines — Lynx

## Feature Parity (UI, CLI, MCP)
- **Every feature added to Lynx must be exposed consistently across all three surfaces:**
  1. **Desktop UI** (`crates/app`)
  2. **CLI** (`crates/cli` / `lynx-cli.exe`)
  3. **Local MCP server** (`lynx-mcp`)
- Keep shared logic in `crates/core` so UI, CLI, and MCP stay thin wrappers over the same core behavior.

## Versioning Policy
- Automatically increment the **patch** version (`0.1.0` → `0.1.1` → `0.1.2`, ...) whenever making a set of user-facing changes / preparing a new release build.
- **Do NOT increment the minor or major version** (e.g., to `0.2.0` or `1.0.0`) unless the user explicitly asks.
- Keep the version in sync across all four places:
  1. `Cargo.toml` (`[workspace.package] version`)
  2. `crates/app/package.json` (`version`)
  3. `crates/app/src-tauri/tauri.conf.json` (`version`)
  4. `CHANGELOG.md` and `crates/app/src/lib/changelog.json` (user-facing notes only, no implementation details; bump triggers the in-app **Updated to X.Y.Z** toast automatically).

## Release & Git Conventions
- Only commit and push when the user asks (they often batch multiple changes into one push).
- Releases publish a single Windows NSIS `.exe` installer (`Lynx-x64-setup.exe` / `Lynx-vX.Y.Z-x64-setup.exe`) — do not revert to a `.zip` with loose DLLs.
- Build `cli` and `app` separately (`scripts/build.ps1 -Target all`) so Cargo feature unification never pulls CUDA into `lynx.exe`.
- Never commit local databases, `.onnx` models, `.exe`/`.dll`/`.msi` binaries, or personal paths.

## UI & Copy Guidelines
- Keep the consistent **orange** primary theme token across Light, Dark, and System modes.
- Avoid em dashes in UI copy and user-facing docs.
- Use the **funnel** icon (`Filter`) for Filters — do not use star/AI sparkle icons.
- Write `README.md`, `CHANGELOG.md`, and in-app **What's new** notes purely from a user's perspective (no implementation jargon).
