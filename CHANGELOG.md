# Changelog

All notable user-facing changes to **Lynx** are documented here.

## 0.1.5 - 2026-12-26

### New
- **macOS support (Apple Silicon + Metal GPU):** Lynx now builds for macOS as a `.dmg` app bundle on GitHub Releases, using Apple Metal GPU acceleration (via CoreML) for fast photo indexing, **Finder** integration, `⌘ K` search shortcut, and standard macOS app data paths.

## 0.1.4 - 2026-12-26

### New
- **Image-to-image search:** Find visually similar photos using any photo file or an existing result. Click the upload icon inside the search bar, drag and drop a photo right into the window, or right-click any photo in the grid and choose **Find similar photos** for instant matches. Also available in the CLI (`lynx-cli search-image`) and local MCP server (`search_similar_images`).
- **Automatic first-run setup:** When opening Lynx for the first time with no photos indexed yet, Lynx welcomes you, asks for your photos folder right away, and starts indexing automatically (including one-time model setup).

## 0.1.3 — 2026-12-26

### New
- **One-click seamless updates:** When a newer version of Lynx is available, an **Update** button appears in the bottom-right corner of the footer. Clicking it shows live download progress, silently installs the update without opening a setup wizard, and restarts Lynx automatically. Also available via CLI (`lynx-cli check-update`) and MCP (`check_update`).

## 0.1.2 — 2026-12-26

### New
- **Local MCP server:** Connect AI assistants like Claude Desktop, Cursor, or VS Code directly to your local photo library using `lynx-cli.exe mcp`. Search photos, filter by date or place, check library status, list locations, index folders or files, and open or reveal photos right from your assistant.
- **Index storage size:** The footer now displays how much disk space your index (catalog + thumbnails) uses right next to the indexed photo count (also shown in CLI `status` and MCP `get_status`).

### Fixed
- **Newly indexed photos searchable immediately:** Fixed an issue where newly added photos did not show up in search results until restarting the app.

## 0.1.1 — 2026-12-26

### New
- **New Lynx logo & app icon:** Sharp orange lynx-eye aperture logo across the app, taskbar, installer, and README.
- **Keyboard shortcuts to search:** Press `Ctrl+K`, `Ctrl+F`, or `/` anytime to jump straight into the search box.
- **Single `.exe` Windows installer:** Releases now download as one simple setup `.exe` instead of a zip folder full of files.

### Improved
- **Cleaner, larger text:** Increased base font size for better readability and simplified the **Ready to search** prompt.
- **Clearer Filters icon:** Switched the Filters toggle to a funnel icon.

### Fixed
- **Smart Filters location & date search:** Fixed an issue where queries like *"photos at Ankleshwar"* could return no results by tightening filter detection and matching cities, states, countries, and years directly against your library.

## 0.1.0 — 2026-12-26

### New
- **Desktop app with instant search:** Search all your local photos using plain English right on your PC, with zero cloud uploads.
- **Add folders or individual photos in the app:** Use **Index folder…** or **Index images…** with live progress, cancel, and automatic first-time setup.
- **Light, Dark & System themes:** Automatically matches your Windows theme on launch, with a quick switcher in the toolbar.
- **CPU & GPU mode switch:** Switch between CPU and NVIDIA GPU indexing anytime right from the top bar.
- **Optional Smart Filters:** In GPU mode, toggle **Filters** on to let a small local AI model pull dates, locations, and camera details from your query. Leave it off for instant search.
- **Photo details & hover info:** Automatically extracts date taken, place name, and camera model offline so you can see them on hover and filter by them.
- **Open & Show in Explorer:** Double-click any photo to open it, or right-click to reveal it in File Explorer.

### Improved
- **Clean custom dropdowns & typography:** Updated interface with crisp icons, rounded menus, and easier-to-read text.
- **Smart re-indexing:** Unchanged photos are skipped automatically, and selecting a subfolder of an already-indexed folder now works smoothly without errors.

### Fixed
- **Phone photo compatibility:** Photos with extra embedded metadata (such as motion photos and HDR shots) now index properly instead of failing.
