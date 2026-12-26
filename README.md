<p align="center">
  <img src="docs/assets/lynx-logo.png" alt="Lynx logo" width="112" height="112" />
</p>

<h1 align="center">Lynx</h1>

<p align="center">
  <strong>Find any photo on your Windows PC using plain English. Fast, private, and completely offline.</strong>
</p>

Lynx indexes your local photo folders and lets you search tens of thousands of images with natural-language descriptions like *"red car on a rainy street"*, *"beach sunset"*, or *"pink dress in 2019"*. No cloud uploads, no accounts, and no subscriptions.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lynx-demo-dark.gif" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/lynx-demo-light.gif" />
    <img alt="Lynx semantic photo search demo animation" src="docs/assets/lynx-demo-dark.gif" width="820" />
  </picture>
</p>

<p align="center">
  <a href="https://lynx.dhyeyparekh.in"><strong>lynx.dhyeyparekh.in</strong></a> · <a href="https://github.com/dhyey2075/lynx/releases/download/latest/Lynx-x64-setup.exe">Download for Windows</a>
</p>

---

## Features

- **Natural-language photo search** — describe what's in the photo and jump straight to the best matches.
- **100% private & local** — your photos and search history never leave your computer.
- **Everything in one desktop app** — pick folders or individual images, watch live progress, browse results, double-click to open, or right-click to reveal in File Explorer.
- **Smart incremental indexing** — re-indexing skips unchanged photos automatically, so updating your library stays quick.
- **Automatic photo details** — reads date taken, location, camera model, and dimensions straight from your photos (offline).
- **Optional GPU acceleration** — switch between **CPU** and **GPU** modes right inside the app.
- **Optional Smart Filters** — in GPU mode, toggle **Filters** on to let a small local AI model (via Ollama) extract dates, locations, and camera filters from your query. Keep it off for instant search.
- **Light, Dark & System themes** — automatically matches your Windows theme on first launch.
- **What's new notifications** — see a clean summary of user-facing updates whenever you open a new version.
- **Supported formats** — JPEG, PNG, WebP, BMP, and GIF.

---

## Getting Started

1. **Download** `Lynx-x64-setup.exe` (or the latest versioned `Lynx-v*-x64-setup.exe`) from the [**Releases**](../../releases) page.
2. **Run** the installer and launch **Lynx** from the Start Menu.
3. Click **Index folder…** (or **Index images…**) and select your photos.
   - On first use, the app downloads the required local model files once and checks their integrity automatically.
4. Type a description in the search bar and press **Enter**.

### Keyboard & Mouse Tips

- **Enter** — run search
- **Double-click** a photo — open it in your default viewer
- **Right-click** a photo — **Open** or **Show in Explorer**
- **Hover** a photo — see filename, date, and location
- **Esc** — close open menus or modals

---

## Optional: GPU Mode & Smart Filters

- **GPU Mode** uses your NVIDIA GPU to index photos much faster. If CUDA libraries aren't available on your system yet, you can switch to **CPU** mode with one click right in the app.
- **Smart Filters** (available when **GPU** mode is enabled):
  1. Install [Ollama](https://ollama.com).
  2. Download the lightweight model:
     ```powershell
     ollama pull gemma3:1b
     ```
  3. Toggle **Filters** on in the top bar of `lynx.exe`.

  Leave **Filters** off whenever you want the fastest possible instant search.

---

## Command-Line Usage (Optional)

A companion command-line tool (`lynx-cli.exe`) is included if you prefer scripts or scheduled updates:

```powershell
# Index a folder
lynx-cli.exe index "D:\Photos"

# Search from the terminal
lynx-cli.exe search "mountain lake at sunset" --top 10

# Check your indexed folders and counts
lynx-cli.exe status

# Remove a folder from your index
lynx-cli.exe remove "D:\Photos"
```

Add `--cpu` to `index` if you want to run on CPU, or `--index-dir "E:\MyIndex"` to store the index somewhere other than the default `%LOCALAPPDATA%\lynx`.

---

## Use with AI Assistants (Local MCP)

Lynx includes a built-in local MCP server so assistants like Claude Desktop, Cursor, or VS Code can search and manage your photos privately on your PC:

```json
{
  "mcpServers": {
    "lynx": {
      "command": "C:\\path\\to\\lynx-cli.exe",
      "args": ["mcp"]
    }
  }
}
```

Everything stays local on your computer.

---

## Privacy

- All photo indexing, thumbnail storage, and searching happen locally on your PC.
- The only internet access is the one-time download of the search model files.
- To delete your index at any time, simply remove `%LOCALAPPDATA%\lynx` (or `%LOCALAPPDATA%\imgsearch` if upgrading from an earlier build).

---

## Building & Contributing

Want to build from source or contribute? See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Released under the [MIT License](LICENSE).
