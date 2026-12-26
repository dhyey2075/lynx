<script>
  import { onMount, onDestroy } from "svelte";
  import { invoke } from "@tauri-apps/api/core";
  import { listen } from "@tauri-apps/api/event";
  import { getCurrentWebview } from "@tauri-apps/api/webview";
  import {
    Search,
    Plus,
    FolderPlus,
    ImagePlus,
    Cpu,
    Zap,
    Filter,
    Sun,
    Moon,
    Monitor,
    X,
    Calendar,
    MapPin,
    Camera,
    AlertTriangle,
    Loader2,
    ExternalLink,
    FolderOpen,
    RefreshCw,
    Download,
    Images,
    Upload,
    Terminal,
    ChevronDown,
    Check,
  } from "lucide-svelte";
  import Button from "./lib/components/Button.svelte";
  import WhatsNewModal from "./lib/components/WhatsNewModal.svelte";
  import changelog from "./lib/changelog.json";
  import lynxLogo from "./assets/lynx-logo.png";
  import { cn } from "./lib/utils.js";

  const CURRENT_VERSION = changelog[0]?.version || "0.1.0";
  const SEEN_VERSION_KEY = "imgsearch-last-seen-version";

  const isWindows = navigator.userAgent.toLowerCase().includes("win");
  const isMac = navigator.userAgent.toLowerCase().includes("mac");
  const thumbUrl = (id) =>
    isWindows ? `http://thumb.localhost/${id}` : `thumb://localhost/${id}`;

  const TILE_SIZE = 204;
  const GAP = 12;
  const PADDING = 18;
  const OVERSCAN_ROWS = 2;

  // Theme state: "system" | "light" | "dark" (defaults to system theme)
  let themeMode = $state(
    (typeof localStorage !== "undefined" && localStorage.getItem("imgsearch-theme")) ||
      "system"
  );
  let themeMenuOpen = $state(false);
  let updateToastVisible = $state(false);
  let whatsNewOpen = $state(false);
  let availableUpdate = $state(null);
  let updateProgress = $state(null);
  let updateInProgress = $state(false);
  let unlistenUpdate = null;

  async function checkForAppUpdate() {
    try {
      const info = await invoke("check_app_update");
      if (info?.update_available && info?.download_url) {
        availableUpdate = info;
      }
    } catch {
      // Silently ignore offline / rate-limit errors on background check.
    }
  }

  async function handleInstallUpdate() {
    if (!availableUpdate?.download_url || updateInProgress) return;
    updateInProgress = true;
    updateProgress = {
      downloaded: 0,
      total: availableUpdate.asset_size_bytes || 0,
      stage: "downloading",
      message: "Starting download...",
    };
    try {
      await invoke("install_app_update", {
        downloadUrl: availableUpdate.download_url,
        latestVersion: availableUpdate.latest_version,
        expectedSize: availableUpdate.asset_size_bytes || 0,
      });
    } catch (e) {
      updateInProgress = false;
      updateProgress = null;
      showToast(`Update failed: ${String(e)}`);
    }
  }

  function updatePct() {
    if (!updateProgress || !updateProgress.total) return 0;
    return Math.min(100, Math.round((updateProgress.downloaded / updateProgress.total) * 100));
  }

  function markVersionSeen() {
    try {
      localStorage.setItem(SEEN_VERSION_KEY, CURRENT_VERSION);
    } catch {}
  }

  function openWhatsNew() {
    updateToastVisible = false;
    whatsNewOpen = true;
    markVersionSeen();
  }

  function dismissUpdateToast() {
    updateToastVisible = false;
    markVersionSeen();
  }

  function closeWhatsNew() {
    whatsNewOpen = false;
    markVersionSeen();
  }
  let systemPrefersDark = $state(
    typeof window !== "undefined" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches
  );

  function applyTheme(mode) {
    const isDark = mode === "dark" || (mode === "system" && systemPrefersDark);
    document.documentElement.classList.toggle("dark", isDark);
  }

  function setTheme(mode) {
    themeMode = mode;
    themeMenuOpen = false;
    try {
      localStorage.setItem("imgsearch-theme", mode);
    } catch {}
    applyTheme(mode);
  }

  let query = $state("");
  let searchInputEl = $state(null);
  let topK = $state(50);
  let searching = $state(false);
  let hasSearched = $state(false);
  let hits = $state([]);
  let lastQueryMs = $state(null);
  let lastFilterMs = $state(0);
  let appliedFilters = $state(null);
  let candidateCount = $state(null);
  let filterWarning = $state("");
  let imageQuery = $state(null); // { label, photoId, thumbUrl }
  let isDraggingFile = $state(false);
  let visionDownloadText = $state("");
  let unlistenVisionDl = null;
  let unlistenDragDrop = null;
  let errorToast = $state("");
  let toastTimer = null;

  let status = $state({
    state: "loading",
    message: "Loading model and vectors...",
    index_dir: "",
    indexed_count: 0,
    index_size_bytes: 0,
    failed_count: 0,
    provider: "CPU",
    model_id: "",
    missing_files: [],
    model_present: false,
    index_present: false,
    download_file: null,
    download_bytes: 0,
    download_total: 0,
    gpu_mode: false,
    llm_filters: false,
    llm_model: null,
    onboarding_completed: true,
  });
  let onboardingTriggered = false;

  // Virtualized grid state
  let gridContainer = $state(null);
  let containerWidth = $state(1100);
  let containerHeight = $state(640);
  let scrollTop = $state(0);

  let cols = $derived(
    Math.max(1, Math.floor((containerWidth - PADDING * 2 + GAP) / (TILE_SIZE + GAP)))
  );
  let tileWidth = $derived(
    Math.floor((containerWidth - PADDING * 2 - GAP * (cols - 1)) / cols)
  );
  let rowStride = $derived(tileWidth + GAP);
  let totalRows = $derived(Math.ceil(hits.length / cols));
  let totalHeight = $derived(
    totalRows > 0 ? totalRows * rowStride - GAP + PADDING * 2 : 0
  );
  let startRow = $derived(
    Math.max(0, Math.floor((scrollTop - PADDING) / rowStride) - OVERSCAN_ROWS)
  );
  let endRow = $derived(
    Math.min(
      totalRows,
      Math.ceil((scrollTop + containerHeight - PADDING) / rowStride) + OVERSCAN_ROWS
    )
  );
  let visibleItems = $derived.by(() => {
    const out = [];
    const startIdx = startRow * cols;
    const endIdx = Math.min(hits.length, endRow * cols);
    for (let i = startIdx; i < endIdx; i++) {
      const r = Math.floor(i / cols);
      const c = i % cols;
      out.push({
        hit: hits[i],
        top: PADDING + r * rowStride,
        left: PADDING + c * (tileWidth + GAP),
      });
    }
    return out;
  });

  // Popovers & menus
  let contextMenu = $state({ visible: false, x: 0, y: 0, hit: null });
  let indexMenuOpen = $state(false);
  let topKMenuOpen = $state(false);
  let indexJob = $state(null);
  let unlistenStatus = null;
  let unlistenIndex = null;
  let resizeObserver = null;
  let mediaQuery = null;

  function showToast(msg) {
    errorToast = msg;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      errorToast = "";
    }, 4500);
  }

  function closeMenus() {
    if (contextMenu.visible) {
      contextMenu = { visible: false, x: 0, y: 0, hit: null };
    }
    if (indexMenuOpen) indexMenuOpen = false;
    if (themeMenuOpen) themeMenuOpen = false;
    if (topKMenuOpen) topKMenuOpen = false;
  }

  async function toggleGpuMode(enabled) {
    try {
      status = await invoke("set_gpu_mode", { enabled });
    } catch (e) {
      showToast(String(e));
    }
  }

  async function toggleLlmFilters() {
    if (!status.gpu_mode) return;
    try {
      status = await invoke("set_llm_filters", { enabled: !status.llm_filters });
    } catch (e) {
      showToast(String(e));
    }
  }

  async function handleIndexFolder() {
    indexMenuOpen = false;
    try {
      await invoke("pick_and_index_folder", { useCpu: !status.gpu_mode });
    } catch (e) {
      showToast(String(e));
    }
  }

  async function handleIndexImages() {
    indexMenuOpen = false;
    try {
      await invoke("pick_and_index_images", { useCpu: !status.gpu_mode });
    } catch (e) {
      showToast(String(e));
    }
  }

  async function handleRetryCpu() {
    if (!indexJob) return;
    try {
      if (indexJob.mode === "folder" && indexJob.last_folder) {
        await invoke("retry_index_folder_cpu", { folder: indexJob.last_folder });
      } else if (indexJob.mode === "files" && indexJob.last_files?.length) {
        await invoke("retry_index_files_cpu", { files: indexJob.last_files });
      }
    } catch (e) {
      showToast(String(e));
    }
  }

  async function handleCancelIndex() {
    try {
      await invoke("cancel_indexing");
    } catch (e) {
      showToast(String(e));
    }
  }

  function tileTooltip(hit) {
    const lines = [hit.exists ? hit.filename : `${hit.filename} (file no longer exists)`];
    if (hit.taken_at) lines.push(hit.taken_at);
    if (hit.location_name) lines.push(hit.location_name);
    if (hit.camera_model) lines.push(hit.camera_model);
    return lines.join("\n");
  }

  function hasFilterChips() {
    return Boolean(
      filterWarning ||
        (appliedFilters &&
          (appliedFilters.date_from ||
            appliedFilters.date_to ||
            appliedFilters.location ||
            appliedFilters.camera ||
            candidateCount !== null))
    );
  }

  function indexPct() {
    if (!indexJob || !indexJob.total) return 0;
    return Math.min(100, Math.round((indexJob.done / indexJob.total) * 100));
  }

  async function maybeStartFirstRunOnboarding(currentStatus) {
    if (
      onboardingTriggered ||
      currentStatus?.state !== "no_index" ||
      currentStatus?.onboarding_completed ||
      indexJob?.active
    ) {
      return;
    }
    onboardingTriggered = true;
    try {
      status = await invoke("mark_onboarding_completed");
    } catch {
      status.onboarding_completed = true;
    }
    // Brief pause so the Welcome screen is visible before opening the folder picker.
    setTimeout(async () => {
      if (status.state === "no_index" && !indexJob?.active) {
        try {
          await invoke("pick_and_index_folder", { useCpu: !status.gpu_mode });
        } catch (e) {
          showToast(String(e));
        }
      }
    }, 300);
  }

  async function refreshStatus() {
    try {
      status = await invoke("status");
      maybeStartFirstRunOnboarding(status);
    } catch (e) {
      showToast(String(e));
    }
  }

  async function runSearch() {
    const trimmed = query.trim();
    if (!trimmed || status.state !== "ready") return;
    searching = true;
    closeMenus();
    try {
      const res = await invoke("search", {
        query: trimmed,
        top: Number(topK),
      });
      hits = res.hits;
      lastQueryMs = res.query_ms;
      lastFilterMs = res.filter_ms || 0;
      appliedFilters = res.applied_filters || null;
      candidateCount = res.candidate_count ?? null;
      filterWarning = res.filter_warning || "";
      imageQuery = null;
      hasSearched = true;
      status.indexed_count = res.indexed_count;
      status.provider = res.provider;
      if (gridContainer) gridContainer.scrollTop = 0;
      scrollTop = 0;
    } catch (e) {
      showToast(String(e));
    } finally {
      searching = false;
    }
  }

  function applyImageSearchResponse(res) {
    hits = res.hits;
    lastQueryMs = res.query_ms;
    lastFilterMs = 0;
    appliedFilters = null;
    candidateCount = null;
    filterWarning = "";
    imageQuery = {
      label: res.query_label,
      photoId: res.query_photo_id ?? null,
      thumbUrl: res.query_thumb_data_url || (res.query_photo_id != null ? thumbUrl(res.query_photo_id) : null),
    };
    hasSearched = true;
    status.indexed_count = res.indexed_count;
    if (gridContainer) gridContainer.scrollTop = 0;
    scrollTop = 0;
  }

  const SUPPORTED_IMG_RE = /\.(jpe?g|png|webp|bmp|gif)$/i;

  async function handleDroppedFiles(paths) {
    if (!paths || paths.length === 0) return;
    if (status.state !== "ready") {
      showToast("Wait for the index and search model to finish loading.");
      return;
    }
    if (searching) return;
    const match = paths.find((p) => SUPPORTED_IMG_RE.test(p));
    if (!match) {
      showToast("Drop a supported image file (JPEG, PNG, WebP, BMP, or GIF).");
      return;
    }
    searching = true;
    visionDownloadText = "";
    closeMenus();
    try {
      const res = await invoke("search_by_image_path", {
        path: match,
        top: Number(topK),
      });
      applyImageSearchResponse(res);
    } catch (e) {
      showToast(String(e));
    } finally {
      searching = false;
      visionDownloadText = "";
    }
  }

  async function handleSearchByImageFile() {
    if (status.state !== "ready" || searching) return;
    searching = true;
    visionDownloadText = "";
    closeMenus();
    try {
      const res = await invoke("pick_and_search_image", { top: Number(topK) });
      if (res) {
        applyImageSearchResponse(res);
      }
    } catch (e) {
      showToast(String(e));
    } finally {
      searching = false;
      visionDownloadText = "";
    }
  }

  async function handleFindSimilar(hit) {
    if (status.state !== "ready" || searching || !hit) return;
    searching = true;
    closeMenus();
    try {
      const res = await invoke("search_by_image_id", {
        id: hit.id,
        top: Number(topK),
        includeSelf: false,
      });
      applyImageSearchResponse(res);
    } catch (e) {
      showToast(String(e));
    } finally {
      searching = false;
    }
  }

  function onKeydown(e) {
    if (e.key === "Enter") {
      runSearch();
    }
  }

  async function handleOpen(hit) {
    closeMenus();
    try {
      await invoke("open_image", { id: hit.id });
    } catch (e) {
      showToast(String(e));
    }
  }

  async function handleReveal(hit) {
    closeMenus();
    try {
      await invoke("reveal_image", { id: hit.id });
    } catch (e) {
      showToast(String(e));
    }
  }

  function handleContextMenu(e, hit) {
    e.preventDefault();
    contextMenu = {
      visible: true,
      x: Math.min(e.clientX, window.innerWidth - 190),
      y: Math.min(e.clientY, window.innerHeight - 96),
      hit,
    };
  }

  async function handleDownloadModel() {
    try {
      await invoke("download_model");
    } catch (e) {
      showToast(String(e));
    }
  }

  function onScroll() {
    if (gridContainer) {
      scrollTop = gridContainer.scrollTop;
    }
  }

  function formatBytes(n) {
    if (!n) return "0 MB";
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
    if (n >= 1024 * 1024 * 1024) return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
    return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  }

  function downloadPct() {
    if (!status.download_total) return 0;
    return Math.min(100, Math.round((status.download_bytes / status.download_total) * 100));
  }

  function onMediaChange(e) {
    systemPrefersDark = e.matches;
    if (themeMode === "system") {
      applyTheme("system");
    }
  }

  function focusSearchBox() {
    if (status.state !== "ready" || whatsNewOpen) return;
    closeMenus();
    searchInputEl?.focus();
    searchInputEl?.select();
  }

  function onGlobalKey(e) {
    if (e.key === "Escape") {
      closeMenus();
      if (whatsNewOpen) closeWhatsNew();
      return;
    }
    const isCtrlOrMeta = e.ctrlKey || e.metaKey;
    const key = e.key.toLowerCase();
    if (isCtrlOrMeta && (key === "k" || key === "f")) {
      e.preventDefault();
      focusSearchBox();
      return;
    }
    if (key === "/" && !isCtrlOrMeta && !e.altKey) {
      const tag = document.activeElement?.tagName?.toLowerCase();
      if (tag !== "input" && tag !== "textarea" && tag !== "select") {
        e.preventDefault();
        focusSearchBox();
      }
    }
  }

  onMount(async () => {
    try {
      const lastSeen = localStorage.getItem(SEEN_VERSION_KEY);
      if (lastSeen !== CURRENT_VERSION) {
        updateToastVisible = true;
      }
    } catch {}

    mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
    systemPrefersDark = mediaQuery.matches;
    applyTheme(themeMode);
    mediaQuery.addEventListener("change", onMediaChange);

    unlistenStatus = await listen("app-status", (event) => {
      status = event.payload;
      maybeStartFirstRunOnboarding(status);
    });
    unlistenIndex = await listen("index-progress", (event) => {
      indexJob = event.payload;
    });
    unlistenUpdate = await listen("update-progress", (event) => {
      updateProgress = event.payload;
      if (event.payload?.stage === "error") {
        updateInProgress = false;
      }
    });
    unlistenVisionDl = await listen("vision-download", (event) => {
      const p = event.payload;
      if (p?.stage === "done") {
        visionDownloadText = "";
      } else if (p?.total > 0) {
        const pct = Math.min(100, Math.round((p.downloaded / p.total) * 100));
        visionDownloadText = `Downloading ${p.file} (${pct}%)…`;
      } else if (p?.file) {
        visionDownloadText = `Preparing ${p.file}…`;
      }
    });
    try {
      unlistenDragDrop = await getCurrentWebview().onDragDropEvent((event) => {
        const kind = event.payload?.type;
        if (kind === "enter" || kind === "over") {
          isDraggingFile = true;
        } else if (kind === "leave") {
          isDraggingFile = false;
        } else if (kind === "drop") {
          isDraggingFile = false;
          handleDroppedFiles(event.payload.paths);
        }
      });
    } catch {
      // Ignore if running outside a Tauri webview context.
    }
    await refreshStatus();
    checkForAppUpdate();

    if (gridContainer) {
      containerWidth = gridContainer.clientWidth;
      containerHeight = gridContainer.clientHeight;
      resizeObserver = new ResizeObserver((entries) => {
        for (const entry of entries) {
          containerWidth = entry.contentRect.width;
          containerHeight = entry.contentRect.height;
        }
      });
      resizeObserver.observe(gridContainer);
    }

    window.addEventListener("click", closeMenus);
    window.addEventListener("keydown", onGlobalKey);
  });

  onDestroy(() => {
    if (unlistenStatus) unlistenStatus();
    if (unlistenIndex) unlistenIndex();
    if (unlistenUpdate) unlistenUpdate();
    if (unlistenVisionDl) unlistenVisionDl();
    if (unlistenDragDrop) unlistenDragDrop();
    if (resizeObserver) resizeObserver.disconnect();
    if (toastTimer) clearTimeout(toastTimer);
    if (mediaQuery) mediaQuery.removeEventListener("change", onMediaChange);
    window.removeEventListener("click", closeMenus);
    window.removeEventListener("keydown", onGlobalKey);
  });
</script>

<div class="flex h-screen w-screen flex-col bg-background text-foreground">
  <!-- Top Toolbar (shadcn-svelte + crisp translucent bar) -->
  <header
    class="z-30 flex h-14 shrink-0 items-center gap-2.5 border-b border-border bg-card/85 px-4 backdrop-blur-md"
  >
    <!-- Brand -->
    <div class="mr-1 flex items-center gap-2 shrink-0">
      <img
        src={lynxLogo}
        alt="Lynx"
        class="h-7 w-7 rounded-[7px] shadow-xs"
        draggable="false"
      />
      <span class="text-sm font-semibold tracking-tight">Lynx</span>
    </div>

    <!-- Search Input -->
    <div class="relative flex flex-1 items-center">
      <Search class="pointer-events-none absolute left-3 h-3.5 w-3.5 text-muted-foreground" />
      <input
        bind:this={searchInputEl}
        type="text"
        placeholder={status.state === "ready"
          ? "Search your photos… (e.g. pink dress, beach sunset)"
          : "Waiting for index and model…"}
        bind:value={query}
        onkeydown={onKeydown}
        disabled={status.state !== "ready"}
        class="h-8.5 w-full rounded-lg border border-input bg-background pl-8.5 pr-28 text-sm text-foreground placeholder:text-muted-foreground/80 shadow-xs transition-colors focus:border-ring focus:outline-none focus:ring-2 focus:ring-ring/25 disabled:cursor-not-allowed disabled:opacity-55"
      />
      <div class="absolute right-2 flex items-center gap-1">
        {#if query}
          <button
            type="button"
            aria-label="Clear search"
            onclick={() => {
              query = "";
              searchInputEl?.focus();
            }}
            class="rounded p-0.5 text-muted-foreground hover:bg-accent hover:text-foreground cursor-pointer"
          >
            <X class="h-3.5 w-3.5" />
          </button>
        {/if}
        <button
          type="button"
          aria-label="Upload image to search"
          title="Upload or drop an image to find visually similar photos"
          disabled={status.state !== "ready" || searching}
          onclick={handleSearchByImageFile}
          class={cn(
            "rounded p-1 transition-colors cursor-pointer disabled:pointer-events-none disabled:opacity-45",
            imageQuery
              ? "bg-primary/15 text-primary hover:bg-primary/20"
              : "text-muted-foreground hover:bg-accent hover:text-foreground"
          )}
        >
          <Upload class="h-3.5 w-3.5" />
        </button>
        {#if query}
          <kbd
            class="pointer-events-none hidden rounded border border-border bg-muted px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground sm:inline-block"
          >
            ↵
          </kbd>
        {:else}
          <kbd
            class="pointer-events-none hidden rounded border border-border bg-muted px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground sm:inline-block"
          >
            {isMac ? "⌘ K" : "Ctrl K"}
          </kbd>
        {/if}
      </div>
    </div>

    <!-- Top K Selector (custom shadcn-style dropdown) -->
    <div class="relative shrink-0">
      <button
        type="button"
        aria-label="Result count"
        disabled={status.state !== "ready"}
        onclick={(e) => {
          e.stopPropagation();
          indexMenuOpen = false;
          themeMenuOpen = false;
          topKMenuOpen = !topKMenuOpen;
        }}
        class="inline-flex h-8.5 min-w-[60px] items-center justify-between gap-1.5 rounded-lg border border-input bg-background px-2.5 text-xs font-medium text-foreground shadow-xs outline-none transition-colors hover:bg-accent focus:border-ring focus:ring-2 focus:ring-ring/25 disabled:pointer-events-none disabled:opacity-55 cursor-pointer"
      >
        <span>{topK}</span>
        <ChevronDown class="h-3.5 w-3.5 text-muted-foreground" />
      </button>

      {#if topKMenuOpen}
        <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
        <div
          class="absolute right-0 top-[calc(100%+6px)] z-50 w-24 rounded-lg border border-border bg-popover p-1 text-popover-foreground shadow-lg"
          onclick={(e) => e.stopPropagation()}
        >
          {#each [20, 50, 100] as count}
            <button
              type="button"
              onclick={() => {
                topK = count;
                topKMenuOpen = false;
              }}
              class={cn(
                "flex w-full items-center justify-between rounded-md px-2.5 py-1.5 text-left text-xs font-medium transition-colors cursor-pointer",
                topK === count
                  ? "bg-accent text-accent-foreground"
                  : "hover:bg-accent/70"
              )}
            >
              <span>{count}</span>
              {#if topK === count}
                <Check class="h-3 w-3 text-foreground" />
              {/if}
            </button>
          {/each}
        </div>
      {/if}
    </div>

    <!-- Search Button -->
    <Button
      onclick={runSearch}
      disabled={status.state !== "ready" || searching || !query.trim()}
      class="h-8.5 px-3.5"
    >
      {#if searching}
        <Loader2 class="h-3.5 w-3.5 animate-spin" />
        <span>Searching</span>
      {:else}
        <span>Search</span>
      {/if}
    </Button>

    <div class="mx-0.5 h-5 w-px bg-border shrink-0"></div>

    <!-- CPU / GPU Segmented Control -->
    <div
      class="inline-flex h-8.5 shrink-0 items-center rounded-lg border border-border bg-muted/70 p-0.5"
      role="group"
      aria-label="Compute mode"
    >
      <button
        type="button"
        onclick={() => toggleGpuMode(false)}
        title="CPU mode: CPU indexing, instant pure SigLIP 2 search"
        class={cn(
          "inline-flex h-full items-center gap-1 rounded-md px-2.5 text-xs font-medium transition-all cursor-pointer",
          !status.gpu_mode
            ? "bg-background text-foreground shadow-xs"
            : "text-muted-foreground hover:text-foreground"
        )}
      >
        <Cpu class="h-3 w-3" />
        <span>CPU</span>
      </button>
      <button
        type="button"
        onclick={() => toggleGpuMode(true)}
        title={isMac
          ? "GPU mode: Apple Metal acceleration (CoreML) and optional Gemma filter extraction"
          : "GPU mode: CUDA indexing and optional Gemma filter extraction"}
        class={cn(
          "inline-flex h-full items-center gap-1 rounded-md px-2.5 text-xs font-medium transition-all cursor-pointer",
          status.gpu_mode
            ? "bg-primary text-primary-foreground shadow-xs"
            : "text-muted-foreground hover:text-foreground"
        )}
      >
        <Zap class="h-3 w-3" />
        <span>GPU</span>
      </button>
    </div>

    <!-- LLM Filters Toggle -->
    <button
      type="button"
      onclick={toggleLlmFilters}
      disabled={!status.gpu_mode}
      title={status.gpu_mode
        ? "Toggle on-device Gemma query filter extraction (date, location, camera)"
        : "Switch to GPU mode to enable LLM query filters"}
      class={cn(
        "inline-flex h-8.5 shrink-0 items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition-colors cursor-pointer disabled:pointer-events-none disabled:opacity-40",
        status.gpu_mode && status.llm_filters
          ? "border-primary/45 bg-primary/12 text-primary"
          : "border-input bg-background text-muted-foreground hover:bg-accent hover:text-foreground"
      )}
    >
      <Filter class="h-3.5 w-3.5" />
      <span>Filters</span>
    </button>

    <!-- + Index Dropdown -->
    <div class="relative shrink-0">
      <Button
        variant="outline"
        class="h-8.5 px-3"
        disabled={indexJob?.active}
        onclick={(e) => {
          e.stopPropagation();
          themeMenuOpen = false;
          indexMenuOpen = !indexMenuOpen;
        }}
      >
        {#if indexJob?.active}
          <Loader2 class="h-3.5 w-3.5 animate-spin" />
          <span>Indexing</span>
        {:else}
          <Plus class="h-3.5 w-3.5" />
          <span>Index</span>
        {/if}
      </Button>

      {#if indexMenuOpen}
        <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
        <div
          class="absolute right-0 top-[calc(100%+6px)] z-50 w-56 rounded-lg border border-border bg-popover p-1 text-popover-foreground shadow-lg"
          onclick={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            onclick={handleIndexFolder}
            class="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-xs font-medium hover:bg-accent hover:text-accent-foreground cursor-pointer"
          >
            <FolderPlus class="h-3.5 w-3.5 text-muted-foreground" />
            <span>Index folder…</span>
          </button>
          <button
            type="button"
            onclick={handleIndexImages}
            class="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-xs font-medium hover:bg-accent hover:text-accent-foreground cursor-pointer"
          >
            <ImagePlus class="h-3.5 w-3.5 text-muted-foreground" />
            <span>Index images…</span>
          </button>
          <div class="my-1 h-px bg-border"></div>
          <div class="flex items-center justify-between px-2.5 py-1.5 text-[11px] text-muted-foreground">
            <span>Compute mode</span>
            <span class="font-medium text-foreground">
              {status.gpu_mode ? (isMac ? "GPU (Metal)" : "GPU (CUDA)") : "CPU"}
            </span>
          </div>
        </div>
      {/if}
    </div>

    <!-- Theme Toggle Dropdown (System / Light / Dark) -->
    <div class="relative shrink-0">
      <Button
        variant="ghost"
        size="icon"
        class="h-8.5 w-8.5"
        aria-label="Theme"
        title={`Theme: ${themeMode}`}
        onclick={(e) => {
          e.stopPropagation();
          indexMenuOpen = false;
          themeMenuOpen = !themeMenuOpen;
        }}
      >
        {#if themeMode === "light"}
          <Sun class="h-4 w-4" />
        {:else if themeMode === "dark"}
          <Moon class="h-4 w-4" />
        {:else}
          <Monitor class="h-4 w-4" />
        {/if}
      </Button>

      {#if themeMenuOpen}
        <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
        <div
          class="absolute right-0 top-[calc(100%+6px)] z-50 w-36 rounded-lg border border-border bg-popover p-1 text-popover-foreground shadow-lg"
          onclick={(e) => e.stopPropagation()}
        >
          {#each [
            { id: "system", label: "System" },
            { id: "light", label: "Light" },
            { id: "dark", label: "Dark" },
          ] as opt}
            <button
              type="button"
              onclick={() => setTheme(opt.id)}
              class={cn(
                "flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs font-medium cursor-pointer",
                themeMode === opt.id
                  ? "bg-accent text-accent-foreground"
                  : "hover:bg-accent/70"
              )}
            >
              {#if opt.id === "system"}
                <Monitor class="h-3.5 w-3.5 text-muted-foreground" />
              {:else if opt.id === "light"}
                <Sun class="h-3.5 w-3.5 text-muted-foreground" />
              {:else}
                <Moon class="h-3.5 w-3.5 text-muted-foreground" />
              {/if}
              <span>{opt.label}</span>
            </button>
          {/each}
        </div>
      {/if}
    </div>
  </header>

  <!-- Active Image Search Banner -->
  {#if imageQuery || visionDownloadText}
    <div
      class="flex shrink-0 items-center gap-2.5 border-b border-border bg-muted/40 px-4 py-2"
    >
      {#if visionDownloadText}
        <Loader2 class="h-3.5 w-3.5 animate-spin text-primary" />
        <span class="text-xs font-medium text-foreground">{visionDownloadText}</span>
      {:else if imageQuery}
        {#if imageQuery.thumbUrl}
          <img
            src={imageQuery.thumbUrl}
            alt={imageQuery.label}
            class="h-8 w-8 rounded-md border border-primary/40 object-cover shadow-xs"
            draggable="false"
          />
        {/if}
        <span class="inline-flex items-center gap-1.5 rounded-full border border-primary/35 bg-primary/10 px-2.5 py-0.5 text-[11.5px] font-medium text-primary">
          <Upload class="h-3 w-3" />
          Similar to: {imageQuery.label}
        </span>
        <span class="text-[11.5px] text-muted-foreground">
          {hits.length} match{hits.length === 1 ? "" : "es"}
        </span>
        <button
          type="button"
          aria-label="Clear image search"
          onclick={() => {
            imageQuery = null;
            hasSearched = false;
            hits = [];
            lastQueryMs = null;
          }}
          class="ml-auto rounded p-0.5 text-muted-foreground hover:bg-accent hover:text-foreground cursor-pointer"
        >
          <X class="h-3.5 w-3.5" />
        </button>
      {/if}
    </div>
  {/if}

  <!-- Active Filter Chips -->
  {#if hasFilterChips()}
    <div
      class="flex shrink-0 flex-wrap items-center gap-1.5 border-b border-border bg-muted/40 px-4 py-2"
    >
      {#if appliedFilters?.date_from || appliedFilters?.date_to}
        <span
          class="inline-flex items-center gap-1 rounded-full border border-border bg-card px-2.5 py-0.5 text-[11.5px] font-medium text-foreground shadow-xs"
        >
          <Calendar class="h-3 w-3 text-muted-foreground" />
          {appliedFilters.date_from || "…"} → {appliedFilters.date_to || "…"}
        </span>
      {/if}
      {#if appliedFilters?.location}
        <span
          class="inline-flex items-center gap-1 rounded-full border border-border bg-card px-2.5 py-0.5 text-[11.5px] font-medium text-foreground shadow-xs"
        >
          <MapPin class="h-3 w-3 text-muted-foreground" />
          {appliedFilters.location}
        </span>
      {/if}
      {#if appliedFilters?.camera}
        <span
          class="inline-flex items-center gap-1 rounded-full border border-border bg-card px-2.5 py-0.5 text-[11.5px] font-medium text-foreground shadow-xs"
        >
          <Camera class="h-3 w-3 text-muted-foreground" />
          {appliedFilters.camera}
        </span>
      {/if}
      {#if appliedFilters?.semantic_query && candidateCount !== null}
        <span
          class="inline-flex items-center gap-1 rounded-full border border-primary/30 bg-primary/10 px-2.5 py-0.5 text-[11.5px] font-medium text-primary"
        >
          <Filter class="h-3 w-3" />
          "{appliedFilters.semantic_query}"
        </span>
      {/if}
      {#if candidateCount !== null}
        <span class="px-1.5 text-[11.5px] text-muted-foreground">
          Matched {candidateCount.toLocaleString()} / {status.indexed_count.toLocaleString()}
        </span>
      {/if}
      {#if filterWarning}
        <span
          class="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-0.5 text-[11.5px] text-amber-800 dark:text-amber-200"
        >
          <AlertTriangle class="h-3 w-3" />
          {filterWarning}
        </span>
      {/if}
      <button
        type="button"
        aria-label="Clear filter chips"
        onclick={() => {
          appliedFilters = null;
          candidateCount = null;
          filterWarning = "";
        }}
        class="ml-auto rounded p-0.5 text-muted-foreground hover:bg-accent hover:text-foreground cursor-pointer"
      >
        <X class="h-3.5 w-3.5" />
      </button>
    </div>
  {/if}

  <!-- Main Viewport -->
  <main
    class="thin-scroll relative flex-1 overflow-y-auto overflow-x-hidden bg-background"
    bind:this={gridContainer}
    onscroll={onScroll}
  >
    {#if status.state === "loading"}
      <div class="flex h-full flex-col items-center justify-center p-8 text-center">
        <div
          class="flex max-w-md flex-col items-center gap-3 rounded-xl border border-border bg-card p-8 shadow-sm"
        >
          <div class="flex h-11 w-11 items-center justify-center rounded-full bg-muted">
            <Loader2 class="h-5 w-5 animate-spin text-foreground" />
          </div>
          <h2 class="text-base font-semibold tracking-tight">
            {status.download_file ? "Downloading model files…" : "Loading search engine…"}
          </h2>
          <p class="text-xs leading-relaxed text-muted-foreground">
            {status.message || "Preparing text encoder and vector index."}
          </p>
          {#if status.download_total > 0}
            <div class="mt-1 h-2 w-64 overflow-hidden rounded-full bg-muted">
              <div
                class="h-full rounded-full bg-primary transition-all duration-200"
                style="width: {downloadPct()}%"
              ></div>
            </div>
            <p class="font-mono text-[11px] text-muted-foreground">
              {formatBytes(status.download_bytes)} / {formatBytes(status.download_total)} ({downloadPct()}%)
            </p>
          {/if}
        </div>
      </div>
    {:else if status.state === "no_index"}
      <div class="flex h-full flex-col items-center justify-center p-8 text-center">
        <div
          class="flex max-w-md flex-col items-center gap-3 rounded-xl border border-border bg-card p-8 shadow-sm"
        >
          <div class="flex h-11 w-11 items-center justify-center rounded-full bg-muted">
            <Images class="h-5 w-5 text-muted-foreground" />
          </div>
          <h2 class="text-base font-semibold tracking-tight">Welcome to Lynx</h2>
          <p class="text-xs leading-relaxed text-muted-foreground">
            Choose your photos folder to automatically build your private, offline index. Unchanged photos are skipped on future scans.
          </p>
          <div class="mt-1 flex items-center gap-2">
            <Button onclick={handleIndexFolder} disabled={indexJob?.active}>
              <FolderPlus class="h-3.5 w-3.5" />
              <span>Choose photos folder…</span>
            </Button>
            <Button variant="outline" onclick={handleIndexImages} disabled={indexJob?.active}>
              <ImagePlus class="h-3.5 w-3.5" />
              <span>Pick images…</span>
            </Button>
          </div>
          <div
            class="mt-2 flex items-center gap-2 rounded-lg border border-border bg-muted/60 px-3 py-1.5 font-mono text-[11px] text-muted-foreground select-all"
          >
            <Terminal class="h-3 w-3 shrink-0" />
            <span>lynx-cli index "D:\Photos"</span>
          </div>
          <Button variant="ghost" size="sm" onclick={refreshStatus}>
            <RefreshCw class="h-3 w-3" />
            <span>Refresh</span>
          </Button>
        </div>
      </div>
    {:else if status.state === "model_missing"}
      <div class="flex h-full flex-col items-center justify-center p-8 text-center">
        <div
          class="flex max-w-md flex-col items-center gap-3 rounded-xl border border-border bg-card p-8 shadow-sm"
        >
          <div class="flex h-11 w-11 items-center justify-center rounded-full bg-muted">
            <Download class="h-5 w-5 text-muted-foreground" />
          </div>
          <h2 class="text-base font-semibold tracking-tight">Text model required</h2>
          <p class="text-xs leading-relaxed text-muted-foreground">
            Download the local text encoder (<span class="font-medium text-foreground">{status.model_id}</span>) to run semantic searches offline.
          </p>
          <p class="font-mono text-[11px] text-muted-foreground">
            {status.missing_files.join(", ")}
          </p>
          <Button onclick={handleDownloadModel} class="mt-1">
            <Download class="h-3.5 w-3.5" />
            <span>Download model</span>
          </Button>
        </div>
      </div>
    {:else if status.state === "error"}
      <div class="flex h-full flex-col items-center justify-center p-8 text-center">
        <div
          class="flex max-w-md flex-col items-center gap-3 rounded-xl border border-destructive/30 bg-card p-8 shadow-sm"
        >
          <div
            class="flex h-11 w-11 items-center justify-center rounded-full bg-destructive/10 text-destructive"
          >
            <AlertTriangle class="h-5 w-5" />
          </div>
          <h2 class="text-base font-semibold tracking-tight text-destructive">Unable to start</h2>
          <p class="text-xs leading-relaxed text-muted-foreground">{status.message}</p>
          <Button variant="outline" size="sm" onclick={refreshStatus}>
            <RefreshCw class="h-3 w-3" />
            <span>Retry</span>
          </Button>
        </div>
      </div>
    {:else if !hasSearched}
      <div class="flex h-full flex-col items-center justify-center p-8 text-center">
        <div class="flex max-w-md flex-col items-center gap-3">
          <div class="flex h-14 w-14 items-center justify-center rounded-2xl border border-border bg-card shadow-xs">
            <Search class="h-6 w-6 text-muted-foreground" />
          </div>
          <h2 class="mt-1 text-xl font-semibold tracking-tight">Ready to search</h2>
          <p class="text-[15px] leading-relaxed text-muted-foreground">
            Describe a photo in plain English, like <span class="font-medium text-foreground">"red car on a rainy street"</span>, and press <kbd class="rounded border border-border bg-muted px-1.5 py-0.5 text-xs">Enter</kbd>.
          </p>
          <p class="text-[13.5px] leading-relaxed text-muted-foreground/85">
            Or click the <Upload class="inline h-3.5 w-3.5 align-text-bottom text-primary" /> icon or drag and drop a photo here to find visually similar images.
          </p>
          {#if status.gpu_mode}
            <p class="text-[13.5px] leading-relaxed text-muted-foreground/85">
              Turn on <span class="font-medium text-foreground">Filters</span> to extract dates and locations with on-device Gemma.
            </p>
          {/if}
        </div>
      </div>
    {:else if hits.length === 0}
      <div class="flex h-full flex-col items-center justify-center p-8 text-center">
        <div class="flex max-w-sm flex-col items-center gap-2">
          <div class="flex h-11 w-11 items-center justify-center rounded-full bg-muted">
            <Images class="h-5 w-5 text-muted-foreground" />
          </div>
          <h2 class="text-sm font-semibold">No matching photos</h2>
          <p class="text-xs text-muted-foreground">
            Try a different description or check your indexed folders.
          </p>
        </div>
      </div>
    {:else}
      <!-- Virtualized Uniform Grid -->
      <div class="relative w-full" style="height: {totalHeight}px;">
        {#each visibleItems as item (item.hit.id)}
          <!-- svelte-ignore a11y_no_static_element_interactions -->
          <div
            class={cn(
              "group absolute overflow-hidden rounded-xl border border-border bg-muted shadow-xs transition-all duration-150 hover:z-10 hover:border-ring/70 hover:shadow-md cursor-pointer",
              !item.hit.exists && "opacity-60"
            )}
            style="top: {item.top}px; left: {item.left}px; width: {tileWidth}px; height: {tileWidth}px;"
            title={tileTooltip(item.hit)}
            ondblclick={() => handleOpen(item.hit)}
            oncontextmenu={(e) => handleContextMenu(e, item.hit)}
          >
            <img
              src={thumbUrl(item.hit.id)}
              alt={item.hit.filename}
              loading="lazy"
              decoding="async"
              draggable="false"
              class="block h-full w-full object-cover transition-transform duration-200 ease-out group-hover:scale-[1.03]"
            />
            <div
              class="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/80 via-black/35 to-transparent px-2.5 pb-2 pt-7 text-[11.5px] font-medium text-white opacity-0 transition-opacity duration-150 group-hover:opacity-100"
            >
              <div class="truncate">{item.hit.filename}</div>
              {#if item.hit.location_name || item.hit.taken_at}
                <div class="truncate text-[10px] font-normal text-white/75">
                  {[item.hit.taken_at?.slice(0, 10), item.hit.location_name]
                    .filter(Boolean)
                    .join(" · ")}
                </div>
              {/if}
            </div>
            {#if !item.hit.exists}
              <span
                class="absolute right-2 top-2 rounded-md bg-destructive px-1.5 py-0.5 text-[10px] font-semibold text-destructive-foreground shadow-xs"
              >
                Missing
              </span>
            {/if}
          </div>
        {/each}
      </div>
    {/if}
  </main>

  <!-- Indexing Job Banner -->
  {#if indexJob}
    <div
      class={cn(
        "flex shrink-0 items-center justify-between gap-3 border-t px-4 py-2 text-xs",
        indexJob.stage === "error"
          ? "border-destructive/40 bg-destructive/10 text-destructive"
          : indexJob.stage === "done"
            ? "border-primary/30 bg-primary/10 text-foreground"
            : "border-border bg-card text-foreground"
      )}
    >
      <div class="flex min-w-0 flex-1 flex-col gap-1">
        <div class="flex min-w-0 items-center gap-2">
          {#if indexJob.active}
            <Loader2 class="h-3.5 w-3.5 shrink-0 animate-spin text-muted-foreground" />
          {:else if indexJob.stage === "error"}
            <AlertTriangle class="h-3.5 w-3.5 shrink-0" />
          {/if}
          <strong class="max-w-[260px] shrink-0 truncate font-semibold">{indexJob.target}</strong>
          <span class="truncate text-muted-foreground {indexJob.stage === 'error' ? 'text-destructive' : ''}">
            {indexJob.message}
          </span>
        </div>
        {#if indexJob.active && indexJob.total > 0}
          <div class="h-1.5 w-full overflow-hidden rounded-full bg-muted">
            <div
              class="h-full rounded-full bg-primary transition-all duration-150"
              style="width: {indexPct()}%"
            ></div>
          </div>
        {/if}
      </div>
      <div class="flex shrink-0 items-center gap-1.5">
        {#if indexJob.active}
          <Button variant="outline" size="sm" onclick={handleCancelIndex}>Cancel</Button>
        {:else}
          {#if indexJob.can_retry_cpu}
            <Button size="sm" onclick={handleRetryCpu}>Retry with CPU</Button>
          {/if}
          <button
            type="button"
            aria-label="Dismiss"
            onclick={() => (indexJob = null)}
            class="rounded-md p-1 text-muted-foreground hover:bg-accent hover:text-foreground cursor-pointer"
          >
            <X class="h-3.5 w-3.5" />
          </button>
        {/if}
      </div>
    </div>
  {/if}

  <!-- Status Footer -->
  <footer
    class="flex h-8 shrink-0 items-center gap-2 border-t border-border bg-card/85 px-4 text-xs text-muted-foreground backdrop-blur-md"
  >
    <span class="font-medium text-foreground/85">{status.indexed_count.toLocaleString()}</span>
    <span>indexed</span>
    {#if status.index_size_bytes > 0}
      <span class="opacity-40">·</span>
      <span title="Storage used by the photo catalog and thumbnails">
        {formatBytes(status.index_size_bytes)}
      </span>
    {/if}
    <span class="opacity-40">·</span>
    <span>
      {#if lastQueryMs !== null}
        {lastQueryMs.toFixed(1)} ms{lastFilterMs > 0 ? ` (LLM ${lastFilterMs.toFixed(0)} ms)` : ""}
      {:else}
        No query yet
      {/if}
    </span>
    <span class="ml-auto flex items-center gap-2">
      <button
        type="button"
        onclick={openWhatsNew}
        title="See what's new in v{CURRENT_VERSION}"
        class="rounded px-1.5 py-0.5 text-[11px] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground cursor-pointer"
      >
        v{CURRENT_VERSION}
      </button>
      <span class="opacity-40">·</span>
      {#if status.gpu_mode && status.llm_filters}
        <span class="inline-block h-1.5 w-1.5 rounded-full bg-primary"></span>
        <span>GPU · Filters: {status.llm_model || "Gemma"}</span>
      {:else if status.gpu_mode}
        <span class="inline-block h-1.5 w-1.5 rounded-full bg-primary/70"></span>
        <span>GPU · Instant search</span>
      {:else}
        <span class="inline-block h-1.5 w-1.5 rounded-full bg-muted-foreground/50"></span>
        <span>CPU mode</span>
      {/if}
      {#if updateInProgress && updateProgress}
        <span class="opacity-40">·</span>
        <span
          class="inline-flex items-center gap-1.5 rounded-md bg-primary/12 px-2 py-0.5 text-[11px] font-medium text-primary"
          title={updateProgress.message}
        >
          <Loader2 class="h-3 w-3 animate-spin" />
          {#if updateProgress.stage === "installing"}
            <span>Installing…</span>
          {:else if updateProgress.total > 0}
            <span class="tabular-nums">
              Updating {updatePct()}% ({formatBytes(updateProgress.downloaded)} / {formatBytes(updateProgress.total)})
            </span>
          {:else}
            <span>Downloading…</span>
          {/if}
        </span>
      {:else if availableUpdate}
        <span class="opacity-40">·</span>
        <button
          type="button"
          onclick={handleInstallUpdate}
          title={`Download and silently install Lynx v${availableUpdate.latest_version}`}
          class="inline-flex items-center gap-1 rounded-md bg-primary px-2 py-0.5 text-[11px] font-semibold text-primary-foreground transition-colors hover:bg-primary/90 cursor-pointer"
        >
          <Download class="h-3 w-3" />
          <span>Update to {availableUpdate.latest_version}</span>
        </button>
      {/if}
    </span>
  </footer>
</div>

<!-- Right-Click Context Menu -->
{#if contextMenu.visible && contextMenu.hit}
  <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
  <div
    class="fixed z-50 w-44 rounded-lg border border-border bg-popover p-1 text-popover-foreground shadow-lg"
    style="left: {contextMenu.x}px; top: {contextMenu.y}px;"
    onclick={(e) => e.stopPropagation()}
  >
    <button
      type="button"
      onclick={() => handleOpen(contextMenu.hit)}
      class="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs font-medium hover:bg-accent hover:text-accent-foreground cursor-pointer"
    >
      <ExternalLink class="h-3.5 w-3.5 text-muted-foreground" />
      <span>Open</span>
    </button>
    <button
      type="button"
      onclick={() => handleReveal(contextMenu.hit)}
      class="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs font-medium hover:bg-accent hover:text-accent-foreground cursor-pointer"
    >
      <FolderOpen class="h-3.5 w-3.5 text-muted-foreground" />
      <span>{isMac ? "Show in Finder" : "Show in Explorer"}</span>
    </button>
    <div class="my-1 h-px bg-border"></div>
    <button
      type="button"
      onclick={() => handleFindSimilar(contextMenu.hit)}
      class="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs font-medium text-primary hover:bg-primary/10 cursor-pointer"
    >
      <Images class="h-3.5 w-3.5" />
      <span>Find similar photos</span>
    </button>
  </div>
{/if}

<!-- Update / Changelog Notification Toast -->
{#if updateToastVisible && !whatsNewOpen && status.state === "ready"}
  <div
    class="fixed bottom-11 right-5 z-40 flex w-[300px] flex-col gap-3 rounded-xl border border-border bg-popover/95 p-3.5 text-popover-foreground shadow-xl backdrop-blur-md"
  >
    <div class="flex items-center justify-between gap-2">
      <div class="flex items-center gap-2 text-[13px] font-semibold text-foreground">
        <Zap class="h-3.5 w-3.5 text-primary" />
        <span>Updated to {CURRENT_VERSION}</span>
      </div>
      <button
        type="button"
        aria-label="Dismiss update notification"
        onclick={dismissUpdateToast}
        class="rounded-md p-0.5 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground cursor-pointer"
      >
        <X class="h-3.5 w-3.5" />
      </button>
    </div>
    <div class="flex justify-end">
      <button
        type="button"
        onclick={openWhatsNew}
        class="rounded-lg bg-primary px-3 py-1.5 text-xs font-semibold text-primary-foreground transition-colors hover:bg-primary/90 cursor-pointer"
      >
        See what changed
      </button>
    </div>
  </div>
{/if}

<WhatsNewModal open={whatsNewOpen} entries={changelog} onclose={closeWhatsNew} />

<!-- Drag-and-Drop Overlay for Image-to-Image Search -->
{#if isDraggingFile}
  <div
    class="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-background/80 p-8 backdrop-blur-sm"
  >
    <div
      class="flex w-full max-w-md flex-col items-center gap-3 rounded-2xl border-2 border-dashed border-primary bg-card/95 p-10 text-center shadow-2xl"
    >
      <div class="flex h-14 w-14 items-center justify-center rounded-2xl bg-primary/15 text-primary">
        <Upload class="h-7 w-7" />
      </div>
      <h2 class="text-lg font-semibold tracking-tight text-foreground">
        Drop image to search
      </h2>
      <p class="text-xs text-muted-foreground">
        Release a JPEG, PNG, WebP, BMP, or GIF photo to find visually similar images.
      </p>
    </div>
  </div>
{/if}

<!-- Error Toast -->
{#if errorToast}
  <div
    class="fixed bottom-10 left-1/2 z-50 flex max-w-[80vw] -translate-x-1/2 items-center gap-2 rounded-lg border border-destructive/40 bg-card px-3.5 py-2 text-xs font-medium text-destructive shadow-lg"
  >
    <AlertTriangle class="h-3.5 w-3.5 shrink-0" />
    <span>{errorToast}</span>
  </div>
{/if}
