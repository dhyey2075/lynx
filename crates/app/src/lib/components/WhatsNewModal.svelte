<script>
  import { Zap, X, ChevronDown, ChevronRight, Images } from "lucide-svelte";

  let { open = false, entries = [], onclose } = $props();

  let expandedVersions = $state({});
  let expandedSections = $state({});

  $effect(() => {
    if (open && entries.length > 0) {
      const latest = entries[0];
      if (expandedVersions[latest.version] === undefined) {
        expandedVersions[latest.version] = true;
      }
      for (const sec of latest.sections || []) {
        const key = `${latest.version}:${sec.title}`;
        if (expandedSections[key] === undefined) {
          expandedSections[key] = true;
        }
      }
    }
  });

  function toggleVersion(version) {
    expandedVersions[version] = !expandedVersions[version];
  }

  function toggleSection(version, title) {
    const key = `${version}:${title}`;
    expandedSections[key] = !expandedSections[key];
  }

  function countByType(sections) {
    const counts = { new: 0, improved: 0, fixed: 0 };
    for (const sec of sections || []) {
      for (const item of sec.items || []) {
        if (counts[item.type] !== undefined) counts[item.type]++;
      }
    }
    const parts = [];
    if (counts.new > 0) parts.push(`New ${counts.new}`);
    if (counts.improved > 0) parts.push(`Improved ${counts.improved}`);
    if (counts.fixed > 0) parts.push(`Fixed ${counts.fixed}`);
    return parts.join(" · ");
  }

  function sectionSummary(items) {
    const counts = { new: 0, improved: 0, fixed: 0 };
    for (const item of items || []) {
      if (counts[item.type] !== undefined) counts[item.type]++;
    }
    const parts = [];
    if (counts.new > 0) parts.push(`New ${counts.new}`);
    if (counts.improved > 0) parts.push(`Improved ${counts.improved}`);
    if (counts.fixed > 0) parts.push(`Fixed ${counts.fixed}`);
    return parts.join(" · ");
  }

  function groupItems(items) {
    const order = [
      { type: "new", label: "New" },
      { type: "improved", label: "Improved" },
      { type: "fixed", label: "Fixed" },
    ];
    return order
      .map((g) => ({
        ...g,
        items: (items || []).filter((i) => i.type === g.type),
      }))
      .filter((g) => g.items.length > 0);
  }
</script>

{#if open && entries.length > 0}
  {@const latest = entries[0]}
  <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
  <div
    class="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-6 backdrop-blur-xs"
    onclick={onclose}
  >
    <div
      class="flex max-h-[86vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-border bg-card text-card-foreground shadow-2xl"
      onclick={(e) => e.stopPropagation()}
    >
      <!-- Header -->
      <div class="flex shrink-0 items-center justify-between border-b border-border px-5 py-3">
        <div class="flex items-center gap-2 text-xs font-medium text-muted-foreground">
          <Zap class="h-3.5 w-3.5 text-primary" />
          <span>What's new</span>
        </div>
        <button
          type="button"
          aria-label="Close what's new"
          onclick={onclose}
          class="rounded-md p-1 text-muted-foreground hover:bg-accent hover:text-foreground cursor-pointer"
        >
          <X class="h-4 w-4" />
        </button>
      </div>

      <!-- Body -->
      <div class="thin-scroll flex-1 overflow-y-auto px-7 py-6">
        <!-- Hero -->
        <div class="mb-6 flex items-center gap-3.5">
          <div
            class="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-primary/15 text-primary ring-1 ring-primary/25"
          >
            <Images class="h-6 w-6" />
          </div>
          <div>
            <h2 class="text-xl font-semibold tracking-tight text-foreground">
              Lynx is now {latest.version}
            </h2>
            <p class="text-xs text-muted-foreground">
              {#if latest.previousVersion}
                What changed since {latest.previousVersion}
              {:else}
                Highlights from this release ({latest.date})
              {/if}
            </p>
          </div>
        </div>

        <!-- Version Entries -->
        <div class="flex flex-col gap-5">
          {#each entries as entry (entry.version)}
            {@const verOpen = expandedVersions[entry.version] ?? false}
            <div>
              <button
                type="button"
                onclick={() => toggleVersion(entry.version)}
                class="mb-2.5 flex w-full items-center gap-2 text-left text-xs hover:text-foreground cursor-pointer"
              >
                {#if verOpen}
                  <ChevronDown class="h-3.5 w-3.5 text-muted-foreground" />
                {:else}
                  <ChevronRight class="h-3.5 w-3.5 text-muted-foreground" />
                {/if}
                <span class="font-semibold text-foreground">{entry.version}</span>
                <span class="text-muted-foreground">{entry.date}</span>
                <span class="text-muted-foreground">{countByType(entry.sections)}</span>
              </button>

              {#if verOpen}
                {#if entry.highlights?.length}
                  <div class="mb-3 rounded-xl border border-border bg-muted/45 px-4 py-3.5">
                    <div class="mb-1.5 text-xs font-semibold text-foreground">
                      What works differently now
                    </div>
                    <ul class="list-disc space-y-1 pl-4 text-[12.5px] leading-relaxed text-muted-foreground">
                      {#each entry.highlights as h}
                        <li>{h}</li>
                      {/each}
                    </ul>
                  </div>
                {/if}

                <div class="flex flex-col gap-2.5">
                  {#each entry.sections || [] as sec (sec.title)}
                    {@const secKey = `${entry.version}:${sec.title}`}
                    {@const secOpen = expandedSections[secKey] ?? false}
                    <div class="overflow-hidden rounded-xl border border-border bg-background/60">
                      <button
                        type="button"
                        onclick={() => toggleSection(entry.version, sec.title)}
                        class="flex w-full items-center justify-between px-4 py-3 text-left transition-colors hover:bg-accent/40 cursor-pointer"
                      >
                        <div class="flex items-center gap-2">
                          {#if secOpen}
                            <ChevronDown class="h-3.5 w-3.5 text-muted-foreground" />
                          {:else}
                            <ChevronRight class="h-3.5 w-3.5 text-muted-foreground" />
                          {/if}
                          <span class="text-[12.5px] font-semibold text-foreground">
                            {sec.title}
                          </span>
                        </div>
                        <span class="text-[11.5px] text-muted-foreground">
                          {sectionSummary(sec.items)}
                        </span>
                      </button>

                      {#if secOpen}
                        <div class="space-y-3 border-t border-border px-4 pb-3.5 pt-3">
                          {#each groupItems(sec.items) as grp}
                            <div>
                              <div class="mb-1 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
                                {grp.label}
                              </div>
                              <ul class="list-disc space-y-1.5 pl-4 text-[12.5px] leading-relaxed text-foreground/90">
                                {#each grp.items as item}
                                  <li>{item.text}</li>
                                {/each}
                              </ul>
                            </div>
                          {/each}
                        </div>
                      {/if}
                    </div>
                  {/each}
                </div>
              {/if}
            </div>
          {/each}
        </div>
      </div>

      <!-- Footer -->
      <div class="flex shrink-0 items-center justify-end border-t border-border bg-card px-5 py-3">
        <button
          type="button"
          onclick={onclose}
          class="rounded-lg bg-primary px-4 py-1.5 text-xs font-semibold text-primary-foreground transition-colors hover:bg-primary/90 cursor-pointer"
        >
          Got it
        </button>
      </div>
    </div>
  </div>
{/if}
