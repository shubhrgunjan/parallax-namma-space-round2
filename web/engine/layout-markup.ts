// Markup of the layout page, moved verbatim from the old Vite layout.html; the engine module binds to these ids.
export const bodyClass = "le";
export const markup = `
    <header class="le-top">
      <a class="brand" href="/" title="Back to all spaces">
        <span class="logo"><svg viewBox="0 0 24 24"><path d="M5 18l7-11 7 11z" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round"/></svg></span>
        Parallax
      </a>
      <span class="le-sep"></span>
      <div class="le-title">
        <b id="space-name">Layout</b>
        <small id="space-sub" class="muted">Loading plan…</small>
      </div>
      <span id="save-state" class="badge muted" aria-live="polite">Saved</span>
      <span style="flex:1"></span>
      <button class="btn sm ghost icon" id="btn-undo" title="Undo (Ctrl+Z)" aria-label="Undo" disabled>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 14L4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/></svg>
      </button>
      <button class="btn sm ghost icon" id="btn-redo" title="Redo (Ctrl+Shift+Z)" aria-label="Redo" disabled>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14l5-5-5-5"/><path d="M20 9H9.5a5.5 5.5 0 0 0 0 11H13"/></svg>
      </button>
      <button class="btn sm ghost icon" id="btn-help" title="Keyboard shortcuts (?)" aria-label="Keyboard shortcuts">?</button>
      <button class="btn sm" id="btn-save" title="Save (Ctrl+S)" disabled>Save</button>
      <button class="btn sm primary" id="btn-primary" disabled>Rebuild 3D from this layout</button>
    </header>

    <div class="le-body">
      <aside class="le-left" aria-label="Objects">
        <div class="le-panel-head">
          <b>Objects</b><span class="badge muted" id="obj-count">0</span>
        </div>
        <input class="input le-search" id="search" type="search" placeholder="Search objects…" aria-label="Search objects" />
        <div class="le-outliner" id="outliner" role="tree"></div>
        <div class="le-panel-head le-checks-head">
          <b>Checks</b><span class="badge muted" id="check-count">0</span>
        </div>
        <div class="le-checks" id="checks"></div>
      </aside>

      <main class="le-canvas-wrap" id="canvas-wrap">
        <svg id="canvas" class="le-canvas" tabindex="0" aria-label="Floor plan editor" role="application"></svg>

        <div class="le-tools" role="toolbar" aria-label="Tools">
          <button class="le-tool" data-tool="select" title="Select & move (V)" aria-pressed="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M5 3l14 8-6 2-3 6z"/></svg><kbd>V</kbd>
          </button>
          <button class="le-tool" data-tool="add" title="Add object (A)">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="4" y="4" width="16" height="16" rx="2"/><path d="M12 8v8M8 12h8"/></svg><kbd>A</kbd>
          </button>
          <button class="le-tool" data-tool="wall" title="Draw wall (W)">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"><path d="M4 18L20 6"/></svg><kbd>W</kbd>
          </button>
          <button class="le-tool" data-tool="floor" title="Edit floor outline (F)">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M4 7l8-3 8 5-3 11-11-2z"/><circle cx="4" cy="7" r="1.6" fill="currentColor"/><circle cx="20" cy="9" r="1.6" fill="currentColor"/></svg><kbd>F</kbd>
          </button>
          <div class="le-add-opts" id="add-opts" hidden>
            <label for="add-label">Label</label>
            <input class="input" id="add-label" list="labels" value="chair" />
            <small>Click the plan to place it.</small>
          </div>
        </div>

        <div class="le-view" aria-label="View options">
          <label class="le-toggle"><input type="checkbox" id="v-bg" checked /> Scan photo</label>
          <input type="range" id="v-bg-op" min="0" max="1" step="0.05" value="0.75" aria-label="Scan photo opacity" />
          <label class="le-toggle"><input type="checkbox" id="v-cams" /> Camera path</label>
          <label class="le-toggle"><input type="checkbox" id="v-labels" checked /> Labels</label>
          <button class="btn sm ghost" id="btn-fit" title="Fit to plan (0)">Fit</button>
        </div>

        <div class="le-status" id="status"></div>
        <div class="le-empty" id="empty" hidden></div>
      </main>

      <aside class="le-right" aria-label="Inspector">
        <div id="inspector"></div>
      </aside>
    </div>

    <datalist id="labels"></datalist>

    <!-- confirm rebuild -->
    <div class="modal-backdrop" id="confirm" hidden>
      <div class="modal" role="dialog" aria-modal="true" aria-labelledby="confirm-title">
        <header><h2 id="confirm-title">Rebuild 3D from this layout?</h2></header>
        <p class="muted" id="confirm-text">The 3D scene is rebuilt from the saved plan. Assets that were already generated are reused, so only new or changed objects take long. Objects you edited are placed exactly as drawn.</p>
        <footer>
          <button class="btn" id="confirm-no">Cancel</button>
          <button class="btn primary" id="confirm-yes">Save &amp; rebuild</button>
        </footer>
      </div>
    </div>

    <!-- shortcuts -->
    <div class="le-help" id="help" hidden role="dialog" aria-label="Keyboard shortcuts">
      <h3>Shortcuts</h3>
      <dl>
        <dt><kbd>V</kbd> <kbd>A</kbd> <kbd>W</kbd> <kbd>F</kbd></dt><dd>Select · Add object · Wall · Floor outline</dd>
        <dt>Drag</dt><dd>Move selection (1 cm snap, <kbd>Alt</kbd> free)</dd>
        <dt>Drag empty space</dt><dd>Pan (also <kbd>Space</kbd>+drag, middle mouse)</dd>
        <dt><kbd>Shift</kbd>+drag empty</dt><dd>Box select</dd>
        <dt><kbd>Shift</kbd>+click</dt><dd>Add to / remove from selection</dd>
        <dt>Wheel</dt><dd>Zoom around the cursor</dd>
        <dt>Rotate handle</dt><dd>Rotate (<kbd>Shift</kbd> snaps 15°)</dd>
        <dt><kbd>R</kbd></dt><dd>Rotate 90°</dd>
        <dt>Arrows</dt><dd>Nudge 1 cm (<kbd>Shift</kbd> 10 cm)</dd>
        <dt><kbd>Del</kbd></dt><dd>Delete selection / wall / floor vertex</dd>
        <dt><kbd>Ctrl</kbd>+<kbd>D</kbd></dt><dd>Duplicate</dd>
        <dt><kbd>Ctrl</kbd>+<kbd>Z</kbd> / <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>Z</kbd></dt><dd>Undo / redo</dd>
        <dt><kbd>Ctrl</kbd>+<kbd>S</kbd></dt><dd>Save</dd>
        <dt><kbd>0</kbd></dt><dd>Fit plan to window</dd>
        <dt><kbd>Esc</kbd></dt><dd>Clear selection / cancel</dd>
      </dl>
    </div>

    <div class="toast" id="toast" role="status" aria-live="polite"></div>
`;
