// Markup of the viewer page, moved verbatim from the old Vite viewer.html; the engine module binds to these ids.
export const bodyClass = "clean";
export const markup = `
    <div id="viewport"></div>
    <div id="labels"></div>
    <div id="crosshair" hidden></div>


    <!-- ── clean first-look HUD (deep options live behind the menu button) ─ -->
    <div id="hud">
      <div class="hud-tl">
        <a class="hud-pill" id="hud-back" href="/"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 12H5M11 6l-6 6 6 6"/></svg>Back</a>
        <button class="hud-pill" id="hud-places" hidden>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="6"/><path d="m16 16 4 4"/></svg>
          Find objects
        </button>
        <button class="hud-pill" id="hud-map" aria-pressed="false" hidden>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="m3 6 6-3 6 3 6-3v15l-6 3-6-3-6 3zM9 3v15m6-12v15"/></svg>
          Map
        </button>
      </div>
      <div class="joy left" id="joy-move"><div class="ring"><div class="knob"></div></div></div>
      <div class="joy right" id="joy-cam"><div class="ring"><div class="knob"></div></div></div>
      <button class="hud-menu" id="hud-menu" title="Menu — modes, objects, places, layout, lighting" aria-label="Open menu">
        <svg viewBox="0 0 24 24"><path d="M5 18L12 6l7 12z" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round"/></svg>
      </button>
      <span class="joy-label left" id="lbl-move">MOVE</span>
      <span class="joy-label right" id="lbl-cam">CAMERA</span>
      <div class="keybar" id="keybar"></div>
    </div>

    <!-- ── top bar ─────────────────────────────────────────────────────── -->
    <header id="topbar">
      <a class="tb-brand" href="/" title="All spaces">
        <span class="tb-logo"><svg viewBox="0 0 24 24"><path d="M5 18L12 6l7 12z" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round"/></svg></span>
        <span class="tb-word">Parallax</span>
      </a>
      <span class="tb-sep"></span>
      <button class="tb-icon" id="btn-drawer" title="Objects and places" aria-label="Toggle side panel">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/></svg>
      </button>
      <div class="tb-title">
        <b id="venue-name">Loading…</b>
        <small id="venue-meta"></small>
      </div>
      <div class="tb-center">
        <div class="segctl" id="mode-seg" role="radiogroup" aria-label="Camera">

          <button data-mode="orbit" role="radio" title="Orbit around the space (V)">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><ellipse cx="12" cy="12" rx="9" ry="4"/><circle cx="12" cy="12" r="2.2" fill="currentColor"/></svg>Orbit
          </button>
          <button data-mode="walk" role="radio" title="Walk through at eye height (V)">
            <svg viewBox="0 0 24 24" fill="currentColor"><circle cx="13" cy="4" r="2"/><path d="M14.8 22l-1.6-6.1-2.2 2.1V22H9v-5l2.8-2.8-.8-3.6L9.4 12H6v-2h2.6l2.2-2.4c.4-.4.9-.6 1.5-.6.7 0 1.3.4 1.7 1l1.2 2c.7 1.2 2 2 3.5 2h.3v2h-.3c-1.6 0-3-.6-4.1-1.6l.6 2.9 2 1.9L17 22z"/></svg>Walk
          </button>
        </div>
        <div class="segctl" id="look-seg" role="radiogroup" aria-label="Look" hidden>
          <button data-look="model" role="radio" title="The clean 3D model: every object a separate mesh">Model</button>
          <button data-look="photo" role="radio" title="The photoreal capture of the same room">Photo</button>
        </div>
      </div>
      <div class="tb-right">
        <span class="tb-dirty" id="dirty" hidden>Unsaved changes</span>
        <button class="tb-btn" id="btn-edit3d" title="Edit objects in 3D (E)">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v18M3 12h18"/><path d="M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3"/></svg>
          <span>Edit</span>
        </button>
        <a class="tb-btn" id="lnk-layout" hidden title="Open the 2D layout editor">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3h18v18H3z"/><path d="M3 10h8v11M11 14h10"/></svg>
          <span>Layout</span>
        </a>
        <span class="tb-sep"></span>
        <button class="tb-icon" id="btn-shot" title="Screenshot (P)" aria-label="Screenshot">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/></svg>
        </button>
        <button class="tb-icon" id="btn-settings" title="View settings" aria-label="View settings">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/></svg>
        </button>
        <button class="tb-icon" id="btn-full" title="Full screen" aria-label="Full screen">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>
        </button>
        <button class="tb-icon" id="btn-help" title="Shortcuts (?)" aria-label="Shortcuts">?</button>
      </div>
    </header>

    <!-- settings popover -->
    <div class="pop" id="settings" hidden>
      <h4>Lighting</h4>
      <div class="segctl small" id="preset-seg">
        <button data-preset="interior">Interior</button>
        <button data-preset="studio">Studio</button>
        <button data-preset="daylight">Daylight</button>
        <button data-preset="soft">Soft</button>
      </div>
      <label class="pop-row"><span>Exposure</span><input type="range" id="set-exposure" min="0.5" max="1.8" step="0.02" /><output id="exposure-out"></output></label>
      <h4>Quality</h4>
      <label class="pop-row" id="render-detail" hidden><span>Render detail</span>
        <select id="set-render-detail"><option value="balanced">Balanced</option><option value="high">High</option></select>
      </label>
      <label class="pop-row check"><input type="checkbox" id="set-ao" /><span>Ambient occlusion</span></label>
      <label class="pop-row check"><input type="checkbox" id="set-shadows" /><span>Shadows</span></label>
      <h4>Show</h4>
      <label class="pop-row check"><input type="checkbox" id="set-labels" /><span>Place labels</span></label>
      <label class="pop-row check"><input type="checkbox" id="set-stats" /><span>Frame rate</span></label>
      <p class="pop-note" id="settings-note" hidden></p>
      <a class="btn sm" id="menu-preview" target="_blank" rel="noopener" hidden>Open photo walkthrough</a>
    </div>

    <!-- shortcuts popover -->
    <div class="pop wide" id="help" hidden>
      <h4>Orbit</h4>
      <table class="keys">
        <tr><td>Drag · right-drag · scroll</td><td>Turn · pan · zoom</td></tr>
        <tr><td>Double-click</td><td>Orbit around that spot</td></tr>
        <tr><td><kbd>V</kbd></td><td>Switch Orbit / Walk</td></tr>
      </table>
      <h4>Walk</h4>
      <table class="keys">
        <tr><td><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> · drag</td><td>Walk · look around</td></tr>
        <tr><td><kbd>Shift</kbd> · <kbd>F</kbd></td><td>Faster · fly through walls (<kbd>Space</kbd>/<kbd>C</kbd> up/down)</td></tr>
        <tr><td><kbd>L</kbd></td><td>Mouse-look (<kbd>Esc</kbd> exits)</td></tr>
        <tr><td><kbd>G</kbd></td><td>Walk me along the route</td></tr>
      </table>
      <h4>Edit (<kbd>E</kbd>)</h4>
      <table class="keys">
        <tr><td>Click</td><td>Select an object</td></tr>
        <tr><td><kbd>W</kbd> <kbd>E</kbd> <kbd>R</kbd></td><td>Move · turn · scale (<kbd>Shift</kbd> per axis)</td></tr>
        <tr><td><kbd>Del</kbd> · <kbd>Ctrl</kbd>+<kbd>D</kbd></td><td>Hide · duplicate</td></tr>
        <tr><td><kbd>Ctrl</kbd>+<kbd>Z</kbd> / <kbd>Shift</kbd>+<kbd>Z</kbd></td><td>Undo / redo</td></tr>
        <tr><td><kbd>Ctrl</kbd>+<kbd>S</kbd> · <kbd>Esc</kbd></td><td>Save · deselect / leave</td></tr>
      </table>
      <h4>Anywhere</h4>
      <table class="keys">
        <tr><td><kbd>/</kbd> · <kbd>M</kbd> · <kbd>P</kbd></td><td>Search places · floor plan · screenshot</td></tr>
      </table>
    </div>

    <!-- ── left drawer (bottom sheet on phones) ──────────────────────────── -->
    <aside id="drawer">
      <div class="sheet-handle" id="sheet-handle" aria-hidden="true"></div>
      <nav class="tabs" role="tablist">
        <button role="tab" data-tab="objects" id="tab-objects">Objects <span class="count" id="obj-count"></span></button>
        <button role="tab" data-tab="places" id="tab-places">Places <span class="count" id="place-count"></span></button>
      </nav>

      <!-- objects -->
      <section class="tabpane" id="pane-objects">
        <div class="searchbox">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
          <input id="obj-search" type="search" placeholder="Filter objects" autocomplete="off" aria-label="Filter objects" />
        </div>
        <div class="obj-summary" id="obj-summary"></div>
        <ul class="objs" id="obj-list"></ul>
      </section>

      <!-- places (search, directions, place editor) -->
      <section class="tabpane" id="pane-places" hidden>
        <div class="places-head">
          <div class="searchbox">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
            <input id="search" type="search" placeholder="Search places" autocomplete="off" aria-label="Search places" />
            <kbd>/</kbd>
          </div>
          <button class="btn ghost icon sm" id="btn-edit" title="Add or edit places" aria-label="Edit places">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 1 1 3 3L7 19l-4 1 1-4z"/></svg>
          </button>
        </div>

        <section class="view" id="view-list">
          <div class="chips" id="chips"></div>
          <ul class="places" id="places" role="listbox"></ul>
        </section>

        <section class="view" id="view-place" hidden>
          <button class="back" data-back>← All places</button>
          <div class="place-hero">
            <span class="cat" id="place-cat"></span>
            <h2 id="place-name"></h2>
            <p id="place-desc"></p>
            <figure id="place-reference" class="place-reference" hidden>
              <img id="place-photo" alt="" decoding="async" />
              <figcaption>Original capture</figcaption>
            </figure>
            <p class="place-dist" id="place-dist"></p>
          </div>
          <div class="place-actions">
            <button class="btn route" id="place-nav">
              <svg viewBox="0 0 24 24" fill="currentColor"><path d="M21.7 11.3l-9-9a1 1 0 0 0-1.4 0l-9 9a1 1 0 0 0 0 1.4l9 9a1 1 0 0 0 1.4 0l9-9a1 1 0 0 0 0-1.4zM14 14.5V12h-4v3H8v-4a1 1 0 0 1 1-1h5V7.5l3.5 3.5z"/></svg>
              Directions
            </button>
            <button class="btn" id="place-jump">Jump there</button>
            <button class="btn icon" id="place-share" title="Copy link" aria-label="Copy link">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7"/><path d="M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7"/></svg>
            </button>
          </div>
          <div class="place-edit edit-only">
            <button class="btn sm" id="place-edit">Edit</button>
            <button class="btn sm danger" id="place-delete">Delete</button>
          </div>
        </section>

        <section class="view" id="view-route" hidden>
          <div class="route-head">
            <small>Walking to</small>
            <h2 id="route-to"></h2>
            <p id="route-summary"></p>
          </div>
          <div class="route-actions">
            <button class="btn route" id="route-auto">
              <svg viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
              Walk me there
            </button>
            <button class="btn" id="route-end">End</button>
          </div>
          <ol class="route-steps" id="route-steps"></ol>
        </section>

        <section class="view" id="view-editor" hidden>
          <form id="editor" class="editor">
            <h2 id="editor-title">New place</h2>
            <p class="hint" id="editor-hint"></p>
            <label class="field"><span>Name</span><input name="name" required placeholder="Meeting Room 4" /></label>
            <label class="field"><span>Type</span>
              <select name="category">
                <option value="room">Room / zone</option>
                <option value="item">Item / furniture</option>
                <option value="facility">Facility (restroom, exit, lift…)</option>
                <option value="desk">Desk / counter</option>
              </select>
            </label>
            <label class="field"><span>Search keywords</span><input name="tags" placeholder="conference, boardroom" /></label>
            <label class="field"><span>Description</span><input name="description" placeholder="Seats 8 · has a TV" /></label>
            <div class="field"><span>Area on the floor</span>
              <div class="seg">
                <label><input type="radio" name="zoneType" value="circle" checked /><b>Circle</b><small>around the point</small></label>
                <label><input type="radio" name="zoneType" value="polygon" /><b>Outline</b><small>click the corners</small></label>
              </div>
            </div>
            <label class="field radius"><span>Radius <output id="radius-out">1.0 m</output></span><input name="radius" type="range" min="0.3" max="8" step="0.1" value="1.0" /></label>
            <div class="editor-actions">
              <button type="button" class="btn" id="editor-cancel">Cancel</button>
              <button type="submit" class="btn primary">Save place</button>
            </div>
          </form>
        </section>

        <footer class="panel-foot" id="edit-foot" hidden>
          <span><b>Editing places</b> · click the floor</span>
          <span class="grow"></span>
          <button class="btn sm" id="pois-export" title="Download pois.json">Export</button>
          <label class="btn sm" title="Load pois.json">Import<input type="file" id="pois-import" accept="application/json" hidden /></label>
          <button class="btn sm primary" id="btn-done">Done</button>
        </footer>
      </section>
    </aside>

    <!-- ── inspector (edit mode) ──────────────────────────────────────────── -->
    <aside id="inspector" hidden>
      <header class="ins-head">
        <div><small>Selected</small><b id="ins-name">Nothing selected</b></div>
        <button class="btn ghost icon sm" id="ins-close" title="Leave edit mode (Esc)" aria-label="Leave edit mode">✕</button>
      </header>
      <div class="segctl small" id="tool-seg">
        <button data-tool="translate" title="Move (W)">Move</button>
        <button data-tool="rotate" title="Turn (E)">Turn</button>
        <button data-tool="scale" title="Scale (R)">Scale</button>
      </div>
      <div class="ins-grid" id="ins-fields">
        <label><span>X</span><input type="number" step="0.01" data-f="x" /></label>
        <label><span>Y</span><input type="number" step="0.01" data-f="y" /></label>
        <label><span>Z</span><input type="number" step="0.01" data-f="z" /></label>
        <label><span>Yaw °</span><input type="number" step="1" data-f="yawDeg" /></label>
        <label><span>Scale</span><input type="number" step="0.01" min="0.05" data-f="scale" /></label>
        <label><span>Size</span><output id="ins-size">—</output></label>
      </div>
      <div class="ins-actions">
        <button class="btn sm" id="ins-dup" title="Duplicate (Ctrl+D)">Duplicate</button>
        <button class="btn sm" id="ins-reset" title="Back to the generated pose">Reset</button>
        <button class="btn sm danger" id="ins-hide" title="Hide (Del)">Hide</button>
      </div>
      <div class="ins-opts">
        <label class="check"><input type="checkbox" id="ins-snap" /><span>Snap (5 cm · 15° · 5%)</span></label>
        <label class="check"><input type="checkbox" id="ins-room" /><span>Allow selecting walls &amp; floor</span></label>
      </div>
      <footer class="ins-foot">
        <button class="btn sm ghost" id="ins-undo" title="Undo (Ctrl+Z)">↶</button>
        <button class="btn sm ghost" id="ins-redo" title="Redo (Shift+Ctrl+Z)">↷</button>
        <span class="grow"></span>
        <button class="btn sm primary" id="ins-save" title="Save (Ctrl+S)">Save</button>
      </footer>
    </aside>

    <!-- turn-by-turn banner -->
    <div id="banner" hidden>
      <svg id="banner-arrow" viewBox="0 0 48 48" width="40" height="40"><path d="M24 6l14 30-14-7-14 7z" fill="currentColor"/></svg>
      <div>
        <div id="banner-text">Go straight</div>
        <div id="banner-sub"></div>
      </div>
    </div>

    <!-- floor plan -->
    <div id="map-card">
      <canvas id="minimap" width="200" height="200"></canvas>
      <button class="btn icon sm" id="map-toggle" title="Floor plan (M)" aria-label="Expand floor plan">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>
      </button>
    </div>

    <div id="hint"></div>
    <div id="joystick" hidden><div class="knob"></div></div>
    <div class="toast" id="toast" role="status" aria-live="polite"></div>
    <div id="stats" hidden></div>

    <div id="loading">
      <div class="loading-inner">
        <div class="ld-brand"><span class="tb-logo"><svg viewBox="0 0 24 24"><path d="M5 18L12 6l7 12z" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round"/></svg></span>Parallax</div>
        <div class="bar"><i id="load-bar" style="width:0"></i></div>
        <span id="load-text" role="status">Loading space</span>
        <small id="load-time" hidden></small>
        <div class="load-actions" id="load-actions" hidden>
          <a class="btn sm" id="load-preview" target="_blank" rel="noopener" hidden>Open photo walkthrough</a>
          <button class="btn sm" id="load-retry" hidden>Retry</button>
        </div>
      </div>
    </div>
`;
