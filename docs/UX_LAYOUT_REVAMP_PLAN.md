# Digital Twin UX & Spatial Layout Revamp Plan

**Target File:** `src/cement_opt/visualization/templates/architecture_visualizer.html`  
**Non-Negotiable Constraint:** **Do NOT alter the internal geometry, physics, or animations of the physical Digital Twin (`#scada-svg`) or the underlying RFR / NSGA-II / SHAP / Heat-Balance math.** Everything in this plan restructures the **layout, hierarchy, progressive disclosure, and visual calm** around the Digital Twin.

---

## 1. UX Audit: Why the Current Page Feels Overwhelming

Auditing `architecture_visualizer.html` (9,320 lines, 422 KB) reveals five structural design flaws causing visual fatigue:

1. **Cramped `1380px` Vertical Tunnel on Widescreen Laptops**
   - `.viz-root` is locked to `max-width: 1380px; margin: 0 auto; flex-direction: column;` (lines 19–25).
   - On 1440p / 16" MacBook / ultrawide displays, this wastes **30–45% of horizontal screen width as dead black margins** while forcing **~3,200 px of vertical scrolling**.
2. **4-Row Bloated Top Header (~280–310 px Tall)**
   - Before the user even sees the rotary kiln, `#header-panel` stacks four dense rows containing **21 simultaneous buttons/selectors/cards**:
     - Row 1: Title + 2-line subtitle + **7 CTA/view buttons** (`Guided Tour`, `Academic Metrics`, `Heat Balance & EU ETS ROI`, `Historian Replay / CSV`, `Export Shift Audit`, `Plant P&ID`, `Flowchart`).
     - Row 2 (`#auto-mode-bar`): Autonomous/Manual switch, Supervisory/Advisory switch, Pause, Inject Disturbance, AI Control toggle, Cycle badge.
     - Row 3 (`.controls-strip`): Plant profile `<select>`, Historian Telemetry toggle, Compare vs. Baseline, 3 Regime buttons + Pareto badge.
     - Row 4 (`#scoreboard`): 4 large KPI boxes.
   - Everything uses loud saturated pills, emoji prefixes, and heavy borders at the exact same visual priority, so the eye has **zero anchor point**.
3. **Redundant Chrome Competing With the Digital Twin**
   - `#zone-a-panel` wraps `#scada-svg` inside yet another titled header, a 2-line helper paragraph, and a **10-button `.unit-selector-strip`** (`1. 4-Stage Preheater` … `9. Exhaust Stack`)—even though every single unit and sensor is already directly clickable on the P&ID canvas.
   - `#scada-svg` is capped at `max-height: 495px`, shrinking the star of the application.
4. **Zero Progressive Disclosure (Everything Open at Once Below the Fold)**
   - Below the kiln, the page dumps **every subsystem simultaneously**: full-width DCS Oscilloscope (`#dcs-oscilloscope-panel`), Impact Strip, Control Room Co-Pilot + Disturbance Lab + 9 Sliders + NSGA-II Pareto Plot + Generation Slider (`#whatif-panel` / `#nsga2-panel`), Unit Deep-Dive Table (`#inspector-panel`), Physics Feature Forge (`#forge-panel`), and Dual RF Twin + Decision Trees + a **second** mini-oscilloscope (`#rf-twin-panel`).
   - Worse: because these live *below* the kiln, **you cannot watch the physical kiln react** (flame length, ID fan RPM, CO₂ plume, Free Lime f-CaO, actuator pulses) while tuning sliders, clicking Pareto points, or inspecting SHAP attributions—they are scrolled off-screen.
5. **Visual Noise & Duplicate Controls**
   - Two oscilloscopes compete on screen, emojis clutter nearly every button label, nested card-inside-card borders create heavy gridlines, and secondary engineering tools (OOD Fault Sim, Plant Profile, Supervisory Mode, Academic Metrics, Export Audit) sit permanently in the primary viewport instead of appearing on demand.

---

## 2. Target UX Architecture: Full-Viewport Spatial Cockpit (`100vw × 100dvh`)

Inspired by modern industrial control-room & mission-critical software (Honeywell Experion Orion, Linear, Palantir Foundry):

- **Zero vertical page scroll on desktop (`≥1024px`).** Zero dead black sidebars. Edge-to-edge `100vw × 100dvh` application shell.
- **Digital Twin First (68–72% of screen area; expandable to 100% Cinema Mode).** The physical Ashaka Kiln P&ID (`#scada-svg`) sits front-and-center at full crisp scale, unobstructed and always visible while you interact with any control or AI view.
- **One Focused Tool at a Time.** All secondary workbenches move into a single, sleek **Right Contextual Inspector Rail (`400px` wide, collapsible to `0px`)** with **4 mutually-exclusive tabs**—plus a **single-line Bottom Status & Trend Dock** that expands smoothly upward only when the user wants the live 60s → T+3m oscilloscope.
- **Calm, High-Craft Visual Restraint.** Deep matte slate canvas (`#090d16` / `#0d1320`), hair-thin `1px` subtle dividers (`rgba(148,163,184,0.14)`), tabular numerals, restrained semantic accents (Emerald = optimal/safe, Amber = warning/drift, Rose = fault/constraint breach, Cyan = telemetry), and clean text/iconography instead of noisy emoji clutter.

### Desktop Spatial Wireframe (`1440×900` to `2560×1440`)

```text
+---------------------------------------------------------------------------------------------------+
| [● Ashaka Kiln Twin]   [Autonomous | Manual] [⏸] [⚡ Upset]    [Low Energy | Balanced | Low CO2]  |  48px Top Command Bar
|                                                                [Guided Tour] [Tools & Reports ▾]  |
+-----------------------------------------------------------------------+---------------------------+
| Energy 1030.4 kWh/t (-11%) | CO2 920.4 kg/h (-5%) | CPR 92.05 tph ✅ | O2 Dev 0.14% (Eff 235)     |  46px Slim KPI Strip
+-----------------------------------------------------------------------+---------------------------+
|                                                                       | [Controls][Pareto][AI][Unit] [»]
|                                                                       +---------------------------+
|                                                                       |                           |
|                   LIVE ROTARY KILN DIGITAL TWIN P&ID                  |   SINGLE ACTIVE PANEL     |
|                      (#scada-svg — UNTOUCHED)                         |   (Scrolls internally     |
|                                                                       |    only if needed;        |
|        • Crisp, edge-to-edge breathing room                           |    kiln NEVER leaves      |
|        • Click any unit or sensor tag → opens "Unit" tab              |    your sight!)           |
|        • Zero redundant unit-chip bars or subtitles above it          |                           |
|        • Floating subtle mode badge in top-right corner               |                           |
|                                                                       |                           |
+-----------------------------------------------------------------------+                           |
| [PHASE 1/4 · STEADY] Autonomous loop cruising...   [▲ Trend Chart]    |                           |  36px Bottom Dock
|  (Expands cleanly upward to 160px DCS Oscilloscope when toggled)      |                           |  (160px expanded)
+-----------------------------------------------------------------------+---------------------------+
```

*When the user clicks `[»]` to collapse the right rail, the Digital Twin expands cleanly across **100% of the viewport width** for pure presentation / control-room monitoring.*

---

## 3. Information Architecture: Where Everything Lives (Zero Feature Loss)

Every existing feature, modal, and DOM ID verified by `tests/test_visualizations.py` is preserved—just moved out of the user's face until asked for:

| Existing Feature / Element | Current Problem | New Home (On-Demand & Uncluttered) |
|---|---|---|
| **Digital Twin P&ID (`#scada-svg`)** | Capped at `495px`, crowded by titles & 10 unit chips | **Hero Centerpiece** filling the entire left stage (`flex: 1`, `min-height: 0`, responsive `height: 100%`) |
| **Title + Primary Mode (`#mode-autonomous-btn`, `#mode-manual-btn`, `#auto-pause-btn`, `#auto-inject-btn`)** | Buried in Row 2 of a 4-row header | **Left Zone of `48px` Top Command Bar** as one compact segmented pill cluster |
| **Regime Switcher (`Low Energy`, `Balanced`, `Low CO2`, `Baseline`)** | Split across Row 3 left & right | **Center Zone of `48px` Top Command Bar** as a single unified segmented switcher |
| **Secondary Modals & Actions (`Heat Balance & EU ETS ROI`, `Historian Replay / CSV`, `Academic Metrics`, `Export Shift Audit`, `Flowchart View`, `Plant Profile`, `Supervisory Mode`, `Historian Telemetry Stream`, `AI Control Compare`)** | 12+ buttons jammed across Rows 1–3 | **Right Zone of `48px` Top Command Bar**: clean `Guided Tour` button + **`Tools & Analytics ▾`** structured popover menu (grouped into *Analytics & Data*, *APC & Simulation Settings*, *Views & Export*) |
| **4 KPI Cards (`#scoreboard`)** | Bulky 4-card grid eating vertical height inside header | **Slim `46px` borderless Telemetry Ribbon** directly above the P&ID canvas with tight horizontal dividers |
| **10-Button `.unit-selector-strip`** | Redundant with clickable SVG units; adds visual clutter | **Hidden on main canvas** (replaced by a subtle compact unit dropdown inside the `Unit` inspector tab; clicking directly on the SVG remains primary) |
| **DCS Oscilloscope + Status Ticker (`#dcs-oscilloscope-panel`)** | Always open (`~220px` tall) pushing everything off-screen | **Collapsible Bottom Trend Dock** under the P&ID: `36px` live single-line status ticker by default; 1-click `[▲ Live Trend]` expands the SVG oscilloscope smoothly in-place |
| **Control Room Co-Pilot, Sliders, Disturbances, OOD Fault (`#whatif-panel`)** | Massive always-visible column below the fold | **Right Rail Tab 1: `Controls`** (sliders, compact disturbance buttons, OOD fault test, Co-Pilot reasoning, `Auto-Balance` CTA) — sits directly beside the live kiln |
| **NSGA-II Pareto Front & Evolution (`#nsga2-panel`)** | Stacked underneath sliders far below the fold | **Right Rail Tab 2: `Pareto`** (interactive scatter plot, Gen 1→100 player, Trade-Off Zones, `g(x) ≤ 0` badge) — click any Pareto dot and watch the kiln morph immediately on the left |
| **Feature Forge + Dual RF Twin + Trees / Importance / SHAP (`#zone-b-panel`, `#forge-panel`, `#rf-twin-panel`)** | Stacked beneath Unit Inspector, plus a duplicate mini-oscilloscope | **Right Rail Tab 3: `AI Engine`** (compact 2×2 Physics Forge strip on top + Dual RF Twin with `[Trees | Importance | SHAP]` tabs below; mini-oscilloscope stays cleanly tucked inside the `Trees` pane only) |
| **Selected Unit Deep-Dive (`#inspector-panel`)** | Permanently occupies half the screen below the fold | **Right Rail Tab 4: `Unit`** (auto-activates when you click any equipment unit or sensor tag on the P&ID, showing equations, baseline vs. optimal table, upstream/downstream streams, and Validation Table button) |
| **ISA-18.2 Interlock Banner (`#isa-interlock-banner`) & Advisory Toast (`#advisory-toast`)** | Pushes layout downward when triggered | **Floating overlay pill** pinned cleanly at the top edge of the P&ID stage—zero layout shift |
| **All Modals (`Academic`, `Heat Balance/ROI`, `Historian Replay/CSV`, `Shift Audit Print`) & `Guided Tour HUD`** | Already overlays | **Preserved cleanly** with upgraded backdrop blur, consistent slate styling, and automatic rail-tab switching during the Guided Tour |

---

## 4. Phased Implementation Plan (6 Small, Fast, Git-Safe Phases)

Each phase is scoped to small, targeted edits on `src/cement_opt/visualization/templates/architecture_visualizer.html` (plus regenerating `outputs/architecture_visualizer.html` at completion) so every step is clean, fast, and independently verifiable.

### Phase 1 — Full-Viewport App Shell & Clean Visual Tokens (CSS Layer)
- Replace `.viz-root { max-width: 1380px; margin: 0 auto; }` with a true full-bleed `100vw × 100dvh` (`overflow: hidden` on desktop `≥1024px`, graceful vertical stack on `<1024px`) workspace grid.
- Establish a unified matte industrial dark theme palette (`--bg-canvas: #080d17`, `--bg-surface: #0f172a`, `--bg-elevated: #141e33`, `--border-subtle: rgba(148,163,184,0.14)`), tighter border radii (`6px`), and refined typography/tabular-nums rules.
- Add CSS for the 4 core spatial regions:
  1. `.topbar` (`48px` fixed height)
  2. `.workspace-main` (`flex: 1; display: grid; grid-template-columns: minmax(0, 1fr) var(--rail-width, 410px); min-height: 0;`) with `.rail-collapsed` transitioning smoothly to `1fr 0px`
  3. `.stage-col` (left column: `46px` KPI strip + `flex: 1` Digital Twin canvas + collapsible bottom Trend Dock)
  4. `.inspector-rail` (right column: `40px` tab bar + internally scrollable single-pane content body)
- **Verification:** CSS syntax clean; existing page renders without broken rules.

### Phase 2 — Single-Row Top Command Bar & `Tools & Analytics ▾` Popover (Header HTML + JS)
- Collapse the 4-row `#header-panel` into:
  - **`.topbar` (`48px`):** Brand dot + concise title (`Ashaka Kiln Digital Twin`) | Primary loop controls (`Autonomous` / `Manual`, `Pause`, `Inject Upset`) | Compact Regime switcher (`Low Energy`, `Balanced`, `Low CO₂`, `Baseline`) | `Guided Tour` button + **`Tools ▾`** popover trigger + Rail collapse toggle (`[»]`).
  - **`.tools-popover`:** Clean, categorized dropdown panel anchored top-right containing the existing controls (preserving every original ID):
    - *Analytics & Reports:* `#heat-roi-btn`, `#historian-replay-btn`, `#academic-metrics-btn`, `#export-audit-btn`
    - *APC & Plant Settings:* `#plant-profile-select`, `#supervisory-mode-switch` (`#mode-auto-btn`, `#mode-advisory-btn`), `#live-stream-btn`, `#ai-control-toggle-btn`, `#auto-cycle-badge`
    - *View Mode:* `#view-twin-btn`, `#view-compact-btn`
- Move `#scoreboard` out of the header into the sleek **`46px` borderless `.kpi-ribbon`** directly above `#scada-svg`.
- Add lightweight JS toggle for the `Tools ▾` popover (click-outside & `Escape` to close).
- **Verification:** Top chrome drops from `~300px` → `48px` (`>80%` reduction in header height); every original button ID remains clickable and tested.

### Phase 3 — Unobstructed Digital Twin Stage & Collapsible Bottom Trend Dock
- Strip redundant titles, helper paragraphs, and the 10-button `.unit-selector-strip` out of `#zone-a-panel` (keep `.unit-selector-strip` hidden or tucked cleanly inside the `Unit` tab so no IDs/listeners break).
- Position `#mode-pill` and `#isa-interlock-banner` as sleek floating overlays inside the top corners of the P&ID stage—zero wasted vertical band.
- Allow `.scada-wrap` and `#scada-svg` (`preserveAspectRatio="xMidYMid meet"`) to fill `100%` of the available stage height and width cleanly—never cramped, never clipped, **zero modifications inside `<svg id="scada-svg">...</svg>`**.
- Restyle `#dcs-oscilloscope-panel` into a **Collapsible Bottom Trend Dock**:
  - Default collapsed state: sleek `36px` single-line bar displaying `#dcs-phase-pill`, `#dcs-ticker-msg`, `#dcs-early-warning-badge` (when active), `#dcs-avoided-badge`, and a `[▲ Live Trend]` toggle button.
  - Expanded state: reveals `#dcs-oscilloscope-svg` (`130px` height) + metric toggles (`Dual`, `Energy`, `CO₂`) smoothly without triggering page scroll.
- **Verification:** Digital Twin occupies `~70%` of the laptop viewport immediately on load with zero scrolling.

### Phase 4 — Unified Right-Hand Contextual Inspector Rail (4 Single-Focus Tabs)
- Replace `.workbench-split` (stacked columns below the fold) with `.inspector-rail` docked cleanly on the right edge of the cockpit:
  - **Rail Tab Header (`40px`):** `Controls` | `Pareto` | `AI Engine` | `Unit` + collapse button `[»]`.
  - **Tab 1 (`Controls`):** Houses `#whatif-panel` (cleaned-up compact Co-Pilot reasoning banner, 1-click Disturbance pills, OOD Fault test, `Auto-Balance with NSGA-II` CTA, Physics Coupling / Auto-Trim toggles, and cleanly spaced single-column sliders—expanded neatly inside this dedicated tab when active).
  - **Tab 2 (`Pareto`):** Houses `#nsga2-panel` (full-width crisp `#pareto-scatter-svg`, Trade-Off Zones & Zoom toggles, Gen 1→100 evolution slider, legend, callout, and `g(x) ≤ 0` constraint box).
  - **Tab 3 (`AI Engine`):** Houses `#zone-b-panel` (`#forge-panel` compact 2×2 thermo cards + `#rf-twin-panel` with Confidence pill, Physics Ablation toggle, and `[Trees | Importance | SHAP]` sub-tabs).
  - **Tab 4 (`Unit`):** Houses `#inspector-panel` (compact equipment header, unit quick-jump selector, equations & live code, baseline vs. optimal comparison table, upstream/downstream streams, and Validation Table button).
- Wire intuitive cross-interactions:
  - Clicking any **equipment unit or sensor tag** inside `#scada-svg` automatically expands the rail (if collapsed) and switches to the `Unit` tab (or focuses the matching slider if already on `Controls`).
  - Clicking **`Inject Upset`** or a **Disturbance** lets you immediately watch the kiln respond on the left while seeing Co-Pilot reasoning / SHAP / Pareto live on the right.
  - Default on initial load: `Controls` or `Unit` tab (or optionally user-selectable; **recommended default: `Controls` collapsed-sliders / clean overview OR `AI Engine`**, and a 1-click `[»]` button to hide the rail completely for pure Digital Twin focus).
- **Verification:** Zero panels below the fold; only 1 focused inspector view is rendered at any time, right beside the live P&ID.

### Phase 5 — Visual Polish, Guided Tour Sync & Print/Modal Consistency
- Update `TOUR_STOPS` and `applyTourSpotlights` so each Guided Defense Tour stop automatically activates the matching right-rail tab (`Unit`, `AI Engine`, `Pareto`, `Controls`) and expands the Bottom Trend Dock on Stop 3—no awkward page jumping.
- Audit and remove excessive emoji clutter from secondary labels/buttons (keeping clean typography and crisp status indicators while preserving any exact text assertions in `tests/test_visualizations.py` such as `"Guided Tour"` and `"Auto-Balance with NSGA-II"`).
- Polish `#compact-view` (Flowchart mode) to sit cleanly inside the exact same full-viewport shell without black side margins.
- Verify `@media print` for `#audit-modal-backdrop` / `#print-audit-sheet` still outputs a spotless printable Engineering Shift Audit Report under the new `100dvh` / `overflow: hidden` desktop shell (`@media print` must reset `height: auto; overflow: visible;`).

### Phase 6 — End-to-End Verification & Artifact Regeneration
- Regenerate `outputs/architecture_visualizer.html` via `.venv/bin/cement-opt optimize`.
- Run `.venv/bin/ruff check src tests` → must pass with zero warnings.
- Run `.venv/bin/pytest -v` → all 6 test suites (including every DOM ID and function assertion in `tests/test_visualizations.py`) must pass.
- Run headless Node VM smoke test against `outputs/architecture_visualizer.html` verifying:
  - Rail tab switching (`Controls` / `Pareto` / `AI Engine` / `Unit`) & rail collapse toggle
  - `Tools & Analytics ▾` popover toggle
  - Bottom Trend Dock expand/collapse
  - P&ID unit/sensor click → `Unit` tab sync
  - Guided Tour step-through (`0 → 5`)
  - Local SHAP additivity (`additivityErr === 0`), 24h Historian Replay, OOD Interlock, and Shift Audit export (`print` + `.json`).

---

## 5. Success Criteria (Definition of Done)

- [ ] **Zero black side margins** on 1440px–2560px screens (`100vw` edge-to-edge layout).
- [ ] **Zero vertical page scroll** on desktop (`≥1024px`) in default view.
- [ ] **Header height reduced from ~300 px to `48 px`** (single clean command bar).
- [ ] **Physical Digital Twin (`#scada-svg`) untouched internally** and occupies **≥65% of the viewport** (expandable to **~92% in Cinema Mode** when the right rail is collapsed).
- [ ] **Single-focus progressive disclosure:** only **1** inspector tab (`Controls` | `Pareto` | `AI Engine` | `Unit`) is visible at a time, docked directly beside the live P&ID so you always see the physical plant react in real time.
- [ ] **Zero regressions:** 100% of existing features (Prompts 1–6) and `pytest` assertions pass cleanly.
