# Crossing (overpass) track support plan

Goal: opt-in support for tracks whose centreline crosses itself once (overpass), so "Village Elevated Rush" (user screenshot, small 'ear' lobe on the left crossing the main stroke, junction near px (141,192)) can be imported. The sim has no elevation physics; only requirement: a kart on one pass must not interact with the other pass's geometry. ALL existing behaviour/numbers stay unchanged for non-crossing tracks (default benchmark results.csv byte-identical, models/es_policy.npz untouched, ALL_TRACKS/TRAIN/HELDOUT unchanged).

Facts: arc-based parts (Observation.centerline_ahead via point_at(s+d), boost pads, checkpoint/lap logic) already key off `s`; they stay correct as long as `project` never jumps to the other pass. Only Track.project, Track.raycast, KartEnv._place/_observe and the importer change. The ear is a figure-8 lobe (kart turns the other way inside it); "counter-clockwise" = positive shoelace area, decided by the big lobe.

## 1. Track model (kartbot/track.py)
- New: `Track(..., crossing="forbid" | "overpass", bridges=None)`. Default "forbid": no new code runs.
- In "overpass": `__post_init__` runs an all-pairs segment test on the centreline (generalise `_first_self_crossing` into `_all_crossings`); each crossing stored as `(i_a, i_b, angle)`, `i_b` = bridge pass. If `bridges` (arc fractions) given it picks the bridge pass, else the pass with larger `s` (arbitrary, symmetric).
- Zone radius in samples: `R_z = ceil(((w/2)/sin(theta) + w/2 + 2)/ds)`. `zone_a`/`zone_b` boolean masks of samples within arc R_z of i_a / i_b. `layer` (K,) int8: 1 on zone_b else 0 (plots/info). For every sample k, `near_b[k]` = k is nearer in circular arc to i_b than i_a; hidden set for kart sample k: if nearer i_a hide zone_b, else hide zone_a.
- Track raises ValueError if: theta < 25 deg; arc gap between passes (both ways) < `2*R_z + 2*hint_half + 4`; zones of different crossings overlap; start sample within w of any zone.
- `project(p, hint_idx)`: hint window half-width = `min(30, gap_min//2 - 2)` (stays 30 without crossings); window contiguous in arc and narrower than the gap so it cannot contain the other pass.
- `raycast(origin, angles, idx=None)`: if idx is None or no crossings: existing path unchanged. Else drop edge segments j whose endpoints j or j+1 are in the hidden set for `idx`.
- env.py: `_observe` passes `idx=self._idx` only when `tr.crossings`; `_place(s)` with crossings sets `idx=round(s/ds)%K` then `project(p, hint_idx=idx)`; otherwise unchanged global search.
- Others: tests/test_track.py::test_no_self_intersection is parametrised over ALL_TRACKS only (leave). benchmark.py trajectory plot may draw layer==1 edges thicker (optional). save_debug_png: mark crossings. real/perception: out of scope (document limitation). Importer boost pads: refuse a pad overlapping a crossing zone.

## 2. Importer (`--allow-crossing`)
`order_loop(skel, allow_crossing=False, stroke_px=None)`: default path unchanged incl. "crosses itself" message. In crossing mode: junction pixels = crossing_number>=3 or neighbour_count>=3; dilate by `r=max(3, round(stroke_px))`, label into junction regions (merges the two nearby degree-3 clusters); arms = skeleton components in `dilate(region,2) & ~region`; exactly 4 arms else raise "branches, not a crossing". Walk as today but do not mark region pixels visited; on entering a region take the incoming direction `cur - path[-8]`, choose the unused arm whose direction (arm pixel minus region centroid) has the largest dot product (straight through), append straight interpolated pixels to the arm pixel, continue, record traversal index. Coverage counts non-region pixels only. Return `(pts, n_crossings)`; two traversals of the same region = one crossing.
`_import`: with allow_crossing accept `len(holes) == 1 + n_crossings`, else refuse with "branches" message. Default refusal keeps text and adds hint "(c) --allow-crossing if it is an overpass". Scaling unchanged (m_per_px = L / perimeter of full walk, both passes). Build `Track(crossing="overpass")`; bridge = pass with larger s after rolling to start and fixing orientation (arbitrary); store `bridges_frac`.
`validate_centerline(cp, width, allow_crossing=False)`: crossings allowed only in that mode, only transversal, count matching, Track checks passing; else MapImportError. Warnings: theta<45 deg; clearance pairs (skip pairs both in a zone); `rmin < width/2` (edges fold); `rmin < 12 m` ("tight ear: kart may need to brake hard").
CLI: `--allow-crossing`. JSON format `"kartbot-track/2"` adds `"crossing":"overpass"`, `"bridges_frac":[[f0,f1]]`, `"crossings":[{"frac_a","frac_b","angle_deg"}]`. `load_track_json` accepts /1 (unchanged) and /2.

## 3. Tests (synthetic only)
Add a figure-8 (lemniscate) control-point track to tests/synth.py (~1.2 km, w=14, theta~70 deg).
- tests/test_crossing.py Track: 1 crossing detected; `layer` 1 only around one pass; project at crossing with hint on pass A returns A's s (same for B); raycast from A's centre at the crossing: side rays ~7 m (not ~0 from B's walls), compare vs zones disabled; oval arrays identical with/without new code and `raycast(idx=...) == raycast()` on oval.
- Env: pure pursuit finishes 2 laps, progress_frac==1; checkpoints monotonic; `s` never jumps > 3 m per step; teleport onto the other pass near the crossing: project keeps old pass, kart off-track, no checkpoint advances; reset with start near the crossing raises.
- Importer: thick figure-8 image + `--allow-crossing` imports: 1 crossing, bridges_frac present, length within 2%; without flag the existing refusal test passes; a T-branch image refuses.
- Regression: full suite green + default benchmark results.csv byte-compare.

## 4. Tasks (each ends with the venv python -m pytest -q)
1. `_all_crossings`, `crossing`/`bridges` fields, zones, `layer`, Track validation.
2. Windowed `project` and `raycast(idx=...)`.
3. env `_place` / `_observe` wiring; benchmark default cmp results.csv vs pre-change copy; `git diff --stat models/` empty.
4. JSON /2 load/save in tracks.py (+ round-trip test).
5. Junction walk in order_loop + hole-count handling.
6. validate_centerline crossing mode, CLI flag, debug PNG markers.
7. Real import: `python -m kartbot.import_map village_elevated_rush.jpg --name village_elevated_rush --mode white --threshold 0.8 --close-px 4 --width-m 14 --length-m 1000 --allow-crossing --debug-png out/ver_debug.png`; inspect overlay; then `python -m kartbot.benchmark --tracks village_elevated_rush`.
8. (later) zero-shot eval of es_policy.npz; train `--warm-start --tracks village_elevated_rush,oval,kidney,chicane --normalize-by-length --out models/es_policy_village.npz`; benchmark `--tracks everything --out results_village`; video.

## Risks
Ear too tight (est. centreline radius ~13 m, inner edge ~6 m at ~0.9 m/px): kart may spin/drift off, pure pursuit may need to brake, ES policy has never seen such a corner. Shallow crossing angle grows R_z and may fail the gap check. Short ear (<~60 m arc) may overlap zones: refuse. Junction walk may fail if close-px 4 makes the junction a blob (hence the 4-arms check and overlay review). L=1000 m and w=14 m are guesses. Hidden zone flips at the ear midpoint (add hysteresis only if tests show spikes). Real-game perception is not handled at crossings.
