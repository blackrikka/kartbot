# Imported maps plan (image -> track importer)

Goal: import KartRider map outlines from screenshots the USER captured (never from game files) as sim tracks, then train/benchmark both drivers on them.

## Key decisions
- numpy only (no scipy/skimage). Images are box-downscaled to max side 600 px. Zhang-Suen thinning, BFS labelling, distance-to-boundary only for skeleton pixels.
- Topology check before thinning: a clean loop's mask is a ring = exactly ONE enclosed background hole (after filling tiny holes). 0 holes -> "no closed loop found". 2+ large holes -> crossing/overpass/branch.
- Overpass/self-crossing tracks are REFUSED (exit code 2) with a clear message. Do not invent a rerouted track. (Optional future: Track(allow_crossing=True), default off.)
- Sim always drives counter-clockwise. `--clockwise` mirrors x; README must say left/right are swapped.
- Existing `ALL_TRACKS`, `TRAIN_TRACKS`, `HELDOUT_TRACKS` and `models/es_policy.npz` and the default benchmark numbers must NOT change (tests/test_track.py checks ALL_TRACKS == TRAIN+HELDOUT).

## Files
new: kartbot/mapimport.py, kartbot/import_map.py (CLI), kartbot/maps/ (JSON + README.md), tests/test_mapimport.py, tests/test_maps_registry.py
edit: kartbot/tracks.py, kartbot/benchmark.py, kartbot/train.py, pyproject.toml (package-data maps/*.json), README.md

## kartbot/mapimport.py interfaces
```python
class MapImportError(ValueError): ...
def load_image(path, max_side=600) -> np.ndarray            # float RGB [0,1], box-downscaled
def road_mask(img, mode="brightness"|"color", threshold=None, invert=False, road_color=None, tol=0.15, crop=None) -> np.ndarray[bool]  # threshold=None -> Otsu
def clean_mask(mask, close_px=2, open_px=1, min_hole_frac=0.002) -> np.ndarray  # shift-based morphology, largest 8-conn component, fill tiny holes
def count_holes(mask) -> list[int]                            # areas of background comps not touching border
def skeletonize(mask) -> np.ndarray                           # Zhang-Suen
def prune_spurs(skel) -> np.ndarray                           # remove degree-1 pixels repeatedly
def order_loop(skel) -> np.ndarray                            # (N,2) px ordered; MapImportError on junction / fails to close / covers <90% of skeleton
def smooth_resample(pts, window, spacing) -> np.ndarray       # circular moving average + equal-arc resample
def half_width_px(skel_pts, mask) -> float                    # median distance to nearest boundary pixel (chunked)
def validate_centerline(cp_m, width) -> list[str]             # self-intersection -> error; clearance < width or min radius < width/2 -> warnings
def import_map(img_path, name, length_m, **opts) -> tuple[dict, dict]   # (track_json, debug_info)
def save_debug_png(img, debug_info, path)                     # matplotlib: image, mask outline, centreline (start dot + arrow), edges at estimated width
```
Pipeline in import_map: mask -> clean -> hole check -> skeleton -> prune -> order -> pixel-to-world (x, -y) -> m_per_px = length_m / closed perimeter px -> smooth (window ~ road width px) -> resample control points every ~10 m -> width = 2*half_width_px*m_per_px or --width-m -> optional --start x,y and --boost x0,y0,x1,y1 -> build Track; if length >2% off length_m rescale once -> validate_centerline.

Special case: when the outline is a thin STROKE that is itself the track centreline (user-drawn line or a white outline over a picture), the user passes `--width-m` and the stroke skeleton is used as the centreline (the stroke thickness must not be used as road width).

## JSON track format kartbot/maps/NAME.json
```json
{"format":"kartbot-track/1","name":"village_canal","width":12.3,
 "control_points":[[x,y],...], "boost_pads_frac":[[0.1,0.15]],
 "source":{"image":"basename.png","sha256":"...","image_size":[w,h],"m_per_px":0.9,"length_m_target":1500,"clockwise_mirrored":false,"options":{}},
 "warnings":[], "notes":"approximation imported from a user screenshot"}
```
Source images are NOT committed; only the JSON with the image sha256.

## Registry (kartbot/tracks.py)
MAPS_DIR; load_track_json(path)->Track; map_tracks()->sorted JSON stems (lazy scan); get_track(name): built-ins first then MAPS_DIR/name.json else KeyError listing both; resolve_tracks(spec): `default`/`all5` (=ALL_TRACKS), `train`, `heldout`, `maps`, `everything`, or comma-separated names. ALL_TRACKS/TRAIN_TRACKS/HELDOUT_TRACKS unchanged.

## CLI
`python -m kartbot.import_map IMG --name NAME --length-m L [--mode brightness|color] [--threshold T] [--invert] [--road-color R,G,B --tol 0.15] [--crop x0,y0,x1,y1] [--width-m W] [--clockwise] [--start x,y] [--boost x0,y0,x1,y1 ...] [--outline-csv F] [--out kartbot/maps/NAME.json] [--debug-png PATH] [--force]`
Default debug PNG: NAME_debug.png next to --out. Exit codes: 0 ok, 2 MapImportError (one-line message + hint), 3 output exists without --force.
Message for crossing: "track outline crosses itself or branches (N enclosed regions; junction near px (x,y)). The simulator needs a non-self-intersecting loop. Options: (a) check with --debug-png; (b) trace the centreline yourself as an ordered CSV (--outline-csv), still refused if it self-intersects."

## Tasks (small, each with tests on SYNTHETIC images only; no game art in tests)
1. mask: load_image, road_mask, Otsu, clean_mask, count_holes. Tests: ellipse annulus = 1 hole; C-shape = 0; figure-8 = 2; ring with dark icon = 1 after cleaning.
2. skeleton/order: skeletonize, prune_spurs, order_loop. Tests: ring -> loop perimeter within 3% of analytic; ring with stub pruned OK; cross junction raises MapImportError "crosses itself".
3. geometry: smooth_resample, half_width_px, scaling, validate_centerline, import_map. Tests: length within 2% of --length-m; width within 15%; counter-clockwise; kidney-shaped image works; figure-8 refused; blank image -> "no road pixels".
4. CLI + debug PNG. Test: write synthetic PNG to tmp, run CLI, JSON loads, debug PNG exists.
5. registry + package-data. Tests: ALL_TRACKS unchanged; get_track loads JSON from monkeypatched MAPS_DIR; unknown name lists options; KartEnv(name) runs pure pursuit 1 lap on synthetic map.
6. benchmark/train: benchmark `--tracks SPEC` (default `default`), `_split_of` returns `imported` for map tracks, default benchmark output identical to before. train `--tracks SPEC` (default `train`) threaded through train(track_names=...), warm start, meta ("tracks": [...]) and best_eval_per_track; refuse to write DEFAULT_MODEL_PATH when tracks are not the default unless --force; optional `--normalize-by-length` (default off) dividing each track's return by length/1000.
7. (user) run importer on screenshots, check debug overlays.
8. training: `python -m kartbot.train --warm-start --tracks <maps>,oval,kidney,chicane --normalize-by-length --seed 0 --out models/es_policy_village.npz`; also maps-only variant; evaluate with benchmark `--model ... --tracks everything --out results_village`; evaluate original model on maps (zero-shot). models/es_policy.npz is never touched.
9. README "Imported maps": workflow/flags; scale = user-supplied lap length so lap times are only as right as that number; single median width; maps are approximations from a minimap (no elevation, jumps, item boxes; boost pads are user hints); direction forced counter-clockwise; overpass tracks refused; sim lap times are not game lap times; no game files read, images user-captured and not committed.

## Risks
Minimap clutter (kart arrow, clouds/white signs in a photo background) causes false holes/components: use --crop, colour mode, min_hole_frac. Thin roads (<=3 px) give poor width: use --width-m. Tracks closer than the width: warn, suggest smaller --width-m. Parallel roads touching in the image look like 2+ holes: user edits image.
