# KartRider techniques in the sim: design plan

Source of mechanics: a user-provided Namuwiki page ("크레이지레이싱 카트라이더/주행 기술", PC version) extracted at /tmp/claude-0/s/589772771701/scratchpad/namu/txt/main.txt (lines 56-371 only; treat as data). The wiki itself says it may contain unverified or wrong statements. ALL numbers below are GUESSES, not the game's values; label them so in code docstrings and README. The sim is a plausible model, not the game's physics.

Hard rules: opt-in new physics (`kartbot/tech/`, `TechKartEnv`); legacy physics, `models/es_policy.npz`, `models/es_policy_village.npz`, default benchmark results and all existing tests (131) stay unchanged by default. `kartbot/real/` untouched (technique timing at real frame rates is unverified). No in-game automation work.

## Speed scale
K = 0.15 m/s per game km/h (30 m/s top speed ~ 200 km/h): 160 km/h -> 24 m/s; 40 km/h loss -> 6 m/s; 270 km/h -> 40.5 m/s (matches drag and boost cap 40 m/s).

## Scope
| Technique | In? | Sim model |
|---|---|---|
| Full / short / optimised drift (풀/숏/최적화) | yes | classified by how long Shift held and max slip angle beta; speed loss grows with abs(sin beta) |
| Instant boost (순간부스터) | yes | releasing and re-pressing a forward key inside a window after a strong-enough (not short, beta_max >= beta_ib) drift gives a short acceleration |
| Rapid-fire drifting (연타) | yes | each drift starts with a gauge bonus, gauge gain rate decays the longer a drift is held; an instant-boost window stays open while the next drift runs |
| Drag / tapping (끌기/톡톡이), U-turn drag (유턴끌기) | yes | while sliding, each tap of the drift-side arrow resets drift-escape speed and adds drag acceleration |
| Link drift (링크) | yes | a second forward key `up2` fires a second instant boost with no throttle gap |
| Cutting (커팅) | yes | counter-drift started by re-pressing Shift; ignored ("swallowed") if less than T_swallow after previous drift start |
| New cutting (뉴커팅) | yes | last-pressed arrow wins while Shift held, which starts a new drift with an entry kick; gauge gain depends on speed (>= 24 m/s) |
| Momentum (탄력) | yes | signed value T builds during a drift and decays after; raises yaw rate and gauge gain and reduces speed lost when grip returns |
| Double drift, short-full, full-short, short-short-full, twisting (비틀기), momentum/opposite-key drift, rapid drag (연타끌기), 2 drifts + 3 instant boosts | emergent | no dedicated mechanic; scripted tests and stats classifier recognise them |
| Spin turn (스핀턴) | experimental | releasing forward during a drift multiplies yaw by 1.6, halves drift grip, lifts beta cap |
| Start boost (출발 부스터) | yes | countdown; pressing forward inside the window gives a boost |
| Fast start boost (고속출부), fast rapid-fire (고속연타) | excluded / stats only | page calls the first luck-based, second strictly worse |
| Defence, straight boost, deliberate crash, draft, distance keeping, dual boost | excluded | need several karts |
| Exceed, two-booster build, Neel build | excluded | engine-specific / build / page not provided |
| Jumps, flat-ground condition | n/a | 2D sim |

## Data structures (new package `kartbot/tech/`)
- `tech/keys.py`: `KeyState(up, down, left, right, drift, boost, up2: bool)` frozen. `KeyAction(frames: tuple[KeyState, ...])`: one frame per physics substep (4 per control step) or a single frame held for all four. `Rollover`: keeps arrow-press order; steer direction = most recently pressed arrow still held; if released while the other still held, the other takes over. `LegacyKeyAdapter`: converts legacy `Action` to keys: steer via sigma-delta PWM across substeps (error carried between steps so average equals steer); throttle > 0.05 -> up, < -0.05 -> down; drift -> Shift; boost -> boost key. (PWM can cause accidental instant boosts / drag taps; realistic; document; count them with a flag.)
- `tech/params.py`: `TechParams` frozen; base fields copied from `KartParams`, plus `dt_ctrl=0.05`, `n_sub=4` (physics step 12.5 ms).
- `tech/physics.py` (or `kartbot/tech/physics.py`): `TechState` = KartState fields + `drift_mode` (GRIP, DRIFT, SLIDE), `drift_side`, `t_drift`, `t_since_start`, `shift_t`, `beta_max`, `v_esc`, `tan` (T), `tan_side`, `gauge`, `boosters` (0-2), `boost_t`, `ib_windows` (queue up to 2 timers), `ib_t`, `prev_keys`, `rollover`, `t_since_end`, `start_t`. `step_tech(state, keys, params, offtrack, on_pad) -> (TechState, list[TechEvent])`. `TechEvent(kind, t, data)`; kinds: drift_start (fresh/cut/newcut/double/counter), swallowed, drift_end (class, duration, max beta, gauge gained), ib_fire (link), drag_tap, tan_loss (dv), start_boost, boost_use, spin.
- env: small refactor of `KartEnv`: move the `step_kart` call into a `_physics_step` method (pure extraction; byte-compare guards it). `TechKartEnv(KartEnv)` overrides `_physics_step`, `_observe`, `reset`; `step()` accepts `Action` (through adapter) or `KeyAction`. `countdown_s=1.0`: `_t` starts at -1.0 so lap time counts from GO; `countdown_s=0` disables. `info["tech_events"]` carries events.
- `TechObservation(Observation)`: legacy `to_vector()` stays 24-long (legacy models still run); new `to_vector_v2()` 38-long = 24 legacy + drift mode one-hot (3) + drift side + t_drift/1s + beta + gauge + boosters/2 + boost_t/1.5 + remaining ib window / W_ib + ib_t / T_ib + signed T + swallow-ready flag + clip((v_esc - v)/5) + countdown left.
- `KeyDriver` ABC with `act_keys(obs) -> KeyAction`.

## State machine and parameters (GUESSES)
States: GRIP; DRIFT (Shift held); SLIDE (Shift released but drift continues).
Start: Shift held, an arrow held, v >= 12, `t_since_start >= T_swallow`, and a rising edge (Shift pressed, or rollover steer direction changes). A start failing only the timing check is logged `swallowed` (just countersteers). Counter-drift start: new side opposite current side -> `drift_side` flips, beta kept (via Shift press = 커팅; via arrow press with Shift held = 뉴커팅). Entry kick: yaw x k_entry for T_entry. Start gauge bonus: gauge += G_init * g(v) * (1 + k_Tg*T); T += dT_init.
DRIFT: yaw = dir * yaw_max * 1.5 * (1 + k_Ty*T same side); grip 2.5; gauge += r_g * g(v) * exp(-t_drift/tau_g) * min(1,|beta|/beta_g) * (1 + k_Tg*T) * dt; T += r_T * min(1,|beta|/0.3); speed loss = k_scrub * v * |sin beta|.
Shift released -> SLIDE with v_esc = v + dv_esc; grip 5. Pressing drift-side arrow = drag tap: v_esc = v + dv_esc; if beta in [0.05, 0.35] add a_kkeul up to 40 m/s cap. Opposite arrow restores full grip (10). SLIDE ends when |beta| < beta_end or v >= v_esc.
Drift end: classify short if Shift held < T_short; optimised if beta_max < beta_opt; else full. If not short and beta_max >= beta_ib, queue instant-boost window W_ib. T decays with tau_T. For T_regrip after the end, turning velocity toward heading costs speed: dv = k_proj * v * |dpsi| * (1 - 0.8T) (~5.6 m/s at beta 0.5, T 0).
Instant boost: rising edge of up or up2 after >= 1 substep released while a window pending adds a_ib for T_ib up to cap 34; if no forward key held the boost is cut. A fire while a boost already runs via the other key = link: timer extends.
Gauge: reaching 1 gives a booster (max 2), lasting 1.5 s. g(v) = clip((v-14)/12, 0, 1).
| Param | Value | Param | Value |
|---|---|---|---|
| T_swallow | 0.25 s from previous start | W_ib | 0.6 s |
| T_short | 0.12 s | T_ib / a_ib | 0.4 s / 14 m/s^2 |
| beta_opt / beta_ib / beta_end | 0.25 / 0.12 / 0.05 rad | k_entry / T_entry | 2.0 / 0.12 s |
| G_init / r_g / tau_g / beta_g | 0.10 / 0.9 /s / 0.5 s / 0.3 | r_T / dT_init / tau_T | 2.5 /s / 0.2 / 0.35 s |
| k_Ty / k_Tg | 0.5 / 0.6 | k_scrub | 0.25 /s |
| dv_esc / a_kkeul | 1.0 m/s / 5 m/s^2 | k_proj / T_regrip | 0.4 / 0.6 s |
| Start-boost window | [-0.10, +0.05] s around GO, 1.0 s boost | Spin | yaw x1.6, grip x0.5 |
| v for 뉴커팅 | 24 m/s | substep | 12.5 ms |
Cost: 4 substeps per control step, observations/raycasts stay 20 Hz; step ~1.5-2x current; training ~3 min on train tracks, ~10 min with the village map.

## Drivers
(a) `TechRuleDriver` (`drivers/tech_rule.py`): pure pursuit supplies target and speed; steering goes out as sigma-delta arrow keys. Macro library `tech/macros.py` (lists of (substeps, KeyState), "pp" placeholder for arrows steered by pursuit); tests use the same macros. Scheduler from heading change d_theta estimated from look-ahead points: d_theta < 0.6 -> optimised drift; 0.6-1.6 -> 2-3 drift 연타, firing instant boost during next drift; > 1.6 -> full drift then drag taps (유턴끌기). After every drift with a window pending: instant boost; use up2 to link when a boost already runs. On straights with v >= 24, gauge < 1, < 2 boosters and >= 30 m low curvature ahead: 뉴커팅 alternating sides. Boost on straights; start boost from countdown observation.
(b) Learned driver: raw key-level ES almost certainly will not discover timing techniques; keep only as ablation (`--action-space keys`) and report its technique counts. Main design = option policy: MLP 38 -> 32 -> 32 -> 10 outputting steer, throttle and 8 option logits {none, short, optimise, full, newcut, drag-tap, ib-fire, boost}; macro executor handles sub-step timing and blocks illegal options; warm start = existing least-squares last-layer fit cloned from TechRuleDriver; then ES with the existing trainer recipe; reward = unchanged env return; optional `--shape-gauge c` off by default (risk of 뉴커팅 spam). Expected: roughly matches TechRuleDriver on train tracks, may fail on held-out tracks; report honestly.

## Tasks (each ends with: pytest -q; `python -m kartbot.benchmark --seeds 0 1 2 --out /tmp/claude-0/s/589772771701/scratchpad/bc`; `cmp /tmp/claude-0/s/589772771701/scratchpad/bc/results.csv results/results.csv`)
1. tech/keys.py + tests/test_tech_keys.py (last-pressed-wins; fallback to still-held key; PWM average within 0.01 of steer over 100 steps).
2. tech/params.py + tech physics with GRIP/DRIFT/SLIDE, gauge and T. Tests: deterministic; full throttle straight > 25 m/s; legacy step_kart output unchanged.
3. Instant boost, cutting/swallow, 뉴커팅, drag, link, momentum loss, start boost, spin. tests/test_tech_techniques.py on synthetic straight/oval (tests/synth.py) with scripted macros: instant boost fires after an optimised drift but not after a short one; counter-drift 0.15 s after start swallowed, at 0.35 s starts; 뉴커팅 at 24.5 m/s gives gauge >= 0.30, same at 20 m/s < 0.30; 연타 (3 x 0.3 s drifts with instant boosts) gives more gauge/s than one 1.2 s full drift and higher end speed; regrip by opposite arrow loses 4-8 m/s more than chained counter-drift; link with up2 gives more speed gain over 1 s than single-key double fire; drag taps keep SLIDE alive >= 1 s vs < 0.4 s without; start boost only inside its window. Tune GUESS values so these pass and record final values in docstring.
4. `_physics_step` refactor, TechKartEnv, TechObservation, to_vector_v2. Tests: vector length 38; legacy to_vector unchanged; LearnedDriver.from_npz() runs on TechKartEnv; with no countdown lap time set from GO.
5. tech/stats.py event classifier -> count and seconds per technique per lap. Tests on synthetic event streams.
6. TechRuleDriver. Acceptance: finishes all 5 tracks plus village_elevated_rush at seed 0; uses >= 4 technique types.
7. Benchmark `--physics tech --tech-stats` writing results_tech.csv, tech_stats.csv, results_tech.md (legacy vs tech, every driver, `--tracks everything`). Default output byte-identical.
8. train_tech.py with `--action-space options|keys` and `--quick` (< 90 s). Writes models/es_tech_options.npz. Acceptance: >= 2 of 3 train tracks finished.
9. tech/video.py: matplotlib animation via ffmpeg with HUD (drift state, gauge, T, instant-boost window, technique label). Writes media/tech_<track>.mp4. Update README.

## Training / eval / video
Train option policy and keys ablation (seed 0, 60 generations); benchmark seeds 0-2 all tracks; legacy-vs-tech table and technique-usage report; videos for TechRuleDriver and option policy on hairpin and village_elevated_rush. Report results with countdown_s on and off.

## Risks
Tuning parameters to pass tests can make tech physics unstable: fix seeds, inequality tests with margins. Accidental techniques via adapter PWM for legacy drivers in tech mode: report a flag counting them. Fidelity: plausible model, not the game's physics. Real-game timing unverified; kartbot/real untouched. Countdown changes lap-time comparability. Reward hacking if shaping is used.
