# Reward / recipe change so the option policy uses techniques

Context: in tech physics (all technique numbers are GUESSES, not the real game) the ES option policy models/es_tech_options.npz finishes train tracks faster than TechRuleDriver but uses NO techniques except executor-run start boost (oval 14.4 s, village_elevated_rush 32.2 s; seed 0: 1611 'none', 76 waits). The warm-start-only model uses techniques (short 19.7, optimised 4.7, instant boost 4.7, rapid fire 3.2 per lap) but fails kidney/hairpin/snake. In this physics techniques are worth only ~0.3 s (oval) to ~2.7 s (village) for TechRuleDriver, so any reward paying for techniques trades lap time for technique use: acceptance must say so.

## 1. Diagnosis (from the code) and cheap confirmation experiments
(a) MAIN CAUSE: warm start teaches a technique that does nothing. `train_tech.LABEL_TO_OPTION` maps rule labels `drift_straight`, `chain_drift`, `drift_rapid` all to option `short`. The rule holds Shift `hold_rapid_cs=4` control steps (0.2 s), enough to open an instant-boost window. `OptionDriver.HOLD_CS["short"]=2` = 0.1 s < `t_short=0.12`, so physics classes it a short drift that never opens a window but still pays scrub + regrip loss. Warm-start stats match: 19.67 short drifts/lap; instant boosts (4.67) == optimised drifts (4.67). Removing short drifts was correct for ES.
(b) Booster payoff gets no signal: gauge only from drifts/new cuts and the `boost` option is masked until boosters>0; once drifts vanish `boost` is never legal.
(c) `none` is an easy default: argmax over masked logits, `none` always legal; weight decay 0.005 and sigma 0.03-0.08 rarely flip argmax; other options cost speed now and pay back later.
(d) Fitness barely sees lap time: 1 s of lap time ~ 0.52 return vs ~100 per km progress + 20 finish bonus; off-track = -5; wider slides add crash variance; one seed per generation; best-model selection uses (finished, mean_return).
(e) Warm start fits only the last layer on random hidden features and fails kidney; ES has to repair driving first and overwrites option logits.
Experiments (minutes each, scripts in scratchpad): E1 roll out warm-start model and tabulate which drift class each option produces (expect short -> short drift, no window, 100%); E2 TechRuleDriver with hold_rapid_cs 2/4/6: lap time + instant boosts per lap; E3 value of each technique: TechRuleDriver with each switched off (`v_newcut=99`, `straight_drifts=0`, `v_boost=99`) on oval and village seeds 0-2; E4 warm start + delta in {0,0.5,1,2} added to the `none` logit: fitness; E5 per-label accuracy of the warm-start fit on its own dataset.

## 2. Primary recipe ("shaped-constrained")
1. `--label-map v2`: map rapid-family labels (drift_straight, chain_drift, drift_rapid) to `optimise` (6 control steps); E2 decides if 6 is safe. `short` taught only where the rule's hold is genuinely < 0.12 s (never).
2. ES fitness = env return + 0.52*S per lap, same per-km normalisation as the return. S in "lap-second equivalents" from a tracker over events and `tech_state`:
   - +0.6 per booster use (`boost_use` event)
   - +1.0 per unit of gauge gained (`drift_end.gauge` + new-cut bonus)
   - +0.3 per `ib_fire` followed by dv >= 0.5 m/s within 0.2 s, or speed above vmax while the instant boost runs
   - coverage +0.8 * sum min(1, n_k/target_k), targets: optimised drift 3, instant boost 3, new cut 2, rapid fire 1, booster 1 (max 4 s)
   - penalties -0.3 each: swallowed start; short drift with gauge < 0.02; instant boost with no gain; new cut below 18 m/s (ramp zero)
   - positive S capped at 6 s per lap; S multiplied by `progress_frac`; max ~3.1 return, well below finish bonus, so finishing dominates.
3. Constraint: if lap time > 1.10 x reference, subtract 1.0 s-equivalent per 1% over. Reference = es_tech_options lap time per track (oval 14.4, kidney 17.4, chicane 16.6, village 32.1), measured at train start and stored in model meta.
4. Best-model selection by shaped score: (finished, shaped mean).
5. Run: 80 generations, population 32, tracks oval, kidney, chicane, village_elevated_rush, seed 0.
Weights stay constant (annealing to zero would bring back the no-technique policy).
Ablation ("BC-regularised"): primary + fitness -= 1.0 s-equivalent * mean cross-entropy between masked option logits and rule v2 labels on the fixed warm-start dataset (no extra rollouts). Optional second run with S=0 but BC kept.
Hacking risks / detection: new-cut zig-zag spam on straights (caps; new cuts per lap in tech_stats); instant-boost fires at the 34 m/s cap (dv gate; share of fires with no gain); drifting into walls for gauge (off-track time, trajectory video); boost pads inflating speed (count only time with ib running or boost_use events, never raw speed above vmax). Report S breakdown per track in meta.

## 3. Evaluation and acceptance
`benchmark --physics tech --tech-stats --tracks everything --seeds 0 1 2`, countdown on and `--countdown-s 0`. Acceptance: finishes 12/12 on oval, kidney, chicane, village; >= 4 distinct core technique types per completed lap on average (start boost excluded); >= 0.5 booster uses per lap; swallowed starts = 0; short drifts with no gain <= 1 per lap; >= 90% of instant boosts gain speed; lap time no worse than TechRuleDriver on every train track (17.4 / 19.5 / 19.3 / 40.6 s); lap-time cost vs es_tech_options reported not hidden (expect up to +10%; state that techniques cost lap time in this physics). Hairpin and snake stay held out, reported honestly (hairpin DNF expected). Accidental-event counts are zero by construction for KeyDrivers. Train seed 1 too if time allows.

## 4. Code changes
- NEW `kartbot/tech/shaping.py`: frozen `ShapingConfig`; `ShapingTracker.update(info, prev_speed)` and `.summary()`; `rollout_shaped(env, driver, seed)` mirroring `run_episode`, identical return + S; `shaped_fitness(r, s, cfg, ref_lap, km)`. Do NOT touch kartbot/env.py or kartbot/tech/env.py (legacy and default tech rewards stay byte-identical).
- `train_tech.py`: flags `--shape {none,outcome}` (default none), `--lap-ref-tol 0.10`, `--bc-weight 0.0`, `--label-map {v1,v2}` (default v1); extend `_eval_task` tuple; `reference_laps()` helper; write shaping/BC settings into meta. Add `models/es_tech_options.npz` to PROTECTED.
- `benchmark.py`: `tech_options_shaped` entry loaded only if models/es_tech_options_shaped.npz exists.
- Outputs: models/es_tech_options_shaped.npz, models/es_tech_options_bc.npz (never overwrite es_policy.npz, es_policy_village.npz, es_tech_options.npz).
- Tests `tests/test_shaping.py`: scripted macros on tests/synth.py (optimised drift + instant boost earns gauge + ib credit; 0.1 s short drift earns penalty; fire at speed cap no credit; swallowed start penalised); `--shape none` fitness equals old fitness; `rollout_shaped` return == `run_episode` return; determinism; BC cross-entropy unit test; label-map v2 mapping; protected-write guard.
- Budget: 80 generations ~ 5.5 min on 4 cores; tracker overhead < 5%.

## 5. Tasks
Gate after every task: `pytest -q`, then `python -m kartbot.benchmark --seeds 0 1 2 --out <scratch>/bc` and `cmp <scratch>/bc/results.csv results/results.csv`.
1. Script E1-E5 under scratchpad; accept: printed table, E1 confirming (a).
2. `--label-map v2` + BC cross-entropy helper + unit tests.
3. shaping.py + tests.
4. Wire flags into train_tech + reference laps + shaped best-selection; accept: `python -m kartbot.train_tech --quick --shape outcome --label-map v2 --out <scratch>/q.npz` < 90 s and a test that `--shape none` reproduces old fitness.
5. Primary run: `python -m kartbot.train_tech --tracks oval,kidney,chicane,village_elevated_rush --normalize-by-length --label-map v2 --shape outcome --generations 80 --seed 0 --out models/es_tech_options_shaped.npz`; accept: < 10 min and meta shows non-`none` options.
6. Ablation: same with `--bc-weight 1.0 --out models/es_tech_options_bc.npz`.
7. Benchmark entry; tech benchmark with countdown on/off; check acceptance criteria.
8. Videos `media/tech_options_shaped_{village_elevated_rush,hairpin}.mp4`.
9. README (recipe, tables, acceptance verdict, lap-time cost of techniques) + update docs/TECH_PLAN.md; run full gate.
