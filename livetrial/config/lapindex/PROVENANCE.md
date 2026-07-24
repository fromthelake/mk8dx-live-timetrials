# lap-index finish-evidence templates

- `lap1_player.png` / `lap1_ghost.png`: 33x33 crops of the circled "1" lap-index
  on the result card, taken from the sharpest annotated instances in
  `data/mk8dtt_rfdetr_lapindex_owner_split_16class_coco_candidate/train`
  (RF-DETR lap-index/owner dataset, real capture-card frames, 1280x720).
- `anchors.json`: source bbox positions. x is rock-stable at 1018 across all
  2704 annotations; y clusters at ~119/207 (top card slot) and ~423/439
  (bottom slot) — the engine probes y in {115, 203, 419, 439} with search=6.
- Calibration (2026-07-22, timetrials_tests.mp4): result screens score 0.95+,
  menu/racing frames <= 0.28 -> production threshold 0.80.
- Used by `engine.Analyzer` as second, independent finish evidence next to the
  sidebar gate (only evaluated while the race HUD is already gone).
- Also used by `results._LapIndexProbe` to compute the result-grid y-shift
  DIRECTLY: the player circle (yellow bg) y gives `shift = Y_EXPECTED - y`,
  Y_EXPECTED{race3:208, race7:392}. Calibrated on 3 verified frames
  (race3 two-card y=208 shift 0, race7 two-card y=424 shift -32, race7 solo
  y=88 shift +304). The ghost circle (grey bg) corr distinguishes solo
  (<0.8) from two-card. Replaces the blind candidate sweep as the primary
  path; the sweep remains a fallback for unclean (mid-animation) frames.
