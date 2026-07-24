# Detection-geometry config (own-recorded, not game assets)

These files are project-recorded detection configuration, copied here so the
LiveTrial program is self-contained. They are NOT part of the MK8DX Clean
Assets baseline (game imagery/names live exclusively there); long-term they
are candidates for promotion into `database.json` as a detection block, the
same way schema 8 absorbed `sevenSegment` and `lanResultLayouts`.

| File | Source | What |
|---|---|---|
| `new_relative_grid_combined.json` | `mobile_android/app/src/main/assets/grid/` (byte-identical to the Workflow Lab copy) | Anchor-based result-card grid, race3/race7 x ghost/player; race3 row spacing ~43px, race7 32px. Note: race7 anchors are baked for the FOOTER card position; a no-footer card sits one lap row (32px) lower. |
| `player_3laps.png`, `ghost_3laps.png`, `player_7laps.png`, `ghost_7laps.png` | `benchmarks/kart_config_card_templates/` | Edge-NCC card registration templates (kart-config grid registration, promoted to v001 2026-07-12). |
