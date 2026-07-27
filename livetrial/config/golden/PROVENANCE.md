# Golden templates — captured from the capture card

Each PNG is one loadout icon **as the game itself drew it**, taken from a
result screen that was verified against the card's own printed name, at the
exact slot size. RGB = the captured pixels; **alpha = the cut-out**, derived
from an opaque player-card capture where that recovery is reliable, or borrowed
from the Clean Assets silhouette when it is not (`alphaFrom` in
`manifest.json`).

Why they exist: the Clean Assets icons are authored art resized into a
detection box — a different rasterisation than the Switch's. Matching a golden
is near-exact (measured 0.905–0.999 vs 0.82–0.92 for the generic references),
which is what makes identification deterministic on fixed hardware. See
`livetrial/HOW_IT_WORKS.md` §8.0-golden.

`manifest.json` records, per file: the part id, card type (player/ghost), lap
layout, the source clip and run, the OCR agreement that verified it, and where
the alpha came from.

## Regenerating

```sh
python livetrial/tests/replay_corpus.py --out runs/_corpus --jobs 4
python livetrial/tests/_golden_harvest.py runs/_corpus      # --dry-run to preview
python livetrial/tests/_golden_audit.py                     # must pass
python livetrial/tests/_identity_card_audit.py runs/_corpus # must pass
```

Nothing is harvested on the matcher's own say-so: a crop is stored only when
the card's printed part name (or, for the character, the name strip) agrees
with the icon read. The library is additive — every verified run can extend it,
and a slot only falls back to the generic references when no golden covers it.

## Scope

Keyed per **card type** and **lap layout**: a ghost card is translucent and a
7-lap card has a different slot size, so a golden only speaks for the situation
it was captured in. Flags are never harvested (no printed name to verify them).
