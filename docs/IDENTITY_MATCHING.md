# Identity (loadout) matching

How LiveTrial reads the **who and what** of a result card — the player's and
ghost's character, kart body, tyres, glider and nationality flag — from a settled
capture-card result screen.

This document is the durable reference for that subsystem. Every function name,
threshold and constant below was verified against the code at the paths cited
(`path:line`). The core matcher (`identity_matcher.py`) is documented, not
changed; the per-category discriminators live in `identity.py` and are the part
that is actively tuned.

Sources of truth:

- `livetrial/livetrial/identity.py` — `IdentityReader`, `_read_card`, the five
  discriminators.
- `livetrial/livetrial/identity_matcher.py` — `identify_crop` /
  `identify_crop_search`, `deploy_slot_boxes`, `parts_subset_for_character`.
- `livetrial/livetrial/results.py` — `_LapIndexProbe` (localisation).
- `livetrial/livetrial/ocr.py` — the 7-segment grid geometry (shared card grid).
- `livetrial/tests/_identity_self_audit.py`, `_flag_self_audit.py` — the
  pool-wide proof.
- `livetrial/tests/_id_scorer.py`, `test_scenarios.py` — the hard gate.

---

## 1. Overview

Identity reading is **per-owner, per-category masked-RGB template matching** on
calibrated slot boxes. For each owner (player, ghost) the reader places five
boxes on the result card — `character`, `kart`, `wheel`, `glider`, `flag`
(`identity.KINDS`, `identity.py:37`) — and matches each crop against the MK8DX
Clean Assets reference icons for that category. References derive **only** from
the Clean Assets database (`database.json` schema 6 + `images/`); no pixels are
stored locally and no local templates are used (`identity_matcher.py:1-17`).

The read runs on the **settled result frame** — the frame on which the owner's
lap-**time** read closed its lap sum. That frame is settled by definition;
mid-animation frames mislead (`identity.py:623-631`). Because icons can still be
mid-animation when the time closes, the reader keeps a **per-field best-score
consensus across frames** (`merge_identity`, `identity.py:660`): correct reads
score ≈0.84–0.92 while unsettled / lookalike reads sit ≈0.75–0.82, so the
highest-scoring frame per field wins. The player name-strip override is
authoritative and never loses the consensus to a higher-scoring icon lookalike
(`identity.py:674-679`). A merged identity is surfaced only when every field
clears `identity_confident` (`min_score=0.84`, or a name-strip override with
ratio ≥0.9) (`identity.py:690`).

Localisation is the **fixed capture-card grid**, not a yellow-card search: the
lap-index probe finds each owner's lap-1 circle and the card box is a fixed
offset from it, so identity uses the *same* localisation as the times
(`identity.py:410-467`, `results.py:45`). Geometry is covered in full in §2.

---

## 2. Geometry — scenarios, card box, slots, and scale

Identity and time reading share **one** localisation model. The result card is
rendered by the capture card at a small, discrete set of positions; the whole
job of the geometry layer is to find *which* position and scale the card is at,
then place the category slots on it.

### 2.1 The scenario space

The reachable result screens span:

| dimension | values |
| --- | --- |
| lap count | 3 (normal) · 7 (Baby Park) |
| physical slot | top · bottom |
| outcome | WIN · LOSE · SOLO |
| footer y-offset | 0 · −30 (a new ghost / record shifts the footer up 30 px) |

Twelve cells are reachable and are frozen as fixtures (`test_scenarios.py`,
`scenarios.json`).

**Critical invariant: slot POSITION is decided by the top/bottom *physical*
slot, never by owner.** The owner→physical-slot mapping *flips* between lap
counts and outcomes — for a 7-lap WIN the player is on top and the ghost on the
bottom; for 3-lap the player is normally on top / ghost on bottom
(`results.py:170-178`). Because owner order is not fixed, the pipeline resolves
the **yellow player card** explicitly (the player card is the saturated-yellow
rectangle; owner-by-fill, `find_player_card`, `identity.py:368-389`, HSV gate
`(18,110,140)–(38,255,255)`) and the 7-seg reader swaps player/ghost field keys
when the resolved player slot is `top` (`ocr.py:808-810`). Assuming a fixed
owner order would read the ghost off the player's decode slot and return
garbage.

### 2.2 From frame to card box to slots (the position chain)

```
lap-1 circle y (probe)  ->  card box (_card_box)  ->  slot boxes (deploy_slot_boxes)
```

1. **`_LapIndexProbe`** (`results.py:45`) locates the owner's circled lap-1
   index. The '1' circle sits at a rock-stable x (`anchors.json`), so only its
   **y** is searched. The **player** circle (yellow-card background) is matched
   apart from the **ghost** circle (grey background), so owner *and* physical
   slot both fall out of a handful of template checks — no scan, no detector.
   - `_best_y` (`results.py:88`) does a coarse step-6 scan then a ±6 step-2
     refine, returning the exact y.
   - `_match_slot` (`results.py:106`) instead checks the **discrete** fixed slot
     positions `SLOT_CIRCLE_Y = {3: {top:208, bottom:441}, 7: {top:122,
     bottom:424}}` each at `_SLOT_OFFSETS = (0, -30)` (`results.py:68-69`) and
     returns `(corr, y, slot)`. This is what the scenario test and the swap
     logic use.

2. **`_card_box(yp, lap_count)`** (`identity.py:463-467`) builds the card
   rectangle from the probe y and fixed constants:
   ```
   x1, x2 = _CARD_X = (549, 1232)
   y1     = round(yp - _CARD_HEADER[k])       # k = 3 or 7
   y2     = y1 + _CARD_HEIGHT[k]
   _CARD_HEADER = {3: 78, 7: 59}              # identity.py:426
   _CARD_HEIGHT = {3: 227, 7: 298}            # identity.py:427
   ```
   The card box is a fixed offset from the lap-1 circle, so identity reuses the
   time reader's localisation. `_CARD_X`, heights and header were checked
   against the hand-labelled COCO ground truth (`identity.py:420-425`).

3. **`deploy_slot_boxes(laps, cw, ch)`** (`identity_matcher.py:555-562`) places
   each category slot inside the detected card. See §2.3–§2.4.

**The y-layout {0, −30} sweep and early-exit.** The probe gives the exact shift
directly, so the y-layout sweep is only a *fallback*. `read()` first computes the
shift from the player lap-1 circle; only when the circle is not clean enough
(mid-animation / partial fade) does it fall back to the candidate sweep
`Y_SHIFT_CANDIDATES = {3: (0, 30, 236), 7: (0, -32, 304)}` (`results.py:167`),
where the lap sum decides which hypothesis was right. In the 7-seg reader the
same idea appears as `capture_card_y_layout="auto"` over `{0, −30}`: it tries the
**race-preferred** layout first (3-lap → native y=0, 7-lap → message-bar y=−30)
and stops as soon as the read fully closes, halving per-frame template matching
on the happy path (`ocr.py:777-796`).

### 2.3 The DB detection methodology (position + size)

Slots come straight from the Clean Assets `detection` block. The formula, verbatim
from `deploy_slot_boxes` (`identity_matcher.py:558-562`):

```
slot_top_left = anchor.offsets[lapmode][kind]      # in deploy pixels
slot_size     = boxSizes[kind]                      # in deploy pixels
```

then each is scaled into card pixels (§2.4). The actual DB values:

**`boxSizes`** (deploy px):

| kind | size |
| --- | --- |
| characters | 48 × 48 |
| bodies | 80 × 50 |
| tires | 80 × 50 |
| gliders | 80 × 50 |
| flags | 55 × 38 |

**`anchor.offsets`** (deploy px, top-left relative to the timetrail box):

| kind | 3-lap | 7-lap | shifts with lap mode? |
| --- | --- | --- | --- |
| characters | (21, 9) | (21, 9) | **no** |
| bodies | (43, 61) | (43, 97) | yes |
| tires | (43, 113) | (43, 149) | yes |
| gliders | (43, 164) | (43, 200) | yes |
| flags | (388, 14) | (388, 14) | **no** |

The character icon sits in the header row and the flag in the top strip, so
neither moves when the taller 7-lap card pushes the body/tyre/glider rows down;
the three vehicle rows do shift. `KIND_GROUP` maps the reader's kind names to DB
groups (`identity_matcher.py:546`): `character→characters`, `kart→bodies`,
`wheel→tires`, `glider→gliders`, `flag→flags`. `alphaThreshold=0.15` binarises
the reference alpha into the match mask (`identity_matcher.py:128`,
`database.json`).

### 2.4 Scale relationship: template ↔ slot

There are **two independent levels of scaling**.

**(a) Geometric slot scaling from card size.** Templates and offsets are authored
at a canonical *deploy* card size:

```
DEPLOY_CARD = {"3laps": (682.0, 227.0), "7laps": (682.0, 297.4)}   # identity_matcher.py:549
```

`deploy_slot_boxes` scales every offset and box size by the ratio of the
*detected* card size to the deploy reference:

```
x = offs[g][0] / dw * cw      y = offs[g][1] / dh * ch
w = sizes[g][0] / dw * cw     h = sizes[g][1] / dh * ch
```

where `(cw, ch)` is the actual on-screen card size and `(dw, dh) =
DEPLOY_CARD[laps]`. So the crop tracks the on-screen card size: a slightly larger
or smaller detected card scales all five slots proportionally.

**(b) The matcher's own fine scale + position search.** On top of the geometric
placement, `identify_crop_search` runs its own ±`search`-px position search
(§3), and can optionally sweep template scale candidates (`scales=...`, default
off, `identity_matcher.py:673-702`). The 7-seg OCR likewise searches template
scale per slot (`template_scale_mode="slot_scale_float"`, x 0.85–1.0, y
0.85–1.2, step 0.05, `ocr.py:103-107`). Level (a) gets the slot to roughly the
right place and size from card geometry; level (b) absorbs the residual few-pixel
and sub-scale error.

**Canonical 7-seg slot sizes** (shared grid, for reference): total digits 22 × 33
(punctuation slots 2 and 5: 8 × 33); lap digits 19 × 27 (punctuation: 7 × 27)
(`_canonical_segment_slot_size`, `ocr.py:161-165`).

### 2.5 Hand-calibrations and bypasses that affect geometry

- **Flag box override.** The DB flag box (55 × 38 @ (388, 14)) is replaced by a
  hand-corrected `_FLAG_BOX = (388.0, 15.0, 54.0, 36.0)`, deploy-scaled like any
  other slot (`identity.py:455`, applied `identity.py:531-535`). The flag slot is
  2–3 px roomier than the flag, so the crop is inset a further 2 px each side
  before matching (`identity.py:616`).

- **Per-(lap × physical-slot × field) Y calibration.** The top and bottom result
  cards render on slightly different sub-pixel grids and the 7-lap card has a
  taller header, so the DB offsets land a few px off per slot. `_SLOT_Y_CAL`
  (`identity.py:438-443`) adds a measured per-field nudge (e.g. 3-lap bottom
  character +2.5 px, 7-lap bottom kart −3.0 px). The physical slot is read from
  the lap-1 circle y against `_SLOT_MID = {3: 320, 7: 258}` (`identity.py:444`,
  applied `identity.py:538-544`). Baking these lifted player identity 41→45/48
  with the time test and reference video unchanged (`identity.py:429-437`). Flags
  carry no nudge — they do not shift with lap mode.

- **`register_card` bypass.** `register_card` (`identity_matcher.py:580`) is an
  edge-NCC template re-alignment built for the *warped* camera / phone path,
  where the card has residual translation and anisotropic scale. On the **fixed
  capture-card grid** it is *harmful*: it re-aligns the already-correct grid
  against a card template and adds residual (measured net −4 cards on the 12
  scenarios). `_read_card` therefore hard-codes the identity transform
  `reg = {dx:0, dy:0, sx:1, sy:1, score:1, fallback:False}` and never calls it
  (`identity.py:518-527`). The lookalike drift that used to flip King Boo↔Metal
  Mario and Monster↔Slim came from `register_card`, not from the card box.

- **7-seg `SEGMENT_OFFSETS`.** The time reader applies proven per-slot integer
  pixel nudges before the fixed-size normalize (`ocr.py:73-94`), with dedicated
  handling for the punctuation slots (indices 2 and 5). These are geometry
  calibration for the digit grid, ported verbatim from the winning workflow.

### 2.6 Why the scenarios are the validation

The 12 scenarios exist precisely to prove the **position + scale** geometry holds
across every `top/bottom × lap-count × win/lose/solo × offset` combination:
`test_scenarios.py` asserts the probe finds the right slot and offset and that
the real OCR returns the lap-sum-closing time, accepted, for all 12. The identity
self-audit (§4) then composites every reference icon **into these same
calibrated slots** and checks it reads itself back. The scale/position geometry
and the matcher audit are two halves of the same guarantee: the geometry puts the
crop where the icon is, the audit proves the icon is then read correctly.

---

## 3. The core matcher

`identify_crop_search(image, box, group, *, subset_ids, search=6, gain_correct,
topk, scales)` (`identity_matcher.py:673`) is the single entry point
`_read_card` calls for every slot.

**Masked-RGB score.** The score is `1 − mean|ΔRGB|` over the **opaque** reference
pixels only, matched in RGB (`_scores`, `identity_matcher.py:311-318`;
`score = 1 − Σ(|rgb−q|·mask)/(masksum·3)`). The card background under transparent
template pixels never counts, so a translucent icon on a busy card still scores
on its own pixels.

**Internal ±search-px position search.** A first vectorised `identify_crop` on the
nominal box ranks candidates; only the top-3 then do a masked `TM_SQDIFF`
position search in a ±`search`-px window, and `identify_crop` re-runs on the
repositioned crop (same score/margin semantics), iterating up to twice to
converge (`identity_matcher.py:703-757`). `_read_card` calls it with **`search=1`**
for character/kart/wheel/glider and **`search=2`** for flags (§4).

**Pooled gain-normalisation — and its failure mode.** Before scoring, the query
is normalised to the mean brightness of the **whole candidate pool**:
`gain = clip(ref_mean / query_mean, 0.6, 1.8)`, applied globally
(`_gain_normalize`, `identity_matcher.py:321-329`; pooled variant in
`identify_crop_search`, `identity_matcher.py:722-726`). This tames ghost dimming
and colour cast without changing colour ratios — but it normalises to the *pool*
mean, so it **under/over-brightens outlier-brightness templates**. A near-white
icon (King Boo, white flags, the bright tan Button tyre) has a high crop mean, so
the pooled gain *floors* toward 0.6 and washes the icon toward mid-grey; the
masked-RGB then no longer separates it and the true reference falls out of the
top ranks. This one mechanism is the **root cause behind several per-category
discriminators** (§4) and is also what made the old grey-200 self-audit
manufacture false clusters (fixed by realistic backgrounds, §4).

**Lab hue refinement + achromatic guard + family/sibling logic.** These live in
`identify_crop` (`identity_matcher.py:332-508`):

- *Achromatic-winner guard* (`identity_matcher.py:364-391`): a colourless
  template (masked saturation ≤0.06, e.g. Metal Mario) may not win over a clearly
  **coloured** crop (crop saturation ≥0.12, computed excluding the card-yellow
  hue band so the yellow card bleeding through the mask cannot fake saturation).
  It re-orders to the best chromatic candidate — but only within a 0.02 delta, so
  a genuinely colourless winner (Cloud Balloons) that wins by >0.02 is kept.
- *Family-external margin* (`identity_matcher.py:396-406`): a runner-up of the
  same colour family does not contest identity (colour is decided separately by
  hue), so identity margin is measured against the best candidate *outside* the
  family.
- *Family colour-variant refinement* (`identity_matcher.py:408-453`): for
  character variants (Yoshi colours etc.) the colour variant is picked by the
  **Lab hue angle** on diagnostic pixels (gain- and offset-robust), with |ΔRGB|
  as fallback for achromatic variants.
- *Sibling pair* (villager m/f, `identity_matcher.py:454-495`): shape-identical,
  hair-colour only; the hue angle plus a shape-evidence veto (the female-only bun
  region) decides, and only on a ≥8° angle margin.

**`parts_subset_for_character`** (`identity_matcher.py:511-521`): in production
the body/tyre/glider pool is restricted to **one colour variant per base part**,
chosen with certainty from the recognised character's `relatedCharacterIds` /
`relatedCharacterVariantIds`. This is why the self-audit only counts *cross-base*
collisions for bodies/gliders (§4): a template losing to a different colour of
the *same* base part is benign because that rival is never in the same subset.

---

## 4. Per-category methodology

For each category: the base read call exactly as `_read_card` invokes it, which
image it reads, and the discriminator(s) with exact gates.

All non-flag categories read the **saturation-restored `work`** image. For the
ghost owner, the card region is saturation-restored before matching
(`_saturation_restore`, `identity.py:392-400`: when mean saturation < 80, boost
by `min(2.0, 90/meanSat)`) because ghost dimming crushes saturation and lets
colourless lookalikes win (APK v145 fix, `identity.py:551-555`). The player owner
reads the pristine `bgr` (no restore needed). **Flags always read the pristine
`bgr`** regardless of owner (see §4.5).

### 4.1 Character

Base read (`identity.py:570`):
```
identify_crop_search(work, cbox, "characters", search=1, topk=8)
```
Then `_char_achromatic_rerank` (`identity.py:571`), then — for the player only —
the name-strip override (`identity.py:572-575`): the yellow player card shows the
character *name*, and a fuzzy match ≥0.78 overrides the icon read
(`_name_strip_override`, `identity.py:505-515`).

**`_char_achromatic_rerank`** (`identity.py:41-91`). Recovers a bright *chromatic*
character (King Boo) that a colourless one (Metal Mario) beats only because of
pooled-gain washing (§3).
- **Gate:** fires only when the whole-box winner is **achromatic**
  (`g["sat"][winner] > 0.06` → return unchanged), a natural extension of the
  achromatic guard, so chromatic winners (all Yoshi variants) are never touched.
- **Near-tie window:** candidates within `margin=0.10` of the top score.
- **Mechanism:** re-score each candidate with its **own per-template gain**
  (`gain = clip(ref_mean_i / query_mean, 0.6, 1.8)`) instead of the pooled gain;
  take the best. Measured: King Boo 0.74 in-pool vs 0.885 own-gain.

### 4.2 Body / kart

Base read only, **no discriminator** (`identity.py:579-583`):
```
subset = parts_subset_for_character(char_id, "bodies")
identify_crop_search(work, wbox, "bodies", subset_ids=subset, search=1, topk=8)
```
The `cat_cruiser` / `25_silver_arrow` near-tie is a documented audit-jitter edge
(the audit's 1 cross-base misrank, §4.6): at production alignment it reads
correctly as #1; only the synthetic-jitter composite flips it.

### 4.3 Tire / wheel

Base read (`identity.py:583`), then two discriminators (`identity.py:584-586`):
```
identify_crop_search(work, wbox, "tires", search=1, topk=8)
-> _tire_disambiguate
-> _tire_button_rescue
```

**`_tire_disambiguate`** (`identity.py:94-153`). The masked-RGB score is dominated
by the dark tyre body that Monster / Slim / Ancient / Triforce share, so the
decisive **hub** is a tiny pixel fraction and the top-2 land within ~0.005,
flipping per scenario.
- **Gate:** top candidates within `margin=0.03` of the top score (a genuine
  near-tie).
- **Mechanism:** re-score just the tied candidates on their **disagreement
  pixels** — the shared-mask region (mask mean ≥0.8) where the candidate
  templates differ most (`diag_pct=60`th percentile of per-pixel std, ≥`min_diag=8`
  pixels) — letting the hub decide. Fixes Monster and Triforce misreads.

**`_tire_button_rescue`** (`identity.py:156-229`). The Button tyre (Knopen: a
bright tan wooden disc with a red X) is buried at ~rank 11 because its small,
bright mask is washed by the pooled gain, and it never reaches
`_tire_disambiguate`'s near-tie window. This mirrors `_flag_white_rerank`'s
full-pool recovery.
- **Gate 1 (signature):** over Button's *own* mask region the query mean
  brightness ≥ `bright_min=0.42` **and** warmth `R−B ≥ warm_min=0.17`. Every dark
  confusable fails this (their brightness 0.24–0.38 vs Button's 0.44–0.46); only
  the genuinely bright Sponge / Cushion also pass.
- **Gate 2 (own-gain #1):** re-score the **full** tyre pool each with its own
  per-template gain (the King-Boo mechanism) and flip to Button **only** when
  Button is the own-gain #1 by ≥ `flip=0.02` over the whole-box winner. Own-gain
  never ranks Button #1 for a non-Button query (incl. Sponge / Cushion, which
  own-gain-win themselves), so a wrong flip is provably impossible.

### 4.4 Glider

Base read only, clean — no discriminator (`identity.py:579-583`):
```
subset = parts_subset_for_character(char_id, "gliders")
identify_crop_search(work, wbox, "gliders", subset_ids=subset, search=1, topk=8)
```

### 4.5 Flag

Read from the **pristine `bgr`**, never the ghost's saturation-restored `work`
(`fsrc = bgr`, `identity.py:595`): sat-restore is tuned for dimmed character
avatars and drives an already-saturated flag's colours to the clip ceiling,
rotating the white regions — which pushed a Union Jack out of the top-40
candidates (`identity.py:588-594`).

A **no-nationality guard** runs first (`identity.py:596-611`): a profile without a
flag leaves the slot as flat card background. Real flags have strong internal
contrast; the guard computes per-channel spatial std over the crop and rejects
the slot as `flag=None` when the mean channel std < 50 (real flags score 84–89, an
empty slot 2–25).

Base read (`identity.py:617`), then two discriminators:
```
fbox = (ox+fx+2, oy+fy+2, fw-4, fh-4)     # 2px inset
identify_crop_search(bgr, fbox, "flags", search=2, topk=10)
-> _flag_disambiguate
-> _flag_white_rerank
```
`search=2` (not the old 5) because the flag box is hand-calibrated
(`identity.py:612-616`).

**`_flag_disambiguate`** (`identity.py:256-307`). On the small (54×36) translucent
flag crop a flat mean-RGB ties every red-ish flag and throws away *where* the
colours sit (the Union Jack scored behind Morocco, not even top-3).
- **Gate:** top flags within `margin=0.06`.
- **Mechanism:** re-score the tied candidates on a **4×6 colour-position grid**
  (`_FLAG_GRID`, `identity.py:232`) of masked mean colours, and flip to the grid
  winner **only** when it beats the whole-box winner's grid score by ≥ `flip=0.04`.
  The decisiveness gate keeps genuinely-close reads on their whole-box answer (a
  NL crop with a card-yellow strip bleeding in still reads NL, never India).

**`_flag_white_rerank`** (`identity.py:310-359`). Recovers a mostly-white / pale
flag (Japan, South Korea, Cyprus, Israel) that pooled-gain washing drops out of
the candidate set **entirely** — not just a near-tie — so `_flag_disambiguate`
cannot help.
- **Gate:** the query crop is mostly white, mean saturation ≤ `sat_max=0.35`. The
  in-game flags that actually appear are **not** (NL/GB/DE/FR sit at 0.44–0.57),
  so the gate never fires on them.
- **Mechanism:** re-score the **full** flag pool on the 4×6 colour-position grid
  (reliable pool-wide: self #1 for every flag) and flip to the grid winner only
  when it beats the whole-box winner's grid score by ≥ `flip=0.05`.

Every discriminator is scoped to its field; the matcher core is untouched, and
each re-runs `identify_crop_search(..., subset_ids=[winner], search=1)` on its
chosen id so the returned score / variant logic stays consistent with the normal
path.

### 4.6 Self-audit results (production read path)

Numbers from running the audits on the current tree (2026-07-25). Rank-1 counts
are total; the meaningful figure for bodies/gliders is **cross-base misranks**
(same-base colour-variant collisions are collapsed by
`parts_subset_for_character` in production and are benign).

**`_identity_self_audit.py`** (each reference composited into its calibrated
3-lap slot, 1px jitter; realistic per-category backgrounds char=180, kart=128,
wheel=125, glider=162):

| category | pool | rank-1 CLEAN | rank-1 WASHED | cross-base misranks (CLEAN) |
| --- | --- | --- | --- | --- |
| character | 79 | 79/79 | 79/79 | **0** |
| kart (bodies) | 254 | 223/254 | 211/254 | 1 (`cat_cruiser`→`25_silver_arrow`) |
| wheel (tires) | 22 | 22/22 (whole-box 21 → +disc 22) | 21/22 | **0** |
| glider | 62 | 56/62 | 55/62 | **0** |

The tyre discriminators visibly do their job: CLEAN whole-box 21/22 → 22/22 after
the discriminators, with **zero** correct reads flipped. The single kart cross-base
miss is the documented `cat_cruiser`/`25_silver_arrow` audit-jitter edge that reads
correctly at production alignment.

**`_flag_self_audit.py`** (110 MK8 flags into the calibrated 54×36 ghost flag
slot, 1px jitter):

| pass | whole-box | + discriminator |
| --- | --- | --- |
| CLEAN | 103/110 | **110/110** |
| WASHED (wash=0.12) | 101/110 | 108/110 |

Discriminator **broke zero** correct whole-box reads. The colour-position
discriminators recover all 7 CLEAN whole-box misses to a perfect 110/110.

**Verdict: every category has clear correct winners on the real production path.**

---

## 5. Known residuals / confusable pairs (the honest floor)

The audits surface genuinely tight lookalikes. Status is honest about *resolved*
vs *accepted*:

- **Character colour-variant siblings** — *accepted, benign.* Thin CLEAN wins
  like Yellow Yoshi > Orange Yoshi (0.0021), Rosalina > Metal Mario (0.0146),
  White Shy Guy > Pink Shy Guy (0.0155). These are correct #1 reads with a small
  margin; colour variants are resolved separately by hue, and the player
  character is additionally pinned by the name strip.

- **Flag risky pairs** — *handled by the grid discriminators; residual thinness
  accepted.* The CLEAN thin-win pairs are Chad/Romania (0.0004),
  El Salvador/Nicaragua (0.0022), Morocco/Vietnam (0.006), Bolivia/Ghana (0.0093),
  Ireland/Mexico (0.0127), Albania/Morocco (0.0131), Australia/New Zealand
  (~0.015), Paraguay/Netherlands (0.0171), Portugal/Mali (0.0183),
  Romania/Moldova (0.0193). They read correctly as #1; the 4×6 colour-position
  grid is what keeps them separated. These pairs are legitimately close, so the
  flag audit is reported, not a hard gate.

- **Tyre {button, slim, monster, ancient} cluster** — *button now resolved,* by
  `_tire_button_rescue`; Monster/Triforce by `_tire_disambiguate`. Residual thin
  wins remain in the audit (Sponge > Metal 0.0123, Mini > Monster ~0.018), read
  correctly.

- **Body `cat_cruiser` / `25_silver_arrow`** — *accepted audit-jitter edge.* The
  only cross-base misrank in the whole body pool; reads correctly (#1) at
  production alignment, only the synthetic ±1px jitter composite flips it.

---

## 6. Validation gate

Every change to identity must keep this green **and** byte-identical, and every
discriminator must fire only on genuine near-ties and flip **zero** correct reads
(`broke` must stay empty in both audits — verified above):

| gate | command | expected |
| --- | --- | --- |
| identity scorer | `python livetrial/tests/_id_scorer.py` | PLAYER **48/48**, GHOST **24/24** |
| scenario regression | `python livetrial/tests/test_scenarios.py` | **12/12** cells pass |
| reference video | `analyze.py` on `timetrials_tests.mp4` | byte-identical (times + identities) |

Current status (2026-07-25): PLAYER 48/48, GHOST 24/24, scenarios 12/12, both
self-audits show `broke = NONE`.
