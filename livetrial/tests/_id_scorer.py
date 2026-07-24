"""Identity scorer: per fixture x owner x field, match vs GT + top-3 diagnostics."""
from __future__ import annotations
import json, sys
from pathlib import Path
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from livetrial import identity as I  # noqa
from livetrial import identity_matcher as cam  # noqa

# GT: player character,kart,wheel,glider
PLAYER_GT = {
 "3lap_win_off0":  ("character.king_boo","body.standard_quad","tire.monster","glider.parafoil"),
 "3lap_win_off30": ("character.luigi","body.city_tripper","tire.roller","glider.parafoil"),
 "3lap_lose_off0": ("character.petey_piranha","body.circuit_special","tire.roller","glider.paraglider"),
 "3lap_lose_off30":("character.luigi","body.city_tripper","tire.roller","glider.parafoil"),
 "3lap_solo_off0": ("character.king_boo","body.standard_quad","tire.monster","glider.parafoil"),
 "3lap_solo_off30":("character.king_boo","body.standard_quad","tire.monster","glider.parafoil"),
 "7lap_win_off0":  ("character.toad","body.city_tripper","tire.leaf_tyres","glider.parafoil"),
 "7lap_win_off30": ("character.yoshi","body.city_tripper","tire.roller","glider.parafoil"),
 "7lap_lose_off0": ("character.king_boo","body.standard_quad","tire.monster","glider.parafoil"),
 "7lap_lose_off30":("character.lemmy","body.circuit_special","tire.triforce_tyres","glider.paraglider"),
 "7lap_solo_off0": ("character.king_boo","body.standard_quad","tire.monster","glider.parafoil"),
 "7lap_solo_off30":("character.toad","body.city_tripper","tire.leaf_tyres","glider.parafoil"),
}
# GT ghost: kart,wheel,glider only
GHOST_GT = {
 "3lap_win_off0":  ("body.sports_coupe","tire.normal","glider.super_glider"),
 "3lap_win_off30": ("body.teddy_buggy","tire.wooden","glider.peach_parasol"),
 "3lap_lose_off0": ("body.city_tripper","tire.roller","glider.parafoil"),
 "3lap_lose_off30":("body.landship","tire.wooden","glider.super_glider"),
 "7lap_win_off0":  ("body.buggybud","tire.normal","glider.super_glider"),
 "7lap_win_off30": ("body.city_tripper","tire.roller","glider.parafoil"),
 "7lap_lose_off0": ("body.city_tripper","tire.roller","glider.parafoil"),
 "7lap_lose_off30":("body.buggybud","tire.normal","glider.super_glider"),
}
FIELDS = ("character","kart","wheel","glider")

def match(got, base):
    if not got: return False
    return str(got).startswith(base) or I.cam._family_of(str(got)) == base or base_of(got)==base

def base_of(rid):
    # body_variant.standard_quad.025 -> body.standard_quad
    return I.cam._family_of(str(rid))

def lap_of(cell): return 7 if cell.startswith("7") else 3

def run():
    manifest = json.loads((HERE/"scenarios.json").read_text())
    reader = I.IdentityReader()
    pc = gc = pt = gt = 0
    lines = []
    for c in manifest:
        cell = c["cell"]; lc = c["lapCount"]
        img = cv2.imread(str(HERE/c["png"]))
        if img.shape[:2]!=(720,1280): img=cv2.resize(img,(1280,720))
        out = reader.read(img, lc, owners=("player","ghost"))
        p = out.get("player") or {}
        g = out.get("ghost") or {}
        gtp = PLAYER_GT[cell]
        for i,f in enumerate(FIELDS):
            got = (p.get(f) or {}).get("id")
            ok = match(got, gtp[i])
            pt += 1; pc += ok
            if not ok:
                sc = (p.get(f) or {}).get("score")
                lines.append(f"  P {cell:16} {f:9} got={str(got):40} want={gtp[i]:24} score={sc}")
        if cell in GHOST_GT and g:
            gtg = GHOST_GT[cell]
            for i,f in enumerate(("kart","wheel","glider")):
                got = (g.get(f) or {}).get("id")
                ok = match(got, gtg[i])
                gt += 1; gc += ok
                if not ok:
                    sc=(g.get(f) or {}).get("score")
                    lines.append(f"  G {cell:16} {f:9} got={str(got):40} want={gtg[i]:24} score={sc}")
        elif cell in GHOST_GT and not g:
            gt += 3
            lines.append(f"  G {cell:16} MISSING ghost read entirely")
    print("\n".join(lines))
    print(f"\nPLAYER identity: {pc}/{pt}")
    print(f"GHOST  parts:    {gc}/{gt}")
    return pc,pt,gc,gt

if __name__=="__main__":
    run()
