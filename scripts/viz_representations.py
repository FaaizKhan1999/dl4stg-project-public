"""Representation maps (graph, grid, overlay, folds, interactive) on an OSM basemap.

    python scripts/viz_representations.py [--only graph grid overlay folds interactive]

Output: results/figures/representations/. Tiles are downloaded once and cached
(~/.cache/dl4stg_tiles, or $DL4STG_TILE_CACHE).
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.load import load_pilot  # noqa: E402
from src.viz.representations import MAPS, Ctx  # noqa: E402

OUT = REPO_ROOT / "results" / "figures" / "representations"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(MAPS))
    ap.add_argument("--single-column", action="store_true",
                    help="write 3.5 in wide versions (text >= 7 pt) to results/figures/report/")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cx = Ctx(load_pilot())
    g = cx.grid
    print(json.dumps({"grid": f"{g.H} x {g.W} = {g.H * g.W} cells", "occupied": int(g.cells["occupied"].sum()),
                      "empty_share": round(g.empty_share, 4),
                      "approach_graph_edges": cx.G.number_of_edges()}))
    if args.single_column:
        from src.viz.report_figs import REPRESENTATIONS
        for name, f in REPRESENTATIONS.items():
            print(f"{name} (1 col): {f(cx)}")
        return
    for name in args.only or MAPS:
        t = time.time()
        r = MAPS[name](cx, OUT)
        print(f"{name}: {time.time() - t:.1f}s {r or ''}")


if __name__ == "__main__":
    main()
