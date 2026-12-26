"""Audit R3 summary metadata without loading any images."""
import csv
import json
from datetime import datetime
from pathlib import Path

results = Path(__file__).resolve().parents[1] / "results"
with (results / "pj36.csv").open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
ids = [r["product_id"] for r in rows]
times = [datetime.fromisoformat(r["utc"].replace("Z", "+00:00")) for r in rows]
if len(rows) != 48 or len(set(ids)) != 48 or times != sorted(set(times)):
    raise SystemExit("Expected 48 unique observations in increasing UTC order.")
synthetic = 0
for i, row in enumerate(rows):
    count = int(row["synthetic_after"])
    if count != (21 if i < 47 else 0) or int(row["frame"]) != i + synthetic:
        raise SystemExit(f"Unexpected timing at {ids[i]}")
    if (float(row["mask_iou"]) != 1 or float(row["ref_delta_deg"]) != 0
            or row["original_hash_match"] != "True"):
        raise SystemExit(f"Unexpected reference comparison at {ids[i]}")
    synthetic += count
test = json.loads((results / "heldout.json").read_text(encoding="utf-8"))
a, b, c = [ids.index(test[key]) for key in ("A", "withheld", "C")]
if not a < b < c or not 0 < test["common_fraction"] <= 1:
    raise SystemExit("Invalid held-out observation or overlap.")
total = len(rows) + synthetic
print(f"{len(rows)} reference matches + {synthetic} synthetic frames = {total} frames ({total/24:.3f} s)")
print(f"One withheld observation, {test['common_fraction']:.2%} common coverage")
print(f"MAE in DN | flow {test['mae_dn']:.2f} | blend {test['blend_mae_dn']:.2f}")
