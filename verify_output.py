from pathlib import Path
import argparse, csv, hashlib, json, math

ROOT = Path(__file__).parent
p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
args = p.parse_args()
expected = json.loads((ROOT / "EXPECTED_OUTPUT.json").read_text())
f = args.output / expected["file"]
digest = hashlib.sha256(f.read_bytes()).hexdigest()
assert digest == expected["sha256"]
with f.open(newline="") as ff:
    r = csv.DictReader(ff)
    assert r.fieldnames == ["id", "height", "agb"]
    rows = list(r)
with (ROOT / "assets/sample_submission.csv").open(newline="") as ff:
    ids = [r["id"] for r in csv.DictReader(ff)]
assert len(rows) == len(set(x["id"] for x in rows)) == 185130
assert [x["id"] for x in rows] == ids
assert all(
    math.isfinite(float(x[k])) and float(x[k]) >= 0
    for x in rows
    for k in ["height", "agb"]
)
report = {
    "status": "PASS",
    "sha256": digest,
    "rows": len(rows),
    "official_order": True,
    "duplicates_missing": 0,
    "finite_nonnegative": True,
    "exact_reference_bytes": True,
}
(args.output / "OUTPUT_VERIFICATION.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
