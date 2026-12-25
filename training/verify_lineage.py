from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent.parent


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def sha256(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def read_history(name):
    return [
        json.loads(line)
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main():
    sources = read_json("training/SOURCES_SHA256.json")
    for entry in sources:
        path = ROOT / entry["path"]
        assert path.stat().st_size == entry["bytes"], entry["path"]
        assert sha256(entry["path"]) == entry["sha256"], entry["path"]

    prepared = read_json("training/dnn/records/prepared.json")
    for name, expected in prepared["code_sha256"].items():
        assert sha256("training/dnn/source/" + name) == expected, name
    assert sha256("assets/dnn_stats.npz") == prepared["stats_sha256"]
    assert sha256("assets/coordinates.npz") == prepared["coordinate_sha256"]

    for arm, asset in [
        ("swish_coordinates", "coordinates.pt"),
        ("swish_control", "control.pt"),
    ]:
        folder = "training/dnn/records/" + arm + "/"
        network = read_json(folder + "network.json")
        result = read_json(folder + "result.json")
        history = read_history(folder + "history.jsonl")
        assert (
            sha256("assets/" + asset)
            == network["weight_sha256"]
            == result["weights_sha256"]
        )
        assert [row["epoch"] for row in history] == list(
            range(1, network["completed_epochs"] + 1)
        )
        best = min(history, key=lambda row: row["validation_mse"])
        assert best["epoch"] == network["best_validation_epoch"]
        assert best["validation_mse"] == network["best_validation_mse"]
        print(
            f"PASS: {arm}, {len(history)} logged epochs, selected epoch {best['epoch']}"
        )

    archived = read_json("training/catboost/records/archived_package_sha256.json")
    contract = read_json("training/catboost/records/CONTRACT.json")
    assert (
        sha256("training/catboost/source/catboost_co2_replacement.py")
        == archived["catboost_co2_replacement.py"]
    )
    assert (
        sha256("training/catboost/source/run_ablation.py")
        == contract["source_code_sha256"]
        == archived["run_ablation.py"]
    )
    for stage, asset in [("height", "cat_height.cbm"), ("agb", "cat_agb.cbm")]:
        folder = "training/catboost/records/" + stage + "/"
        result = read_json(folder + "result.json")
        history = read_history(folder + "history.jsonl")
        native = read_json(folder + "training/catboost_training.json")
        prefix = "CUM_ABOVE_YEAR1/" + stage + "/"
        assert (
            sha256("assets/" + asset)
            == result["best_sha256"]
            == archived[prefix + "best.cbm"]
        )
        for name in ["parameters.json", "result.json", "history.jsonl"]:
            assert sha256(folder + name) == archived[prefix + name], name
        assert [row["iteration"] for row in history] == list(
            range(1, result["actual_rounds"] + 1)
        )
        assert len(native["iterations"]) == result["actual_rounds"]
        best = min(history, key=lambda row: row["validation_residual_mse"])
        assert best["iteration"] == result["best_round"]
        assert best["validation_residual_mse"] == result["best_validation_residual_mse"]
        print(
            f"PASS: CatBoost {stage}, {len(history)} logged iterations, selected {best['iteration']} trees"
        )
    print(
        f"PASS: {len(sources)} archived files and four official checkpoint links verified"
    )


if __name__ == "__main__":
    main()
