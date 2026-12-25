"""Compare CO2 feature definitions in the original two-stage Tree pipeline."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

ROOT = Path("/workspace/carbonglobe-runs/podb-rtx6000-fusion-36h")
EXPERT = ROOT / "followup_b10_b11_20261107/expert_import"
LEGACY = EXPERT.parent / "B14_B15_Ensembles"
CACHE = ROOT.parent / "rtx6000ada-fp32-v1/data"
RAW = Path("/workspace/carbonglobe/data_global/glob_X_fea.npy")
AGES = np.array([1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500])
SCALE = np.array([10.90645, 3.39567], dtype=np.float32)
LEGACY_MIXED = np.arange(8, 247, 13)
ARMS = {
    "NO_CO2": [],
    "LAST_1Y": ["last_1y"],
    "CUM_ABOVE_YEAR1": ["cum_above_year1"],
    "MEAN_LAST_3Y": ["last_3y"],
    "MEAN_LAST_5Y": ["last_5y"],
    "MEAN_LAST_10Y": ["last_10y"],
    "FULL_CO2": ["pure_legacy_19"],
}
PARAMS = dict(
    objective="regression", metric="l2", learning_rate=0.05, num_leaves=63,
    max_bin=63, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    seed=20261105, device_type="gpu", gpu_use_dp=False, num_threads=2, verbosity=-1,
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def atomic_model(model, path, iteration):
    temp = path.with_suffix(".tmp")
    model.save_model(str(temp), num_iteration=iteration)
    os.replace(temp, path)


def site_rows(sites):
    return (sites[:, None] * len(AGES) + np.arange(len(AGES))).ravel()


def load_arrays():
    with np.load(ROOT / "data/split.npz") as split, np.load(EXPERT / "assets/rows.npz") as archived:
        train, valid = archived["train"], archived["validation"]
        for rows, name, count in [(train, "train", 48736), (valid, "validation", 5416)]:
            expected = site_rows(split[name])
            assert len(expected) == count * len(AGES)
            assert np.array_equal(np.sort(rows), np.sort(expected)), name
        assert np.intersect1d(train, valid).size == 0
    groups = np.load(CACHE / "train_groups.npy", mmap_mode="r")
    assert np.intersect1d(groups[train // len(AGES)], groups[valid // len(AGES)]).size == 0
    with np.load(EXPERT / "assets/empty_selected.npz") as archived:
        assert len(archived["rows"]) == 0
    initial = np.load(CACHE / "train_initial.npy", mmap_mode="r")
    targets = np.load(CACHE / "train_target.npy", mmap_mode="r")
    summary = np.load(LEGACY / "legacy_cache/train_summary.npy", mmap_mode="r")
    assert initial.shape == (54152, 15, 7) and targets.shape == (54152, 15, 2)
    assert summary.shape == (54152, 284)
    return train, valid, initial, targets.reshape(-1, 2), summary


def temporal19(month):
    year = month.mean(axis=2)
    time_axis = np.arange(40, dtype=np.float32) - 19.5
    return np.column_stack((
        month.mean(axis=(1, 2)), month.std(axis=(1, 2)),
        month.min(axis=(1, 2)), month.max(axis=(1, 2)),
        year @ time_axis / (time_axis @ time_axis),
        year[:, :10].mean(axis=1), year[:, -10:].mean(axis=1), month.mean(axis=1),
    ))


def prepare_co2(path):
    raw = np.load(RAW, mmap_mode="r")
    assert raw.shape == (54152, 40, 12, 136)
    co2 = np.empty((len(raw), 19), dtype=np.float32)
    dst = np.empty_like(co2)
    annual = np.empty((len(raw), 40), dtype=np.float32)
    for i in range(0, len(raw), 128):
        block = raw[i:i + 128]
        rows = slice(i, i + len(block))
        month = block[..., 8:32].mean(axis=-1, dtype=np.float32)
        co2[rows] = temporal19(month)
        dst[rows] = temporal19(np.asarray(block[..., 32], dtype=np.float32))
        annual[rows] = month.mean(axis=2)
    assert np.isfinite(co2).all() and np.isfinite(dst).all() and np.isfinite(annual).all()
    values = {f"last_{n}y": annual[:, -n:].mean(axis=1) for n in (1, 3, 5, 10)}
    values["cum_above_year1"] = (annual.astype(np.float64) - annual[:, :1]).sum(axis=1).astype(np.float32)
    np.savez(path, pure_legacy_19=co2, dst=dst, **values)


def matrix(rows, summary, initial, scaler, extras=None, arm=None):
    site, age = np.divmod(rows, len(AGES))
    own = initial[site, age]
    flat = np.column_stack((summary[site], own, np.log1p(AGES[age]).astype(np.float32)))
    flat = (flat - scaler["flat_median"]) / scaler["flat_scale"]
    if extras is not None:
        keep = np.ones(flat.shape[1], dtype=bool)
        keep[LEGACY_MIXED] = False
        parts = [flat[:, keep], extras["dst"][site]]
        parts.extend(extras[name][site] for name in ARMS[arm])
        flat = np.column_stack(parts)
    assert np.isfinite(flat).all()
    return np.ascontiguousarray(flat, dtype=np.float32), own[:, :2] / SCALE


def predict(model, x, base, iteration=None):
    return np.maximum(model.predict(x, num_iteration=iteration, num_threads=2).astype(np.float32) + base, 0)


def evaluate(out, rows, truth, prediction, oracle, metadata):
    error = np.square(prediction.astype(np.float64) - truth)
    oracle_error = np.square(oracle.astype(np.float64) - truth[:, 1])
    np.savez(out / "validation.npz", rows=rows, prediction=prediction, truth=truth, agb_oracle=oracle)
    result = dict(
        status="COMPLETE", **metadata, validation_rows=len(rows),
        height_mse=float(error[:, 0].mean()), agb_cascade_mse=float(error[:, 1].mean()),
        combined_mse=float(error.mean()), agb_oracle_mse=float(oracle_error.mean()),
        validation_sha256=sha(out / "validation.npz"),
        by_initial_age={
            str(age): dict(height_mse=float(error[rows % 15 == i, 0].mean()),
                           agb_cascade_mse=float(error[rows % 15 == i, 1].mean()))
            for i, age in enumerate(AGES)
        },
    )
    dump(out / "result.json", result)
    return result


def replay(out, arrays, scaler):
    import lightgbm as lgb
    _, valid, initial, target, summary = arrays
    x, base = matrix(valid, summary, initial, scaler)
    y = target[valid]
    weights = {s: EXPERT / "tree" / s / "weights.txt" for s in ("height", "agb")}
    models = {s: lgb.Booster(model_file=str(path)) for s, path in weights.items()}
    height = predict(models["height"], x, base[:, 0])
    agb = predict(models["agb"], np.column_stack((x, height)), base[:, 1])
    oracle = predict(models["agb"], np.column_stack((x, y[:, 0])), base[:, 1])
    pred = np.column_stack((height, agb))
    with np.load(LEGACY / "experts/TREE/validation.npz") as z:
        order = np.argsort(z["rows"])
        at = np.searchsorted(z["rows"][order], valid)
        assert np.array_equal(z["rows"][order][at], valid)
        reference = z["prediction"][order][at]
        np.testing.assert_allclose(pred, reference, rtol=3e-5, atol=2e-5)
        np.testing.assert_allclose(oracle, z["agb_oracle"][order][at], rtol=3e-5, atol=2e-5)
    out.mkdir()
    return evaluate(out, valid, y, pred, oracle, dict(
        arm="LEGACY_FROZEN", replay_max_abs_diff=float(np.abs(pred - reference).max()),
        stages={s: dict(best_iteration=m.current_iteration(), weights_sha256=sha(weights[s]))
                for s, m in models.items()},
    ))


def fit_stage(out, stage, rounds, x, vx, label, valid_label):
    import lightgbm as lgb
    started = time.monotonic()
    folder = out / stage
    folder.mkdir()
    best_score = float("inf")
    best_round = 0
    log = (folder / "history.jsonl").open("w", buffering=1)
    t = lgb.Dataset(x, label=label)
    v = lgb.Dataset(vx, label=valid_label, reference=t)

    def record(env):
        nonlocal best_score, best_round
        iteration = env.iteration + 1
        score = float(env.evaluation_result_list[0][2])
        if score < best_score:
            best_score, best_round = score, iteration
        state = dict(iteration=iteration, validation_residual_mse=score, best_iteration=best_round,
                     best_validation_residual_mse=best_score, seconds=time.monotonic() - started)
        log.write(json.dumps(state) + "\n")
        if iteration == 1 or iteration % 250 == 0:
            dump(folder / "progress.json", state)
            atomic_model(env.model, folder / "last.txt", iteration)

    try:
        model = lgb.train(PARAMS, t, num_boost_round=rounds, valid_sets=[v], callbacks=[record],
                          keep_training_booster=True)
    finally:
        log.close()
    atomic_model(model, folder / "last.txt", model.current_iteration())
    atomic_model(model, folder / "best.txt", best_round)
    best = lgb.Booster(model_file=str(folder / "best.txt"))
    assert best.current_iteration() == best_round
    result = dict(actual_iterations=model.current_iteration(), best_iteration=best_round,
                  best_validation_residual_mse=best_score, weights_sha256=sha(folder / "best.txt"),
                  last_sha256=sha(folder / "last.txt"), seconds=time.monotonic() - started)
    dump(folder / "result.json", result)
    return best, model, result


def run_arm(out, name, rounds):
    folder = out / name
    folder.mkdir()
    print(f"{name} START", flush=True)
    started = time.monotonic()
    train, valid, initial, target, summary = load_arrays()
    with np.load(EXPERT / "assets/tree_stats.npz") as stats, np.load(out / "co2_site_features.npz") as features:
        scaler, extras = dict(stats), dict(features)
    x, b = matrix(train, summary, initial, scaler, extras, name)
    vx, vb = matrix(valid, summary, initial, scaler, extras, name)
    y, v = target[train], target[valid]
    height, height_last, hr = fit_stage(folder, "height", rounds, x, vx, y[:, 0] - b[:, 0], v[:, 0] - vb[:, 0])
    hp = predict(height, vx, vb[:, 0])
    hl = predict(height_last, vx, vb[:, 0])
    vx_oracle = np.column_stack((vx, v[:, 0]))
    agb, agb_last, ar = fit_stage(folder, "agb", rounds, np.column_stack((x, y[:, 0])), vx_oracle,
                                 y[:, 1] - b[:, 1], v[:, 1] - vb[:, 1])
    ap = predict(agb, np.column_stack((vx, hp)), vb[:, 1])
    al = predict(agb_last, np.column_stack((vx, hl)), vb[:, 1])
    ao = predict(agb, vx_oracle, vb[:, 1])
    last_err = np.square(np.column_stack((hl, al)).astype(np.float64) - v).mean(axis=0)
    result = evaluate(folder, valid, v, np.column_stack((hp, ap)), ao, dict(
        arm=name, features=x.shape[1], stages=dict(height=hr, agb=ar), seconds=time.monotonic() - started,
        last_iteration_metrics=dict(height_mse=float(last_err[0]), agb_cascade_mse=float(last_err[1]),
                                    combined_mse=float(last_err.mean())),
    ))
    print(f"{name} COMPLETE combined={result['combined_mse']:.9f}", flush=True)
    return result


def summarize(out):
    fields = ("arm", "height_mse", "agb_cascade_mse", "combined_mse", "agb_oracle_mse")
    results = [json.loads(p.read_text()) for p in out.glob("*/result.json")]
    results.sort(key=lambda r: r["combined_mse"])
    dump(out / "results.json", results)
    with (out / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=5000)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    out = args.out
    if not 1 <= args.rounds <= 5000 or not 1 <= args.jobs <= len(ARMS):
        parser.error("rounds must be 1–5000 and jobs must be 1–7")
    out.mkdir(parents=True)
    arrays = load_arrays()
    import lightgbm
    dump(out / "contract.json", dict(
        arms=ARMS, rounds=args.rounds, jobs=args.jobs, params=PARAMS,
        lightgbm=lightgbm.__version__, numpy=np.__version__, source_sha256=sha(Path(__file__)),
        train_sites=48736, validation_sites=5416, ages=AGES.tolist(),
        site_split_sha256=sha(ROOT / "data/split.npz"), row_order_sha256=sha(EXPERT / "assets/rows.npz"),
        target_cache_sha256=sha(CACHE / "train_target.npy"),
        initial_cache_sha256=sha(CACHE / "train_initial.npy"),
        legacy_summary_sha256=sha(LEGACY / "legacy_cache/train_summary.npy"),
        original_scaler_sha256=sha(EXPERT / "assets/tree_stats.npz"),
        original_scaler_scope="preserved, unchanged for retained legacy non-CO2 columns",
        raw_file=str(RAW), raw_file_bytes=RAW.stat().st_size, co2_raw_channels=list(range(8, 32)),
        dst_raw_channel=32, pseudo_labels_used=0, ssp_used=False, training_labels="original Train90 only",
        co2_units="source-array units", annual_mean="arithmetic mean of 12 phase-averaged months",
        cumulative="signed sum of 40 annual means minus the site's year-1 mean, one-year steps",
        best_rule="minimum original validation residual MSE, AGB with true Height",
        primary_metric="mean of clipped Height and own-Height AGB normalized MSE",
    ))
    with np.load(EXPERT / "assets/tree_stats.npz") as z:
        replay(out / "LEGACY_FROZEN", arrays, dict(z))
    summarize(out)
    print("LEGACY_FROZEN replay verified", flush=True)
    prepare_co2(out / "co2_site_features.npz")
    print("CO2 and dst feature cache ready", flush=True)
    failures = {}
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_arm, out, arm, args.rounds): arm for arm in ARMS}
        for future in as_completed(futures):
            arm = futures[future]
            try:
                future.result()
            except Exception as error:
                failures[arm] = repr(error)
                print(f"{arm} FAILED {error!r}", flush=True)
            summarize(out)
    dump(out / "status.json", dict(status="FAILED" if failures else "COMPLETE", failures=failures))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
