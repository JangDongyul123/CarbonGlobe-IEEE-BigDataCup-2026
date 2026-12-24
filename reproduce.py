import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
import argparse, csv, hashlib, io, json, platform, sys, time, zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
AGES = np.array([1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500])
SCALE = np.array([10.90645, 3.39567], np.float32)
ARRAY_ARCHIVE = None
ARRAY_NAMES = [
    "dnn_train_x",
    "cat_train_x",
    "cat_validation_x",
    "dnn_test_x",
    "cat_test_x",
]
EXPECTED_SUFFIXES = [
    "pretrained_dnn_specialists_20261111/data/x.npy",
    "CUM_ABOVE_YEAR1/train_x.npy",
    "CUM_ABOVE_YEAR1/validation_x.npy",
    "environment90_twostage_20261111/data/test_x.npy",
    "CUM_ABOVE_YEAR1/test_x.npy",
]


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, v):
    Path(path).write_text(
        json.dumps(
            v,
            indent=2,
            ensure_ascii=False,
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item(),
        ),
        encoding="utf-8",
    )


def progress(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


class HashWriter:
    def __init__(self):
        self.h = hashlib.sha256()

    def write(self, b):
        self.h.update(b)
        return len(b)

    def flush(self):
        pass


def npy_sha(a):
    writer = HashWriter()
    np.save(writer, a, allow_pickle=False)
    return writer.h.hexdigest()


def check_array(name, a, expected, out, save):
    digest = npy_sha(a)
    result = dict(
        name=name,
        shape=list(a.shape),
        dtype=str(a.dtype),
        sha256=digest,
        original_sha256=expected,
        exact_original_npy=(digest == expected),
    )
    progress(f'ARRAY {name}: exact={result["exact_original_npy"]}')
    if save:
        folder = out / "arrays"
        folder.mkdir(exist_ok=True)
        np.save(folder / (name + ".npy"), a)
    if ARRAY_ARCHIVE is not None:
        with ARRAY_ARCHIVE.open("arrays/" + name + ".npy", "w", force_zip64=True) as f:
            np.save(f, a, allow_pickle=False)
    return result


def temporal19(month):
    year = month.mean(2)
    t = np.arange(40, dtype=np.float32) - 19.5
    return np.column_stack(
        (
            month.mean((1, 2)),
            month.std((1, 2)),
            month.min((1, 2)),
            month.max((1, 2)),
            year @ t / (t @ t),
            year[:, :10].mean(1),
            year[:, -10:].mean(1),
            month.mean(1),
        )
    )


def summary_block(x, ini):

    n = len(x)
    c = np.concatenate(
        [
            x[..., :8],
            x[..., 8:33].mean(-1, keepdims=True, dtype=np.float32),
            x[..., 33:129].reshape(n, 40, 12, 24, 4).mean(3, dtype=np.float32),
        ],
        -1,
    )
    annual = c.mean(2, dtype=np.float32)
    t = np.arange(40, dtype=np.float32) - 19.5
    trend = np.einsum("btc,t->bc", annual, t) / np.dot(t, t)
    context = np.concatenate(
        [(ini[..., :2] / SCALE).reshape(n, 30), x[:, 0, 0, 129:136]], 1
    )
    result = np.concatenate(
        [
            c.mean((1, 2)),
            c.std((1, 2)),
            c.min((1, 2)),
            c.max((1, 2)),
            trend,
            annual[:, :10].mean(1),
            annual[:, -10:].mean(1),
            c.mean(1).reshape(n, -1),
            context,
        ],
        1,
    )
    month = x[..., 8:32].mean(-1, dtype=np.float32)
    year = month.mean(2)
    cum = (year.astype(np.float64) - year[:, :1]).sum(1).astype(np.float32)
    dst = temporal19(np.asarray(x[..., 32], np.float32)).astype(np.float32)

    temp = x[..., 0].astype(float).mean(1) - 273.15
    prec = x[..., 1].astype(float).mean(1)
    return result, cum, dst, temp, prec


def npz_blocks(path, key, chunk=128):

    with zipfile.ZipFile(path) as z, z.open(key + ".npy") as f:
        version = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, version)
        assert (
            shape == (6171, 40, 12, 136)
            and not fortran
            and dtype == np.dtype("float32")
        )
        size = int(np.prod(shape[1:])) * dtype.itemsize
        for start in range(0, shape[0], chunk):
            n = min(chunk, shape[0] - start)
            data = f.read(n * size)
            assert len(data) == n * size
            yield start, np.frombuffer(data, dtype=dtype).reshape(n, *shape[1:]).copy()


def summarize(blocks, initial):
    n = len(initial)
    summary = np.empty((n, 284), np.float32)
    cum = np.empty(n, np.float32)
    dst = np.empty((n, 19), np.float32)
    temp = np.empty((n, 12))
    prec = np.empty((n, 12))
    for start, x in blocks:
        end = start + len(x)
        (
            summary[start:end],
            cum[start:end],
            dst[start:end],
            temp[start:end],
            prec[start:end],
        ) = summary_block(x, initial[start:end])
        if start % 4096 == 0:
            progress(f"RAW SUMMARY {start}/{n}")
    return dict(
        summary=summary, cum=cum, dst=dst, temp=temp, prec=prec, initial=initial
    )


def dnn_matrix(data, coords, stats, clip):
    ini = data["initial"]
    own = ini.reshape(-1, 7)
    raw = np.column_stack(
        (
            data["summary"].repeat(15, 0),
            own,
            np.tile(np.log1p(AGES).astype(np.float32), len(ini)),
        )
    )
    ix = np.array(clip["source_summary_indices"])[[1, 4]]
    lo = np.array(clip["summary_lower"], np.float32)[[1, 4]]
    hi = np.array(clip["summary_upper"], np.float32)[[1, 4]]
    assert ix.tolist() == [21, 60]
    raw[:, ix] = np.clip(raw[:, ix], lo, hi)
    x = np.column_stack(
        (
            (raw - stats["flat_median"]) / stats["flat_scale"],
            coords.repeat(15, 0) / np.array([90, 180], np.float32),
        )
    ).astype("float32")
    return x, own[:, :2] / SCALE


def tree_matrix(data, rows, stats):
    site, age = np.divmod(rows, 15)
    own = data["initial"][site, age]
    flat = np.column_stack(
        (data["summary"][site], own, np.log1p(AGES[age]).astype(np.float32))
    )
    flat = (flat - stats["flat_median"]) / stats["flat_scale"]
    keep = np.ones(292, bool)
    keep[np.arange(8, 247, 13)] = False
    x = np.column_stack((flat[:, keep], data["dst"][site], data["cum"][site]))
    return np.ascontiguousarray(x, dtype="float32"), own[:, :2] / SCALE


def climate_environment(temp, prec, latitude, known):
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    mid = np.cumsum(days) - days / 2
    delta = 0.409 * np.sin(2 * np.pi * mid / 365 - 1.39)
    dl = (
        24
        / np.pi
        * np.arccos(
            np.clip(-np.tan(np.deg2rad(latitude[:, None])) * np.tan(delta), -1, 1)
        )
    )
    tt = np.maximum(temp, 0)
    heat = np.sum((tt / 5) ** 1.514, axis=1)
    a = 6.75e-7 * heat**3 - 7.71e-5 * heat**2 + 0.01792 * heat + 0.49239
    pet = 16 * (10 * tt / np.maximum(heat[:, None], 1e-12)) ** a[:, None]
    hot = np.minimum(tt, 37.5)
    pet = np.where(tt > 26.5, -415.85 + 32.24 * hot - 0.43 * hot**2, pet)
    pet = np.maximum(pet, 0) * dl / 12 * days / 30
    valid = known & (pet.sum(1) > 1)
    ai = np.divide(prec.sum(1), pet.sum(1), out=np.full(len(prec), np.nan), where=valid)
    env = (ai < 0.65).astype(int) + 2 * (temp.mean(1) <= 0).astype(int)
    env[~valid] = -1
    return env


def write_csv(path, ids, pred):
    assert pred.shape == (185130, 2) and np.isfinite(pred).all() and (pred >= 0).all()
    with path.open("x", newline="", encoding="ascii") as f:
        w = csv.writer(f)
        w.writerow(["id", "height", "agb"])
        w.writerows((i, repr(float(h)), repr(float(a))) for i, (h, a) in zip(ids, pred))
    with path.open(newline="") as f:
        back = list(csv.DictReader(f))
    assert [r["id"] for r in back] == ids and len(set(ids)) == 185130
    np.testing.assert_array_equal(
        np.array([[float(r["height"]), float(r["agb"])] for r in back]), pred
    )
    return sha(path)


def cached_state(args, out):
    expected = json.loads((ROOT / "EXPECTED_INPUTS.json").read_text())
    z = zipfile.ZipFile(args.arrays_zip) if args.arrays_zip else None

    def read(name):
        if z:
            with z.open("arrays/" + name) as f:
                return np.load(io.BytesIO(f.read()), allow_pickle=False)
        return np.load(args.arrays_dir / name, allow_pickle=False)

    arrays = {}
    receipts = []
    for name, suffix in zip(ARRAY_NAMES, EXPECTED_SUFFIXES):
        progress("LOAD VERIFIED ARRAY " + name)
        a = read(name + ".npy")
        h = next(r["sha256"] for r in expected if r["source"].endswith(suffix))
        receipts.append(check_array(name, a, h, out, False))
        arrays[name] = a
    assert all(r["exact_original_npy"] for r in receipts)
    with read("context.npz") as ctx:
        ctx = dict(ctx)
    if z:
        z.close()
    split = np.load(ASSETS / "split_rows.npz")
    tr = split["train"]
    va = split["validation"]
    train = arrays.pop("dnn_train_x")
    nlo = train[tr].min(0).astype(float)
    nhi = train[tr].max(0).astype(float)
    vx = train[va].copy()
    del train
    train = arrays.pop("cat_train_x")
    tlo = train.min(0).astype(float)
    thi = train.max(0).astype(float)
    del train
    nx = arrays["dnn_test_x"]
    tx = arrays["cat_test_x"]
    tvx = arrays["cat_validation_x"]
    nb = ctx["nb"]
    tb = ctx["tb"]
    vb = ctx["vb"]
    tvb = ctx["tvb"]
    target = ctx["target"]
    env = ctx["env"]
    allowed = ctx["allowed"]
    known = np.load(ASSETS / "coordinates.npz")["known"].repeat(15)
    dump(
        out / "PREPROCESSING_VERIFICATION.json",
        dict(arrays=receipts, all_five_exact=True, mode="preserved_arrays"),
    )
    np.savez_compressed(out / "recomputed_environment.npz", env=env, eligible=allowed)
    return locals()


def main():
    global ARRAY_ARCHIVE
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--raw-root", type=Path)
    group.add_argument("--arrays-zip", type=Path)
    group.add_argument("--arrays-dir", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--save-arrays", action="store_true")
    ap.add_argument(
        "--pack-arrays",
        type=Path,
        help="Create a new ZIP with all five arrays and auxiliary context, without staging .npy files.",
    )
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    assert not (
        out / "004_CatBoost_CUM_ABOVE_YEAR1_Hard2_DNN_50_50.csv"
    ).exists(), "Use a fresh output directory."
    started = time.time()
    raw = args.raw_root
    for name, digest in json.loads((ROOT / "ASSETS_SHA256.json").read_text()).items():
        assert sha(ASSETS / name) == digest, name
    if args.arrays_zip or args.arrays_dir:
        assert not args.pack_arrays
        state = cached_state(args, out)
        if not args.prepare_only:
            infer(args, out, started, state)
        return
    if args.pack_arrays:
        ARRAY_ARCHIVE = zipfile.ZipFile(
            args.pack_arrays, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        )
    expected = json.loads((ROOT / "EXPECTED_INPUTS.json").read_text())
    hashes = {r["source"]: r["sha256"] for r in expected}

    def expected_hash(suffix):
        return next(v for k, v in hashes.items() if k.endswith(suffix))

    inputs = (
        [raw / "data_global/glob_X_fea.npy"]
        + [raw / "data_global" / f"glob_Y{a:03d}.npy" for a in AGES]
        + [raw / "public" / f"test_{s}.npz" for s in ["ssp126", "ssp585"]]
    )
    assert all(p.is_file() for p in inputs), "Missing raw inputs; see README."
    source = []
    for p in inputs:
        progress("RAW SHA " + p.name)
        source.append(dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p)))
    dump(out / "RAW_SOURCE_SHA256.json", source)
    initial = np.empty((54152, 15, 7), np.float32)
    target = np.empty((54152, 15, 2), np.float32)
    for j, age in enumerate(AGES):
        y = np.load(raw / "data_global" / f"glob_Y{age:03d}.npy", mmap_mode="r")
        assert y.shape == (54152, 41, 12, 7)
        initial[:, j] = y[:, 0, 0]
        target[:, j] = y[:, -1, 0, :2] / SCALE
        del y
    a = np.load(inputs[0], mmap_mode="r")
    assert a.shape == (54152, 40, 12, 136)
    train = summarize(
        ((s, np.array(a[s : s + 128], copy=True)) for s in range(0, len(a), 128)),
        initial,
    )
    del a
    coords = dict(np.load(ASSETS / "coordinates.npz"))
    ds = dict(np.load(ASSETS / "dnn_stats.npz"))
    ts = dict(np.load(ASSETS / "tree_stats.npz"))
    clip = json.loads((ASSETS / "co2_feature_mapping.json").read_text())["populations"][
        "baseline"
    ]
    split = np.load(ASSETS / "split_rows.npz")
    tr = split["train"]
    va = split["validation"]
    receipts = []
    nx, nb = dnn_matrix(train, coords["train"], ds, clip)
    receipts.append(
        check_array(
            "dnn_train_x",
            nx,
            expected_hash("pretrained_dnn_specialists_20261111/data/x.npy"),
            out,
            args.save_arrays,
        )
    )
    nlo = nx[tr].min(0).astype(float)
    nhi = nx[tr].max(0).astype(float)
    vx = nx[va].copy()
    vb = nb[va].copy()
    del nx, nb
    tx, tb = tree_matrix(train, tr, ts)
    receipts.append(
        check_array(
            "cat_train_x",
            tx,
            expected_hash("CUM_ABOVE_YEAR1/train_x.npy"),
            out,
            args.save_arrays,
        )
    )
    tlo = tx.min(0).astype(float)
    thi = tx.max(0).astype(float)
    del tx, tb
    tvx, tvb = tree_matrix(train, va, ts)
    receipts.append(
        check_array(
            "cat_validation_x",
            tvx,
            expected_hash("CUM_ABOVE_YEAR1/validation_x.npy"),
            out,
            args.save_arrays,
        )
    )
    del train, initial
    test_parts = []
    contract = json.loads((ASSETS / "dnn_preprocessing.json").read_text())
    for scenario in ["ssp126", "ssp585"]:
        path = raw / "public" / f"test_{scenario}.npz"
        with np.load(path) as z:
            ini = z["test_y0"]
        assert ini.shape == (6171, 15, 7)

        ini = (ini - np.array(contract["initial_offset"], np.float32)) / np.array(
            contract["initial_scale"], np.float32
        )
        test_parts.append(summarize(npz_blocks(path, "test_x"), ini))
    test = {k: np.concatenate([d[k] for d in test_parts]) for k in test_parts[0]}
    del test_parts
    xy = coords["test"].copy()
    known = coords["known"]
    xy[~known] = 0
    nx, nb = dnn_matrix(test, xy, ds, clip)
    receipts.append(
        check_array(
            "dnn_test_x",
            nx,
            expected_hash("environment90_twostage_20261111/data/test_x.npy"),
            out,
            args.save_arrays,
        )
    )
    tx, tb = tree_matrix(test, np.arange(185130), ts)
    receipts.append(
        check_array(
            "cat_test_x",
            tx,
            expected_hash("CUM_ABOVE_YEAR1/test_x.npy"),
            out,
            args.save_arrays,
        )
    )
    env = climate_environment(test["temp"], test["prec"], coords["test"][:, 0], known)
    allowed = ((env > 0) & known).repeat(15)
    known = known.repeat(15)
    del test
    dump(
        out / "PREPROCESSING_VERIFICATION.json",
        dict(
            arrays=receipts,
            all_five_exact=all(r["exact_original_npy"] for r in receipts),
            seconds=time.time() - started,
        ),
    )
    if not all(r["exact_original_npy"] for r in receipts):
        raise RuntimeError(
            "Preprocessing SHA mismatch: inference blocked; inspect audit."
        )
    np.savez_compressed(out / "recomputed_environment.npz", env=env, eligible=allowed)
    if ARRAY_ARCHIVE is not None:
        context = io.BytesIO()
        np.savez(
            context,
            target=target,
            nb=nb,
            tb=tb,
            vb=vb,
            tvb=tvb,
            env=env,
            allowed=allowed,
        )
        ARRAY_ARCHIVE.writestr("arrays/context.npz", context.getvalue())
        ARRAY_ARCHIVE.close()
        ARRAY_ARCHIVE = None
    if args.prepare_only:
        return
    infer(args, out, started, locals())


def infer(args, out, started, state):
    (
        nx,
        nb,
        tx,
        tb,
        vx,
        vb,
        tvx,
        tvb,
        tr,
        va,
        target,
        nlo,
        nhi,
        tlo,
        thi,
        known,
        allowed,
    ) = (
        state[k]
        for k in [
            "nx",
            "nb",
            "tx",
            "tb",
            "vx",
            "vb",
            "tvx",
            "tvb",
            "tr",
            "va",
            "target",
            "nlo",
            "nhi",
            "tlo",
            "thi",
            "known",
            "allowed",
        ]
    )
    import torch
    from torch import nn
    import catboost
    from catboost import CatBoostRegressor

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    class DNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(294, 256),
                nn.SiLU(),
                nn.Linear(256, 128),
                nn.SiLU(),
                nn.Linear(128, 64),
                nn.SiLU(),
                nn.Linear(64, 2),
            )

        def forward(self, x):
            return self.mlp(x)

    dnns = []
    for name in ["coordinates", "control"]:
        m = DNN().to(args.device)
        m.load_state_dict(
            torch.load(ASSETS / (name + ".pt"), map_location="cpu", weights_only=True),
            strict=True,
        )
        m.eval()
        dnns.append(m)
    cats = []
    for name in ["height", "agb"]:
        m = CatBoostRegressor()
        m.load_model(str(ASSETS / ("cat_" + name + ".cbm")))
        cats.append(m)

    @torch.inference_mode()
    def neural(m, x):
        return np.concatenate(
            [
                m(
                    torch.from_numpy(np.ascontiguousarray(x[s : s + 2048])).to(
                        args.device
                    )
                )
                .cpu()
                .numpy()
                for s in range(0, len(x), 2048)
            ]
        )

    def base_dnn(x, b, k):
        pred = np.empty((len(x), 2), np.float32)
        for flag, m in [(True, dnns[0]), (False, dnns[1])]:
            ix = np.flatnonzero(k == flag)
            if not len(ix):
                continue
            xx = x[ix].copy()
            if not flag:
                xx[:, -2:] = 0
            pred[ix] = np.maximum(neural(m, xx) + b[ix], 0)
        return pred

    def base_tree(x, b):
        h = np.maximum(
            cats[0].predict(x, thread_count=2).astype(np.float32) + b[:, 0], 0
        )
        a = np.maximum(
            cats[1].predict(np.column_stack((x, h)), thread_count=2).astype(np.float32)
            + b[:, 1],
            0,
        )
        return np.column_stack((h, a))

    progress("FROZEN BASELINE inference")
    tree_original = base_tree(tx, tb)
    dnn_original = base_dnn(nx, nb, known)
    original = 0.5 * (tree_original.astype(float) + dnn_original.astype(float))
    with (ASSETS / "sample_submission.csv").open(newline="") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    assert ids == [
        f"{s}_{i}_{a}" for s in ["ssp126", "ssp585"] for i in range(6171) for a in AGES
    ]
    filename = "004_CatBoost_CUM_ABOVE_YEAR1_Hard2_DNN_50_50.csv"
    digest = write_csv(out / filename, ids, original)
    expected = "42b44d82c785087e071e10e0fb09625844bfe47294f8bf732399a4a57e077c2a"
    assert (
        digest == expected
    ), "Output SHA mismatch; inspect numeric/runtime differences."
    progress("VALIDATION frozen weights")
    validation = 0.5 * (
        base_tree(tvx, tvb).astype(float)
        + base_dnn(vx, vb, np.ones(len(va), bool)).astype(float)
    )
    mse = ((validation - target.reshape(-1, 2)[va]) ** 2).mean(0)
    np.savez_compressed(
        out / "validation.npz",
        rows=va,
        prediction=validation,
        truth=target.reshape(-1, 2)[va],
    )
    dump(
        out / "COMPLETE.json",
        dict(
            status=(
                "RAW_TO_ORIGINAL_COMPLETE"
                if args.raw_root
                else "ARRAYS_TO_ORIGINAL_COMPLETE"
            ),
            new_training=False,
            processed_arrays_used_from_archive=0 if args.raw_root else 5,
            prediction_csv_inputs=0,
            preprocessing_all_five_exact=True,
            rows=185130,
            unique_ids=185130,
            finite=True,
            nonnegative=True,
            height_upper_cap=None,
            output_sha256=digest,
            exact_reference_sha256=(digest == expected),
            validation_mse=dict(height=mse[0], agb=mse[1], combined=mse.mean()),
            runtime=dict(
                python=sys.version,
                numpy=np.__version__,
                torch=torch.__version__,
                catboost=catboost.__version__,
                device=args.device,
                platform=platform.platform(),
            ),
            seconds=time.time() - started,
        ),
    )
    progress("COMPLETE " + digest)


if __name__ == "__main__":
    try:
        main()
    finally:
        if ARRAY_ARCHIVE is not None:
            ARRAY_ARCHIVE.close()
