"""Verify the frozen CoCo SOURCE release against its original DEV evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys

RELEASE_SHA = "2a0a06ba1781fa7351c860876489e0db7f16adc9114ea8065b7ba6d0b1b3c63b"
ARCHIVE_SHA = {
    2025: "ca42b19cb9775f065f61c07d862287a3d52299404933c3798cb484914da05d0d",
    2026: "a612968d2169d91ad499b1f261d8b205811c2b25d14c44f120c77e447a9a6e30",
    2027: "5e982d1f5357a325e43e14b6def82af60a1ce0666adfcee9d89f896a1633b6da",
}
PERIODS = (
    ("DEV_SCREEN", "13-05-2024_13-05-2024_metrics.csv", 8064,
     "ea379987debd9e69309367b01f7cecf8c8d8f970bc9162872a1e4daf60051fa1"),
    ("CROSS_WEEK_EXPOSED_DEV", "20-05-2024_20-05-2024_metrics.csv", 0,
     "a68847979d1ea8e2edd38871fab927a0804a2ee51697ffb3391513c55edaf01b"),
)


def check_hash(path, expected):
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def load_period(path, channels, start):
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(path)
    features = [c for c in frame if c not in {"time", "anomaly", "anomaly_load", "anomaly_fis"}]
    if features != channels:
        raise ValueError("SOURCE feature order differs from the frozen release")
    raw = frame[channels].to_numpy(np.float64)
    time = pd.to_datetime(frame["time"], utc=True).astype("int64").to_numpy() / 1e9
    gold = frame["anomaly"].to_numpy()
    if not np.isfinite(raw[start:]).all() or not np.all(np.diff(time[start:]) == 60):
        raise ValueError("Invalid observations or cadence within the declared period")
    if not np.isin(gold, [0, 1]).all():
        raise ValueError("Expected binary SOURCE labels")
    endpoints = np.arange(start + 95, len(raw))
    return raw, time, gold.astype(bool), endpoints


def run_period(runtime, period, expected, start):
    import numpy as np
    from sklearn.metrics import average_precision_score

    raw, time, gold, endpoints = period
    table = expected.set_index("ep", verify_integrity=True).sort_index()
    np.testing.assert_array_equal(table.index, endpoints)
    np.testing.assert_array_equal(table["timestamp"], time[endpoints])
    np.testing.assert_array_equal(table["gold"].to_numpy(bool), gold[endpoints])
    scores = []
    alarms = []
    for offset in range(0, len(endpoints), 64):
        batch = endpoints[offset:offset + 64]
        windows = raw[batch[:, None] + np.arange(-95, 1)]
        result = runtime.predict_raw(windows, channel_names=runtime.channels)
        archived = table.loc[batch]
        # Tight roundoff tolerance accommodates floating-point vendor libraries.
        for name in "RABC":
            np.testing.assert_allclose(result["branches"][name], archived[name], rtol=1e-10, atol=1e-10, err_msg=name)
        np.testing.assert_allclose(result["score"], archived["score"], rtol=1e-10, atol=1e-10, err_msg="fused score")
        np.testing.assert_allclose(result["tau"], archived["tau"], rtol=0, atol=1e-12, err_msg="CAL threshold")
        np.testing.assert_array_equal(result["alarm"], archived["alarm"])
        np.testing.assert_array_equal(result["alarm"], result["score"] > result["tau"])
        scores.extend(result["score"])
        alarms.extend(result["alarm"])
    labels = gold[endpoints]
    alarms = np.asarray(alarms, dtype=bool)
    normal = ~labels
    # Count full-label intervals overlapping the declared evaluation region.
    rising = np.diff(np.r_[0, gold.astype(np.int8), 0])
    starts = np.flatnonzero(rising == 1)
    stops = np.flatnonzero(rising == -1)
    intervals = [(a, b) for a, b in zip(starts, stops) if b > start]
    alarm_points = endpoints[alarms]
    return {
        "evaluated_endpoints": len(endpoints),
        "ap": float(average_precision_score(labels, scores)),
        "normal_endpoints": int(normal.sum()),
        "normal_alarm_points": int(np.count_nonzero(normal & alarms)),
        "original_intervals": len(intervals),
        "hits": sum(bool(np.any((alarm_points >= a) & (alarm_points < b))) for a, b in intervals),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True, help="Trusted local frozen_runtime directory")
    parser.add_argument("--source", type=Path, required=True, help="Directory containing the two original SOURCE CSVs")
    parser.add_argument("--archive", type=Path, required=True, help="Directory containing seed2025/DEV_SCORES.parquet and peers")
    parser.add_argument("--seed", choices=ARCHIVE_SHA, type=int, action="append", help="Repeat for multiple fits. Defaults to all three.")
    args = parser.parse_args()
    seeds = sorted(set(args.seed or ARCHIVE_SHA))
    args.release = args.release.resolve()
    check_hash(args.release / "RELEASE_MANIFEST.json", RELEASE_SHA)
    # The manifest pins the bytes before any external model code is imported.
    manifest = json.loads((args.release / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    for name, digest in manifest["files"].items():
        asset = (args.release / name).resolve()
        if not asset.is_relative_to(args.release):
            raise ValueError("Release asset is outside its directory")
        check_hash(asset, digest)
    for _, filename, _, digest in PERIODS:
        check_hash(args.source / filename, digest)
    for seed in seeds:
        check_hash(args.archive / f"seed{seed}/DEV_SCORES.parquet", ARCHIVE_SHA[seed])

    for env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[env_var] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.release))
    import pandas as pd
    import torch
    from release_runtime import ReleaseRuntime

    torch.set_num_threads(1)
    results = []
    for seed in seeds:
        model = ReleaseRuntime(args.release, "SOURCE", seed, "geometry")
        archived = pd.read_parquet(args.archive / f"seed{seed}/DEV_SCORES.parquet")
        frozen = archived[archived["model"] == "geometry_half"]
        if set(frozen["case"]) != {p[0] for p in PERIODS}:
            raise ValueError("Incorrect frozen geometry cohort")
        periods = [
            run_period(model, load_period(args.source / filename, model.channels, start),
                       frozen[frozen["case"] == case], start)
            for case, filename, start, _ in PERIODS
        ]
        result = {
            "seed": seed,
            "evaluated_endpoints": sum(p["evaluated_endpoints"] for p in periods),
            "equal_period_ap": mean(p["ap"] for p in periods),
            "normal_occupancy_pct": 100 * sum(p["normal_alarm_points"] for p in periods) / sum(p["normal_endpoints"] for p in periods),
            "interval_hits": sum(p["hits"] for p in periods),
            "original_intervals": sum(p["original_intervals"] for p in periods),
        }
        results.append(result)
        print(json.dumps(result), flush=True)
    summary = {
        "status": "PASS",
        "scope": "SOURCE exposed development, geometry profile",
        "evaluated_endpoints_across_fits": sum(r["evaluated_endpoints"] for r in results),
        "mean_ap": mean(r["equal_period_ap"] for r in results),
        "sample_sd_ap": stdev(r["equal_period_ap"] for r in results) if len(results) > 1 else None,
        "mean_interval_hits": mean(r["interval_hits"] for r in results),
        "mean_normal_occupancy_pct": mean(r["normal_occupancy_pct"] for r in results),
    }
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
