# CoCo SOURCE verification

This verifier checks the frozen SOURCE geometry profile on the two original development periods. It runs the archived trained runtime on the original physical windows and compares each output with independently stored reference artifacts from the historical run.

## Run the verification

Use Python 3.12 and the dependencies listed in [requirements.txt](requirements.txt). The tested machine used PyTorch 2.11.0+cu128 for CPU inference.

```bash
python -m pip install -r requirements.txt
python -B verify_source.py --release FROZEN_RUNTIME --source SOURCE_CSV_DIRECTORY --archive REFERENCE_SCORE_DIRECTORY
```

- `--release` points to the existing local folder with `RELEASE_MANIFEST.json`, the frozen inference runtime and the model assets.
- `--source` points to the two original May 2024 SOURCE metrics CSVs.
- `--archive` points to the historical SOURCE geometry result folder with `seed2025/DEV_SCORES.parquet`, `seed2026/DEV_SCORES.parquet` and `seed2027/DEV_SCORES.parquet`.
- Add `--seed 2025` for a single-fit verification. Supply the directories above through the project's existing access arrangements.

The verifier first checks SHA-256 fingerprints for the release manifest, every runtime asset, both CSVs and the selected archived reference files. It aligns endpoints, timestamps and labels. It then compares the four branch scores, fused score, fixed CAL threshold and binary alarms on consecutive batches of 96-point windows. Floating-point scores use a tight numerical tolerance, while labels and alarm decisions require exact agreement. It reports equal-period average precision, original-interval hits and pooled normal alarm occupancy to standard output.

## Interpretation

The score and alarm comparisons detect drift in the model or readout. The reported metrics quantify the reproduced behavior on development data. The three fits reuse the same two periods and events. Independent evaluation, other datasets and causal attribution of each component require separate protocols. Model artifacts, original observations and archived scores are supplied externally.
