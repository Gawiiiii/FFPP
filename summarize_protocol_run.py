import argparse
import csv
import statistics
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize protocol metrics and runtime.")
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--output_dir", default=None)
    return parser.parse_args()


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def load_verification(run_root):
    rows = read_csv(Path(run_root) / "verification" / "verification_summary.csv")
    return rows


def load_quality(run_root):
    rows = read_csv(Path(run_root) / "quality_metrics_fast_cv" / "quality_summary.csv")
    return rows


def load_fid(run_root):
    rows = read_csv(Path(run_root) / "fid_protocol" / "fid_summary.csv")
    return {row["metric"]: row["value"] for row in rows}


def load_runtime(run_root):
    values = []
    paths = sorted(Path(run_root).rglob("generation_times.csv"))
    for path in paths:
        for row in read_csv(path):
            if row.get("runtime_seconds"):
                values.append(float(row["runtime_seconds"]))
    if not values:
        return {}
    ordered = sorted(values)
    p95_index = max(0, int(0.95 * len(ordered)) - 1)
    return {
        "runtime_num_images": len(values),
        "runtime_total_seconds": sum(values),
        "runtime_mean_seconds": statistics.mean(values),
        "runtime_median_seconds": statistics.median(values),
        "runtime_min_seconds": min(values),
        "runtime_max_seconds": max(values),
        "runtime_p95_seconds": ordered[p95_index],
    }


def row_for_target(rows, target_name, fr_model):
    for row in rows:
        if row["target"] == target_name and row["fr_model"] == fr_model:
            return row
    return None


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, rows):
    with path.open("w") as handle:
        handle.write("| Metric | Value |\n")
        handle.write("| --- | ---: |\n")
        for row in rows:
            handle.write(f"| `{row['metric']}` | {row['value']} |\n")


def main():
    args = parse_args()
    run_root = Path(args.run_root)
    output_dir = Path(args.output_dir or run_root / "summary")
    output_dir.mkdir(parents=True, exist_ok=True)

    verification = load_verification(run_root)
    quality = load_quality(run_root)
    fid = load_fid(run_root)
    runtime = load_runtime(run_root)

    rows = []
    ver_avg = row_for_target(verification, "avg_fr_models", "avg")
    qual_avg = row_for_target(quality, "avg_fr_models", "avg")
    if ver_avg is not None:
        rows.extend(
            [
                {"metric": "verification_far_0.1", "value": ver_avg["verification_far_0.1"]},
                {"metric": "verification_far_0.01", "value": ver_avg["verification_far_0.01"]},
                {"metric": "verification_far_0.001", "value": ver_avg["verification_far_0.001"]},
            ]
        )
    if qual_avg is not None:
        rows.extend(
            [
                {"metric": "mse", "value": qual_avg["mse"]},
                {"metric": "psnr", "value": qual_avg["psnr"]},
                {"metric": "ssim", "value": qual_avg["ssim"]},
            ]
        )
    fid_value = fid.get("fid_vs_reference", fid.get("fid_vs_celeba_hq"))
    if fid_value is not None:
        rows.append({"metric": "fid_vs_reference", "value": fid_value})
    for key, value in runtime.items():
        rows.append({"metric": key, "value": f"{value:.6f}" if isinstance(value, float) else value})

    write_csv(output_dir / "summary.csv", rows)
    write_markdown(output_dir / "summary.md", rows)
    print(f"saved {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
