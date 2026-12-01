import argparse
import csv
import os
from pathlib import Path

CPU_THREAD_LIMIT = max(1, int(os.environ.get("CPU_THREAD_LIMIT", "1")))
for env_name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(env_name, str(CPU_THREAD_LIMIT))

import cv2
import numpy as np
from skimage.metrics import structural_similarity
from tqdm import tqdm

from utils.runtime_monitor import start_cpu_load_monitor


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fast CPU image quality metrics for WDP protocol outputs."
    )
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--source_dir", default="assets/datasets/CelebA-HQ")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--targets", nargs="+", default=["1", "2", "3", "4"])
    parser.add_argument(
        "--fr_models",
        nargs="+",
        default=["irse50", "ir152", "facenet", "mobile_face"],
    )
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def configure_runtime_threads():
    cv2.setNumThreads(CPU_THREAD_LIMIT)
    if hasattr(cv2, "ocl"):
        cv2.ocl.setUseOpenCL(False)


def protected_dir(run_root, target_choice, fr_model):
    return (
        Path(run_root)
        / f"target_{target_choice}"
        / f"holdout_{fr_model}"
        / "protected_images"
        / fr_model
        / str(target_choice)
    )


def list_images(directory, limit=None):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    paths = sorted(path for path in Path(directory).glob("*") if path.suffix.lower() in exts)
    if limit is not None:
        paths = paths[:limit]
    return paths


def source_for(source_dir, protected_path):
    for suffix in (".jpg", ".png", ".jpeg", ".bmp"):
        candidate = Path(source_dir) / f"{protected_path.stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def read_rgb_float(path, image_size):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[0] != image_size or image.shape[1] != image_size:
        image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return image.astype(np.float32) / 255.0


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    out = []
    for fr_model in sorted({row["fr_model"] for row in rows}):
        subset = [row for row in rows if row["fr_model"] == fr_model]
        total = sum(int(row["num_images"]) for row in subset)
        item = {"target": "avg_targets", "fr_model": fr_model, "num_images": total}
        for key in ("mse", "psnr", "ssim"):
            item[key] = sum(float(row[key]) * int(row["num_images"]) for row in subset) / total
        out.append(item)
    if out:
        item = {
            "target": "avg_fr_models",
            "fr_model": "avg",
            "num_images": sum(int(row["num_images"]) for row in out),
        }
        for key in ("mse", "psnr", "ssim"):
            item[key] = sum(float(row[key]) for row in out) / len(out)
        out.append(item)
    return out


def write_markdown(path, rows):
    with path.open("w") as handle:
        handle.write("| Target | FR model | N | MSE | PSNR | SSIM |\n")
        handle.write("| --- | --- | ---: | ---: | ---: | ---: |\n")
        for row in rows:
            handle.write(
                f"| {row['target']} | {row['fr_model']} | {row['num_images']} | "
                f"{float(row['mse']):.6f} | {float(row['psnr']):.3f} | "
                f"{float(row['ssim']):.6f} |\n"
            )


def main():
    args = parse_args()
    configure_runtime_threads()
    output_dir = Path(args.output_dir or Path(args.run_root) / "quality_metrics_fast")
    output_dir.mkdir(parents=True, exist_ok=True)
    start_cpu_load_monitor(str(output_dir), label="evaluate_quality")

    per_target = []
    per_image = []
    for target_choice in args.targets:
        for fr_model in args.fr_models:
            directory = protected_dir(args.run_root, target_choice, fr_model)
            protected_paths = list_images(directory, limit=args.limit)
            mses = []
            psnrs = []
            ssims = []
            missing = 0
            for protected_path in tqdm(protected_paths, desc=f"fast quality target {target_choice} {fr_model}"):
                source_path = source_for(args.source_dir, protected_path)
                if source_path is None:
                    missing += 1
                    continue
                source = read_rgb_float(source_path, args.image_size)
                protected = read_rgb_float(protected_path, args.image_size)
                mse = float(np.mean((protected - source) ** 2))
                psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
                ssim = float(
                    structural_similarity(
                        source,
                        protected,
                        channel_axis=2,
                        data_range=1.0,
                    )
                )
                mses.append(mse)
                psnrs.append(psnr)
                ssims.append(ssim)
                per_image.append(
                    {
                        "target": target_choice,
                        "fr_model": fr_model,
                        "image": protected_path.name,
                        "mse": mse,
                        "psnr": psnr,
                        "ssim": ssim,
                    }
                )
            row = {
                "target": target_choice,
                "fr_model": fr_model,
                "num_images": len(mses),
                "missing_sources": missing,
                "mse": float(np.mean(mses)),
                "psnr": float(np.mean(psnrs)),
                "ssim": float(np.mean(ssims)),
            }
            per_target.append(row)
            print(row)

    summary = per_target + aggregate(per_target)
    write_csv(output_dir / "quality_per_target.csv", per_target)
    write_csv(output_dir / "quality_per_image.csv", per_image)
    write_csv(output_dir / "quality_summary.csv", summary)
    write_markdown(output_dir / "quality_summary.md", summary)
    print(f"saved {output_dir / 'quality_summary.csv'}")


if __name__ == "__main__":
    main()
