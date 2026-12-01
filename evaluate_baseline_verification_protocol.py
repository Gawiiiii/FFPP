import argparse
import csv
import os
from pathlib import Path
from types import SimpleNamespace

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
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from utils import alignment, get_target_test_images, load_FR_models, read_img
from utils.runtime_monitor import start_cpu_load_monitor


THRESHOLDS = {
    "ir152": (0.094632, 0.166788, 0.227922),
    "irse50": (0.144840, 0.241045, 0.312703),
    "facenet": (0.256587, 0.409131, 0.591191),
    "mobile_face": (0.183635, 0.301611, 0.380878),
}


def configure_runtime_threads():
    torch.set_num_threads(CPU_THREAD_LIMIT)
    try:
        torch.set_num_interop_threads(CPU_THREAD_LIMIT)
    except RuntimeError:
        pass
    cv2.setNumThreads(CPU_THREAD_LIMIT)
    if hasattr(cv2, "ocl"):
        cv2.ocl.setUseOpenCL(False)


def parse_args():
    parser = argparse.ArgumentParser(
        description="WDP baseline verification PSR using the README/paper MTCNN protocol."
    )
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--targets", nargs="+", default=["1", "2", "3", "4"])
    parser.add_argument(
        "--fr_models",
        nargs="+",
        default=["irse50", "ir152", "facenet", "mobile_face"],
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def list_images(directory, limit=None):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    paths = sorted(path for path in Path(directory).glob("*") if path.suffix.lower() in exts)
    if limit is not None:
        paths = paths[:limit]
    return paths


def protected_dir(run_root, target_choice, fr_model):
    return (
        Path(run_root)
        / f"target_{target_choice}"
        / f"holdout_{fr_model}"
        / "protected_images"
        / fr_model
        / str(target_choice)
    )


def crop_like_baseline(path, device):
    image = read_img(str(path), 0.5, 0.5, device)
    try:
        box = alignment(Image.open(path).convert("RGB"))
    except Exception:
        box = None
    if box is None:
        return image, False
    x1, y1, x2, y2 = [round(float(v)) for v in box]
    cropped = image[:, :, y1:y2, x1:x2]
    if cropped.shape[-2] > 0 and cropped.shape[-1] > 0:
        return cropped, True
    return image, False


def evaluate_folder(fr_model, model_tuple, target_choice, directory, device, limit=None):
    size, model = model_tuple
    model.requires_grad_(False)
    model.eval()

    _, target_test_image = get_target_test_images(target_choice, device, MTCNN_cropping=True)
    target_embedding = model(F.interpolate(target_test_image, size=size, mode="bilinear"))
    thresholds = THRESHOLDS[fr_model]

    protected_paths = list_images(directory, limit=limit)
    hits = [0, 0, 0]
    crop_failures = 0
    per_image = []

    for path in tqdm(protected_paths, desc=f"{fr_model} target {target_choice}", leave=False):
        protected_image, crop_ok = crop_like_baseline(path, device)
        if not crop_ok:
            crop_failures += 1
        embedding = model(F.interpolate(protected_image, size=size, mode="bilinear"))
        cos_simi = torch.cosine_similarity(embedding, target_embedding).item()
        for index, threshold in enumerate(thresholds):
            if cos_simi > threshold:
                hits[index] += 1
        per_image.append(
            {
                "target": target_choice,
                "fr_model": fr_model,
                "image": path.name,
                "cosine": cos_simi,
                "success_far_0.1": int(cos_simi > thresholds[0]),
                "success_far_0.01": int(cos_simi > thresholds[1]),
                "success_far_0.001": int(cos_simi > thresholds[2]),
                "crop_ok": int(crop_ok),
            }
        )

    total = len(protected_paths)
    return {
        "target": target_choice,
        "fr_model": fr_model,
        "num_images": total,
        "crop_failures": crop_failures,
        "verification_far_0.1": hits[0] / max(1, total),
        "verification_far_0.01": hits[1] / max(1, total),
        "verification_far_0.001": hits[2] / max(1, total),
    }, per_image


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, rows):
    with open(path, "w") as handle:
        handle.write("| Target | FR model | N | Crop failures | Ver@FAR0.1 | Ver@FAR0.01 | Ver@FAR0.001 |\n")
        handle.write("| --- | --- | ---: | ---: | ---: | ---: | ---: |\n")
        for row in rows:
            handle.write(
                f"| {row['target']} | {row['fr_model']} | {row['num_images']} | {row['crop_failures']} | "
                f"{row['verification_far_0.1'] * 100:.2f} | "
                f"{row['verification_far_0.01'] * 100:.2f} | "
                f"{row['verification_far_0.001'] * 100:.2f} |\n"
            )


def aggregate_rows(rows):
    aggregated = []
    for fr_model in sorted({row["fr_model"] for row in rows}):
        subset = [row for row in rows if row["fr_model"] == fr_model]
        total = sum(row["num_images"] for row in subset)
        if total == 0:
            continue
        aggregated.append(
            {
                "target": "avg_targets",
                "fr_model": fr_model,
                "num_images": total,
                "crop_failures": sum(row["crop_failures"] for row in subset),
                "verification_far_0.1": sum(row["verification_far_0.1"] * row["num_images"] for row in subset) / total,
                "verification_far_0.01": sum(row["verification_far_0.01"] * row["num_images"] for row in subset) / total,
                "verification_far_0.001": sum(row["verification_far_0.001"] * row["num_images"] for row in subset) / total,
            }
        )
    if aggregated:
        aggregated.append(
            {
                "target": "avg_fr_models",
                "fr_model": "avg",
                "num_images": sum(row["num_images"] for row in aggregated),
                "crop_failures": sum(row["crop_failures"] for row in aggregated),
                "verification_far_0.1": sum(row["verification_far_0.1"] for row in aggregated) / len(aggregated),
                "verification_far_0.01": sum(row["verification_far_0.01"] for row in aggregated) / len(aggregated),
                "verification_far_0.001": sum(row["verification_far_0.001"] for row in aggregated) / len(aggregated),
            }
        )
    return aggregated


def main():
    args = parse_args()
    configure_runtime_threads()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(args.output_dir or Path(args.run_root) / "verification")
    output_dir.mkdir(parents=True, exist_ok=True)
    start_cpu_load_monitor(str(output_dir), label="evaluate_verification")
    fr_args = SimpleNamespace(device=device)
    fr_models = load_FR_models(fr_args, args.fr_models)

    rows = []
    per_image_rows = []
    for target_choice in args.targets:
        for fr_model in args.fr_models:
            directory = protected_dir(args.run_root, target_choice, fr_model)
            if not directory.exists():
                raise FileNotFoundError(f"Missing protected directory: {directory}")
            row, per_image = evaluate_folder(
                fr_model,
                fr_models[fr_model],
                target_choice,
                directory,
                device,
                limit=args.limit,
            )
            rows.append(row)
            per_image_rows.extend(per_image)
            print(row)

    summary_rows = rows + aggregate_rows(rows)
    write_csv(output_dir / "verification_per_target.csv", rows)
    write_csv(output_dir / "verification_summary.csv", summary_rows)
    write_csv(output_dir / "verification_per_image.csv", per_image_rows)
    write_markdown(output_dir / "verification_summary.md", summary_rows)
    print(f"saved {output_dir / 'verification_summary.csv'}")


if __name__ == "__main__":
    main()
