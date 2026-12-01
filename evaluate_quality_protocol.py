import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute image quality metrics for WDP protocol outputs."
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
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no_lpips", action="store_true")
    return parser.parse_args()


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


def load_batch(pairs, image_size, device):
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )
    sources = []
    protected = []
    names = []
    for source_path, protected_path in pairs:
        sources.append(transform(Image.open(source_path).convert("RGB")))
        protected.append(transform(Image.open(protected_path).convert("RGB")))
        names.append(protected_path.name)
    return (
        torch.stack(sources, dim=0).to(device),
        torch.stack(protected, dim=0).to(device),
        names,
    )


def ssim_batch(x, y, window_size=11):
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    padding = window_size // 2
    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=padding)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=padding)
    sigma_x = F.avg_pool2d(x * x, window_size, stride=1, padding=padding) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, window_size, stride=1, padding=padding) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=padding) - mu_x * mu_y
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2)
    )
    return score.flatten(1).mean(dim=1)


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    keys = ["mse", "psnr", "ssim"]
    if rows and rows[0].get("lpips") != "":
        keys.append("lpips")
    out = []
    for fr_model in sorted({row["fr_model"] for row in rows}):
        subset = [row for row in rows if row["fr_model"] == fr_model]
        total = sum(int(row["num_images"]) for row in subset)
        item = {"target": "avg_targets", "fr_model": fr_model, "num_images": total}
        for key in keys:
            item[key] = sum(float(row[key]) * int(row["num_images"]) for row in subset) / total
        out.append(item)
    if out:
        item = {
            "target": "avg_fr_models",
            "fr_model": "avg",
            "num_images": sum(int(row["num_images"]) for row in out),
        }
        for key in keys:
            item[key] = sum(float(row[key]) for row in out) / len(out)
        out.append(item)
    return out


def write_markdown(path, rows):
    with open(path, "w") as handle:
        handle.write("| Target | FR model | N | MSE | PSNR | SSIM | LPIPS |\n")
        handle.write("| --- | --- | ---: | ---: | ---: | ---: | ---: |\n")
        for row in rows:
            lpips_value = row.get("lpips", "")
            lpips_text = "-" if lpips_value == "" else f"{float(lpips_value):.6f}"
            handle.write(
                f"| {row['target']} | {row['fr_model']} | {row['num_images']} | "
                f"{float(row['mse']):.6f} | {float(row['psnr']):.3f} | "
                f"{float(row['ssim']):.6f} | {lpips_text} |\n"
            )


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(args.output_dir or Path(args.run_root) / "quality_metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    lpips_model = None
    if not args.no_lpips:
        import lpips

        lpips_model = lpips.LPIPS(net="alex").to(device)
        lpips_model.eval()

    per_target = []
    per_image = []
    for target_choice in args.targets:
        for fr_model in args.fr_models:
            directory = protected_dir(args.run_root, target_choice, fr_model)
            protected_paths = list_images(directory, limit=args.limit)
            pairs = []
            missing = 0
            for protected_path in protected_paths:
                source_path = source_for(args.source_dir, protected_path)
                if source_path is None:
                    missing += 1
                    continue
                pairs.append((source_path, protected_path))
            if not pairs:
                raise FileNotFoundError(f"No matched image pairs for {directory}")

            values = {"mse": [], "psnr": [], "ssim": [], "lpips": []}
            for start in tqdm(
                range(0, len(pairs), args.batch_size),
                desc=f"quality target {target_choice} {fr_model}",
            ):
                batch_pairs = pairs[start:start + args.batch_size]
                source, protected, names = load_batch(batch_pairs, args.image_size, device)
                mse = F.mse_loss(protected, source, reduction="none").flatten(1).mean(dim=1)
                psnr = 10.0 * torch.log10(1.0 / mse.clamp_min(1e-12))
                ssim = ssim_batch(protected, source)
                if lpips_model is not None:
                    with torch.no_grad():
                        lpips_values = lpips_model(protected * 2 - 1, source * 2 - 1)
                    lpips_values = lpips_values.flatten()
                else:
                    lpips_values = None

                for index, name in enumerate(names):
                    row = {
                        "target": target_choice,
                        "fr_model": fr_model,
                        "image": name,
                        "mse": float(mse[index].detach().cpu()),
                        "psnr": float(psnr[index].detach().cpu()),
                        "ssim": float(ssim[index].detach().cpu()),
                        "lpips": "" if lpips_values is None else float(lpips_values[index].detach().cpu()),
                    }
                    per_image.append(row)
                    for key in ("mse", "psnr", "ssim"):
                        values[key].append(row[key])
                    if row["lpips"] != "":
                        values["lpips"].append(row["lpips"])

            summary = {
                "target": target_choice,
                "fr_model": fr_model,
                "num_images": len(pairs),
                "missing_sources": missing,
                "mse": float(np.mean(values["mse"])),
                "psnr": float(np.mean(values["psnr"])),
                "ssim": float(np.mean(values["ssim"])),
                "lpips": "" if not values["lpips"] else float(np.mean(values["lpips"])),
            }
            per_target.append(summary)
            print(summary)

    summary_rows = per_target + aggregate(per_target)
    write_csv(output_dir / "quality_per_target.csv", per_target)
    write_csv(output_dir / "quality_summary.csv", summary_rows)
    write_csv(output_dir / "quality_per_image.csv", per_image)
    write_markdown(output_dir / "quality_summary.md", summary_rows)
    print(f"saved {output_dir / 'quality_summary.csv'}")


if __name__ == "__main__":
    main()
