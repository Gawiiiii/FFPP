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

import numpy as np
import torch
from PIL import Image
from scipy import linalg
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3
from tqdm import tqdm

from utils.runtime_monitor import start_cpu_load_monitor


FR_MODELS = ["irse50", "ir152", "facenet", "mobile_face"]


def configure_runtime_threads():
    torch.set_num_threads(CPU_THREAD_LIMIT)
    try:
        torch.set_num_interop_threads(CPU_THREAD_LIMIT)
    except RuntimeError:
        pass


class ImagePathDataset(Dataset):
    def __init__(self, paths, image_size=299):
        self.paths = list(paths)
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = Image.open(path).convert("RGB")
        return str(path), self.transform(image)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate protocol-wide FID for WDP outputs.")
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--reference_dir", default="assets/datasets/CelebA-HQ")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--targets", nargs="+", default=["1", "2", "3", "4"])
    parser.add_argument("--fr_models", nargs="+", default=FR_MODELS)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--limit_per_fold", type=int, default=None)
    parser.add_argument("--device", default=None)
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


def inception_features(paths, batch_size, device):
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights, transform_input=False, aux_logits=True)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    dataset = ImagePathDataset(paths, image_size=299)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    feats = []
    with torch.no_grad():
        for _, image in tqdm(loader, desc="inception features"):
            image = image.to(device)
            image = (image - mean) / std
            output = model(image)
            if isinstance(output, tuple):
                output = output[0]
            feats.append(output.detach().cpu().numpy())
    return np.concatenate(feats, axis=0)


def frechet_distance(feats_a, feats_b):
    mu_a = np.mean(feats_a, axis=0)
    mu_b = np.mean(feats_b, axis=0)
    sigma_a = np.cov(feats_a, rowvar=False)
    sigma_b = np.cov(feats_b, rowvar=False)
    covmean = linalg.sqrtm(sigma_a.dot(sigma_b))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu_a - mu_b
    return float(diff.dot(diff) + np.trace(sigma_a + sigma_b - 2 * covmean))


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
    configure_runtime_threads()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(args.output_dir or Path(args.run_root) / "fid_protocol")
    output_dir.mkdir(parents=True, exist_ok=True)
    start_cpu_load_monitor(str(output_dir), label="evaluate_fid")

    protected_paths = []
    fold_rows = []
    for target_choice in args.targets:
        for fr_model in args.fr_models:
            directory = protected_dir(args.run_root, target_choice, fr_model)
            paths = list_images(directory, limit=args.limit_per_fold)
            if not paths:
                raise FileNotFoundError(f"No protected images found in {directory}")
            protected_paths.extend(paths)
            fold_rows.append(
                {
                    "target": target_choice,
                    "fr_model": fr_model,
                    "num_images": len(paths),
                    "directory": str(directory),
                }
            )

    reference_paths = list_images(args.reference_dir)
    if not reference_paths:
        raise FileNotFoundError(f"No reference images found in {args.reference_dir}")

    print(f"reference_images={len(reference_paths)} protected_images={len(protected_paths)}")
    ref_feats = inception_features(reference_paths, args.batch_size, device)
    protected_feats = inception_features(protected_paths, args.batch_size, device)
    fid = frechet_distance(ref_feats, protected_feats)

    summary_rows = [
        {"metric": "reference_images", "value": len(reference_paths)},
        {"metric": "protected_images", "value": len(protected_paths)},
        {"metric": "fid_vs_reference", "value": f"{fid:.6f}"},
        {"metric": "fid_vs_celeba_hq", "value": f"{fid:.6f}"},
    ]
    write_csv(output_dir / "fid_summary.csv", summary_rows)
    write_csv(output_dir / "fid_folds.csv", fold_rows)
    write_markdown(output_dir / "fid_summary.md", summary_rows)
    print(f"saved {output_dir / 'fid_summary.csv'}")
    print(f"fid_vs_reference={fid:.6f}")


if __name__ == "__main__":
    main()
