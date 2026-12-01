import argparse
import csv
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from diffusers import DDIMScheduler, StableDiffusionPipeline
from torch.utils.data import DataLoader
from torchvision.transforms import transforms
from tqdm import tqdm

from adversarial_optimization import Adversarial_Opt
from attention_control import AttentionControlEdit
from dataset import ImageDataset
from utils import alignment, get_target_test_images, synchronize_device
from utils.attention_capture import AttentionCapture


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cache WDP teacher outputs for student distillation."
    )
    parser.add_argument("--source_dir", required=True, type=str)
    parser.add_argument("--cache_dir", default="outputs/teacher_cache", type=str)
    parser.add_argument("--baseline_image_dir", default=None, type=str)
    parser.add_argument("--target_choice", default="2", type=str)
    parser.add_argument("--test_model_name", nargs="+", default=["mobile_face"])
    parser.add_argument(
        "--surrogate_model_names",
        nargs="+",
        default=["ir152", "facenet", "irse50"],
    )
    parser.add_argument("--is_makeup", action="store_true")
    parser.add_argument("--source_text", default="face", type=str)
    parser.add_argument("--makeup_prompt", default="red lipstick", type=str)
    parser.add_argument("--MTCNN_cropping", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--is_obfuscation", action="store_true")
    parser.add_argument("--image_size", default=256, type=int)
    parser.add_argument("--prot_steps", default=30, type=int)
    parser.add_argument("--diffusion_steps", default=20, type=int)
    parser.add_argument("--start_step", default=17, type=int)
    parser.add_argument("--null_optimization_steps", default=20, type=int)
    parser.add_argument("--adv_optim_weight", default=0.003, type=float)
    parser.add_argument("--makeup_weight", default=0.0, type=float)
    parser.add_argument("--seed", default=10, type=int)
    parser.add_argument("--sd_model", default="assets/stable-diffusion-2-base")
    parser.add_argument("--limit", default=None, type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default=None, type=str)
    parser.add_argument("--modelscope_model", default=None, type=str)
    parser.add_argument("--cache_attention", action="store_true")
    parser.add_argument("--timing_csv", default=None, type=str)
    parser.add_argument("--loss_csv", default=None, type=str)
    return parser.parse_args()


def initialize_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _feature_vector(features):
    pooled = [F.normalize(feature.detach(), dim=-1) for feature in features]
    return torch.stack(pooled, dim=0).mean(dim=0)


def _build_adv_args(args, dataloader, device):
    values = vars(args).copy()
    values.update(
        {
            "device": device,
            "dataloader": dataloader,
            "protected_image_dir": "outputs/teacher_cache_preview",
            "comparison_null_text": False,
        }
    )
    return SimpleNamespace(**values)


def tensor_to_png(tensor, path):
    image = (tensor.detach().cpu()[0] / 2 + 0.5).clamp(0, 1)
    image = image.permute(1, 2, 0).numpy()
    image = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), image)


def append_csv_row(path, fieldnames, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def load_sd_pipeline(sd_model, modelscope_model, device):
    try:
        return StableDiffusionPipeline.from_pretrained(sd_model).to(device)
    except Exception:
        if not modelscope_model:
            raise
        try:
            from modelscope import snapshot_download
        except ImportError as import_exc:
            raise ImportError(
                "Install modelscope or provide a local --sd_model path."
            ) from import_exc
        model_dir = snapshot_download(modelscope_model)
        return StableDiffusionPipeline.from_pretrained(model_dir).to(device)


def main():
    args = parse_args()
    if not 1 <= args.start_step < args.diffusion_steps:
        raise ValueError("Require 1 <= --start_step < --diffusion_steps.")
    initialize_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    dataset = ImageDataset(
        args.source_dir,
        transforms.Compose(
            [
                transforms.Resize((args.image_size, args.image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        ),
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    diff_model = load_sd_pipeline(args.sd_model, args.modelscope_model, device)
    diff_model.scheduler = DDIMScheduler.from_config(diff_model.scheduler.config)

    adv_args = _build_adv_args(args, dataloader, device)
    teacher = Adversarial_Opt(adv_args, diff_model)
    target_image, _ = get_target_test_images(
        args.target_choice,
        device,
        args.MTCNN_cropping,
    )
    with torch.no_grad():
        target_embeddings = teacher.get_FR_embeddings(target_image)
        target_fr = _feature_vector(target_embeddings)

    cache_root = Path(args.cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    baseline_image_dir = Path(args.baseline_image_dir) if args.baseline_image_dir else None
    if baseline_image_dir is not None:
        baseline_image_dir.mkdir(parents=True, exist_ok=True)
    timing_csv = Path(args.timing_csv) if args.timing_csv else None
    timing_fieldnames = ["image_id", "runtime_seconds", "cache_path", "output_path"]
    loss_csv = Path(args.loss_csv) if args.loss_csv else None
    if loss_csv is None:
        loss_csv = cache_root.parent / "teacher_loss_steps.csv"
    loss_fieldnames = [
        "image_id",
        "step",
        "adv_loss",
        "self_attn_loss",
        "clip_loss",
        "total_loss",
        "step_runtime_seconds",
    ]

    def log_loss(row):
        append_csv_row(loss_csv, loss_fieldnames, row)

    teacher.loss_logger = log_loss

    for index, (fname, image) in enumerate(tqdm(dataloader, desc="teacher cache")):
        if args.limit is not None and index >= args.limit:
            break

        image_name = fname[0]
        source_path = dataset.source_paths[index][1]
        out_file = cache_root / f"{image_name}.pt"
        baseline_file = baseline_image_dir / f"{image_name}.png" if baseline_image_dir else None
        if out_file.exists() and (baseline_file is None or baseline_file.exists()) and not args.overwrite:
            continue

        image = image.to(device)
        bb_src1 = None
        if args.MTCNN_cropping:
            from PIL import Image

            pil_image = Image.open(source_path).convert("RGB")
            if pil_image.size[0] != args.image_size:
                pil_image = pil_image.resize((args.image_size, args.image_size))
            bb_src1 = alignment(pil_image)

        image_for_fr = image
        if args.is_obfuscation and args.MTCNN_cropping and bb_src1 is not None:
            cropped = image[
                :,
                :,
                round(bb_src1[1]):round(bb_src1[3]),
                round(bb_src1[0]):round(bb_src1[2]),
            ]
            if cropped.shape[-1] != 0 and cropped.shape[-2] != 0:
                image_for_fr = cropped

        with torch.no_grad():
            source_embeddings = teacher.get_FR_embeddings(image_for_fr)
            source_fr = _feature_vector(source_embeddings)

        controller = AttentionControlEdit(
            num_steps=args.diffusion_steps,
            self_replace_steps=1.0,
        )
        synchronize_device(device)
        start = time.time()
        cache = teacher.attacker(
            image,
            image_name,
            source_embeddings if args.is_obfuscation else None,
            target_embeddings,
            controller,
            None,
            bb_src1,
            return_teacher_cache=True,
        )
        synchronize_device(device)
        runtime = time.time() - start
        if cache is None:
            continue

        sample = {
            "source_image_path": source_path,
            "target_choice": args.target_choice,
            "z_inv": cache["z_inv"].detach().cpu(),
            "z_teacher": cache["z_teacher"].detach().cpu(),
            "phi_base": cache["phi_base"].detach().cpu(),
            "phi_teacher": cache["phi_teacher"].detach().cpu(),
            "x_source": image.detach().cpu(),
            "x_target": target_image.detach().cpu(),
            "x_teacher": cache["x_teacher"].detach().cpu(),
            "source_fr": source_fr.cpu(),
            "target_fr": target_fr.cpu(),
            "timesteps": cache["timesteps"].detach().cpu(),
            "start_step": args.start_step,
            "diffusion_steps": args.diffusion_steps,
        }
        if args.cache_attention:
            with torch.no_grad(), AttentionCapture(
                diff_model.unet,
                mode="teacher",
                num_ddim_steps=len(cache["timesteps"]),
                capture_on_cpu=True,
            ) as capture:
                teacher.ddim_generate(
                    z_student=cache["z_teacher"],
                    phi_student=cache["phi_teacher"],
                    start_step=args.start_step,
                    diffusion_steps=args.diffusion_steps,
                    attention_capture=capture,
                )
                sample["teacher_attention_maps"] = capture.get_maps()

        torch.save(sample, out_file)
        if baseline_file is not None:
            tensor_to_png(cache["x_teacher"], baseline_file)
        if timing_csv is not None:
            append_csv_row(
                timing_csv,
                timing_fieldnames,
                {
                    "image_id": image_name,
                    "runtime_seconds": runtime,
                    "cache_path": str(out_file),
                    "output_path": str(baseline_file) if baseline_file is not None else "",
                },
            )


if __name__ == "__main__":
    main()
