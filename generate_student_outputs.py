import argparse
import csv
import os
import random
import time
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
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from PIL import Image
from torchvision.transforms import transforms
from tqdm import tqdm

from dataset import ImageDataset
from models.student_wdp import WDPStudent
from train_student_wdp import TeacherCacheDataset, build_student, ddim_generate, load_sd_pipeline
from utils import get_target_test_images, load_FR_models, synchronize_device
from utils.runtime_monitor import start_cpu_load_monitor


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
    parser = argparse.ArgumentParser(description="Generate protected images with a trained FFPP student.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--source_dir", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sd_model", default="assets/stable-diffusion-2-base")
    parser.add_argument("--modelscope_model", default=None)
    parser.add_argument("--version", default="E", choices=["A", "B", "C", "D", "E"])
    parser.add_argument("--num_refine_steps", type=int, default=2)
    parser.add_argument("--target_choice", default="2")
    parser.add_argument("--fr_models", nargs="+", default=["ir152", "facenet", "irse50"])
    parser.add_argument("--diffusion_steps", type=int, default=20)
    parser.add_argument("--start_step", type=int, default=17)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--MTCNN_cropping", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--delta_z_scale", type=float, default=1.0)
    parser.add_argument("--delta_phi_scale", type=float, default=1.0)
    parser.add_argument("--refiner_scale", type=float, default=1.0)
    parser.add_argument(
        "--ablation_mode",
        default="full",
        choices=[
            "full",
            "no_latent_adapter_refiner",
            "no_nulltext_embedding_adapter",
            "no_target_direction_encoder",
            "no_refiner",
        ],
    )
    return parser.parse_args()


def initialize_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tensor_to_png(tensor, path):
    image = (tensor.detach().cpu()[0] / 2 + 0.5).clamp(0, 1)
    image = image.permute(1, 2, 0).numpy()
    image = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), image)


def mean_fr(image, fr_models):
    features = []
    with torch.no_grad():
        for _, (size, model) in fr_models.items():
            features.append(model(F.interpolate(image, size=size, mode="bilinear")))
    return torch.stack([F.normalize(feature, dim=-1) for feature in features], dim=0).mean(dim=0)


def null_text_embeddings(pipe, device):
    uncond_input = pipe.tokenizer(
        [""],
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        return_tensors="pt",
    )
    return pipe.text_encoder(uncond_input.input_ids.to(device))[0]


def image2latent(pipe, image):
    generator = torch.Generator().manual_seed(8888)
    gpu_generator = torch.Generator(device=image.device)
    gpu_generator.manual_seed(generator.initial_seed())
    latents = pipe.vae.encode(image).latent_dist.sample(generator=gpu_generator)
    return latents * 0.18215


def ddim_inversion(pipe, image, diffusion_steps, uncond_embeddings):
    pipe.scheduler.set_timesteps(diffusion_steps)
    latent = image2latent(pipe, image)
    all_latents = [latent]
    for i in range(diffusion_steps - 1):
        t = pipe.scheduler.timesteps[diffusion_steps - i - 1]
        noise_pred = pipe.unet(
            latent,
            t,
            encoder_hidden_states=uncond_embeddings,
        )["sample"]
        next_timestep = (
            t
            + pipe.scheduler.config.num_train_timesteps
            // pipe.scheduler.num_inference_steps
        )
        alpha_bar_next = (
            pipe.scheduler.alphas_cumprod[next_timestep]
            if next_timestep <= pipe.scheduler.config.num_train_timesteps
            else torch.tensor(0.0, device=latent.device)
        )
        reverse_x0 = (
            1
            / torch.sqrt(pipe.scheduler.alphas_cumprod[t])
            * (latent - noise_pred * torch.sqrt(1 - pipe.scheduler.alphas_cumprod[t]))
        )
        latent = reverse_x0 * torch.sqrt(alpha_bar_next) + torch.sqrt(1 - alpha_bar_next) * noise_pred
        all_latents.append(latent)
    return all_latents


def _load_compatible_state_dict(student, state, strict):
    if strict:
        student.load_state_dict(state)
        return

    model_state = student.state_dict()
    compatible = {}
    skipped = []
    for key, value in state.items():
        if key in model_state and model_state[key].shape == value.shape:
            compatible[key] = value
        else:
            target_shape = tuple(model_state[key].shape) if key in model_state else None
            skipped.append((key, tuple(value.shape), target_shape))
    missing, unexpected = student.load_state_dict(compatible, strict=False)
    print(
        "checkpoint_load "
        f"compatible={len(compatible)} skipped={len(skipped)} "
        f"missing={len(missing)} unexpected={len(unexpected)}"
    )
    for key, source_shape, target_shape in skipped[:20]:
        print(f"checkpoint_skip key={key} source={source_shape} target={target_shape}")


def load_student_from_checkpoint(
    checkpoint_path, version, sample, device, ablation_mode="full",
    text_dim=1024, num_tokens=77,
):
    if sample is not None:
        student = build_student(
            SimpleNamespace(version=version, ablation_mode=ablation_mode),
            sample,
        ).to(device)
    else:
        enable_delta_phi = (
            version in {"B", "C", "D", "E"}
            and ablation_mode != "no_nulltext_embedding_adapter"
        )
        enable_latent_adapter = ablation_mode != "no_latent_adapter_refiner"
        enable_refiner = ablation_mode not in {"no_latent_adapter_refiner", "no_refiner"}
        condition_mode = "concat" if ablation_mode == "no_target_direction_encoder" else "direction"
        student = WDPStudent(
            d_fr=512,
            cond_dim=512,
            latent_channels=4,
            num_tokens=num_tokens,
            text_dim=text_dim,
            null_rank=16,
            enable_delta_phi=enable_delta_phi,
            enable_latent_adapter=enable_latent_adapter,
            enable_refiner=enable_refiner,
            condition_mode=condition_mode,
        ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint["student"] if "student" in checkpoint else checkpoint
    _load_compatible_state_dict(student, state, strict=ablation_mode == "full")
    student.eval()
    return student


def generate_from_cache(args, pipe, student, device, output_dir):
    dataset = TeacherCacheDataset(args.cache_dir)
    if args.limit is not None:
        indices = range(min(args.limit, len(dataset)))
    else:
        indices = range(len(dataset))
    rows = []
    for index in tqdm(indices, desc="generate cache"):
        sample = dataset[index]
        batch = {}
        for key, value in sample.items():
            if torch.is_tensor(value):
                batch[key] = value.to(device) if key != "timesteps" else value
            else:
                batch[key] = value
        synchronize_device(device)
        start = time.time()
        with torch.no_grad():
            outputs = student(
                batch["z_inv"],
                batch["phi_base"],
                batch["source_fr"],
                batch["target_fr"],
                batch["timesteps"],
                num_refine_steps=args.num_refine_steps,
                delta_z_scale=args.delta_z_scale,
                delta_phi_scale=args.delta_phi_scale,
                refiner_scale=args.refiner_scale,
                ablation_mode=args.ablation_mode,
            )
            image = ddim_generate(pipe, outputs["z_student"], outputs["phi_student"], batch["timesteps"])
        synchronize_device(device)
        runtime = time.time() - start
        stem = Path(sample["cache_path"]).stem
        out_file = output_dir / f"{stem}.png"
        tensor_to_png(image, out_file)
        rows.append({"image_id": stem, "runtime_seconds": runtime, "output_path": str(out_file)})
    return rows


def generate_from_images(args, pipe, student, device, output_dir):
    transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )
    dataset = ImageDataset(args.source_dir, transform)
    indices = range(min(args.limit, len(dataset))) if args.limit is not None else range(len(dataset))
    fr_args = SimpleNamespace(device=device)
    fr_models = load_FR_models(fr_args, args.fr_models)
    for _, model in fr_models.values():
        model.requires_grad_(False)
        model.eval()

    target_image, _ = get_target_test_images(
        args.target_choice,
        device,
        MTCNN_cropping=args.MTCNN_cropping,
    )
    target_image = F.interpolate(target_image, size=(args.image_size, args.image_size), mode="bilinear", align_corners=False)
    target_fr = mean_fr(target_image, fr_models)
    uncond = null_text_embeddings(pipe, device)
    timesteps = pipe.scheduler.timesteps[args.start_step:args.diffusion_steps].detach().cpu()
    phi_base = uncond[:, None].expand(-1, len(timesteps), -1, -1)

    rows = []
    for index in tqdm(indices, desc="generate images"):
        fname, image = dataset[index]
        image = image.unsqueeze(0).to(device)
        synchronize_device(device)
        start = time.time()
        with torch.no_grad():
            inversion_latents = ddim_inversion(pipe, image, args.diffusion_steps, uncond)
            inversion_latents = inversion_latents[::-1]
            z_inv = inversion_latents[args.start_step - 1]
            source_fr = mean_fr(image, fr_models)
            outputs = student(
                z_inv,
                phi_base,
                source_fr,
                target_fr,
                timesteps,
                num_refine_steps=args.num_refine_steps,
                delta_z_scale=args.delta_z_scale,
                delta_phi_scale=args.delta_phi_scale,
                refiner_scale=args.refiner_scale,
                ablation_mode=args.ablation_mode,
            )
            protected = ddim_generate(pipe, outputs["z_student"], outputs["phi_student"], timesteps)
        synchronize_device(device)
        runtime = time.time() - start
        out_file = output_dir / f"{fname}.png"
        tensor_to_png(protected, out_file)
        rows.append({"image_id": fname, "runtime_seconds": runtime, "output_path": str(out_file)})
    return rows


def main():
    args = parse_args()
    if bool(args.cache_dir) == bool(args.source_dir):
        raise ValueError("Provide exactly one of --cache_dir and --source_dir.")
    if not 1 <= args.start_step < args.diffusion_steps:
        raise ValueError("Require 1 <= --start_step < --diffusion_steps.")
    configure_runtime_threads()
    initialize_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_cpu_load_monitor(str(output_dir), label="generate")

    pipe = load_sd_pipeline(args.sd_model, args.modelscope_model, device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler.set_timesteps(args.diffusion_steps)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.unet.requires_grad_(False)

    sample = TeacherCacheDataset(args.cache_dir)[0] if args.cache_dir else None
    student = load_student_from_checkpoint(
        args.checkpoint,
        args.version,
        sample,
        device,
        ablation_mode=args.ablation_mode,
        text_dim=pipe.text_encoder.config.hidden_size,
        num_tokens=pipe.tokenizer.model_max_length,
    )

    if args.cache_dir:
        rows = generate_from_cache(args, pipe, student, device, output_dir)
    else:
        rows = generate_from_images(args, pipe, student, device, output_dir)

    with open(output_dir / "generation_times.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "runtime_seconds", "output_path"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"generated={len(rows)} output_dir={output_dir}")


if __name__ == "__main__":
    main()
