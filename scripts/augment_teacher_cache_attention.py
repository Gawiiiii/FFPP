import argparse
import sys
from pathlib import Path

import torch
from diffusers import DDIMScheduler
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train_student_wdp import load_sd_pipeline
from utils.attention_capture import AttentionCapture


def parse_args():
    parser = argparse.ArgumentParser(
        description="Augment WDP teacher cache files with teacher attention maps."
    )
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--sd_model", default="assets/stable-diffusion-2-base")
    parser.add_argument("--modelscope_model", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def capture_teacher_attention(pipe, sample, device):
    diffusion_steps = int(sample["diffusion_steps"])
    timesteps = sample["timesteps"]
    if not torch.is_tensor(timesteps):
        timesteps = torch.tensor(timesteps)
    timesteps = timesteps.detach().cpu()

    pipe.scheduler.set_timesteps(diffusion_steps)
    z_teacher = sample["z_teacher"].to(device)
    phi_teacher = sample["phi_teacher"].to(device)
    if phi_teacher.dim() == 3:
        phi_teacher = phi_teacher.unsqueeze(0)

    with torch.no_grad(), AttentionCapture(
        pipe.unet,
        mode="teacher",
        num_ddim_steps=len(timesteps),
        capture_on_cpu=True,
    ) as capture:
        latent = z_teacher
        for step_index, timestep in enumerate(timesteps):
            timestep = timestep.to(device)
            capture.set_timestep(timestep, step_index=step_index)
            noise_pred = pipe.unet(
                latent,
                timestep,
                encoder_hidden_states=phi_teacher[:, step_index],
            )["sample"]
            latent = pipe.scheduler.step(noise_pred, timestep, latent)["prev_sample"]
    return capture.get_maps()


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cache_dir = Path(args.cache_dir)
    cache_paths = sorted(cache_dir.glob("*.pt"))
    if args.limit is not None:
        cache_paths = cache_paths[: args.limit]
    if not cache_paths:
        raise FileNotFoundError(f"No cache files found in {cache_dir}")

    pipe = load_sd_pipeline(args.sd_model, args.modelscope_model, device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.unet.requires_grad_(False)

    updated = 0
    skipped = 0
    for path in tqdm(cache_paths, desc="augment attention"):
        sample = torch.load(path, map_location="cpu")
        if "teacher_attention_maps" in sample and not args.overwrite:
            skipped += 1
            continue
        sample["teacher_attention_maps"] = capture_teacher_attention(pipe, sample, device)
        torch.save(sample, path)
        updated += 1

    print(f"cache_dir={cache_dir}")
    print(f"updated={updated}")
    print(f"skipped={skipped}")


if __name__ == "__main__":
    main()
