import argparse
import csv
import os
import random
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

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
from diffusers import DDIMScheduler, StableDiffusionPipeline
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from losses.student_wdp_losses import total_student_loss
from models.student_wdp import WDPStudent
from utils import load_FR_models
from utils.attention_capture import AttentionCapture
from utils.runtime_monitor import start_cpu_load_monitor


def configure_runtime_threads():
    torch.set_num_threads(CPU_THREAD_LIMIT)
    try:
        torch.set_num_interop_threads(CPU_THREAD_LIMIT)
    except RuntimeError:
        pass


class TeacherCacheDataset(Dataset):
    def __init__(self, cache_dir: str):
        cache_root = Path(cache_dir).expanduser()
        if not cache_root.exists():
            raise FileNotFoundError(f"Teacher cache directory does not exist: {cache_dir}")
        cache_root = cache_root.resolve()
        self.paths = sorted(path.resolve() for path in cache_root.glob("*.pt"))
        if not self.paths:
            raise FileNotFoundError(f"No .pt teacher cache files found in {cache_root}.")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        sample = torch.load(self.paths[index], map_location="cpu")
        for key in ("z_inv", "z_teacher"):
            if key in sample and torch.is_tensor(sample[key]) and sample[key].dim() == 3:
                sample[key] = sample[key].unsqueeze(0)
        for key in ("phi_base", "phi_teacher"):
            if key in sample and torch.is_tensor(sample[key]) and sample[key].dim() == 3:
                sample[key] = sample[key].unsqueeze(0)
        for key in ("x_source", "x_target", "x_teacher"):
            if key in sample and torch.is_tensor(sample[key]) and sample[key].dim() == 3:
                sample[key] = sample[key].unsqueeze(0)
        for key in ("source_fr", "target_fr"):
            if key in sample and torch.is_tensor(sample[key]) and sample[key].dim() == 1:
                sample[key] = sample[key].unsqueeze(0)
        sample["cache_path"] = str(self.paths[index])
        return sample


def _collate(batch):
    if len(batch) != 1:
        collated: Dict[str, object] = {}
        keys = batch[0].keys()
        for key in keys:
            values = [item[key] for item in batch]
            if key == "timesteps" and torch.is_tensor(values[0]):
                collated[key] = values[0]
            elif torch.is_tensor(values[0]):
                collated[key] = torch.cat(values, dim=0)
            else:
                collated[key] = values
        return collated
    return batch[0]


def parse_args():
    parser = argparse.ArgumentParser(description="Train the FFPP target-conditioned student from WDP teacher caches.")
    parser.add_argument("--cache_dir", required=True, type=str)
    parser.add_argument("--output_dir", default="outputs/student", type=str)
    parser.add_argument("--stage", choices=["1", "2", "3"], default="1")
    parser.add_argument("--version", choices=["A", "B", "C", "D", "E"], default="B")
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--grad_clip", default=1.0, type=float)
    parser.add_argument("--rollout_every", default=4, type=int)
    parser.add_argument("--save_every", default=1, type=int)
    parser.add_argument("--resume", default=None, type=str)
    parser.add_argument("--sd_model", default="assets/stable-diffusion-2-base")
    parser.add_argument("--modelscope_model", default=None, type=str)
    parser.add_argument("--device", default=None, type=str)
    parser.add_argument("--seed", default=10, type=int)

    parser.add_argument("--w_z", default=1.0, type=float)
    parser.add_argument("--w_phi", default=1.0, type=float)
    parser.add_argument("--w_target", default=0.1, type=float)
    parser.add_argument("--w_disp", default=0.1, type=float)
    parser.add_argument("--w_attn", default=0.01, type=float)
    parser.add_argument("--w_low", default=0.05, type=float)
    parser.add_argument("--w_refiner", default=1.0, type=float)

    parser.add_argument(
        "--surrogate_model_names",
        nargs="+",
        default=["ir152", "facenet", "irse50"],
    )
    parser.add_argument("--test_model_name", nargs="+", default=["mobile_face"])
    parser.add_argument("--image_size", default=256, type=int)
    parser.add_argument("--target_choice", default="2", type=str)
    parser.add_argument("--MTCNN_cropping", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--is_obfuscation", action="store_true")
    parser.add_argument("--diffusion_steps", default=None, type=int)
    parser.add_argument("--start_step", default=None, type=int)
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
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_sd_pipeline(sd_model, modelscope_model, device):
    try:
        return StableDiffusionPipeline.from_pretrained(sd_model).to(device)
    except Exception as exc:
        if not modelscope_model:
            raise
        try:
            from modelscope import snapshot_download
        except ImportError as import_exc:
            raise ImportError(
                "Install modelscope or provide a local --sd_model path."
            ) from import_exc
        model_dir = snapshot_download(modelscope_model)
        try:
            return StableDiffusionPipeline.from_pretrained(model_dir).to(device)
        except Exception as model_exc:
            raise RuntimeError(
                f"Failed to load SD pipeline from HuggingFace ({sd_model}) "
                f"and ModelScope ({modelscope_model})."
            ) from model_exc


def move_to_device(batch, device):
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value if key == "timesteps" else value.to(device)
        else:
            out[key] = value
    return out


def build_student(args, sample):
    ablation_mode = getattr(args, "ablation_mode", "full")
    enable_delta_phi = (
        args.version in {"B", "C", "D", "E"}
        and ablation_mode != "no_nulltext_embedding_adapter"
    )
    enable_latent_adapter = ablation_mode != "no_latent_adapter_refiner"
    enable_refiner = ablation_mode not in {"no_latent_adapter_refiner", "no_refiner"}
    condition_mode = "concat" if ablation_mode == "no_target_direction_encoder" else "direction"
    num_tokens = sample["phi_base"].shape[-2]
    text_dim = sample["phi_base"].shape[-1]
    d_fr = sample["source_fr"].shape[-1]
    return WDPStudent(
        d_fr=d_fr,
        cond_dim=512,
        latent_channels=sample["z_inv"].shape[1],
        num_tokens=num_tokens,
        text_dim=text_dim,
        null_rank=16,
        enable_delta_phi=enable_delta_phi,
        enable_latent_adapter=enable_latent_adapter,
        enable_refiner=enable_refiner,
        condition_mode=condition_mode,
    )


def version_refine_steps(version):
    if version == "D":
        return 1
    if version == "E":
        return 2
    return 0


def active_weights(args, rollout, has_attention=False):
    ablation_mode = getattr(args, "ablation_mode", "full")
    weights = {
        "z": 0.0 if ablation_mode == "no_latent_adapter_refiner" else args.w_z,
        "phi": (
            args.w_phi
            if args.version in {"B", "C", "D", "E"}
            and ablation_mode != "no_nulltext_embedding_adapter"
            else 0.0
        ),
        "target": args.w_target if rollout and args.stage in {"2", "3"} else 0.0,
        "disp": args.w_disp if rollout and args.stage in {"2", "3"} else 0.0,
        "attn": args.w_attn if rollout and args.version in {"C", "D", "E"} and has_attention else 0.0,
        "low": args.w_low if rollout and args.stage in {"2", "3"} else 0.0,
        "refiner": (
            args.w_refiner
            if args.version in {"D", "E"}
            and ablation_mode not in {"no_latent_adapter_refiner", "no_refiner"}
            else 0.0
        ),
    }
    return weights


def ddim_generate(diff_model, z_student, phi_student, timesteps, attention_capture=None):
    latent = z_student
    for step_index, timestep in enumerate(timesteps):
        if attention_capture is not None:
            attention_capture.set_timestep(timestep, step_index=step_index)
        context = phi_student[:, step_index]
        noise_pred = diff_model.unet(
            latent,
            timestep,
            encoder_hidden_states=context,
        )["sample"]
        latent = diff_model.scheduler.step(noise_pred, timestep, latent)["prev_sample"]
    return diff_model.vae.decode(1 / 0.18215 * latent)["sample"]


def _attention_maps_from_batch(batch):
    for key in ("teacher_attention_maps", "attention_maps", "attn_teacher"):
        value = batch.get(key)
        if isinstance(value, list) and value:
            value = value[0]
        if isinstance(value, dict):
            return value
    return None


def save_checkpoint(path, student, optimizer, epoch, global_step, best_loss):
    torch.save(
        {
            "student": student.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_loss": best_loss,
        },
        path,
    )


def _component_value(components, key):
    value = components.get(key)
    if value is None:
        return ""
    return float(value.detach().cpu())


def _write_csv_header(path, fieldnames):
    if path.exists():
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()


def main():
    args = parse_args()
    configure_runtime_threads()
    initialize_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    dataset = TeacherCacheDataset(args.cache_dir)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate,
    )
    first_sample = dataset[0]
    student = build_student(args, first_sample).to(device)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    start_cpu_load_monitor(str(output_dir), label="train")
    step_csv = output_dir / "train_steps.csv"
    epoch_csv = output_dir / "train_epochs.csv"
    component_names = [
        "delta_z",
        "delta_phi",
        "refiner",
        "target_fr",
        "teacher_disp",
        "low_frequency",
        "attention",
        "total",
    ]
    _write_csv_header(
        step_csv,
        [
            "epoch",
            "batch_index",
            "global_step",
            "rollout",
            "cache_path",
            *component_names,
        ],
    )
    _write_csv_header(
        epoch_csv,
        [
            "epoch",
            "num_steps",
            *component_names,
        ],
    )

    global_step = 0
    best_loss = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        student.load_state_dict(checkpoint["student"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        global_step = int(checkpoint.get("global_step", 0))
        # Each invocation writes a fresh timestamped run directory. A previous
        # stage's best loss is not comparable with the current stage objective.
        best_loss = float("inf")

    diff_model = None
    fr_models = None
    if args.stage in {"2", "3"}:
        diff_model = load_sd_pipeline(args.sd_model, args.modelscope_model, device)
        diff_model.scheduler = DDIMScheduler.from_config(diff_model.scheduler.config)
        diffusion_steps = args.diffusion_steps
        if diffusion_steps is None:
            diffusion_steps = int(
                first_sample.get("diffusion_steps", first_sample["phi_base"].shape[1])
            )
        diff_model.scheduler.set_timesteps(diffusion_steps)
        diff_model.vae.requires_grad_(False)
        diff_model.text_encoder.requires_grad_(False)
        diff_model.unet.requires_grad_(False)
        fr_model_args = SimpleNamespace(device=device)
        fr_models = load_FR_models(fr_model_args, args.surrogate_model_names)
        for _, model in fr_models.values():
            model.requires_grad_(False)
            model.eval()

    for epoch in range(1, args.epochs + 1):
        student.train()
        running_loss = 0.0
        epoch_sums = {name: 0.0 for name in component_names}
        epoch_counts = {name: 0 for name in component_names}
        pbar = tqdm(loader, desc=f"epoch {epoch:03d}")
        for batch_index, batch in enumerate(pbar):
            batch = move_to_device(batch, device)
            timesteps = batch.get("timesteps")
            num_refine_steps = version_refine_steps(args.version)

            outputs = student(
                z_inv=batch["z_inv"],
                phi_base=batch["phi_base"],
                source_fr=batch["source_fr"],
                target_fr=batch["target_fr"],
                timesteps=timesteps,
                num_refine_steps=num_refine_steps,
                ablation_mode=args.ablation_mode,
            )

            rollout = (
                args.stage in {"2", "3"}
                and args.rollout_every > 0
                and global_step % args.rollout_every == 0
            )
            x_student = None
            attn_student = None
            attn_teacher = _attention_maps_from_batch(batch)
            use_attention = rollout and attn_teacher is not None and args.version in {"C", "D", "E"}
            if rollout:
                if use_attention:
                    with AttentionCapture(
                        diff_model.unet,
                        mode="student",
                        num_ddim_steps=len(batch["timesteps"]),
                        detach=False,
                    ) as capture:
                        x_student = ddim_generate(
                            diff_model=diff_model,
                            z_student=outputs["z_student"],
                            phi_student=outputs["phi_student"],
                            timesteps=batch["timesteps"],
                            attention_capture=capture,
                        )
                        attn_student = capture.get_maps()
                else:
                    x_student = ddim_generate(
                        diff_model=diff_model,
                        z_student=outputs["z_student"],
                        phi_student=outputs["phi_student"],
                        timesteps=batch["timesteps"],
                    )

            loss, components = total_student_loss(
                outputs=outputs,
                batch=batch,
                weights=active_weights(args, rollout, has_attention=use_attention),
                fr_models=fr_models,
                x_student=x_student,
                attn_student=attn_student,
                attn_teacher=attn_teacher,
            )
            if not torch.isfinite(loss).all():
                bad_path = output_dir / f"nonfinite_step_{global_step:08d}.pt"
                torch.save({"batch": batch, "outputs": outputs, "components": components}, bad_path)
                raise FloatingPointError(f"Non-finite loss at step {global_step}; saved {bad_path}.")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            optimizer.step()

            global_step += 1
            running_loss += loss.item()
            for name in component_names:
                value = components.get(name)
                if value is not None:
                    epoch_sums[name] += float(value.detach().cpu())
                    epoch_counts[name] += 1
            row = {
                "epoch": epoch,
                "batch_index": batch_index,
                "global_step": global_step,
                "rollout": int(rollout),
                "cache_path": batch.get("cache_path", ""),
            }
            for name in component_names:
                row[name] = _component_value(components, name)
            with open(step_csv, "a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=row.keys())
                writer.writerow(row)
            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "z": f"{components.get('delta_z', loss).item():.4f}",
                }
            )

        epoch_loss = running_loss / max(1, len(loader))
        epoch_row = {
            "epoch": epoch,
            "num_steps": len(loader),
        }
        for name in component_names:
            if epoch_counts[name]:
                epoch_row[name] = epoch_sums[name] / epoch_counts[name]
            else:
                epoch_row[name] = ""
        with open(epoch_csv, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=epoch_row.keys())
            writer.writerow(epoch_row)
        print(
            "epoch_summary "
            + " ".join(
                f"{name}={epoch_row[name]:.6f}"
                for name in component_names
                if epoch_row[name] != ""
            )
        )
        save_checkpoint(output_dir / "last.pt", student, optimizer, epoch, global_step, best_loss)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_checkpoint(output_dir / "best.pt", student, optimizer, epoch, global_step, best_loss)
        if args.save_every and epoch % args.save_every == 0:
            save_checkpoint(
                output_dir / f"checkpoint_epoch_{epoch:04d}.pt",
                student,
                optimizer,
                epoch,
                global_step,
                best_loss,
            )

    print(f"Saved student checkpoints to {output_dir}")


if __name__ == "__main__":
    main()
