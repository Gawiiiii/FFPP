from typing import Dict, Iterable, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F


def _flatten(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1)


def _mean_cosine_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(_flatten(x), _flatten(y), dim=-1, eps=1e-8).mean()


def _zero_like_reference(*values: object) -> torch.Tensor:
    for value in values:
        if torch.is_tensor(value):
            return value.new_tensor(0.0)
        if isinstance(value, Mapping):
            for inner in value.values():
                if torch.is_tensor(inner):
                    return inner.new_tensor(0.0)
    return torch.tensor(0.0)


def _as_phi_tensor(phi: torch.Tensor) -> torch.Tensor:
    if phi.dim() == 3:
        return phi.unsqueeze(0)
    if phi.dim() == 4:
        return phi
    raise ValueError(f"Expected phi with shape [T,N,D] or [B,T,N,D], got {phi.shape}.")


def delta_z_loss(
    delta_z_student: torch.Tensor,
    z_teacher: torch.Tensor,
    z_inv: torch.Tensor,
    lambda_cos: float = 1.0,
) -> torch.Tensor:
    delta_z_teacher = z_teacher - z_inv
    l1 = F.l1_loss(delta_z_student, delta_z_teacher)
    cos = _mean_cosine_distance(delta_z_student, delta_z_teacher)
    return l1 + lambda_cos * cos


def delta_phi_loss(
    delta_phi_student: torch.Tensor,
    phi_teacher: torch.Tensor,
    phi_base: torch.Tensor,
    timestep_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if delta_phi_student is None:
        raise ValueError("delta_phi_student is required for delta_phi_loss.")
    phi_teacher = _as_phi_tensor(phi_teacher).to(delta_phi_student.device)
    phi_base = _as_phi_tensor(phi_base).to(delta_phi_student.device)
    delta_phi_teacher = phi_teacher - phi_base

    if delta_phi_teacher.shape[0] == 1 and delta_phi_student.shape[0] > 1:
        delta_phi_teacher = delta_phi_teacher.expand(delta_phi_student.shape[0], -1, -1, -1)

    per_timestep = (delta_phi_student - delta_phi_teacher).pow(2).flatten(2).mean(dim=2)
    if timestep_weights is None:
        return per_timestep.mean()

    weights = timestep_weights.to(device=per_timestep.device, dtype=per_timestep.dtype)
    if weights.dim() != 1 or weights.numel() != per_timestep.shape[1]:
        raise ValueError(
            f"Expected timestep_weights shape [{per_timestep.shape[1]}], "
            f"got {tuple(weights.shape)}."
        )
    weights = weights / weights.sum().clamp_min(1e-8)
    return (per_timestep * weights[None, :]).sum(dim=1).mean()


def refiner_latent_loss(
    z_initial: torch.Tensor,
    z_refined: torch.Tensor,
    z_teacher: torch.Tensor,
    lambda_cos: float = 1.0,
) -> torch.Tensor:
    target_update = z_teacher - z_initial
    pred_update = z_refined - z_initial
    l1 = F.l1_loss(z_refined, z_teacher)
    cos = _mean_cosine_distance(pred_update, target_update)
    return l1 + lambda_cos * cos


def _iter_fr_models(fr_models: object) -> Iterable[Tuple[Tuple[int, int], torch.nn.Module]]:
    if isinstance(fr_models, Mapping):
        for value in fr_models.values():
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                size = value[0]
                if isinstance(size, int):
                    size = (size, size)
                yield tuple(size), value[1]
            else:
                raise ValueError("FR model dict values must be [input_size, model].")
        return

    for model in fr_models:
        input_size = getattr(model, "input_size", None)
        if input_size is None:
            raise ValueError(
                "FR model lists must contain modules with an input_size attribute, "
                "or use the baseline dict format [input_size, model]."
            )
        if isinstance(input_size, int):
            input_size = (input_size, input_size)
        yield tuple(input_size), model


def _fr_embedding(
    image: torch.Tensor,
    input_size: Tuple[int, int],
    model: torch.nn.Module,
) -> torch.Tensor:
    return model(F.interpolate(image, size=input_size, mode="bilinear", align_corners=False))


def _match_batch(reference: torch.Tensor, target_batch: int) -> torch.Tensor:
    if reference.shape[0] == target_batch:
        return reference
    if reference.shape[0] == 1:
        return reference.expand(target_batch, -1, -1, -1)
    raise ValueError(
        f"Cannot match image batch {reference.shape[0]} to target batch {target_batch}."
    )


def target_fr_loss(
    x_student: torch.Tensor,
    x_target: torch.Tensor,
    fr_models: object,
) -> torch.Tensor:
    x_target = _match_batch(x_target.to(x_student.device), x_student.shape[0])
    losses = []
    for input_size, model in _iter_fr_models(fr_models):
        model.eval()
        e_student = _fr_embedding(x_student, input_size, model)
        e_target = _fr_embedding(x_target, input_size, model)
        losses.append(1.0 - F.cosine_similarity(e_student, e_target, dim=-1, eps=1e-8))
    if not losses:
        raise ValueError("target_fr_loss requires at least one FR model.")
    return torch.cat([loss.reshape(-1) for loss in losses]).mean()


def teacher_displacement_loss(
    x_student: torch.Tensor,
    x_teacher: torch.Tensor,
    x_source: torch.Tensor,
    fr_models: object,
) -> torch.Tensor:
    x_teacher = _match_batch(x_teacher.to(x_student.device), x_student.shape[0])
    x_source = _match_batch(x_source.to(x_student.device), x_student.shape[0])
    losses = []
    for input_size, model in _iter_fr_models(fr_models):
        model.eval()
        e_student = _fr_embedding(x_student, input_size, model)
        e_teacher = _fr_embedding(x_teacher, input_size, model)
        e_source = _fr_embedding(x_source, input_size, model)
        d_student = F.normalize(e_student - e_source, dim=-1, eps=1e-8)
        d_teacher = F.normalize(e_teacher - e_source, dim=-1, eps=1e-8)
        losses.append(1.0 - F.cosine_similarity(d_student, d_teacher, dim=-1, eps=1e-8))
    if not losses:
        raise ValueError("teacher_displacement_loss requires at least one FR model.")
    return torch.cat([loss.reshape(-1) for loss in losses]).mean()


def attention_map_loss(
    attn_student: Mapping[Tuple[str, int], torch.Tensor],
    attn_teacher: Mapping[Tuple[str, int], torch.Tensor],
) -> torch.Tensor:
    shared_keys = sorted(set(attn_student.keys()) & set(attn_teacher.keys()))
    if not shared_keys:
        return _zero_like_reference(attn_student, attn_teacher)

    losses = []
    for key in shared_keys:
        student = attn_student[key]
        teacher = attn_teacher[key].to(device=student.device, dtype=student.dtype)
        losses.append(F.mse_loss(student, teacher))
    return torch.stack(losses).mean()


def low_frequency_loss(
    x_student: torch.Tensor,
    x_source: torch.Tensor,
    kernel_size: int = 15,
) -> torch.Tensor:
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd.")
    x_source = _match_batch(x_source.to(x_student.device), x_student.shape[0])
    pad = kernel_size // 2
    low_student = F.avg_pool2d(
        x_student,
        kernel_size=kernel_size,
        stride=1,
        padding=pad,
        count_include_pad=False,
    )
    low_source = F.avg_pool2d(
        x_source,
        kernel_size=kernel_size,
        stride=1,
        padding=pad,
        count_include_pad=False,
    )
    return F.l1_loss(low_student, low_source)


def total_student_loss(
    outputs: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    weights: Optional[Mapping[str, float]] = None,
    fr_models: Optional[object] = None,
    x_student: Optional[torch.Tensor] = None,
    attn_student: Optional[Mapping[Tuple[str, int], torch.Tensor]] = None,
    attn_teacher: Optional[Mapping[Tuple[str, int], torch.Tensor]] = None,
    timestep_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    weights = dict(weights or {})
    components: Dict[str, torch.Tensor] = {}

    if weights.get("z", 1.0) != 0:
        components["delta_z"] = delta_z_loss(
            outputs["delta_z"],
            batch["z_teacher"],
            batch["z_inv"],
            lambda_cos=weights.get("z_cos", 1.0),
        )

    if outputs.get("delta_phi") is not None and weights.get("phi", 1.0) != 0:
        components["delta_phi"] = delta_phi_loss(
            outputs["delta_phi"],
            batch["phi_teacher"],
            batch["phi_base"],
            timestep_weights=timestep_weights,
        )

    if (
        outputs.get("z_initial") is not None
        and outputs.get("z_student") is not None
        and weights.get("refiner", 0.0) != 0
    ):
        components["refiner"] = refiner_latent_loss(
            outputs["z_initial"],
            outputs["z_student"],
            batch["z_teacher"],
            lambda_cos=weights.get("refiner_cos", 1.0),
        )

    if x_student is not None and fr_models is not None:
        if weights.get("target", 0.0) != 0:
            components["target_fr"] = target_fr_loss(
                x_student,
                batch["x_target"],
                fr_models,
            )
        if weights.get("disp", 0.0) != 0:
            components["teacher_disp"] = teacher_displacement_loss(
                x_student,
                batch["x_teacher"],
                batch["x_source"],
                fr_models,
            )
        if weights.get("low", 0.0) != 0:
            components["low_frequency"] = low_frequency_loss(
                x_student,
                batch["x_source"],
                kernel_size=int(weights.get("low_kernel", 15)),
            )

    if (
        attn_student is not None
        and attn_teacher is not None
        and weights.get("attn", 0.0) != 0
    ):
        components["attention"] = attention_map_loss(attn_student, attn_teacher)

    if not components:
        raise ValueError("No active loss components were produced.")

    total = None
    for name, loss in components.items():
        key = {
            "delta_z": "z",
            "delta_phi": "phi",
            "refiner": "refiner",
            "target_fr": "target",
            "teacher_disp": "disp",
            "low_frequency": "low",
            "attention": "attn",
        }[name]
        weighted = float(weights.get(key, 1.0)) * loss
        total = weighted if total is None else total + weighted

    components["total"] = total
    return total, components
