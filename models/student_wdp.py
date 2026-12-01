import math
from typing import Dict, Iterable, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


TensorLikeTimesteps = Union[torch.Tensor, Sequence[int], Sequence[float]]

ABLATION_MODES = {
    "full",
    "no_latent_adapter_refiner",
    "no_nulltext_embedding_adapter",
    "no_target_direction_encoder",
    "no_refiner",
}


def _group_norm(num_channels: int) -> nn.GroupNorm:
    groups = min(32, num_channels)
    while num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(num_groups=groups, num_channels=num_channels)


def zero_module(module: nn.Module) -> nn.Module:
    for parameter in module.parameters():
        nn.init.zeros_(parameter)
    return module


def sinusoidal_timestep_embedding(
    timesteps: TensorLikeTimesteps,
    dim: int,
    max_period: int = 10000,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    if not torch.is_tensor(timesteps):
        timesteps = torch.tensor(timesteps, device=device, dtype=torch.float32)
    else:
        timesteps = timesteps.to(device=device)
        if not timesteps.is_floating_point():
            timesteps = timesteps.float()

    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=timesteps.device, dtype=timesteps.dtype)
        / max(half, 1)
    )
    args = timesteps[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    if dtype is not None:
        emb = emb.to(dtype=dtype)
    return emb


class TargetDirectionEncoder(nn.Module):
    def __init__(self, d_fr: int = 512, cond_dim: int = 512):
        super().__init__()
        self.d_fr = d_fr
        self.cond_dim = cond_dim
        self.net = nn.Sequential(
            nn.Linear(3 * d_fr, 1024),
            nn.SiLU(),
            nn.Linear(1024, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(self, source_fr: torch.Tensor, target_fr: torch.Tensor) -> torch.Tensor:
        if source_fr.shape[-1] != self.d_fr or target_fr.shape[-1] != self.d_fr:
            raise ValueError(
                f"Expected FR feature dim {self.d_fr}, got "
                f"{source_fr.shape[-1]} and {target_fr.shape[-1]}."
            )
        direction = F.normalize(target_fr - source_fr, dim=-1, eps=1e-8)
        q = torch.cat([source_fr, target_fr, direction], dim=-1)
        return self.net(q)


class ConcatTargetConditioner(nn.Module):
    def __init__(self, d_fr: int = 512):
        super().__init__()
        self.d_fr = d_fr
        self.cond_dim = 2 * d_fr

    def forward(self, source_fr: torch.Tensor, target_fr: torch.Tensor) -> torch.Tensor:
        if source_fr.shape[-1] != self.d_fr or target_fr.shape[-1] != self.d_fr:
            raise ValueError(
                f"Expected FR feature dim {self.d_fr}, got "
                f"{source_fr.shape[-1]} and {target_fr.shape[-1]}."
            )
        return torch.cat([source_fr, target_fr], dim=-1)


class FiLMResBlock(nn.Module):
    def __init__(self, channels: int, cond_dim: int = 512):
        super().__init__()
        self.norm1 = _group_norm(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.film = nn.Linear(cond_dim, 2 * channels)
        self.norm2 = _group_norm(channels)
        self.conv2 = zero_module(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]
        h = h * (1 + gamma) + beta
        h = self.conv2(F.silu(self.norm2(h)))
        return residual + h


class SpatialSelfAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.norm = _group_norm(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, kernel_size=1)
        self.proj_out = zero_module(nn.Conv2d(channels, channels, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        q = q.flatten(2).transpose(1, 2)
        k = k.flatten(2).transpose(1, 2)
        v = v.flatten(2).transpose(1, 2)
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / math.sqrt(c), dim=-1)
        out = torch.bmm(attn, v).transpose(1, 2).reshape(b, c, h, w)
        return x + self.proj_out(out)


class LatentAdapter(nn.Module):
    def __init__(
        self,
        latent_channels: int = 4,
        cond_dim: int = 512,
        delta_z_scale: float = 0.1,
        learnable_delta_z_scale: bool = False,
    ):
        super().__init__()
        self.in_conv = nn.Conv2d(latent_channels, 128, kernel_size=3, padding=1)
        self.block1 = FiLMResBlock(128, cond_dim)
        self.down1 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.block2 = FiLMResBlock(256, cond_dim)
        self.attn = SpatialSelfAttention(256)
        self.block3 = FiLMResBlock(256, cond_dim)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up_conv = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.block4 = FiLMResBlock(128, cond_dim)
        self.out_conv = zero_module(
            nn.Conv2d(128, latent_channels, kernel_size=3, padding=1)
        )

        scale = torch.tensor(float(delta_z_scale))
        if learnable_delta_z_scale:
            self.delta_z_scale = nn.Parameter(scale)
        else:
            self.register_buffer("delta_z_scale", scale)

    def forward(self, z_inv: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.in_conv(z_inv)
        h = self.block1(h, cond)
        target_size = h.shape[-2:]
        h = self.down1(h)
        h = self.block2(h, cond)
        h = self.attn(h)
        h = self.block3(h, cond)
        h = self.up1(h)
        if h.shape[-2:] != target_size:
            h = F.interpolate(h, size=target_size, mode="nearest")
        h = self.up_conv(h)
        h = self.block4(h, cond)
        delta_z_raw = self.out_conv(h)
        return self.delta_z_scale * torch.tanh(delta_z_raw)


class NullTextResidualPredictor(nn.Module):
    def __init__(
        self,
        cond_dim: int = 512,
        rank: int = 16,
        num_tokens: int = 77,
        text_dim: int = 768,
        hidden_dim: int = 512,
        time_dim: int = 128,
    ):
        super().__init__()
        self.rank = rank
        self.num_tokens = num_tokens
        self.text_dim = text_dim
        self.time_dim = time_dim

        self.basis = nn.Parameter(torch.empty(rank, num_tokens, text_dim))
        nn.init.normal_(self.basis, mean=0.0, std=0.02)

        self.global_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coeff_mlp = nn.Sequential(
            nn.Linear(hidden_dim + time_dim, hidden_dim),
            nn.SiLU(),
            zero_module(nn.Linear(hidden_dim, rank)),
        )

    def forward(
        self,
        cond: torch.Tensor,
        timesteps: TensorLikeTimesteps,
        phi_shape: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        if phi_shape is not None:
            expected = tuple(phi_shape[-2:])
            actual = (self.num_tokens, self.text_dim)
            if expected != actual:
                raise ValueError(
                    f"Null-text predictor was built for phi shape {actual}, "
                    f"but got {expected}."
                )

        t_emb = sinusoidal_timestep_embedding(
            timesteps,
            self.time_dim,
            device=cond.device,
            dtype=cond.dtype,
        )
        global_code = self.global_mlp(cond)
        b = cond.shape[0]
        t = t_emb.shape[0]
        global_code = global_code[:, None, :].expand(b, t, -1)
        t_emb = t_emb[None, :, :].expand(b, t, -1)
        coeff = self.coeff_mlp(torch.cat([global_code, t_emb], dim=-1))
        return torch.einsum("btr,rnd->btnd", coeff, self.basis.to(coeff.dtype))


class LearnedRefiner(nn.Module):
    def __init__(
        self,
        latent_channels: int = 4,
        cond_dim: int = 512,
        update_scale: float = 0.05,
        max_refine_steps: int = 2,
    ):
        super().__init__()
        self.step_embed = nn.Embedding(max_refine_steps, cond_dim)
        self.in_conv = nn.Conv2d(latent_channels, 128, kernel_size=3, padding=1)
        self.block1 = FiLMResBlock(128, cond_dim)
        self.block2 = FiLMResBlock(128, cond_dim)
        self.out_conv = zero_module(
            nn.Conv2d(128, latent_channels, kernel_size=3, padding=1)
        )
        self.register_buffer("update_scale", torch.tensor(float(update_scale)))

    def forward(
        self,
        z_current: torch.Tensor,
        cond: torch.Tensor,
        step_index: int = 0,
    ) -> torch.Tensor:
        if step_index < 0 or step_index >= self.step_embed.num_embeddings:
            raise ValueError(
                f"step_index must be in [0, {self.step_embed.num_embeddings - 1}], "
                f"got {step_index}."
            )
        step = torch.full(
            (cond.shape[0],),
            int(step_index),
            device=cond.device,
            dtype=torch.long,
        )
        cond = cond + self.step_embed(step)
        h = self.in_conv(z_current)
        h = self.block1(h, cond)
        h = self.block2(h, cond)
        return self.update_scale * torch.tanh(self.out_conv(h))


class WDPStudent(nn.Module):
    def __init__(
        self,
        d_fr: int = 512,
        cond_dim: int = 512,
        latent_channels: int = 4,
        num_tokens: int = 77,
        text_dim: int = 768,
        null_rank: int = 16,
        delta_z_scale: float = 0.1,
        learnable_delta_z_scale: bool = False,
        refiner_update_scale: float = 0.05,
        max_refine_steps: int = 2,
        enable_delta_phi: bool = True,
        enable_latent_adapter: bool = True,
        enable_refiner: bool = True,
        condition_mode: str = "direction",
    ):
        super().__init__()
        if condition_mode not in {"direction", "concat"}:
            raise ValueError(
                f"Unsupported condition_mode={condition_mode}; expected direction|concat."
            )
        self.enable_delta_phi = enable_delta_phi
        self.enable_latent_adapter = enable_latent_adapter
        self.enable_refiner = enable_refiner
        self.condition_mode = condition_mode
        if condition_mode == "concat":
            self.target_encoder = ConcatTargetConditioner(d_fr=d_fr)
            effective_cond_dim = self.target_encoder.cond_dim
        else:
            self.target_encoder = TargetDirectionEncoder(d_fr=d_fr, cond_dim=cond_dim)
            effective_cond_dim = cond_dim
        self.cond_dim = effective_cond_dim

        if enable_latent_adapter:
            self.latent_adapter = LatentAdapter(
                latent_channels=latent_channels,
                cond_dim=effective_cond_dim,
                delta_z_scale=delta_z_scale,
                learnable_delta_z_scale=learnable_delta_z_scale,
            )
        else:
            self.latent_adapter = None
        if enable_delta_phi:
            self.null_text_predictor = NullTextResidualPredictor(
                cond_dim=effective_cond_dim,
                rank=null_rank,
                num_tokens=num_tokens,
                text_dim=text_dim,
            )
        else:
            self.null_text_predictor = None
        if enable_refiner:
            self.refiner = LearnedRefiner(
                latent_channels=latent_channels,
                cond_dim=effective_cond_dim,
                update_scale=refiner_update_scale,
                max_refine_steps=max_refine_steps,
            )
        else:
            self.refiner = None
        self.max_refine_steps = max_refine_steps

    @staticmethod
    def _stack_phi(phi: Union[torch.Tensor, Sequence[torch.Tensor]]) -> torch.Tensor:
        if torch.is_tensor(phi):
            if phi.dim() == 3:
                return phi.unsqueeze(0)
            if phi.dim() == 4:
                return phi
            raise ValueError(f"Expected phi tensor with 3 or 4 dims, got {phi.dim()}.")
        return torch.stack(list(phi), dim=1)

    def forward(
        self,
        z_inv: torch.Tensor,
        phi_base: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]],
        source_fr: torch.Tensor,
        target_fr: torch.Tensor,
        timesteps: Optional[TensorLikeTimesteps] = None,
        num_refine_steps: int = 0,
        delta_z_scale: float = 1.0,
        delta_phi_scale: float = 1.0,
        refiner_scale: float = 1.0,
        ablation_mode: str = "full",
    ) -> Dict[str, Union[torch.Tensor, Iterable[torch.Tensor]]]:
        if ablation_mode not in ABLATION_MODES:
            raise ValueError(
                f"Unsupported ablation_mode={ablation_mode}; "
                f"expected one of {sorted(ABLATION_MODES)}."
            )
        if ablation_mode == "no_target_direction_encoder" and self.condition_mode != "concat":
            raise ValueError(
                "no_target_direction_encoder requires WDPStudent(condition_mode='concat')."
            )

        if num_refine_steps < 0 or num_refine_steps > self.max_refine_steps:
            raise ValueError(
                f"num_refine_steps must be in [0, {self.max_refine_steps}], "
                f"got {num_refine_steps}."
            )

        cond = self.target_encoder(source_fr, target_fr)
        use_latent_adapter = (
            self.enable_latent_adapter
            and self.latent_adapter is not None
            and ablation_mode != "no_latent_adapter_refiner"
        )
        if use_latent_adapter:
            delta_z = self.latent_adapter(z_inv, cond) * float(delta_z_scale)
        else:
            delta_z = torch.zeros_like(z_inv)
        z_initial = z_inv + delta_z

        use_delta_phi = (
            self.enable_delta_phi
            and self.null_text_predictor is not None
            and ablation_mode != "no_nulltext_embedding_adapter"
        )
        if use_delta_phi:
            if phi_base is None:
                raise ValueError("phi_base is required when enable_delta_phi=True.")
            phi_base = self._stack_phi(phi_base)
            if phi_base.shape[0] != z_inv.shape[0]:
                if phi_base.shape[0] == 1:
                    phi_base = phi_base.expand(z_inv.shape[0], -1, -1, -1)
                else:
                    raise ValueError(
                        f"phi_base batch {phi_base.shape[0]} does not match "
                        f"z_inv batch {z_inv.shape[0]}."
                    )
            if timesteps is None:
                timesteps = torch.arange(phi_base.shape[1], device=z_inv.device)
            delta_phi = self.null_text_predictor(
                cond,
                timesteps,
                phi_shape=phi_base.shape[-2:],
            ) * float(delta_phi_scale)
            phi_student = phi_base + delta_phi
        else:
            if phi_base is not None:
                phi_base = self._stack_phi(phi_base)
                if phi_base.shape[0] != z_inv.shape[0] and phi_base.shape[0] == 1:
                    phi_base = phi_base.expand(z_inv.shape[0], -1, -1, -1)
                delta_phi = torch.zeros_like(phi_base)
            else:
                delta_phi = None
            phi_student = phi_base

        z_current = z_initial
        refinement_updates = []
        use_refiner = (
            self.enable_refiner
            and self.refiner is not None
            and ablation_mode not in {"no_latent_adapter_refiner", "no_refiner"}
        )
        if use_refiner:
            for i in range(num_refine_steps):
                update_i = self.refiner(z_current, cond, step_index=i) * float(refiner_scale)
                z_current = z_current + update_i
                refinement_updates.append(update_i)

        return {
            "z_initial": z_initial,
            "z_student": z_current,
            "delta_z": delta_z,
            "delta_phi": delta_phi,
            "phi_student": phi_student,
            "cond": cond,
            "refinement_updates": refinement_updates,
        }
