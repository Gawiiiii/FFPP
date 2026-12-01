import types
from typing import Dict, Iterable, Optional, Sequence, Set, Tuple

import torch


AttentionKey = Tuple[str, int]


def _to_int(value) -> Optional[int]:
    if value is None:
        return None
    if torch.is_tensor(value):
        return int(value.detach().flatten()[0].item())
    return int(value)


def _default_step_indices(num_ddim_steps: int) -> Set[int]:
    if num_ddim_steps <= 1:
        return {0}
    return {
        min(num_ddim_steps - 1, max(0, round((num_ddim_steps - 1) * ratio)))
        for ratio in (0.25, 0.50, 0.75)
    }


class AttentionCapture:
    """Capture selected self-attention maps from a diffusion UNet."""

    def __init__(
        self,
        unet: torch.nn.Module,
        mode: str = "teacher",
        selected_layers: Optional[Sequence[str]] = None,
        selected_step_indices: Optional[Iterable[int]] = None,
        selected_timesteps: Optional[Iterable[int]] = None,
        num_ddim_steps: int = 20,
        average_heads: bool = True,
        detach: bool = True,
        capture_on_cpu: bool = False,
    ):
        if mode not in {"teacher", "student"}:
            raise ValueError("mode must be 'teacher' or 'student'.")
        self.unet = unet
        self.mode = mode
        self.selected_layers = tuple(
            selected_layers or ("mid", "up_blocks.1", "up_blocks.2")
        )
        self.selected_step_indices = set(
            selected_step_indices
            if selected_step_indices is not None
            else _default_step_indices(num_ddim_steps)
        )
        self.selected_timesteps = (
            {int(t) for t in selected_timesteps}
            if selected_timesteps is not None
            else None
        )
        self.average_heads = average_heads
        self.detach = detach
        self.capture_on_cpu = capture_on_cpu
        self.current_step_index: Optional[int] = None
        self.current_timestep: Optional[int] = None
        self.maps: Dict[AttentionKey, torch.Tensor] = {}
        self._patched = []
        self._installed = False

    def __enter__(self):
        self.install()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.remove()

    def install(self):
        if self._installed:
            return self

        candidates = self._select_attention_modules(require_attn1=True)
        if not candidates:
            candidates = self._select_attention_modules(require_attn1=False)
        if not candidates:
            raise RuntimeError(
                "No selected self-attention modules were found in the UNet. "
                "Check selected_layers against unet.named_modules()."
            )

        for name, module in candidates:
            original_forward = module.forward
            module.forward = types.MethodType(
                self._build_forward(name, original_forward),
                module,
            )
            self._patched.append((module, original_forward))

        self._installed = True
        return self

    def remove(self):
        for module, original_forward in reversed(self._patched):
            module.forward = original_forward
        self._patched.clear()
        self._installed = False

    def clear(self):
        self.maps.clear()

    def set_timestep(self, timestep, step_index: Optional[int] = None):
        self.current_timestep = _to_int(timestep)
        self.current_step_index = _to_int(step_index)

    def get_maps(self) -> Dict[AttentionKey, torch.Tensor]:
        return dict(self.maps)

    def _select_attention_modules(self, require_attn1: bool):
        selected = []
        for name, module in self.unet.named_modules():
            class_name = module.__class__.__name__
            if class_name not in {"CrossAttention", "Attention"}:
                continue
            if require_attn1 and "attn1" not in name:
                continue
            if "attn2" in name:
                continue
            if any(layer_key in name for layer_key in self.selected_layers):
                selected.append((name, module))
        return selected

    def _should_capture(self) -> bool:
        step_match = (
            self.current_step_index is not None
            and self.current_step_index in self.selected_step_indices
        )
        timestep_match = (
            self.selected_timesteps is not None
            and self.current_timestep is not None
            and self.current_timestep in self.selected_timesteps
        )
        return step_match or timestep_match

    def _record(self, layer_name: str, module: torch.nn.Module, attn: torch.Tensor):
        if not self._should_capture():
            return
        key_time = self.current_timestep
        if key_time is None:
            key_time = self.current_step_index
        if key_time is None:
            return

        attn_map = attn
        heads = getattr(module, "heads", None)
        if self.average_heads and heads and attn_map.shape[0] % heads == 0:
            batch = attn_map.shape[0] // heads
            attn_map = attn_map.reshape(batch, heads, *attn_map.shape[1:]).mean(dim=1)
        if self.detach:
            attn_map = attn_map.detach()
        if self.capture_on_cpu:
            attn_map = attn_map.cpu()
        self.maps[(layer_name, int(key_time))] = attn_map

    def _head_to_batch(self, module: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        if hasattr(module, "reshape_heads_to_batch_dim"):
            return module.reshape_heads_to_batch_dim(x)
        if hasattr(module, "head_to_batch_dim"):
            return module.head_to_batch_dim(x)
        raise AttributeError("Attention module does not expose a head reshape method.")

    def _batch_to_head(self, module: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        if hasattr(module, "reshape_batch_dim_to_heads"):
            return module.reshape_batch_dim_to_heads(x)
        if hasattr(module, "batch_to_head_dim"):
            return module.batch_to_head_dim(x)
        raise AttributeError("Attention module does not expose a batch reshape method.")

    def _build_forward(self, layer_name: str, original_forward):
        capture = self

        def forward(
            module,
            hidden_states,
            context=None,
            mask=None,
            encoder_hidden_states=None,
            attention_mask=None,
            **kwargs,
        ):
            if encoder_hidden_states is not None:
                context = encoder_hidden_states
            if attention_mask is not None:
                mask = attention_mask

            is_self_attention = context is None
            context_states = hidden_states if is_self_attention else context

            q = module.to_q(hidden_states)
            k = module.to_k(context_states)
            v = module.to_v(context_states)
            q = capture._head_to_batch(module, q)
            k = capture._head_to_batch(module, k)
            v = capture._head_to_batch(module, v)

            scale = getattr(module, "scale", q.shape[-1] ** -0.5)
            sim = torch.einsum("b i d, b j d -> b i j", q, k) * scale
            if mask is not None:
                sim = sim + mask
            attn = sim.softmax(dim=-1)
            if is_self_attention:
                capture._record(layer_name, module, attn)

            out = torch.einsum("b i j, b j d -> b i d", attn, v)
            out = capture._batch_to_head(module, out)
            to_out = module.to_out
            if isinstance(to_out, (torch.nn.ModuleList, list, tuple)):
                for layer in to_out:
                    out = layer(out)
            else:
                out = to_out(out)
            return out

        return forward


def register_attention_capture(
    unet: torch.nn.Module,
    mode: str = "teacher",
    selected_layers: Optional[Sequence[str]] = None,
    selected_step_indices: Optional[Iterable[int]] = None,
    selected_timesteps: Optional[Iterable[int]] = None,
    num_ddim_steps: int = 20,
) -> AttentionCapture:
    capture = AttentionCapture(
        unet=unet,
        mode=mode,
        selected_layers=selected_layers,
        selected_step_indices=selected_step_indices,
        selected_timesteps=selected_timesteps,
        num_ddim_steps=num_ddim_steps,
    )
    capture.install()
    return capture
