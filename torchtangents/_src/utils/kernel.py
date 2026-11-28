# Copyright 2019 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Class with infinite-width NTK and NNGP and PyTorch `__torch_function__` dispatch."""

from contextlib import contextmanager
import dataclasses
import math
import operator as op
import threading
from typing import Any, Callable, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils import _pytree as pytree
from . import utils

DotDimensionNumbers = tuple[tuple[Sequence[int], Sequence[int]], tuple[Sequence[int], Sequence[int]]]


@dataclasses.dataclass
class ConversionConfig:
    preserve_weight_std: bool = True
    parameterization: str = 'standard'
    softmax_mode: str = 'mc'
    n_mc_samples: int = 256
    dtype: Optional[torch.dtype] = None


_CONFIG_TLS = threading.local()


def get_conversion_config() -> ConversionConfig:
    cfg = getattr(_CONFIG_TLS, 'current', None)
    if cfg is None:
        cfg = ConversionConfig()
        _CONFIG_TLS.current = cfg
    return cfg


@contextmanager
def conversion_config(
    *,
    preserve_weight_std: Optional[bool] = None,
    parameterization: Optional[str] = None,
    softmax_mode: Optional[str] = None,
    n_mc_samples: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
):
    """Context manager configuring PyTorch -> Infinite-Width Kernel conversion & dispatch."""
    prev = get_conversion_config()
    updated = ConversionConfig(
        preserve_weight_std=prev.preserve_weight_std if preserve_weight_std is None else bool(preserve_weight_std),
        parameterization=prev.parameterization if parameterization is None else str(parameterization).lower(),
        softmax_mode=prev.softmax_mode if softmax_mode is None else str(softmax_mode).lower(),
        n_mc_samples=prev.n_mc_samples if n_mc_samples is None else int(n_mc_samples),
        dtype=prev.dtype if dtype is None else dtype,
    )
    _CONFIG_TLS.current = updated
    try:
        yield updated
    finally:
        _CONFIG_TLS.current = prev


def extract_weight_bias_std(
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    fan_in: float = 1.0,
    preserve_weight_std: Optional[bool] = None,
) -> tuple[float, Optional[float]]:
    cfg = get_conversion_config()
    preserve = cfg.preserve_weight_std if preserve_weight_std is None else bool(preserve_weight_std)
    if not preserve:
        return 1.0, (1.0 if bias is not None else None)
    if weight is not None:
        w_rms = float(torch.sqrt(torch.mean(weight.detach().float() ** 2)).item())
        w_std = math.sqrt(float(fan_in)) * w_rms
    else:
        w_std = 1.0
    if bias is not None:
        b_std = float(torch.sqrt(torch.mean(bias.detach().float() ** 2)).item())
    else:
        b_std = None
    return w_std, b_std


# Optional active hook callback used by `tt.layer_kernels` to intercept functional dispatches
_LAYER_KERNEL_HOOK_TLS = threading.local()


def _get_layer_kernel_recorder():
    return getattr(_LAYER_KERNEL_HOOK_TLS, 'recorder', None)


def _infer_padding_str(padding: Any) -> str:
    if isinstance(padding, str):
        return padding.upper()
    if isinstance(padding, (tuple, list)):
        return 'SAME' if any(p > 0 for p in padding) else 'VALID'
    if isinstance(padding, int):
        return 'SAME' if padding > 0 else 'VALID'
    return 'VALID'


def _broadcast_kernel_batch(k_src: 'Kernel', target_b1: int, target_b2: int) -> 'Kernel':
    b1_src = k_src.shape1[k_src.batch_axis]
    b2_src = k_src.shape2[k_src.batch_axis]
    if b1_src == target_b1 and b2_src == target_b2:
        return k_src
    if b1_src != 1 or b2_src != 1:
        return k_src

    s1 = list(k_src.shape1)
    s1[k_src.batch_axis] = target_b1
    s2 = list(k_src.shape2)
    s2[k_src.batch_axis] = target_b2

    def _exp_cov(c: Optional[torch.Tensor], b: int) -> Optional[torch.Tensor]:
        if c is None:
            return None
        if k_src.diagonal_batch:
            return c.expand((b,) + c.shape[1:])
        return c.expand((b, b) + c.shape[2:])

    cov1 = _exp_cov(k_src.cov1, target_b1)
    cov2 = None if k_src.cov2 is None else _exp_cov(k_src.cov2, target_b2)
    nngp = k_src.nngp.expand((target_b1, target_b2) + k_src.nngp.shape[2:])
    ntk = k_src.ntk.expand((target_b1, target_b2) + k_src.ntk.shape[2:]) if (k_src.ntk is not None and k_src.ntk.ndim >= 2) else k_src.ntk
    x1_is_x2 = k_src.x1_is_x2 and (target_b1 == target_b2)
    if not x1_is_x2 and cov2 is None and k_src.cov1 is not None:
        cov2 = _exp_cov(k_src.cov1, target_b2)
    return k_src.replace(
        cov1=cov1,
        cov2=cov2,
        nngp=nngp,
        ntk=ntk,
        x1_is_x2=x1_is_x2,
        shape1=tuple(s1),
        shape2=tuple(s2),
    )


def _align_kernels_for_binary(k1: 'Kernel', k2: 'Kernel') -> tuple['Kernel', 'Kernel']:
    # Handle leading broadcast dims (e.g. (T, D) promoted to (1, T, D) vs (B, T, D))
    b1_a, b2_a = k1.shape1[k1.batch_axis], k1.shape2[k1.batch_axis]
    b1_b, b2_b = k2.shape1[k2.batch_axis], k2.shape2[k2.batch_axis]
    target_b1 = max(b1_a, b1_b)
    target_b2 = max(b2_a, b2_b)
    k1 = _broadcast_kernel_batch(k1, target_b1, target_b2)
    k2 = _broadcast_kernel_batch(k2, target_b1, target_b2)
    if not (k1.x1_is_x2 and k2.x1_is_x2):
        if k1.cov2 is None and k1.cov1 is not None:
            k1 = k1.replace(cov2=k1.cov1, x1_is_x2=False)
        if k2.cov2 is None and k2.cov1 is not None:
            k2 = k2.replace(cov2=k2.cov1, x1_is_x2=False)
    return k1, k2


def _combine_kernels_sum(k1: 'Kernel', k2: 'Kernel') -> 'Kernel':
    from ... import stax as _stax
    from ..stax.branching import _preprocess_kernels_for_fan_in
    k1, k2 = _align_kernels_for_binary(k1, k2)
    try:
        out = _stax.FanInSum()([k1, k2])
        if k1._extra_channel_axes:
            out._extra_channel_axes = k1._extra_channel_axes
        return out
    except (NotImplementedError, ValueError):
        ks, is_reversed = _preprocess_kernels_for_fan_in([k1, k2])
        a, b = ks[0], ks[1]
        cov2_a = a.cov2 if a.cov2 is not None else (a.cov1 if a.x1_is_x2 else None)
        cov2_b = b.cov2 if b.cov2 is not None else (b.cov1 if b.x1_is_x2 else None)
        return a.replace(
            cov1=a.cov1 + b.cov1,
            nngp=a.nngp + b.nngp,
            cov2=(cov2_a + cov2_b) if cov2_a is not None and cov2_b is not None else None,
            ntk=(a.ntk + b.ntk) if a.ntk is not None and b.ntk is not None else (a.ntk if a.ntk is not None else b.ntk),
            is_reversed=is_reversed,
            x1_is_x2=(a.x1_is_x2 and b.x1_is_x2),
        )


def _slice_tensor_spatial_to_ref(
    t_base: torch.Tensor,
    ref_k: 'Kernel',
    b_ax: int,
    c_ax: int,
    extra_c: tuple[int, ...],
    had_full_rank: bool,
) -> Optional[torch.Tensor]:
    ref_sp2 = [
        ref_k.shape2[i]
        for i in range(len(ref_k.shape2))
        if i not in (ref_k.batch_axis, ref_k.channel_axis, *extra_c)
    ]
    base_sp_axes = [i for i in range(t_base.ndim) if i not in (b_ax % t_base.ndim, c_ax % t_base.ndim)]
    if len(base_sp_axes) != len(ref_sp2):
        return None
    sl = [slice(None)] * t_base.ndim
    changed = False
    for ax_b, sz2 in zip(base_sp_axes, ref_sp2):
        if t_base.shape[ax_b] > sz2:
            sl[ax_b] = slice(0, sz2)
            changed = True
        elif t_base.shape[ax_b] < sz2:
            return None
    return t_base[tuple(sl)] if changed else None


def _tensor_to_matching_kernel(t: torch.Tensor, ref_k: 'Kernel') -> 'Kernel':
    """Converts a deterministic Tensor or learnable `nn.Parameter` (e.g. positional
    encoding buffer, ViT `pos_embed`, `cls_token`, or RoPE `cos`/`sin`) into a
    Gaussian `Kernel` matching `ref_k`'s layout and spatial/batch structure.
    """
    from ..stax.requirements import _inputs_to_kernel
    cfg = get_conversion_config()
    is_param = isinstance(t, nn.Parameter) and t.requires_grad

    # Align dimensionality with ref_k (ignoring _extra_channel_axes if t lacks them or collapsing 1-sized head dims)
    extra_c = ref_k._extra_channel_axes
    base_ndim = len(ref_k.shape1) - len(extra_c)

    t_work = t.detach()
    if extra_c and t_work.ndim == len(ref_k.shape1):
        # Move extra_c + channel_axis together and flatten into single channel dim so Gram averages over all channels
        non_c = [i for i in range(t_work.ndim) if i not in (ref_k.channel_axis, *extra_c)]
        c_all = list(extra_c) + [ref_k.channel_axis]
        perm = non_c + c_all
        t_perm = t_work.permute(perm)
        t_base = t_perm.reshape(t_perm.shape[:len(non_c)] + (-1,))
        b_ax = non_c.index(ref_k.batch_axis) if ref_k.batch_axis in non_c else 0
        c_ax = t_base.ndim - 1
    else:
        t_base = t_work
        while t_base.ndim < base_ndim:
            t_base = t_base.unsqueeze(0)
        b_ax = 0 if ref_k.batch_axis == 0 else (ref_k.batch_axis % t_base.ndim)
        c_ax = t_base.ndim - 1 if ref_k.channel_axis == len(ref_k.shape1) - 1 else (ref_k.channel_axis % t_base.ndim)

    k_t = _inputs_to_kernel(
        t_base,
        (
            None
            if (ref_k.shape2 is None or ref_k.shape2 == ref_k.shape1)
            else _slice_tensor_spatial_to_ref(t_base, ref_k, b_ax, c_ax, extra_c, len(t.shape) == len(ref_k.shape1))
        ),
        diagonal_batch=ref_k.diagonal_batch,
        diagonal_spatial=ref_k.diagonal_spatial,
        compute_ntk=(ref_k.ntk is not None),
        batch_axis=b_ax,
        channel_axis=c_ax,
        mask_constant=None,
        dtype=ref_k.dtype,
    )
    k_t = k_t.replace(is_gaussian=True)
    if extra_c and len(t.shape) == len(ref_k.shape1):
        s_t1 = list(ref_k.shape1)
        s_t1[ref_k.batch_axis] = t.shape[ref_k.batch_axis]
        for i in range(len(ref_k.shape1)):
            if i not in (ref_k.batch_axis, ref_k.channel_axis, *extra_c):
                s_t1[i] = t.shape[i]
        s_t2 = list(s_t1)
        if ref_k.shape2 is not None and ref_k.shape2 != ref_k.shape1:
            for i in range(len(ref_k.shape1)):
                if i not in (ref_k.batch_axis, ref_k.channel_axis, *extra_c):
                    s_t2[i] = min(s_t1[i], ref_k.shape2[i])
        k_t = k_t.replace(
            shape1=tuple(s_t1),
            shape2=tuple(s_t2),
            batch_axis=ref_k.batch_axis,
            channel_axis=ref_k.channel_axis,
            _extra_channel_axes=extra_c,
        )

    if ref_k.ntk is not None and is_param:
        # Parameter derivative d(x + P)/dP gives identity over shared positions
        spatial_shape = k_t.nngp.shape[2:]
        if ref_k.diagonal_spatial or len(spatial_shape) == 0:
            eye_s = torch.ones_like(k_t.nngp)
        else:
            # Zipped spatial: diagonal across paired spatial axes
            half_dims = k_t.nngp.shape[2::2]
            total_s = math.prod(half_dims)
            eye_flat = torch.eye(total_s, device=ref_k.device, dtype=ref_k.dtype).reshape(half_dims + half_dims)
            eye_zipped = utils.zip_axes(eye_flat, 0)
            b_sz = k_t.shape1[k_t.batch_axis]
            if b_sz == 1:
                eye_s = eye_zipped.unsqueeze(0).unsqueeze(0)
            else:
                b_eye = torch.eye(b_sz, device=ref_k.device, dtype=ref_k.dtype).reshape((b_sz, b_sz) + (1,) * eye_zipped.ndim)
                eye_s = b_eye * eye_zipped.unsqueeze(0).unsqueeze(0)
        scale_ntk = (float(torch.mean(t.detach().float() ** 2).item()) if cfg.parameterization == 'ntk' else 1.0)
        k_t = k_t.replace(ntk=eye_s * scale_ntk)

    return _broadcast_kernel_batch(k_t, ref_k.shape1[ref_k.batch_axis], ref_k.shape2[ref_k.batch_axis])


class TokenInput:
    """Sentinel wrapper for discrete integer token inputs `(x1, x2)` entering an Embedding model."""

    def __init__(
        self,
        x1: torch.Tensor,
        x2: Optional[torch.Tensor] = None,
        *,
        compute_ntk: bool = True,
        diagonal_batch: bool = True,
        diagonal_spatial: bool = False,
        batch_axis: int = 0,
        dtype: Optional[torch.dtype] = None,
    ):
        self.x1 = x1
        self.x2 = x2
        self.compute_ntk = bool(compute_ntk)
        self.diagonal_batch = bool(diagonal_batch)
        self.diagonal_spatial = bool(diagonal_spatial)
        self.batch_axis = int(batch_axis)
        self.dtype = dtype

    @property
    def shape(self) -> torch.Size:
        return self.x1.shape

    @property
    def ndim(self) -> int:
        return self.x1.ndim

    @property
    def device(self) -> torch.device:
        return self.x1.device

    @property
    def dtype_tensor(self) -> torch.dtype:
        return self.x1.dtype

    @property
    def is_nested(self) -> bool:
        return False

    def is_floating_point(self) -> bool:
        return False

    def size(self, dim: Optional[int] = None):
        return self.x1.size() if dim is None else self.x1.size(dim)

    def dim(self) -> int:
        return self.x1.dim()

    def ndimension(self) -> int:
        return self.x1.ndimension()

    def numel(self) -> int:
        return self.x1.numel()

    def __len__(self) -> int:
        return len(self.x1)

    def _map(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> 'TokenInput':
        return TokenInput(
            fn(self.x1),
            None if self.x2 is None else fn(self.x2),
            compute_ntk=self.compute_ntk,
            diagonal_batch=self.diagonal_batch,
            diagonal_spatial=self.diagonal_spatial,
            batch_axis=self.batch_axis,
            dtype=self.dtype,
        )

    def to(self, *args, **kwargs) -> 'TokenInput':
        return self._map(lambda t: t.to(*args, **kwargs))

    def long(self) -> 'TokenInput':
        return self._map(lambda t: t.long())

    def int(self) -> 'TokenInput':
        return self._map(lambda t: t.int())

    def unsqueeze(self, dim: int) -> 'TokenInput':
        new_b = self.batch_axis + (1 if (dim % (self.x1.ndim + 1)) <= (self.batch_axis % self.x1.ndim) else 0)
        out = self._map(lambda t: t.unsqueeze(dim))
        out.batch_axis = new_b
        return out

    def squeeze(self, dim: Optional[int] = None) -> 'TokenInput':
        return self._map(lambda t: t.squeeze() if dim is None else t.squeeze(dim))

    def __getitem__(self, idx) -> 'TokenInput':
        return self._map(lambda t: t[idx])

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func is F.embedding:
            tok: TokenInput = args[0]
            weight: torch.Tensor = args[1]
            padding_idx = args[2] if len(args) > 2 else kwargs.get('padding_idx', None)
            from ..stax.linear import _embedding_kernel_from_tokens
            cfg = get_conversion_config()
            w_std, _ = extract_weight_bias_std(weight, None, fan_in=1.0)
            eff_dtype = tok.dtype if tok.dtype is not None else cfg.dtype
            k_out = _embedding_kernel_from_tokens(
                tok.x1,
                tok.x2,
                out_dim=weight.shape[1],
                W_std=w_std,
                parameterization=cfg.parameterization,
                padding_idx=padding_idx,
                diagonal_batch=tok.diagonal_batch,
                diagonal_spatial=tok.diagonal_spatial,
                batch_axis=tok.batch_axis,
                channel_axis=-1,
                compute_ntk=tok.compute_ntk,
                dtype=eff_dtype,
                has_trainable_weight=weight.requires_grad,
            )
            rec = _get_layer_kernel_recorder()
            if rec is not None:
                k_out = rec('embedding', None, k_out, weight=weight, bias=None, fan_in=1.0, W_std=w_std, b_std=None)
            return k_out

        if func in (torch.Tensor.size,):
            tok = args[0]
            return tok.size(args[1]) if len(args) > 1 else tok.size()
        if func in (torch.Tensor.dim, torch.Tensor.ndimension):
            return args[0].dim()
        if func in (torch.Tensor.numel, torch.numel):
            return args[0].numel()
        if func in (torch.unsqueeze, torch.Tensor.unsqueeze):
            return args[0].unsqueeze(args[1] if len(args) > 1 else kwargs['dim'])
        if func in (torch.squeeze, torch.Tensor.squeeze):
            return args[0].squeeze(args[1] if len(args) > 1 else kwargs.get('dim', None))
        if func is torch.Tensor.__getitem__:
            return args[0][args[1]]
        if func in (torch.Tensor.to,):
            return args[0].to(*args[1:], **kwargs)
        if func in (torch.Tensor.long,):
            return args[0].long()
        if func in (torch.Tensor.int,):
            return args[0].int()
        raise NotImplementedError(
            f"torchtangents.TokenInput does not implement {func}; token IDs must pass into an Embedding layer first."
        )


class _KernelDispatchMode(TorchFunctionMode):
    """Intercepts standalone `F.embedding(pos, weight)` calls (such as `wpe(torch.arange(T))`
    inside `NanoGPT.forward`) during infinite-width kernel evaluation so learned positional
    embeddings produce analytical infinite-width `Kernel`s instead of finite-width `Tensor`s.
    """

    def __init__(
        self,
        *,
        compute_ntk: bool = True,
        diagonal_batch: bool = True,
        diagonal_spatial: bool = False,
        dtype: Optional[torch.dtype] = None,
        seq_len2: Optional[int] = None,
    ):
        super().__init__()
        self.compute_ntk = bool(compute_ntk)
        self.diagonal_batch = bool(diagonal_batch)
        self.diagonal_spatial = bool(diagonal_spatial)
        self.dtype = dtype
        self.seq_len2 = seq_len2

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func is F.embedding and not any(issubclass(t, (Kernel, TokenInput)) for t in types):
            idx_t = args[0]
            weight = args[1]
            padding_idx = args[2] if len(args) > 2 else kwargs.get('padding_idx', None)
            from ..stax.linear import _embedding_kernel_from_tokens
            cfg = get_conversion_config()
            w_std, _ = extract_weight_bias_std(weight, None, fan_in=1.0)
            eff_dtype = self.dtype if self.dtype is not None else cfg.dtype
            idx2 = None
            if self.seq_len2 is not None and idx_t.shape[-1] != self.seq_len2 and idx_t.ndim <= 2:
                idx2 = torch.arange(self.seq_len2, device=idx_t.device, dtype=idx_t.dtype)
                if idx_t.ndim == 2:
                    idx2 = idx2.unsqueeze(0).expand(1, self.seq_len2)
            k_out = _embedding_kernel_from_tokens(
                idx_t,
                idx2,
                out_dim=weight.shape[1],
                W_std=w_std,
                parameterization=cfg.parameterization,
                padding_idx=padding_idx,
                diagonal_batch=self.diagonal_batch,
                diagonal_spatial=self.diagonal_spatial,
                batch_axis=0,
                channel_axis=-1,
                compute_ntk=self.compute_ntk,
                dtype=eff_dtype,
                has_trainable_weight=weight.requires_grad,
            )
            rec = _get_layer_kernel_recorder()
            if rec is not None:
                k_out = rec('embedding', None, k_out, weight=weight, bias=None, fan_in=1.0, W_std=w_std, b_std=None)
            return k_out
        return func(*args, **kwargs)


class _ChannelSecondMoment:
    """Symbolic channel-axis second moment `x.pow(2).mean(dim=-1, keepdim=True)` for custom RMSNorm."""

    def __init__(self, source: 'Kernel', axes: tuple[int, ...], eps: float = 0.0):
        self.source = source
        self.axes = axes
        self.eps = float(eps)

    def _add_eps(self, other) -> '_ChannelSecondMoment':
        if isinstance(other, (int, float)):
            return _ChannelSecondMoment(self.source, self.axes, self.eps + float(other))
        if isinstance(other, torch.Tensor) and other.ndim == 0:
            return _ChannelSecondMoment(self.source, self.axes, self.eps + float(other.detach().item()))
        raise NotImplementedError(f"Unsupported operand for channel second moment + {type(other)}")

    def __add__(self, other):
        return self._add_eps(other)

    def __radd__(self, other):
        return self._add_eps(other)

    def clamp(self, min=None, max=None) -> '_ChannelSecondMoment':
        new_eps = self.eps if min is None else builtins_max(self.eps, float(min))
        return _ChannelSecondMoment(self.source, self.axes, new_eps)

    def rsqrt(self) -> '_ChannelMomentScale':
        return _ChannelMomentScale(self.source, self.axes, self.eps, inv=True)

    def sqrt(self) -> '_ChannelMomentScale':
        return _ChannelMomentScale(self.source, self.axes, self.eps, inv=False)

    def pow(self, exponent) -> '_ChannelMomentScale':
        exp_f = float(exponent)
        if abs(exp_f + 0.5) < 1e-7:
            return self.rsqrt()
        if abs(exp_f - 0.5) < 1e-7:
            return self.sqrt()
        raise NotImplementedError(f"Unsupported exponent {exponent} on channel second moment.")

    def __pow__(self, exponent):
        return self.pow(exponent)

    def to(self, *args, **kwargs) -> '_ChannelSecondMoment':
        return self

    def float(self) -> '_ChannelSecondMoment':
        return self

    def double(self) -> '_ChannelSecondMoment':
        return self

    def half(self) -> '_ChannelSecondMoment':
        return self

    def bfloat16(self) -> '_ChannelSecondMoment':
        return self

    def type_as(self, other) -> '_ChannelSecondMoment':
        return self

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func in (torch.add, torch.Tensor.add, torch.Tensor.__add__):
            lhs, rhs = args[0], args[1]
            return lhs._add_eps(rhs) if isinstance(lhs, _ChannelSecondMoment) else rhs._add_eps(lhs)
        if func is torch.Tensor.__radd__:
            return args[0]._add_eps(args[1])
        if func in (torch.rsqrt, torch.Tensor.rsqrt):
            return args[0].rsqrt()
        if func in (torch.sqrt, torch.Tensor.sqrt):
            return args[0].sqrt()
        if func in (torch.pow, torch.Tensor.pow, torch.Tensor.__pow__):
            exp = args[1] if len(args) > 1 else kwargs['exponent']
            return args[0].pow(exp)
        if func in (torch.clamp, torch.Tensor.clamp):
            min_v = args[1] if len(args) > 1 else kwargs.get('min', None)
            max_v = args[2] if len(args) > 2 else kwargs.get('max', None)
            return args[0].clamp(min=min_v, max=max_v)
        if func in (
            torch.Tensor.to,
            torch.Tensor.float,
            torch.Tensor.double,
            torch.Tensor.half,
            torch.Tensor.bfloat16,
            torch.Tensor.type_as,
        ):
            return args[0]
        raise NotImplementedError(f"Channel second moment does not implement {func}.")


builtins_max = max


class _ChannelMomentScale:
    """Symbolic `(mean(x^2) + eps)^{-1/2}` or `(mean(x^2) + eps)^{+1/2}` factor for custom RMSNorm."""

    def __init__(self, source: 'Kernel', axes: tuple[int, ...], eps: float = 0.0, inv: bool = True):
        self.source = source
        self.axes = axes
        self.eps = float(eps)
        self.inv = bool(inv)

    def reciprocal(self) -> '_ChannelMomentScale':
        return _ChannelMomentScale(self.source, self.axes, self.eps, inv=not self.inv)

    def __mul__(self, other):
        if isinstance(other, Kernel):
            return other.__mul__(self)
        raise NotImplementedError(f"Unsupported operand for _ChannelMomentScale * {type(other)}")

    def __rmul__(self, other):
        if isinstance(other, Kernel):
            return other.__mul__(self)
        raise NotImplementedError(f"Unsupported operand for {type(other)} * _ChannelMomentScale")

    def __rtruediv__(self, other):
        if isinstance(other, Kernel):
            return other.__truediv__(self)
        if isinstance(other, (int, float)) and float(other) == 1.0:
            return self.reciprocal()
        if isinstance(other, torch.Tensor) and other.ndim == 0 and float(other.detach().item()) == 1.0:
            return self.reciprocal()
        raise NotImplementedError(f"Unsupported operand for {type(other)} / _ChannelMomentScale")

    def to(self, *args, **kwargs) -> '_ChannelMomentScale':
        return self

    def float(self) -> '_ChannelMomentScale':
        return self

    def double(self) -> '_ChannelMomentScale':
        return self

    def half(self) -> '_ChannelMomentScale':
        return self

    def bfloat16(self) -> '_ChannelMomentScale':
        return self

    def type_as(self, other) -> '_ChannelMomentScale':
        return self

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func in (torch.mul, torch.Tensor.mul, torch.Tensor.__mul__):
            lhs, rhs = args[0], args[1]
            if isinstance(lhs, Kernel):
                return lhs.__mul__(rhs)
            if isinstance(rhs, Kernel):
                return rhs.__mul__(lhs)
        if func is torch.Tensor.__rmul__:
            return args[0].__rmul__(args[1])
        if func in (torch.div, torch.true_divide, torch.Tensor.div, torch.Tensor.__truediv__):
            lhs, rhs = args[0], args[1]
            if isinstance(lhs, Kernel) and isinstance(rhs, _ChannelMomentScale):
                return lhs.__truediv__(rhs)
            if isinstance(rhs, _ChannelMomentScale):
                return rhs.__rtruediv__(lhs)
        if func in (torch.reciprocal, torch.Tensor.reciprocal):
            return args[0].reciprocal()
        if func in (
            torch.Tensor.to,
            torch.Tensor.float,
            torch.Tensor.double,
            torch.Tensor.half,
            torch.Tensor.bfloat16,
            torch.Tensor.type_as,
        ):
            return args[0]
        raise NotImplementedError(f"_ChannelMomentScale does not implement {func}.")


class Kernel:
    """
    Kernel object representing infinite-width NNGP and NTK matrices.
    The base tensor (`self._raw` / `self.nngp`) corresponds to the NNGP matrix.
    """

    is_nested: bool = False

    def __init__(self, nngp, ntk=None, cov1=None, cov2=None, x1_is_x2=None,
                 is_gaussian=False, is_reversed=False, is_input=False,
                 diagonal_batch=False, diagonal_spatial=False,
                 shape1=None, shape2=None, batch_axis=0, channel_axis=1,
                 is_height_aware=False, mask1=None, mask2=None,
                 _extra_channel_axes: tuple[int, ...] = (),
                 _is_complex_view: bool = False):
        if isinstance(nngp, Kernel):
            nngp = nngp._raw

        # Ensure nngp is a tensor on the correct device
        if not isinstance(nngp, torch.Tensor):
            if cov1 is not None and isinstance(cov1, torch.Tensor):
                nngp = torch.as_tensor(nngp, device=cov1.device)
            elif ntk is not None and isinstance(ntk, torch.Tensor):
                nngp = torch.as_tensor(nngp, device=ntk.device)
            else:
                nngp = torch.as_tensor(nngp)

        self._raw = nngp
        self.ntk = ntk
        self.cov1 = cov1 if cov1 is not None else self._raw

        # Structural metadata must be Python objects to avoid graph breaks
        self.x1_is_x2 = bool(x1_is_x2.item() if isinstance(x1_is_x2, torch.Tensor) else (True if x1_is_x2 is None else x1_is_x2))
        if self.x1_is_x2:
            self.cov2 = self.cov1 if cov2 is not None else None
        else:
            self.cov2 = cov2
        self.is_gaussian = bool(is_gaussian.item() if isinstance(is_gaussian, torch.Tensor) else is_gaussian)
        self.is_input = bool(is_input.item() if isinstance(is_input, torch.Tensor) else is_input)
        self.diagonal_batch = bool(diagonal_batch)
        self.diagonal_spatial = bool(diagonal_spatial)
        self.is_reversed = bool(is_reversed)

        self.shape1 = tuple(shape1) if shape1 is not None else None
        self.shape2 = tuple(shape2) if shape2 is not None else None

        self.batch_axis = batch_axis
        self.channel_axis = channel_axis
        self.is_height_aware = bool(is_height_aware)

        self.mask1 = mask1
        self.mask2 = mask2
        self._extra_channel_axes = tuple(_extra_channel_axes) if _extra_channel_axes else ()
        self._is_complex_view = bool(_is_complex_view)
        self._linear_parent = None
        self._relu_parent = None
        self._square_parent = None
        self._unweighted_rmsnorm = None

    @property
    def nngp(self) -> torch.Tensor:
        return self._raw

    @property
    def device(self) -> torch.device:
        return self._raw.device

    @property
    def dtype(self) -> torch.dtype:
        return self._raw.dtype

    @property
    def shape(self) -> torch.Size:
        return self._raw.shape

    @property
    def ndim(self) -> int:
        return self._raw.ndim

    def is_floating_point(self) -> bool:
        return not self._is_complex_view

    def is_complex(self) -> bool:
        return bool(self._is_complex_view)

    def size(self, dim: Optional[int] = None):
        if self.shape1 is not None:
            s = torch.Size(self.shape1)
        else:
            s = self._raw.shape
        return s if dim is None else s[dim]

    def dim(self) -> int:
        return len(self.shape1) if self.shape1 is not None else self._raw.ndim

    def ndimension(self) -> int:
        return self.dim()

    def numel(self) -> int:
        return math.prod(self.shape1) if self.shape1 is not None else self._raw.numel()

    def contiguous(self, *args, **kwargs) -> 'Kernel':
        return self

    _SAFE_RAW_ATTRS = frozenset({
        'is_cuda', 'is_cpu', 'is_meta', 'is_mps', 'is_xpu',
        'layout', 'grad', 'grad_fn', 'is_leaf', 'retains_grad',
    })

    def __getattr__(self, name: str):
        if name.startswith('_') or '_raw' not in self.__dict__:
            raise AttributeError(name)
        if name in self._SAFE_RAW_ATTRS:
            return getattr(self._raw, name)
        if hasattr(torch.Tensor, name):
            raise NotImplementedError(
                f"torchtangents.Kernel does not yet implement Tensor.{name}; "
                f"register a kernel handler or stax conversion instead of unwrapping raw covariances."
            )
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    @property
    def requires_grad(self) -> bool:
        return self._raw.requires_grad

    def __len__(self) -> int:
        return self.shape1[0] if self.shape1 is not None else len(self._raw)

    def __repr__(self) -> str:
        return f"Kernel(nngp={self._raw}, ntk={self.ntk}, cov1={self.cov1}, cov2={self.cov2})"

    def to(self, *args, **kwargs) -> 'Kernel':
        out = self.replace(
            nngp=self._raw.to(*args, **kwargs),
            ntk=self.ntk.to(*args, **kwargs) if self.ntk is not None else None,
            cov1=self.cov1.to(*args, **kwargs) if self.cov1 is not None else None,
            cov2=self.cov2.to(*args, **kwargs) if self.cov2 is not None else None,
        )
        if self._relu_parent is not None:
            out._relu_parent = self._relu_parent.to(*args, **kwargs)
        if self._square_parent is not None:
            out._square_parent = self._square_parent.to(*args, **kwargs)
        if self._unweighted_rmsnorm is not None:
            k_src, axes, eps = self._unweighted_rmsnorm
            out._unweighted_rmsnorm = (k_src.to(*args, **kwargs), axes, eps)
        return out

    def float(self) -> 'Kernel':
        return self.to(torch.float32)

    def double(self) -> 'Kernel':
        return self.to(torch.float64)

    def half(self) -> 'Kernel':
        return self.to(torch.float16)

    def bfloat16(self) -> 'Kernel':
        return self.to(torch.bfloat16)

    def type_as(self, other) -> 'Kernel':
        return self.to(dtype=other.dtype, device=other.device)

    def cpu(self) -> 'Kernel':
        return self.to('cpu')

    def cuda(self, device=None) -> 'Kernel':
        return self.to(f'cuda:{device}' if device is not None else 'cuda')

    def clone(self) -> 'Kernel':
        out = self.replace(
            nngp=self._raw.clone(),
            ntk=self.ntk.clone() if self.ntk is not None else None,
            cov1=self.cov1.clone() if self.cov1 is not None else None,
            cov2=self.cov2.clone() if self.cov2 is not None else None,
        )
        out._relu_parent = self._relu_parent
        out._square_parent = self._square_parent
        out._unweighted_rmsnorm = self._unweighted_rmsnorm
        return out

    def detach(self) -> 'Kernel':
        out = self.replace(
            nngp=self._raw.detach(),
            ntk=self.ntk.detach() if self.ntk is not None else None,
            cov1=self.cov1.detach() if self.cov1 is not None else None,
            cov2=self.cov2.detach() if self.cov2 is not None else None,
        )
        out._relu_parent = self._relu_parent.detach() if self._relu_parent is not None else None
        out._square_parent = self._square_parent.detach() if self._square_parent is not None else None
        if self._unweighted_rmsnorm is not None:
            k_src, axes, eps = self._unweighted_rmsnorm
            out._unweighted_rmsnorm = (k_src.detach(), axes, eps)
        return out

    def __neg__(self) -> 'Kernel':
        return self

    def __add__(self, other):
        if isinstance(other, Kernel):
            return _combine_kernels_sum(self, other)
        if isinstance(other, (int, float)):
            if other == 0:
                return self
            shift = float(other) ** 2
            return self.replace(
                cov1=self.cov1 + shift,
                cov2=None if self.cov2 is None else (self.cov2 + shift),
                nngp=self._raw + shift,
            )
        if isinstance(other, torch.Tensor):
            if other.ndim == 0:
                shift = (other.to(dtype=self.dtype, device=self.device)) ** 2
                ntk_new = self.ntk
                if ntk_new is not None and isinstance(other, nn.Parameter) and other.requires_grad:
                    cfg = get_conversion_config()
                    ntk_new = ntk_new + (shift if cfg.parameterization == 'ntk' else 1.0)
                return self.replace(
                    cov1=self.cov1 + shift,
                    cov2=None if self.cov2 is None else (self.cov2 + shift),
                    nngp=self._raw + shift,
                    ntk=ntk_new,
                )
            # Channel-only vector/broadcast bias (e.g. (D,) or (1, 1, D))
            if other.shape[-1] == self.shape1[self.channel_axis] and math.prod(other.shape[:-1]) == 1:
                shift = torch.mean(other.detach().to(dtype=self.dtype, device=self.device) ** 2)
                ntk_new = self.ntk
                if ntk_new is not None and isinstance(other, nn.Parameter) and other.requires_grad:
                    cfg = get_conversion_config()
                    ntk_new = ntk_new + (shift if cfg.parameterization == 'ntk' else 1.0)
                return self.replace(
                    cov1=self.cov1 + shift,
                    cov2=None if self.cov2 is None else (self.cov2 + shift),
                    nngp=self._raw + shift,
                    ntk=ntk_new,
                )
            # Positional / spatial tensor or Parameter (e.g. (T, D) or (1, T, D))
            k_other = _tensor_to_matching_kernel(other, self)
            return _combine_kernels_sum(self, k_other)
        raise NotImplementedError(f"Unsupported operand type for Kernel + {type(other)}")

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, Kernel):
            return _combine_kernels_sum(self, other)
        return self.__add__(-other)

    def __rsub__(self, other):
        return (-self).__add__(other)

    def _apply_unweighted_rmsnorm(self, axes: tuple[int, ...], eps: float) -> 'Kernel':
        from ... import stax as _stax
        cfg = get_conversion_config()
        eff_eps = float(eps) if eps and eps > 0 else torch.finfo(self.dtype).eps
        ndim = len(self.shape1)
        norm_axes = tuple(ax % ndim for ax in axes)
        if (self.channel_axis % ndim) not in norm_axes:
            norm_axes = (self.channel_axis % ndim,) + norm_axes
        k_in = self if bool(self.is_gaussian) else self.replace(is_gaussian=True)
        k_out = _stax.RMSNorm(
            axis=norm_axes,
            eps=eff_eps,
            batch_axis=self.batch_axis,
            channel_axis=self.channel_axis,
            W_std=1.0,
            parameterization=cfg.parameterization,
            has_trainable_weight=False,
        )(k_in)
        if self._extra_channel_axes:
            k_out = k_out.replace(_extra_channel_axes=self._extra_channel_axes)
        k_out._unweighted_rmsnorm = (k_in, norm_axes, eff_eps)
        return k_out

    def pow(self, exponent) -> 'Kernel':
        from ... import stax as _stax
        if isinstance(exponent, torch.Tensor) and exponent.ndim == 0:
            exponent = exponent.detach().item()
        if not (isinstance(exponent, int) or (isinstance(exponent, float) and float(exponent).is_integer())):
            raise NotImplementedError(f"Kernel.pow requires a non-negative integer exponent, got {exponent}.")
        d = int(exponent)
        if d < 0:
            raise NotImplementedError(f"Kernel.pow requires a non-negative integer exponent, got {d}.")
        if d == 1:
            return self
        if self._relu_parent is not None:
            k_src = self._relu_parent
            out = _stax.RectifiedMonomial(d)(k_src)
            if self._extra_channel_axes:
                out = out.replace(_extra_channel_axes=self._extra_channel_axes)
            return out
        if self.is_gaussian:
            out = _stax.Monomial(d)(self)
            if self._extra_channel_axes:
                out = out.replace(_extra_channel_axes=self._extra_channel_axes)
            if d == 2:
                out._square_parent = self
            return out
        if d == 2:
            out = _stax.Monomial(2)(self.replace(is_gaussian=True))
            if self._extra_channel_axes:
                out = out.replace(_extra_channel_axes=self._extra_channel_axes)
            out._square_parent = self
            return out
        raise NotImplementedError(
            "Kernel.pow is only supported on Gaussian kernels or immediately after ReLU (e.g. F.relu(x) ** k)."
        )

    def __pow__(self, exponent) -> 'Kernel':
        return self.pow(exponent)

    def square(self) -> 'Kernel':
        return self.pow(2)

    def view_as_complex(self) -> 'Kernel':
        if self._is_complex_view:
            return self
        ndim_old = len(self.shape1)
        if ndim_old < 2 or self.shape1[-1] != 2 or (ndim_old - 1) not in (self.channel_axis, *self._extra_channel_axes):
            raise NotImplementedError(
                f"torch.view_as_complex on Kernel requires trailing channel dim of size 2, got shape {self.shape1}."
            )
        rem_c = sorted(ax for ax in (self.channel_axis, *self._extra_channel_axes) if ax < ndim_old - 1)
        if not rem_c:
            raise NotImplementedError("torch.view_as_complex requires at least one remaining channel dimension.")
        return self.replace(
            shape1=self.shape1[:-1],
            shape2=self.shape2[:-1] if self.shape2 is not None else None,
            channel_axis=rem_c[-1],
            _extra_channel_axes=tuple(rem_c[:-1]),
            _is_complex_view=True,
        )

    def view_as_real(self) -> 'Kernel':
        if not self._is_complex_view:
            raise NotImplementedError("torch.view_as_real on Kernel requires a complex-viewed Kernel.")
        old_ndim = len(self.shape1)
        new_extra = tuple(sorted((*self._extra_channel_axes, self.channel_axis)))
        return self.replace(
            shape1=self.shape1 + (2,),
            shape2=(self.shape2 + (2,)) if self.shape2 is not None else None,
            channel_axis=old_ndim,
            _extra_channel_axes=new_extra,
            _is_complex_view=False,
        )

    def conj(self) -> 'Kernel':
        return self

    def __mul__(self, other):
        if isinstance(other, _ChannelMomentScale):
            if not other.inv:
                raise NotImplementedError("Multiplying Kernel by non-inverted RMS factor; use `/` or `rsqrt`.")
            return self._apply_unweighted_rmsnorm(other.axes, other.eps)
        if other is self:
            return self.pow(2)
        if isinstance(other, Kernel):
            from ... import stax as _stax
            k1, k2 = _align_kernels_for_binary(self, other)
            out = _stax.FanInProd()([k1, k2])
            if k1._extra_channel_axes:
                out = out.replace(_extra_channel_axes=k1._extra_channel_axes)
            return out
        if isinstance(other, (int, float)):
            var = float(other) ** 2
            return self.replace(
                nngp=self._raw * var,
                ntk=self.ntk * var if self.ntk is not None else None,
                cov1=self.cov1 * var,
                cov2=self.cov2 * var if self.cov2 is not None else None,
            )
        if isinstance(other, torch.Tensor):
            if self._is_complex_view and other.is_complex():
                k_real = self.view_as_real()
                f = other.detach()
                while f.ndim < len(self.shape1):
                    f = f.unsqueeze(0)
                f_real = torch.view_as_real(f).to(dtype=self.dtype, device=self.device)
                k_f = _tensor_to_matching_kernel(f_real, k_real)
                k1, k2 = _align_kernels_for_binary(k_real, k_f)
                # Complex entry (c + i s) on 2D isotropic pair has 1/2 Tr(M_t^T M_s) = c_t c_s + s_t s_s = 2 * real_gram
                c2_f = None if k2.cov2 is None else (2.0 * k2.cov2)
                cov1 = k1.cov1 * (2.0 * k2.cov1)
                cov2 = None if (k1.cov2 is None or c2_f is None) else (cov1 if (k1.x1_is_x2 and k2.x1_is_x2) else k1.cov2 * c2_f)
                nngp = k1.nngp * (2.0 * k2.nngp)
                ntk = (k1.ntk * (2.0 * k2.nngp)) if k1.ntk is not None else None
                return k1.replace(cov1=cov1, cov2=cov2, nngp=nngp, ntk=ntk, is_gaussian=k1.is_gaussian).view_as_complex()

            if other.ndim == 0:
                var = (other.to(dtype=self.dtype, device=self.device)) ** 2
                ntk_new = self.ntk * var if self.ntk is not None else None
                if ntk_new is not None and isinstance(other, nn.Parameter) and other.requires_grad:
                    ntk_new = ntk_new + self._raw
                return self.replace(
                    nngp=self._raw * var,
                    ntk=ntk_new,
                    cov1=self.cov1 * var,
                    cov2=self.cov2 * var if self.cov2 is not None else None,
                )
            # Channel-only scaling vector (e.g. custom RMSNorm `self.weight * x` or LayerScale `gamma * x`)
            if other.shape[-1] == self.shape1[self.channel_axis] and math.prod(other.shape[:-1]) == 1:
                cfg = get_conversion_config()
                w_std, _ = extract_weight_bias_std(other, None, fan_in=1.0)
                var = w_std ** 2
                ntk_new = self.ntk * var if self.ntk is not None else None
                has_w_grad = bool(other.requires_grad)
                if ntk_new is not None and has_w_grad:
                    if self._unweighted_rmsnorm is not None:
                        if cfg.parameterization == 'standard':
                            ntk_new = ntk_new + self._raw
                    else:
                        ntk_new = ntk_new + (self._raw * var if cfg.parameterization == 'ntk' else self._raw)
                k_out = self.replace(
                    nngp=self._raw * var,
                    ntk=ntk_new,
                    cov1=self.cov1 * var,
                    cov2=self.cov2 * var if self.cov2 is not None else None,
                )
                rec = _get_layer_kernel_recorder()
                if rec is not None and has_w_grad:
                    k_in_rec = self._unweighted_rmsnorm[0] if self._unweighted_rmsnorm is not None else self
                    k_out = rec('rms_norm', k_in_rec, k_out, weight=other, bias=None, fan_in=1.0, W_std=w_std, b_std=None)
                return k_out
            # Spatial + channel tensor modulation (e.g. RoPE `q * cos` and `rotate_half(q) * sin`)
            k_other = _tensor_to_matching_kernel(other, self)
            k1, k2 = _align_kernels_for_binary(self, k_other)
            cov1 = k1.cov1 * k2.cov1
            cov2 = None if (k1.cov2 is None or k2.cov2 is None) else (cov1 if (k1.x1_is_x2 and k2.x1_is_x2) else k1.cov2 * k2.cov2)
            nngp = k1.nngp * k2.nngp
            ntk = None
            if k1.ntk is not None:
                ntk = k1.ntk * k2.nngp
                if isinstance(other, nn.Parameter) and other.requires_grad and k2.ntk is not None:
                    ntk = ntk + k1.nngp * k2.ntk
            return k1.replace(cov1=cov1, cov2=cov2, nngp=nngp, ntk=ntk, is_gaussian=k1.is_gaussian)
        raise NotImplementedError(f"Unsupported operand type for Kernel * {type(other)}")

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, _ChannelMomentScale):
            if other.inv:
                raise NotImplementedError("Dividing Kernel by already-inverted RMS factor; use `*` instead.")
            return self._apply_unweighted_rmsnorm(other.axes, other.eps)
        if isinstance(other, (int, float)):
            return self.__mul__(1.0 / float(other))
        if isinstance(other, torch.Tensor) and other.ndim == 0:
            return self.__mul__(1.0 / other)
        raise NotImplementedError(f"Unsupported operand type for Kernel / {type(other)}")

    @classmethod
    def from_inputs(
        cls,
        x1: torch.Tensor,
        x2: Optional[torch.Tensor] = None,
        compute_ntk: bool = True,
        diagonal_batch: bool = True,
        diagonal_spatial: bool = False,
        batch_axis: int = 0,
        channel_axis: Union[int, str] = 1,
        mask_constant: Optional[float] = None,
        eps: float = 1e-12,
        dtype: Optional[torch.dtype] = None,
    ) -> 'Kernel':
        """Constructs an initial infinite-width Kernel directly from input tensor(s)."""
        from ..stax.requirements import _inputs_to_kernel
        eff_dtype = dtype if dtype is not None else get_conversion_config().dtype
        return _inputs_to_kernel(
            x1,
            x2,
            compute_ntk=compute_ntk,
            diagonal_batch=diagonal_batch,
            diagonal_spatial=diagonal_spatial,
            batch_axis=batch_axis,
            channel_axis=channel_axis,
            mask_constant=mask_constant,
            eps=eps,
            dtype=eff_dtype,
        )

    def replace(self,
                nngp=None, ntk=None, cov1=None, cov2=None, x1_is_x2=None,
                is_gaussian=None, is_reversed=None, is_input=False if False else None,
                diagonal_batch=None, diagonal_spatial=None,
                shape1=None, shape2=None, batch_axis=None, channel_axis=None,
                is_height_aware=None, mask1=None, mask2=None,
                _extra_channel_axes=None,
                _is_complex_view=None) -> 'Kernel':
        """
        Returns a new Kernel with updated attributes.
        Uses explicit arguments to avoid dynamic kwargs specialization in torch.compile.
        """
        new_x1_is_x2 = x1_is_x2 if x1_is_x2 is not None else self.x1_is_x2
        new_cov1 = cov1 if cov1 is not None else self.cov1
        if new_x1_is_x2:
            new_cov2 = new_cov1 if (cov2 is not None or self.cov2 is not None) else None
        else:
            new_cov2 = cov2 if cov2 is not None else self.cov2

        new_s1 = shape1 if shape1 is not None else self.shape1
        if _extra_channel_axes is not None:
            new_extra = _extra_channel_axes
        elif new_s1 is not None and self.shape1 is not None and len(new_s1) != len(self.shape1):
            new_extra = ()
        else:
            new_extra = self._extra_channel_axes

        out = Kernel(
            nngp=nngp if nngp is not None else self.nngp,
            ntk=ntk if ntk is not None else self.ntk,
            cov1=new_cov1,
            cov2=new_cov2,
            x1_is_x2=new_x1_is_x2,
            is_gaussian=is_gaussian if is_gaussian is not None else self.is_gaussian,
            is_reversed=is_reversed if is_reversed is not None else self.is_reversed,
            is_input=is_input if is_input is not None else self.is_input,
            diagonal_batch=diagonal_batch if diagonal_batch is not None else self.diagonal_batch,
            diagonal_spatial=diagonal_spatial if diagonal_spatial is not None else self.diagonal_spatial,
            shape1=new_s1,
            shape2=shape2 if shape2 is not None else self.shape2,
            batch_axis=batch_axis if batch_axis is not None else self.batch_axis,
            channel_axis=channel_axis if channel_axis is not None else self.channel_axis,
            is_height_aware=is_height_aware if is_height_aware is not None else self.is_height_aware,
            mask1=mask1 if mask1 is not None else self.mask1,
            mask2=mask2 if mask2 is not None else self.mask2,
            _extra_channel_axes=new_extra,
            _is_complex_view=_is_complex_view if _is_complex_view is not None else self._is_complex_view,
        )
        shape_unchanged = (shape1 is None or tuple(shape1) == self.shape1) and (shape2 is None or tuple(shape2) == self.shape2)
        if nngp is None and ntk is None and cov1 is None and cov2 is None and shape_unchanged:
            out._linear_parent = self._linear_parent
            out._relu_parent = self._relu_parent
            out._square_parent = self._square_parent
            out._unweighted_rmsnorm = self._unweighted_rmsnorm
        return out

    def __getitem__(self, idx) -> 'Kernel':
        ndim = len(self.shape1)
        if idx is None or (isinstance(idx, tuple) and any(s is None for s in idx)):
            # Handle None / newaxis indexing via unsqueeze steps
            k_cur = self
            items = (idx,) if not isinstance(idx, tuple) else idx
            non_none_idx = []
            unsqueeze_positions = []
            pos = 0
            for item in items:
                if item is None:
                    unsqueeze_positions.append(pos)
                    pos += 1
                elif item is Ellipsis:
                    non_none_idx.append(Ellipsis)
                    rem = len(self.shape1) - sum(1 for x in items if x is not None and x is not Ellipsis)
                    pos += rem
                else:
                    non_none_idx.append(item)
                    if not isinstance(item, int):
                        pos += 1
            if any(x != slice(None) and x is not Ellipsis for x in non_none_idx):
                k_cur = k_cur[tuple(non_none_idx)]
            for u_pos in unsqueeze_positions:
                k_cur = k_cur._unsqueeze_dim(u_pos)
            return k_cur

        idx_can = utils.canonicalize_idx(idx, ndim)

        channel_idx = idx_can[self.channel_axis]
        batch_idx = idx_can[self.batch_axis]

        if isinstance(channel_idx, int):
            raise NotImplementedError(f'Integer indexing into the channel axis {self.channel_axis} is not supported in the infinite-width limit.')
        if isinstance(batch_idx, int):
            raise NotImplementedError('Indexing the batch axis with an integer removes the batch dimension.')

        # Check if channel_idx is a non-trivial slice (e.g. `x[..., :D//2]` in RoPE `rotate_half`)
        c_size1 = len(range(*channel_idx.indices(self.shape1[self.channel_axis])))
        c_size2 = len(range(*channel_idx.indices(self.shape2[self.channel_axis]))) if self.shape2 is not None else c_size1
        if c_size1 <= 0:
            raise ValueError(f'Empty slice on channel_axis {self.channel_axis}.')

        k_work = self
        if channel_idx != slice(None) and self._linear_parent is not None:
            k_in_p, w_p, b_p, p_cfg = self._linear_parent
            w_slice = w_p[channel_idx]
            b_slice = b_p[channel_idx] if b_p is not None else None
            with conversion_config(**p_cfg):
                k_work = F.linear(k_in_p, w_slice, b_slice)
            idx_can_list = list(idx_can)
            idx_can_list[self.channel_axis] = slice(None)
            idx_can = tuple(idx_can_list)

        extra_set = set(k_work._extra_channel_axes)
        spatial_axes = [i for i in range(ndim) if i not in (k_work.batch_axis, k_work.channel_axis, *extra_set)]
        spatial_idx = tuple(idx_can[i] for i in spatial_axes)

        all_spatial_full = all(s == slice(None) for s in spatial_idx) and (batch_idx == slice(None))
        if all_spatial_full:
            # Pure channel / extra-channel slice or integer index (e.g. `qkv[0]` on `(3, B, H, T, d_h)`)
            new_s1 = list(utils.slice_shape(k_work.shape1, idx_can))
            new_s2 = list(utils.slice_shape(k_work.shape2, idx_can)) if k_work.shape2 is not None else None
            new_c = k_work.channel_axis
            new_b = k_work.batch_axis
            new_extra = list(k_work._extra_channel_axes)
            for i in range(ndim - 1, -1, -1):
                if isinstance(idx_can[i], int):
                    if i in new_extra:
                        new_extra.remove(i)
                    new_extra = [e - 1 if e > i else e for e in new_extra]
                    if i < new_c:
                        new_c -= 1
                    if i < new_b:
                        new_b -= 1
            return k_work.replace(
                shape1=tuple(new_s1),
                shape2=tuple(new_s2) if new_s2 is not None else None,
                batch_axis=new_b,
                channel_axis=new_c,
                _extra_channel_axes=tuple(new_extra),
            )

        nngp_raw = k_work._raw
        if k_work.is_reversed:
            spatial_idx = spatial_idx[::-1]

        if not k_work.diagonal_spatial:
            spatial_idx = tuple(v for s in spatial_idx for v in (s, s))

        nngp_batch_slice = (batch_idx, batch_idx)
        cov_batch_slice = (batch_idx,) if k_work.diagonal_batch else (batch_idx, batch_idx)

        nngp_slice = nngp_batch_slice + spatial_idx
        cov_slice = cov_batch_slice + spatial_idx

        nngp = nngp_raw[nngp_slice]
        ntk = k_work.ntk[nngp_slice] if k_work.ntk is not None and k_work.ntk.ndim > 0 else k_work.ntk
        cov1 = k_work.cov1[cov_slice] if k_work.cov1 is not None else None
        cov2 = k_work.cov2[cov_slice] if k_work.cov2 is not None else None

        new_channel_axis, new_batch_axis = k_work.channel_axis, k_work.batch_axis
        new_extra = list(k_work._extra_channel_axes)
        for i, s in reversed(list(enumerate(idx_can))):
            if isinstance(s, int):
                if i in new_extra:
                    new_extra.remove(i)
                new_extra = [e - 1 if e > i else e for e in new_extra]
                if i < new_channel_axis:
                    new_channel_axis -= 1
                if i < new_batch_axis:
                    new_batch_axis -= 1

        return k_work.replace(
            nngp=nngp, ntk=ntk, cov1=cov1, cov2=cov2,
            channel_axis=new_channel_axis,
            batch_axis=new_batch_axis,
            shape1=utils.slice_shape(k_work.shape1, idx_can),
            shape2=utils.slice_shape(k_work.shape2, idx_can),
            mask1=k_work.mask1[idx] if k_work.mask1 is not None else None,
            mask2=k_work.mask2[idx] if k_work.mask2 is not None else None,
            _extra_channel_axes=tuple(new_extra),
        )

    def _unsqueeze_dim(self, dim: int) -> 'Kernel':
        new_ndim = len(self.shape1) + 1
        d = dim % new_ndim
        s1 = list(self.shape1)
        s1.insert(d, 1)
        s2 = list(self.shape2)
        s2.insert(d, 1)
        new_b = self.batch_axis + (1 if d <= self.batch_axis else 0)
        new_c = self.channel_axis + (1 if d <= self.channel_axis else 0)
        new_extra = tuple(e + (1 if d <= e else 0) for e in self._extra_channel_axes) + (d,)
        return self.replace(
            shape1=tuple(s1),
            shape2=tuple(s2),
            batch_axis=new_b,
            channel_axis=new_c,
            _extra_channel_axes=new_extra,
        )

    def _squeeze_dim(self, dim: Optional[int] = None) -> 'Kernel':
        ndim = len(self.shape1)
        if dim is not None:
            d = dim % ndim
            if self.shape1[d] != 1:
                return self
            if d in (self.batch_axis, self.channel_axis):
                return self
            if d in self._extra_channel_axes:
                s1 = list(self.shape1)
                s1.pop(d)
                s2 = list(self.shape2)
                s2.pop(d)
                new_b = self.batch_axis - (1 if d < self.batch_axis else 0)
                new_c = self.channel_axis - (1 if d < self.channel_axis else 0)
                new_extra = tuple(e - 1 if e > d else e for e in self._extra_channel_axes if e != d)
                return self.replace(shape1=tuple(s1), shape2=tuple(s2), batch_axis=new_b, channel_axis=new_c, _extra_channel_axes=new_extra)
            return self[tuple(0 if i == d else slice(None) for i in range(ndim))]
        k_cur = self
        for d in range(ndim - 1, -1, -1):
            if k_cur.shape1[d] == 1 and d not in (k_cur.batch_axis, k_cur.channel_axis):
                k_cur = k_cur._squeeze_dim(d)
        return k_cur

    def unsqueeze(self, dim: int) -> 'Kernel':
        return self._unsqueeze_dim(dim)

    def squeeze(self, dim: Optional[int] = None) -> 'Kernel':
        return self._squeeze_dim(dim)

    def mean(self, dim: Optional[Union[int, Sequence[int]]] = None, keepdim: bool = False, **kwargs) -> 'Kernel':
        return torch.mean(self, dim=dim, keepdim=keepdim)

    def relu(self) -> 'Kernel':
        return F.relu(self)

    def gelu(self, approximate: str = 'none') -> 'Kernel':
        return F.gelu(self, approximate=approximate)

    def silu(self) -> 'Kernel':
        return F.silu(self)

    def tanh(self) -> 'Kernel':
        return torch.tanh(self)

    def sigmoid(self) -> 'Kernel':
        return torch.sigmoid(self)

    def sin(self) -> 'Kernel':
        return torch.sin(self)

    def cos(self) -> 'Kernel':
        return torch.cos(self)

    def exp(self) -> 'Kernel':
        return torch.exp(self)

    def abs(self) -> 'Kernel':
        return torch.abs(self)

    def sign(self) -> 'Kernel':
        return torch.sign(self)

    def erf(self) -> 'Kernel':
        return torch.erf(self)

    def permute(self, *dims) -> 'Kernel':
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        ndim = len(self.shape1)
        dims = tuple(d % ndim for d in dims)
        if len(dims) != ndim or len(set(dims)) != ndim:
            raise ValueError(f"Invalid permutation {dims} for shape {self.shape1}")

        k_work = self.reverse() if self.is_reversed else self
        old_spatial = [i for i in range(ndim) if i not in (k_work.batch_axis, k_work.channel_axis, *k_work._extra_channel_axes)]
        new_spatial_old_ids = [d for d in dims if d in old_spatial]
        spatial_rel_perm = tuple(old_spatial.index(d) for d in new_spatial_old_ids)

        if len(old_spatial) > 1 and spatial_rel_perm != tuple(range(len(old_spatial))):
            k_work = k_work._transpose_spatial(spatial_rel_perm)

        new_b = dims.index(k_work.batch_axis)
        new_c = dims.index(k_work.channel_axis)
        new_extra = tuple(dims.index(e) for e in k_work._extra_channel_axes)
        new_s1 = tuple(k_work.shape1[d] for d in dims)
        new_s2 = tuple(k_work.shape2[d] for d in dims) if k_work.shape2 is not None else None
        out = k_work.replace(
            shape1=new_s1,
            shape2=new_s2,
            batch_axis=new_b,
            channel_axis=new_c,
            _extra_channel_axes=new_extra,
        )
        return out

    def _transpose_spatial(self, axes=None) -> 'Kernel':
        extra_c = self._extra_channel_axes
        n_spatial = len(self.shape1) - 2 - len(extra_c)
        if axes is None:
            axes = tuple(reversed(range(n_spatial)))
        def perm(mat, b_ndim):
            if mat is None:
                return None
            _axes = tuple(b_ndim + a for a in axes)
            if not self.diagonal_spatial:
                _axes = tuple(j for a in _axes for j in (2 * a - b_ndim, 2 * a - b_ndim + 1))
            return torch.permute(mat, tuple(range(b_ndim)) + _axes)
        return self.replace(
            cov1=perm(self.cov1, 1 if self.diagonal_batch else 2),
            cov2=perm(self.cov2, 1 if self.diagonal_batch else 2),
            nngp=perm(self.nngp, 2),
            ntk=perm(self.ntk, 2),
            _extra_channel_axes=extra_c,
        )

    def transpose(self, dim0=None, dim1=None) -> 'Kernel':
        """Dual-signature transpose supporting both PyTorch `x.transpose(dim0, dim1)`
        and `stax` spatial `k.transpose(axes)`.
        """
        if dim1 is not None and isinstance(dim0, int) and isinstance(dim1, int):
            ndim = len(self.shape1)
            perm_dims = list(range(ndim))
            d0, d1 = dim0 % ndim, dim1 % ndim
            perm_dims[d0], perm_dims[d1] = perm_dims[d1], perm_dims[d0]
            return self.permute(*perm_dims)
        return self._transpose_spatial(dim0)

    def movedim(self, source: Union[int, Sequence[int]], destination: Union[int, Sequence[int]]) -> 'Kernel':
        ndim = len(self.shape1)
        dummy = torch.empty((1,) * ndim, device='meta')
        order = list(range(ndim))
        src = [s % ndim for s in ([source] if isinstance(source, int) else source)]
        dst = [d % ndim for d in ([destination] if isinstance(destination, int) else destination)]
        order = [i for i in order if i not in src]
        for dst_idx, src_idx in sorted(zip(dst, src)):
            order.insert(dst_idx, src_idx)
        _ = dummy  # unused
        return self.permute(*order)

    def _reshape_impl(self, raw_target_shape: Sequence[int]) -> 'Kernel':
        from ... import stax as _stax
        total_elems1 = math.prod(self.shape1)
        target_list = list(raw_target_shape)
        if -1 in target_list:
            neg_idx = target_list.index(-1)
            known_prod = math.prod(s for i, s in enumerate(target_list) if i != neg_idx)
            target_list[neg_idx] = total_elems1 // known_prod
        target_s1 = tuple(int(s) for s in target_list)
        if math.prod(target_s1) != total_elems1:
            raise ValueError(f"Cannot reshape Kernel of shape {self.shape1} into {target_s1}")

        if target_s1 == self.shape1:
            return self

        k_work = self.reverse() if self.is_reversed else self
        ndim_in = len(k_work.shape1)
        b1 = k_work.shape1[k_work.batch_axis]
        b2 = k_work.shape2[k_work.batch_axis]
        old_spatial_axes = [i for i in range(ndim_in) if i not in (k_work.batch_axis, k_work.channel_axis, *k_work._extra_channel_axes)]
        old_spatial1 = tuple(k_work.shape1[i] for i in old_spatial_axes)
        old_spatial2 = tuple(k_work.shape2[i] for i in old_spatial_axes)
        total_c1 = k_work.shape1[k_work.channel_axis] * math.prod(k_work.shape1[i] for i in k_work._extra_channel_axes)
        total_c2 = k_work.shape2[k_work.channel_axis] * math.prod(k_work.shape2[i] for i in k_work._extra_channel_axes)

        # Case 1: Collapsing spatial + channel to 2D `(B, -1)` (standard CNN -> Linear flatten)
        if len(target_s1) == 2 and target_s1[0] == b1 and len(old_spatial_axes) >= 1:
            if k_work._extra_channel_axes:
                # Collapse virtual head dims into channel_axis before stax.Flatten
                keep_axes = [i for i in range(ndim_in) if i not in k_work._extra_channel_axes]
                base_s1 = [k_work.shape1[i] for i in keep_axes]
                base_s2 = [k_work.shape2[i] for i in keep_axes]
                c_pos = keep_axes.index(k_work.channel_axis)
                b_pos = keep_axes.index(k_work.batch_axis)
                base_s1[c_pos] = total_c1
                base_s2[c_pos] = total_c2
                k_work = k_work.replace(shape1=tuple(base_s1), shape2=tuple(base_s2), batch_axis=b_pos, channel_axis=c_pos, _extra_channel_axes=())
            return _stax.Flatten(batch_axis=k_work.batch_axis)(k_work)

        # Case 2: Preserving batch & spatial dims while splitting/merging channel/head dims
        # e.g. `(B, T, D) -> (B, T, H, d_h)` or `(B, T, H, d_h) -> (B, T, D)` or `(B, H, T, d_h)` -> `(B, H1, H2, T, d_h)`
        new_b_ax = 0 if target_s1[0] == b1 else k_work.batch_axis
        # Match spatial dims in order after excluding batch_axis
        matched_spatial_indices = []
        search_start = 0
        for sp_dim in old_spatial1:
            found = None
            for idx_cand in range(search_start, len(target_s1)):
                if idx_cand == new_b_ax:
                    continue
                if target_s1[idx_cand] == sp_dim:
                    found = idx_cand
                    search_start = idx_cand + 1
                    break
            if found is None:
                matched_spatial_indices = None
                break
            matched_spatial_indices.append(found)

        if matched_spatial_indices is not None:
            cand_c_axes = [i for i in range(len(target_s1)) if i != new_b_ax and i not in matched_spatial_indices]
            if len(cand_c_axes) >= 1 and math.prod(target_s1[i] for i in cand_c_axes) == total_c1:
                primary_c = cand_c_axes[-1]
                extra_c = tuple(cand_c_axes[:-1])
                target_s2 = list(target_s1)
                target_s2[new_b_ax] = b2
                for sp_i, sp2_val in zip(matched_spatial_indices, old_spatial2):
                    target_s2[sp_i] = sp2_val
                if total_c2 != total_c1:
                    extra_prod = math.prod(target_s2[i] for i in extra_c) if extra_c else 1
                    target_s2[primary_c] = total_c2 // extra_prod
                return k_work.replace(
                    shape1=target_s1,
                    shape2=tuple(target_s2),
                    batch_axis=new_b_ax,
                    channel_axis=primary_c,
                    _extra_channel_axes=extra_c,
                )

        # Case 3: Flattening multiple spatial dims into 1 sequence dim while preserving batch & channel
        # e.g. ViT `x.flatten(2)`: `(B, C, H, W)` -> `(B, C, H*W)` or `(B, H, W, C)` -> `(B, H*W, C)`
        if len(target_s1) == 3 and len(old_spatial_axes) >= 2 and not k_work._extra_channel_axes:
            flat_sp1 = math.prod(old_spatial1)
            flat_sp2 = math.prod(old_spatial2)
            if target_s1[0] == b1 and target_s1[1] == total_c1 and target_s1[2] == flat_sp1:
                new_c, new_sp = 1, 2
            elif target_s1[0] == b1 and target_s1[2] == total_c1 and target_s1[1] == flat_sp1:
                new_c, new_sp = 2, 1
            else:
                new_c, new_sp = None, None
            if new_c is not None:
                b_ndim_cov = 1 if k_work.diagonal_batch else 2
                if k_work.diagonal_spatial:
                    cov1_f = k_work.cov1.reshape(k_work.cov1.shape[:b_ndim_cov] + (flat_sp1,))
                    cov2_f = None if k_work.cov2 is None else k_work.cov2.reshape(k_work.cov2.shape[:b_ndim_cov] + (flat_sp2,))
                    nngp_f = k_work.nngp.reshape(k_work.nngp.shape[:2] + (flat_sp1,))
                    ntk_f = None if k_work.ntk is None else k_work.ntk.reshape(k_work.ntk.shape[:2] + (flat_sp1,))
                else:
                    cov1_f = utils.make_2d(k_work.cov1, b_ndim_cov)
                    cov2_f = None if k_work.cov2 is None else (cov1_f if k_work.x1_is_x2 else utils.make_2d(k_work.cov2, b_ndim_cov))
                    nngp_f = utils.make_2d(k_work.nngp, 2)
                    ntk_f = utils.make_2d(k_work.ntk, 2)
                target_s2 = [b2, 0, 0]
                target_s2[new_c] = total_c2
                target_s2[new_sp] = flat_sp2
                return k_work.replace(
                    cov1=cov1_f,
                    cov2=cov2_f,
                    nngp=nngp_f,
                    ntk=ntk_f,
                    shape1=target_s1,
                    shape2=tuple(target_s2),
                    batch_axis=0,
                    channel_axis=new_c,
                    _extra_channel_axes=(),
                )

        raise NotImplementedError(
            f"Reshaping Kernel from {self.shape1} (batch_axis={self.batch_axis}, channel_axis={self.channel_axis}) "
            f"to {target_s1} is not supported in the infinite-width limit."
        )

    def view(self, *shape) -> 'Kernel':
        if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
            shape = tuple(shape[0])
        return self._reshape_impl(shape)

    def reshape(self, *shape) -> 'Kernel':
        if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
            shape = tuple(shape[0])
        return self._reshape_impl(shape)

    def reshape_as(self, other) -> 'Kernel':
        return self.reshape(other.shape)

    def expand_as(self, other) -> 'Kernel':
        return self.expand(other.shape)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> 'Kernel':
        ndim = len(self.shape1)
        s = start_dim % ndim
        e = end_dim % ndim
        if s > e:
            return self
        new_shape = self.shape1[:s] + (math.prod(self.shape1[s:e + 1]),) + self.shape1[e + 1:]
        return self._reshape_impl(new_shape)

    def split(self, split_size_or_sections: Union[int, Sequence[int]], dim: int = 0) -> tuple['Kernel', ...]:
        ndim = len(self.shape1)
        d = dim % ndim
        dim_len = self.shape1[d]
        if isinstance(split_size_or_sections, int):
            step = split_size_or_sections
            sections = [min(step, dim_len - start) for start in range(0, dim_len, step)]
        else:
            sections = [int(x) for x in split_size_or_sections]
        if sum(sections) != dim_len:
            raise ValueError(f"Split sections {sections} do not sum to dimension size {dim_len} along dim {d}.")

        if d in (self.channel_axis, *self._extra_channel_axes):
            if d == self.channel_axis and self._linear_parent is not None:
                k_in_p, w_p, b_p, p_cfg = self._linear_parent
                outputs = []
                offset = 0
                with conversion_config(**p_cfg):
                    for sec in sections:
                        w_sub = w_p[offset:offset + sec]
                        b_sub = b_p[offset:offset + sec] if b_p is not None else None
                        outputs.append(F.linear(k_in_p, w_sub, b_sub))
                        offset += sec
                return tuple(outputs)

            outputs = []
            for sec in sections:
                s1 = list(self.shape1)
                s1[d] = sec
                s2 = list(self.shape2)
                s2[d] = sec
                outputs.append(self.replace(shape1=tuple(s1), shape2=tuple(s2), _extra_channel_axes=self._extra_channel_axes))
            return tuple(outputs)

        # Spatial or batch split via slicing
        outputs = []
        offset = 0
        for sec in sections:
            sl = tuple(slice(offset, offset + sec) if i == d else slice(None) for i in range(ndim))
            outputs.append(self[sl])
            offset += sec
        return tuple(outputs)

    def chunk(self, chunks: int, dim: int = 0) -> tuple['Kernel', ...]:
        ndim = len(self.shape1)
        d = dim % ndim
        dim_len = self.shape1[d]
        chunk_size = math.ceil(dim_len / chunks)
        return self.split(chunk_size, dim=d)

    def unbind(self, dim: int = 0) -> tuple['Kernel', ...]:
        ndim = len(self.shape1)
        d = dim % ndim
        return tuple(
            self[tuple(idx_i if i == d else slice(None) for i in range(ndim))]
            for idx_i in range(self.shape1[d])
        )

    def expand(self, *sizes) -> 'Kernel':
        if len(sizes) == 1 and isinstance(sizes[0], (tuple, list, torch.Size)):
            sizes = tuple(sizes[0])
        k_cur = self
        while len(k_cur.shape1) < len(sizes):
            k_cur = k_cur._unsqueeze_dim(0)
        s1 = list(k_cur.shape1)
        s2 = list(k_cur.shape2)
        for i, sz in enumerate(sizes):
            if sz == -1:
                continue
            if i == k_cur.batch_axis and s1[i] == 1 and sz > 1:
                k_cur = _broadcast_kernel_batch(k_cur, int(sz), int(sz))
                s1[i] = int(sz)
                s2[i] = int(sz)
            elif i in k_cur._extra_channel_axes and s1[i] == 1:
                s1[i] = int(sz)
                s2[i] = int(sz)
        return k_cur.replace(shape1=tuple(s1), shape2=tuple(s2), _extra_channel_axes=k_cur._extra_channel_axes)

    def repeat_interleave(self, repeats: int, dim: Optional[int] = None, **kwargs) -> 'Kernel':
        if dim is None:
            raise NotImplementedError("Kernel.repeat_interleave requires an explicit `dim`.")
        d = dim % len(self.shape1)
        if d in self._extra_channel_axes or d == self.channel_axis:
            s1 = list(self.shape1)
            s2 = list(self.shape2)
            s1[d] *= int(repeats)
            s2[d] *= int(repeats)
            return self.replace(shape1=tuple(s1), shape2=tuple(s2), _extra_channel_axes=self._extra_channel_axes)
        raise NotImplementedError(f"Kernel.repeat_interleave is only supported along head/channel axes, got dim={d}.")

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        from ... import stax as _stax
        from ..stax.linear import _scaled_dot_product_attention_kernel
        cfg = get_conversion_config()
        rec = _get_layer_kernel_recorder()

        # 1. Linear layer dispatch: F.linear(input, weight, bias=None)
        if func is F.linear:
            k: Kernel = args[0]
            weight: torch.Tensor = args[1]
            bias: Optional[torch.Tensor] = args[2] if len(args) > 2 else kwargs.get('bias', None)
            out_features, in_features = weight.shape[0], weight.shape[1]
            ndim = len(k.shape1)
            # PyTorch F.linear always contracts the trailing dimension (-1)
            target_c = ndim - 1
            if k.channel_axis != target_c and k.shape1[target_c] == in_features and ndim == 2:
                k = k.replace(channel_axis=target_c)
            w_std, b_std = extract_weight_bias_std(weight, bias, fan_in=in_features)
            has_w_grad = bool(weight.requires_grad)
            has_b_grad = bool(bias is not None and bias.requires_grad)
            k_out = _stax.Linear(
                out_features,
                W_std=w_std,
                b_std=b_std,
                batch_axis=k.batch_axis,
                channel_axis=-1,
                parameterization=cfg.parameterization,
                has_trainable_weight=has_w_grad,
                has_trainable_bias=has_b_grad,
            )(k)
            if k._extra_channel_axes:
                k_out = k_out.replace(_extra_channel_axes=k._extra_channel_axes)
            parent_info = (
                k,
                weight,
                bias,
                {
                    'preserve_weight_std': cfg.preserve_weight_std,
                    'parameterization': cfg.parameterization,
                    'softmax_mode': cfg.softmax_mode,
                    'n_mc_samples': cfg.n_mc_samples,
                    'dtype': cfg.dtype,
                },
            )
            if rec is not None:
                k_out = rec('linear', k, k_out, weight=weight, bias=bias, fan_in=in_features, W_std=w_std, b_std=b_std)
            k_out._linear_parent = parent_info
            return k_out

        # 2. Convolution dispatch: F.conv1d / F.conv2d / F.conv3d
        if func in (F.conv1d, F.conv2d, F.conv3d):
            k = args[0]
            weight = args[1]
            bias = args[2] if len(args) > 2 else kwargs.get('bias', None)
            stride = args[3] if len(args) > 3 else kwargs.get('stride', 1)
            padding = args[4] if len(args) > 4 else kwargs.get('padding', 0)
            out_channels = weight.shape[0]
            kernel_size = tuple(weight.shape[2:])
            fan_in = weight.shape[1] * math.prod(kernel_size)
            w_std, b_std = extract_weight_bias_std(weight, bias, fan_in=fan_in)
            spatial_ndim = len(kernel_size)
            strides = stride if isinstance(stride, (tuple, list)) else (stride,) * spatial_ndim
            pad_str = _infer_padding_str(padding)
            k_out = _stax.Conv(
                out_channels,
                kernel_size,
                strides=strides,
                padding=pad_str,
                W_std=w_std,
                b_std=b_std,
                batch_axis=k.batch_axis,
                channel_axis=k.channel_axis,
                parameterization=cfg.parameterization,
                has_trainable_weight=bool(weight.requires_grad),
                has_trainable_bias=bool(bias is not None and bias.requires_grad),
            )(k)
            if rec is not None:
                k_out = rec('conv', k, k_out, weight=weight, bias=bias, fan_in=fan_in, W_std=w_std, b_std=b_std)
            return k_out

        # 3. Transposed Convolution dispatch: F.conv_transpose1d / 2d / 3d
        if func in (F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d):
            k = args[0]
            weight = args[1]
            bias = args[2] if len(args) > 2 else kwargs.get('bias', None)
            stride = args[3] if len(args) > 3 else kwargs.get('stride', 1)
            padding = args[4] if len(args) > 4 else kwargs.get('padding', 0)
            out_channels = weight.shape[1]
            kernel_size = tuple(weight.shape[2:])
            fan_in = weight.shape[0] * math.prod(kernel_size)
            w_std, b_std = extract_weight_bias_std(weight, bias, fan_in=fan_in)
            spatial_ndim = len(kernel_size)
            strides = stride if isinstance(stride, (tuple, list)) else (stride,) * spatial_ndim
            pad_str = _infer_padding_str(padding)
            k_out = _stax.ConvTranspose(
                out_channels,
                kernel_size,
                strides=strides,
                padding=pad_str,
                W_std=w_std,
                b_std=b_std,
                batch_axis=k.batch_axis,
                channel_axis=k.channel_axis,
                parameterization=cfg.parameterization,
                has_trainable_weight=bool(weight.requires_grad),
                has_trainable_bias=bool(bias is not None and bias.requires_grad),
            )(k)
            if rec is not None:
                k_out = rec('conv_transpose', k, k_out, weight=weight, bias=bias, fan_in=fan_in, W_std=w_std, b_std=b_std)
            return k_out

        # 4. Attention dispatch: F.scaled_dot_product_attention & F.multi_head_attention_forward
        if func is F.scaled_dot_product_attention:
            k_q: Kernel = args[0]
            k_k: Kernel = args[1]
            k_v: Kernel = args[2]
            attn_mask = args[3] if len(args) > 3 else kwargs.get('attn_mask', None)
            dropout_p = args[4] if len(args) > 4 else kwargs.get('dropout_p', 0.0)
            is_causal = args[5] if len(args) > 5 else kwargs.get('is_causal', False)
            scale = kwargs.get('scale', None)

            d_head = k_q.shape1[k_q.channel_axis]
            scale_factor_sq = 1.0 if scale is None else (float(scale) ** 2) * float(d_head)

            lb = None
            if attn_mask is not None:
                # In F.scaled_dot_product_attention, boolean True = ALLOWED, False = MASKED OUT (-inf)
                if attn_mask.dtype == torch.bool:
                    lb = torch.zeros(attn_mask.shape, dtype=k_v.dtype, device=k_v.device).masked_fill(~attn_mask.to(k_v.device), -float('inf'))
                else:
                    lb = attn_mask.to(device=k_v.device, dtype=k_v.dtype)
                # Strip singleton head dims so (B, 1, T, T) or (1, 1, T, T) aligns with (B, T, T) / (T, T)
                while lb.ndim > 3 and lb.shape[-3] == 1:
                    lb = lb.squeeze(-3)
                if lb.ndim == 3 and lb.shape[0] == 1:
                    lb = lb.squeeze(0)

            k_attn = _scaled_dot_product_attention_kernel(
                k_q,
                k_k,
                k_v,
                logit_bias1=lb,
                logit_bias2=lb,
                is_causal=bool(is_causal),
                scale_factor_sq=scale_factor_sq,
                d_head=d_head,
                softmax_mode=cfg.softmax_mode,
                n_mc_samples=cfg.n_mc_samples,
            )
            if dropout_p and dropout_p > 0.0:
                k_attn = _stax.Dropout(rate=1.0 - float(dropout_p), mode='train')(k_attn)
            return k_attn

        if func is F.multi_head_attention_forward:
            query, key, value = args[0], args[1], args[2]
            embed_dim = args[3]
            num_heads = args[4]
            in_proj_weight = args[5]
            in_proj_bias = args[6]
            dropout_p = args[10]
            out_proj_weight = args[11]
            out_proj_bias = args[12]
            training = args[13] if len(args) > 13 else kwargs.get('training', False)
            key_padding_mask = args[14] if len(args) > 14 else kwargs.get('key_padding_mask', None)
            attn_mask = args[16] if len(args) > 16 else kwargs.get('attn_mask', None)
            use_sep = args[17] if len(args) > 17 else kwargs.get('use_separate_proj_weight', False)
            q_proj_w = args[18] if len(args) > 18 else kwargs.get('q_proj_weight', None)
            k_proj_w = args[19] if len(args) > 19 else kwargs.get('k_proj_weight', None)
            v_proj_w = args[20] if len(args) > 20 else kwargs.get('v_proj_weight', None)
            is_causal = args[24] if len(args) > 24 else kwargs.get('is_causal', False)

            if not use_sep:
                w_q, w_k, w_v = in_proj_weight.chunk(3, dim=0)
            else:
                w_q, w_k, w_v = q_proj_w, k_proj_w, v_proj_w
            if in_proj_bias is not None:
                b_q, b_k, b_v = in_proj_bias.chunk(3, dim=0)
            else:
                b_q = b_k = b_v = None

            k_q = F.linear(query, w_q, b_q)
            k_k = F.linear(key, w_k, b_k)
            k_v = F.linear(value, w_v, b_v)

            lb1, lb2 = None, None
            if attn_mask is not None:
                # In nn.MultiheadAttention, boolean True = MASKED OUT (-inf)
                if attn_mask.dtype == torch.bool:
                    lb1 = torch.zeros(attn_mask.shape, dtype=k_v.dtype, device=k_v.device).masked_fill(attn_mask.to(k_v.device), -float('inf'))
                else:
                    lb1 = attn_mask.to(device=k_v.device, dtype=k_v.dtype)
                if lb1.ndim == 3:
                    lb1 = lb1[0::num_heads]
                lb2 = lb1

            if key_padding_mask is not None:
                kpm = key_padding_mask.to(k_v.device)
                if kpm.dtype == torch.bool:
                    kpm_bias = torch.zeros(kpm.shape, dtype=k_v.dtype, device=k_v.device).masked_fill(kpm, -float('inf')).unsqueeze(-2)
                else:
                    kpm_bias = kpm.to(dtype=k_v.dtype).unsqueeze(-2)
                lb1 = kpm_bias if lb1 is None else (lb1 + kpm_bias)
                if k_v.x1_is_x2:
                    lb2 = lb1

            d_head = embed_dim // num_heads
            k_attn = _scaled_dot_product_attention_kernel(
                k_q,
                k_k,
                k_v,
                logit_bias1=lb1,
                logit_bias2=lb2,
                is_causal=bool(is_causal),
                scale_factor_sq=1.0,
                d_head=d_head,
                softmax_mode=cfg.softmax_mode,
                n_mc_samples=cfg.n_mc_samples,
            )
            if training and dropout_p and dropout_p > 0.0:
                k_attn = _stax.Dropout(rate=1.0 - float(dropout_p), mode='train')(k_attn)
            k_out = F.linear(k_attn, out_proj_weight, out_proj_bias)
            return k_out, None

        # 5. Elementwise activations
        if func in (F.relu, torch.relu, torch.Tensor.relu, torch.Tensor.relu_):
            k_in = args[0]
            out = _stax.ReLU()(k_in)
            return out.replace(_extra_channel_axes=k_in._extra_channel_axes) if k_in._extra_channel_axes else out

        if func is F.leaky_relu:
            k_in = args[0]
            neg_slope = args[1] if len(args) > 1 else kwargs.get('negative_slope', 0.01)
            out = _stax.LeakyReLU(neg_slope)(k_in)
            return out.replace(_extra_channel_axes=k_in._extra_channel_axes) if k_in._extra_channel_axes else out

        if func is F.gelu:
            k_in = args[0]
            approx = args[1] if len(args) > 1 else kwargs.get('approximate', 'none')
            out = _stax.GeLU(approximate=approx)(k_in)
            return out.replace(_extra_channel_axes=k_in._extra_channel_axes) if k_in._extra_channel_axes else out

        if func in (F.silu, torch.ops.aten.silu if hasattr(torch.ops, 'aten') else F.silu):
            k_in = args[0]
            out = _stax.SiLU()(k_in)
            return out.replace(_extra_channel_axes=k_in._extra_channel_axes) if k_in._extra_channel_axes else out

        if func in (torch.tanh, F.tanh, torch.Tensor.tanh):
            k_in = args[0]
            out = _stax.Tanh()(k_in)
            return out.replace(_extra_channel_axes=k_in._extra_channel_axes) if k_in._extra_channel_axes else out

        if func in (torch.sigmoid, F.sigmoid, torch.Tensor.sigmoid):
            k_in = args[0]
            out = _stax.Sigmoid_like()(k_in)
            return out.replace(_extra_channel_axes=k_in._extra_channel_axes) if k_in._extra_channel_axes else out

        if func in (torch.erf, torch.Tensor.erf):
            return _stax.Erf()(args[0])

        if func in (torch.sin, torch.Tensor.sin):
            return _stax.Sin()(args[0])

        if func in (torch.cos, torch.Tensor.cos):
            return _stax.Cos()(args[0])

        if func in (torch.exp, torch.Tensor.exp):
            return _stax.Exp()(args[0])

        if func in (torch.abs, torch.Tensor.abs):
            return _stax.Abs()(args[0])

        if func in (torch.sign, torch.Tensor.sign):
            return _stax.Sign()(args[0])

        # 6. Normalization & Dropout
        if func is F.layer_norm:
            k = args[0]
            normalized_shape = args[1] if len(args) > 1 else kwargs.get('normalized_shape')
            weight = args[2] if len(args) > 2 else kwargs.get('weight', None)
            bias = args[3] if len(args) > 3 else kwargs.get('bias', None)
            eps = args[4] if len(args) > 4 else kwargs.get('eps', 1e-5)
            ndim = len(k.shape1)
            norm_ndim = len(normalized_shape) if isinstance(normalized_shape, (tuple, list, torch.Size)) else 1
            axes = tuple(range(ndim - norm_ndim, ndim))
            if (k.channel_axis % ndim) not in axes:
                axes = (k.channel_axis % ndim,) + axes
            w_std, b_std = extract_weight_bias_std(weight, bias, fan_in=1.0)
            k_in = k if bool(k.is_gaussian) else k.replace(is_gaussian=True)
            k_out = _stax.LayerNorm(
                axis=axes,
                eps=eps,
                batch_axis=k.batch_axis,
                channel_axis=k.channel_axis,
                W_std=w_std,
                b_std=b_std,
                parameterization=cfg.parameterization,
                has_trainable_weight=bool(weight is not None and weight.requires_grad),
                has_trainable_bias=bool(bias is not None and bias.requires_grad),
            )(k_in)
            if k._extra_channel_axes:
                k_out = k_out.replace(_extra_channel_axes=k._extra_channel_axes)
            if rec is not None and ((weight is not None and weight.requires_grad) or (bias is not None and bias.requires_grad)):
                k_out = rec('layer_norm', k_in, k_out, weight=weight, bias=bias, fan_in=1.0, W_std=w_std, b_std=b_std)
            return k_out

        if hasattr(F, 'rms_norm') and func is F.rms_norm:
            k = args[0]
            normalized_shape = args[1] if len(args) > 1 else kwargs.get('normalized_shape')
            weight = args[2] if len(args) > 2 else kwargs.get('weight', None)
            eps = args[3] if len(args) > 3 else kwargs.get('eps', None)
            if eps is None:
                eps = torch.finfo(k.dtype).eps
            ndim = len(k.shape1)
            norm_ndim = len(normalized_shape) if isinstance(normalized_shape, (tuple, list, torch.Size)) else 1
            axes = tuple(range(ndim - norm_ndim, ndim))
            if (k.channel_axis % ndim) not in axes:
                axes = (k.channel_axis % ndim,) + axes
            w_std, _ = extract_weight_bias_std(weight, None, fan_in=1.0)
            k_in = k if bool(k.is_gaussian) else k.replace(is_gaussian=True)
            k_out = _stax.RMSNorm(
                axis=axes,
                eps=eps,
                batch_axis=k.batch_axis,
                channel_axis=k.channel_axis,
                W_std=w_std,
                parameterization=cfg.parameterization,
                has_trainable_weight=bool(weight is not None and weight.requires_grad),
            )(k_in)
            if k._extra_channel_axes:
                k_out = k_out.replace(_extra_channel_axes=k._extra_channel_axes)
            if rec is not None and (weight is not None and weight.requires_grad):
                k_out = rec('rms_norm', k_in, k_out, weight=weight, bias=None, fan_in=1.0, W_std=w_std, b_std=None)
            return k_out

        if func is F.batch_norm:
            return args[0]

        if func in (F.dropout, F.dropout1d, F.dropout2d, F.dropout3d):
            k = args[0]
            p = args[1] if len(args) > 1 else kwargs.get('p', 0.5)
            training = args[2] if len(args) > 2 else kwargs.get('training', False)
            if training and 0.0 < p < 1.0:
                out = _stax.Dropout(rate=1.0 - p, mode='train')(k)
                return out.replace(_extra_channel_axes=k._extra_channel_axes) if k._extra_channel_axes else out
            return k

        # 7. Pooling & spatial mean reductions
        if func in (F.adaptive_avg_pool1d, F.adaptive_avg_pool2d, F.adaptive_avg_pool3d):
            k = args[0]
            return _stax.GlobalAvgPool(batch_axis=k.batch_axis, channel_axis=k.channel_axis)(k)

        if func in (torch.mean, torch.Tensor.mean):
            k: Kernel = args[0]
            dim = args[1] if len(args) > 1 else kwargs.get('dim', None)
            keepdim = args[2] if len(args) > 2 else kwargs.get('keepdim', False)
            ndim = len(k.shape1)
            spatial_axes = tuple(i for i in range(ndim) if i not in (k.batch_axis, k.channel_axis, *k._extra_channel_axes))
            if dim is not None:
                dims = tuple(d % ndim for d in ([dim] if isinstance(dim, int) else dim))
                if set(dims) == set(spatial_axes) and len(spatial_axes) > 0:
                    pooled = _stax.GlobalAvgPool(batch_axis=k.batch_axis, channel_axis=k.channel_axis)(k)
                    if keepdim:
                        for ax in sorted(spatial_axes):
                            pooled = pooled._unsqueeze_dim(ax)
                    return pooled
                if (k.channel_axis % ndim) in dims and k._square_parent is not None and keepdim:
                    return _ChannelSecondMoment(k._square_parent, dims, eps=0.0)
            raise NotImplementedError(f"Kernel.mean is only supported across spatial/sequence axes {spatial_axes} (or channel second moment in RMSNorm), got dim={dim}.")

        if func in (F.avg_pool1d, F.avg_pool2d, F.avg_pool3d, F.max_pool1d, F.max_pool2d, F.max_pool3d):
            k = args[0]
            kernel_size = args[1] if len(args) > 1 else kwargs.get('kernel_size')
            stride = args[2] if len(args) > 2 else kwargs.get('stride', None)
            padding = args[3] if len(args) > 3 else kwargs.get('padding', 0)
            spatial_ndim = len(k.shape1) - 2 - len(k._extra_channel_axes)
            if spatial_ndim <= 0:
                return k
            ws = kernel_size if isinstance(kernel_size, (tuple, list)) else (kernel_size,) * spatial_ndim
            st = (stride if isinstance(stride, (tuple, list)) else (stride,) * spatial_ndim) if stride is not None else ws
            pad_str = _infer_padding_str(padding)
            return _stax.AvgPool(window_shape=ws, strides=st, padding=pad_str, batch_axis=k.batch_axis, channel_axis=k.channel_axis)(k)

        # 8. Shape / View / Reshape / Flatten / Transpose / Permute / Split / Chunk / Indexing
        if func in (torch.Tensor.dim, torch.Tensor.ndimension):
            return args[0].dim()

        if func is torch.Tensor.size:
            k = args[0]
            return k.size(args[1]) if len(args) > 1 else k.size()

        if func in (torch.numel, torch.Tensor.numel):
            return args[0].numel()

        if func is torch.Tensor.contiguous:
            return args[0]

        if func in (torch.flatten, torch.Tensor.flatten):
            k = args[0]
            start_dim = args[1] if len(args) > 1 else kwargs.get('start_dim', 0)
            end_dim = args[2] if len(args) > 2 else kwargs.get('end_dim', -1)
            return k.flatten(start_dim=start_dim, end_dim=end_dim)

        if func in (torch.Tensor.view, torch.reshape, torch.Tensor.reshape):
            k = args[0]
            shape_args = args[1:] if len(args) > 1 else (kwargs['shape'],)
            return k.reshape(*shape_args)

        if func is torch.Tensor.reshape_as:
            return args[0].reshape_as(args[1])

        if func is torch.vmap:
            raise NotImplementedError("torch.vmap is not directly supported on Kernel objects.")

        if func is torch.view_as_complex:
            return args[0].view_as_complex()

        if func is torch.view_as_real:
            return args[0].view_as_real()

        if func in (torch.conj, torch.Tensor.conj):
            return args[0].conj()

        if func in (torch.transpose, torch.Tensor.transpose):
            k = args[0]
            d0 = args[1] if len(args) > 1 else kwargs['dim0']
            d1 = args[2] if len(args) > 2 else kwargs['dim1']
            return k.transpose(d0, d1)

        if func in (torch.permute, torch.Tensor.permute):
            k = args[0]
            dims = args[1] if (len(args) == 2 and isinstance(args[1], (tuple, list))) else (args[1:] if len(args) > 1 else kwargs['dims'])
            return k.permute(dims)

        if func in (torch.movedim, torch.Tensor.movedim, torch.moveaxis, torch.Tensor.moveaxis):
            k = args[0]
            src = args[1] if len(args) > 1 else kwargs['source']
            dst = args[2] if len(args) > 2 else kwargs['destination']
            return k.movedim(src, dst)

        if func in (torch.split, torch.Tensor.split):
            k = args[0]
            split_sz = args[1] if len(args) > 1 else kwargs['split_size_or_sections']
            dim = args[2] if len(args) > 2 else kwargs.get('dim', 0)
            return k.split(split_sz, dim=dim)

        if func in (torch.chunk, torch.Tensor.chunk):
            k = args[0]
            chunks = args[1] if len(args) > 1 else kwargs['chunks']
            dim = args[2] if len(args) > 2 else kwargs.get('dim', 0)
            return k.chunk(chunks, dim=dim)

        if func in (torch.unbind, torch.Tensor.unbind):
            k = args[0]
            dim = args[1] if len(args) > 1 else kwargs.get('dim', 0)
            return k.unbind(dim=dim)

        if func in (torch.unsqueeze, torch.Tensor.unsqueeze):
            k = args[0]
            dim = args[1] if len(args) > 1 else kwargs['dim']
            return k._unsqueeze_dim(dim)

        if func in (torch.squeeze, torch.Tensor.squeeze):
            k = args[0]
            dim = args[1] if len(args) > 1 else kwargs.get('dim', None)
            return k._squeeze_dim(dim)

        if func is torch.Tensor.expand:
            return args[0].expand(*args[1:])

        if func is torch.Tensor.expand_as:
            return args[0].expand_as(args[1])

        if func in (torch.repeat_interleave, torch.Tensor.repeat_interleave):
            k = args[0]
            repeats = args[1] if len(args) > 1 else kwargs['repeats']
            dim = args[2] if len(args) > 2 else kwargs.get('dim', None)
            return k.repeat_interleave(repeats, dim=dim)

        if func is torch.Tensor.__getitem__:
            return args[0][args[1]]

        # 9. Arithmetic & Branching
        if func in (torch.add, torch.Tensor.add, torch.Tensor.add_, torch.Tensor.__add__, torch.Tensor.__iadd__):
            lhs, rhs = args[0], args[1]
            alpha = kwargs.get('alpha', 1)
            if alpha != 1:
                rhs = rhs * alpha
            return lhs.__add__(rhs) if isinstance(lhs, Kernel) else rhs.__add__(lhs)

        if func is torch.Tensor.__radd__:
            return args[0].__add__(args[1])

        if func in (torch.sub, torch.Tensor.sub, torch.Tensor.__sub__):
            lhs, rhs = args[0], args[1]
            alpha = kwargs.get('alpha', 1)
            if alpha != 1:
                rhs = rhs * alpha
            return lhs.__sub__(rhs) if isinstance(lhs, Kernel) else (-rhs).__add__(lhs)

        if func is torch.Tensor.__rsub__:
            return (-args[0]).__add__(args[1])

        if func in (torch.neg, torch.Tensor.neg, torch.Tensor.__neg__):
            return -args[0]

        if func in (torch.mul, torch.Tensor.mul, torch.Tensor.__mul__):
            lhs, rhs = args[0], args[1]
            return lhs.__mul__(rhs) if isinstance(lhs, Kernel) else rhs.__mul__(lhs)

        if func is torch.Tensor.__rmul__:
            return args[0].__mul__(args[1])

        if func in (torch.div, torch.true_divide, torch.Tensor.div, torch.Tensor.__truediv__):
            lhs, rhs = args[0], args[1]
            if isinstance(lhs, Kernel):
                return lhs.__truediv__(rhs)

        if func in (torch.pow, torch.Tensor.pow, torch.Tensor.__pow__):
            lhs = args[0]
            exp = args[1] if len(args) > 1 else kwargs['exponent']
            if isinstance(lhs, Kernel):
                return lhs.pow(exp)

        if func in (torch.square, torch.Tensor.square):
            return args[0].square()

        if func in (torch.cat, torch.concat):
            tensors = list(args[0])
            dim = args[1] if len(args) > 1 else kwargs.get('dim', 0)
            ref_k = next((t for t in tensors if isinstance(t, Kernel)), None)
            if ref_k is not None:
                ks = [t if isinstance(t, Kernel) else _tensor_to_matching_kernel(t, ref_k) for t in tensors]
                all_gauss = all(k_item.is_gaussian for k_item in ks)
                out = _stax.FanInConcat(axis=dim)(ks)
                if all_gauss and not out.is_gaussian:
                    out = out.replace(is_gaussian=True)
                if ref_k._extra_channel_axes:
                    out = out.replace(_extra_channel_axes=ref_k._extra_channel_axes)
                return out

        # 10. Safe metadata-preserving Tensor methods
        if func in (torch.clone, torch.Tensor.clone):
            return args[0].clone()

        if func in (torch.detach, torch.Tensor.detach):
            return args[0].detach()

        if func is torch.Tensor.to:
            return args[0].to(*args[1:], **kwargs)

        if func is torch.Tensor.float:
            return args[0].float()

        if func is torch.Tensor.double:
            return args[0].double()

        if func is torch.Tensor.half:
            return args[0].half()

        if func is torch.Tensor.bfloat16:
            return args[0].bfloat16()

        if func is torch.Tensor.type_as:
            return args[0].type_as(args[1])

        raise NotImplementedError(
            f"torchtangents.Kernel does not yet implement {func}; "
            f"register a kernel handler or stax conversion instead of unwrapping raw covariances."
        )

    # Helper methods
    def slice(self, n1_slice, n2_slice):
        return self.__getitem__((n1_slice, n2_slice))

    def reverse(self):
        batch_ndim = 1 if self.diagonal_batch else 2
        return self.replace(
            cov1=utils.reverse_zipped(self.cov1, batch_ndim),
            cov2=utils.reverse_zipped(self.cov2, batch_ndim),
            nngp=utils.reverse_zipped(self.nngp, 2),
            ntk=utils.reverse_zipped(self.ntk, 2),
            is_reversed=not self.is_reversed,
        )

    def mask(self, m1, m2):
        mask11, mask12, mask22 = self._get_mask_prods(m1, m2)
        return self.replace(
            cov1=utils.mask(self.cov1, mask11),
            cov2=utils.mask(self.cov2, mask22),
            nngp=utils.mask(self.nngp, mask12),
            ntk=utils.mask(self.ntk, mask12),
            mask1=m1,
            mask2=m2,
        )

    def _get_mask_prods(self, m1, m2):
        def get_p(m_a, m_b, b_ndim):
            if m_a is None and m_b is None:
                return None
            def rs(m):
                if m is None:
                    return None
                m = torch.squeeze(torch.movedim(m, (self.batch_axis, self.channel_axis), (0, -1)), -1)
                if self.is_reversed:
                    m = torch.movedim(m, tuple(range(1, m.ndim)), tuple(range(m.ndim - 1, 0, -1)))
                return m
            m_a, m_b = rs(m_a), rs(m_b)
            return utils.outer_prod(m_a, m_b, 2 - b_ndim, 1 if self.diagonal_spatial else m_a.ndim, op.or_)
        m11 = get_p(m1, m1, 1 if self.diagonal_batch else 2)
        return m11, get_p(m1, m2, 2), (get_p(m2, m2, 1 if self.diagonal_batch else 2) if m2 is not None else m11)

    def dot_general(self, other1, other2, is_lhs, dimension_numbers):
        if other1 is None and other2 is None:
            return self

        if other1 is not None and other2 is not None:
            if other1.ndim != other2.ndim:
                raise NotImplementedError('Factors with different dimensionality not implemented.')

        if is_lhs:
            (other_cs, input_cs), (other_bs, input_bs) = dimension_numbers
        else:
            (input_cs, other_cs), (input_bs, other_bs) = dimension_numbers

        n_input = len(self.shape1)
        n_other = other1.ndim if other1 is not None else other2.ndim

        input_cs = utils.mod(input_cs, n_input)
        input_bs = utils.mod(input_bs, n_input)
        other_cs = utils.mod(other_cs, n_other)
        other_bs = utils.mod(other_bs, n_other)

        other_dims = tuple(other_bs) + tuple(other_cs)
        input_dims = tuple(input_bs) + tuple(input_cs)

        def to_kernel_dim(i: int, batch_ndim: int, is_left: bool) -> int:
            if i == self.batch_axis:
                i = 0 if (is_left or batch_ndim == 1) else 1
            elif i == self.channel_axis:
                raise ValueError(f'Dimension {i} cannot be equal to `channel_axis`.')
            else:
                i -= int(i > self.batch_axis) + int(i > self.channel_axis)
                i = batch_ndim + (1 if self.diagonal_spatial else 2) * i
                i += not is_left and not self.diagonal_spatial
            return i

        def get_other_dims(batch_ndim: int, is_left: bool) -> list[int]:
            dims = [-i - 1 - (0 if is_left or self.diagonal_spatial else n_other)
                    for i in range(n_other)]
            for i_inputs, i_other in zip(input_dims, other_dims):
                dims[i_other] = to_kernel_dim(i_inputs, batch_ndim, is_left)
            return dims

        def get_mat_non_c_dims(batch_ndim: int) -> list[int]:
            input_non_c_dims = list(input_bs) + [
                i for i in range(n_input)
                if i not in list(input_cs) + list(input_bs) + [self.channel_axis]
            ]
            if self.batch_axis in input_non_c_dims:
                input_non_c_dims.remove(self.batch_axis)
                input_non_c_dims.insert(0, self.batch_axis)
            mat_non_c_dims = []
            for i in input_non_c_dims:
                left = to_kernel_dim(i, batch_ndim, True)
                right = to_kernel_dim(i, batch_ndim, False)
                mat_non_c_dims += [left] if left == right else [left, right]
            return mat_non_c_dims

        def get_other_non_c_dims() -> list[int]:
            other_non_c_dims = [-i - 1 for i in range(n_other) if i not in other_dims]
            if not self.diagonal_spatial:
                other_non_c_dims = list(utils.zip_flat(
                    other_non_c_dims,
                    [-i - 1 - n_other for i in range(n_other) if i not in other_dims]))
            return other_non_c_dims

        def get_out_dims(batch_ndim: int) -> list[int]:
            mat_non_c_dims = get_mat_non_c_dims(batch_ndim)
            other_non_c_dims = get_other_non_c_dims()
            n_b_spatial = len(input_bs) - (1 if self.batch_axis in input_bs else 0)
            n_b = (len(mat_non_c_dims) if not is_lhs else
                   (((0 if self.batch_axis in input_cs else batch_ndim) +
                     (1 if self.diagonal_spatial else 2) * n_b_spatial)))
            return mat_non_c_dims[:n_b] + other_non_c_dims + mat_non_c_dims[n_b:]

        def dot(mat: Optional[torch.Tensor], batch_ndim: int,
                o1: Optional[torch.Tensor] = None,
                o2: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
            if mat is None or mat.ndim == 0 or (o1 is None and o2 is None):
                return mat
            operands_and_dims = []
            if o1 is not None:
                operands_and_dims.extend([o1, get_other_dims(batch_ndim, True)])
            mat_dims = list(range(mat.ndim))
            if self.is_reversed:
                mat_dims = utils.reverse_zipped(mat_dims, batch_ndim)
            operands_and_dims.extend([mat, mat_dims])
            if o2 is not None:
                operands_and_dims.extend([o2, get_other_dims(batch_ndim, False)])
            operands_and_dims.append(get_out_dims(batch_ndim))

            counter = [0]
            dim_to_char = {}
            def get_char(dim_idx):
                if dim_idx not in dim_to_char:
                    dim_to_char[dim_idx] = chr(ord('a') + counter[0])
                    counter[0] += 1
                return dim_to_char[dim_idx]
            eq_ps = []
            ts = []
            for i in range(0, len(operands_and_dims) - 1, 2):
                ts.append(operands_and_dims[i])
                eq_ps.append("".join(get_char(d) for d in operands_and_dims[i + 1]))
            equation = ",".join(eq_ps) + "->" + "".join(get_char(d) for d in operands_and_dims[-1])
            return torch.einsum(equation, *ts)

        cov1 = dot(self.cov1, 1 if self.diagonal_batch else 2, other1, other1)
        cov2 = dot(self.cov2, 1 if self.diagonal_batch else 2, other2, other2)
        nngp = dot(self.nngp, 2, other1, other2)
        ntk = dot(self.ntk, 2, other1, other2)
        lhs_ndim = n_other if is_lhs else None
        return self.replace(
            cov1=cov1, nngp=nngp, cov2=cov2, ntk=ntk, is_reversed=False,
            batch_axis=utils.axis_after_dot(self.batch_axis, input_cs, input_bs, lhs_ndim),
            channel_axis=utils.axis_after_dot(self.channel_axis, input_cs, input_bs, lhs_ndim),
        )

    def asdict(self) -> dict[str, Any]:
        return {
            'nngp': self.nngp, 'ntk': self.ntk, 'cov1': self.cov1, 'cov2': self.cov2,
            'x1_is_x2': self.x1_is_x2, 'is_gaussian': self.is_gaussian,
            'is_reversed': self.is_reversed, 'is_input': self.is_input,
            'diagonal_batch': self.diagonal_batch, 'diagonal_spatial': self.diagonal_spatial,
            'shape1': self.shape1, 'shape2': self.shape2, 'batch_axis': self.batch_axis,
            'channel_axis': self.channel_axis, 'is_height_aware': self.is_height_aware,
            'mask1': self.mask1, 'mask2': self.mask2,
        }

    def astuple(self) -> tuple[Any, ...]:
        return tuple(self.asdict().values())


# Register with PyTorch's PyTree system to support torch.compile
def _kernel_flatten(obj: Kernel):
    """Flattens a Kernel into its Tensor children and metadata context."""
    children = [obj._raw, obj.ntk, obj.cov1, obj.cov2]
    metadata = {
        'x1_is_x2': obj.x1_is_x2,
        'is_gaussian': obj.is_gaussian,
        'is_input': obj.is_input,
        'diagonal_batch': obj.diagonal_batch,
        'diagonal_spatial': obj.diagonal_spatial,
        'is_reversed': obj.is_reversed,
        'shape1': obj.shape1,
        'shape2': obj.shape2,
        'batch_axis': obj.batch_axis,
        'channel_axis': obj.channel_axis,
        'is_height_aware': obj.is_height_aware,
        'mask1': obj.mask1,
        'mask2': obj.mask2,
        '_extra_channel_axes': obj._extra_channel_axes,
        '_is_complex_view': obj._is_complex_view,
    }
    return children, metadata


def _kernel_unflatten(children: list[torch.Tensor], metadata: dict) -> Kernel:
    """Reconstructs a Kernel from flattened children and context."""
    nngp, ntk, cov1, cov2 = children[:4]
    return Kernel(nngp=nngp, ntk=ntk, cov1=cov1, cov2=cov2, **metadata)


pytree.register_pytree_node(Kernel, _kernel_flatten, _kernel_unflatten)
