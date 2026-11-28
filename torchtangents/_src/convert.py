from collections import OrderedDict
import dataclasses
import math
import operator
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.conv import _ConvNd
from typing import Callable, Any, Dict, Type, Optional, Union, List, Tuple
from .nn.modules import (
    Sequential,
    Linear,
    ReLU,
    Conv1d,
    Conv2d,
    Conv3d,
    ConvTranspose1d,
    ConvTranspose2d,
    ConvTranspose3d,
    AdaptiveAvgPool1d,
    AdaptiveAvgPool2d,
    AdaptiveAvgPool3d,
    AvgPool1d,
    AvgPool2d,
    AvgPool3d,
    SumPool1d,
    SumPool2d,
    SumPool3d,
    LayerNorm,
    RMSNorm,
    RoPE,
    RotaryEmbedding,
    SwiGLU,
    Embedding,
    MultiheadAttention,
    Dropout,
    StaxModule,
    Flatten,
    Identity,
    StaxModuleMixin,
    LeakyReLU,
    GELU,
    Abs,
    SigmoidLike,
    SiLU,
    Tanh,
    Erf,
    Polynomial,
    RectifiedMonomial,
    ReLUSquared,
    FanInProd,
    FanInConcat,
    compute_empirical_ntk,
)
from .. import stax as _stax
from .utils.kernel import (
    Kernel,
    TokenInput,
    _ChannelMomentScale,
    _ChannelSecondMoment,
    _KernelDispatchMode,
    _LAYER_KERNEL_HOOK_TLS,
    _broadcast_kernel_batch,
    _combine_kernels_sum,
    conversion_config,
    extract_weight_bias_std,
    get_conversion_config,
)
from .stax.requirements import StaxKernelModule

# Registry mapping standard PyTorch modules to Tangential modules
_CONVERSION_REGISTRY: Dict[Type[nn.Module], Callable[[Any], nn.Module]] = {}


def register_conversion(torch_layer_type: Type[nn.Module], conversion_fn: Callable[[Any], nn.Module]):
    """Registers a mapping allowing Torchtangents to parse standard modules iteratively."""
    _CONVERSION_REGISTRY[torch_layer_type] = conversion_fn


def _add_kernels(args, kw, get):
    res = args[0] + args[1]
    if isinstance(res, Kernel) and get is not None:
        return _stax.Identity().kernel_fn(res, get=get)
    return res


def _dispatch_fx_fn(fn, args, kw, get):
    res = fn(*args, **kw)
    if isinstance(res, Kernel) and get is not None:
        return _stax.Identity().kernel_fn(res, get=get)
    return res


# Functional mapping for torch.fx call_function nodes operating on Kernel objects
_FUNCTIONAL_KERNEL_MAP: Dict[Any, Callable[..., Any]] = {
    torch.relu: lambda args, kw, get: _stax.ReLU().kernel_fn(args[0], get=get),
    F.relu: lambda args, kw, get: _stax.ReLU().kernel_fn(args[0], get=get),
    F.leaky_relu: lambda args, kw, get: _stax.LeakyReLU(kw.get('negative_slope', args[1] if len(args) > 1 else 0.01)).kernel_fn(args[0], get=get),
    F.gelu: lambda args, kw, get: _stax.GeLU(approximate=kw.get('approximate', args[1] if len(args) > 1 else 'none')).kernel_fn(args[0], get=get),
    F.silu: lambda args, kw, get: _stax.SiLU().kernel_fn(args[0], get=get),
    torch.tanh: lambda args, kw, get: _stax.Tanh().kernel_fn(args[0], get=get),
    F.tanh: lambda args, kw, get: _stax.Tanh().kernel_fn(args[0], get=get),
    torch.sigmoid: lambda args, kw, get: _stax.Sigmoid_like().kernel_fn(args[0], get=get),
    F.sigmoid: lambda args, kw, get: _stax.Sigmoid_like().kernel_fn(args[0], get=get),
    torch.erf: lambda args, kw, get: _stax.Erf().kernel_fn(args[0], get=get),
    torch.abs: lambda args, kw, get: _stax.Abs().kernel_fn(args[0], get=get),
    torch.sin: lambda args, kw, get: _stax.Sin().kernel_fn(args[0], get=get),
    torch.cos: lambda args, kw, get: _stax.Cos().kernel_fn(args[0], get=get),
    torch.exp: lambda args, kw, get: _stax.Exp().kernel_fn(args[0], get=get),
    torch.sign: lambda args, kw, get: _stax.Sign().kernel_fn(args[0], get=get),
    torch.flatten: lambda args, kw, get: _dispatch_fx_fn(torch.flatten, args, kw, get),
    torch.mean: lambda args, kw, get: _dispatch_fx_fn(torch.mean, args, kw, get),
    torch.rsqrt: lambda args, kw, get: _dispatch_fx_fn(torch.rsqrt, args, kw, get),
    torch.sqrt: lambda args, kw, get: _dispatch_fx_fn(torch.sqrt, args, kw, get),
    torch.pow: lambda args, kw, get: _dispatch_fx_fn(torch.pow, args, kw, get),
    torch.square: lambda args, kw, get: _dispatch_fx_fn(torch.square, args, kw, get),
    torch.view_as_complex: lambda args, kw, get: _dispatch_fx_fn(torch.view_as_complex, args, kw, get),
    torch.view_as_real: lambda args, kw, get: _dispatch_fx_fn(torch.view_as_real, args, kw, get),
    torch.conj: lambda args, kw, get: _dispatch_fx_fn(torch.conj, args, kw, get),
    F.linear: lambda args, kw, get: _dispatch_fx_fn(F.linear, args, kw, get),
    F.layer_norm: lambda args, kw, get: _dispatch_fx_fn(F.layer_norm, args, kw, get),
    F.scaled_dot_product_attention: lambda args, kw, get: _dispatch_fx_fn(F.scaled_dot_product_attention, args, kw, get),
    operator.add: _add_kernels,
    torch.add: _add_kernels,
    operator.sub: lambda args, kw, get: _dispatch_fx_fn(operator.sub, args, kw, get),
    torch.sub: lambda args, kw, get: _dispatch_fx_fn(torch.sub, args, kw, get),
    operator.mul: lambda args, kw, get: _dispatch_fx_fn(operator.mul, args, kw, get),
    torch.mul: lambda args, kw, get: _dispatch_fx_fn(torch.mul, args, kw, get),
    operator.truediv: lambda args, kw, get: _dispatch_fx_fn(operator.truediv, args, kw, get),
    operator.pow: lambda args, kw, get: _dispatch_fx_fn(operator.pow, args, kw, get),
    torch.cat: lambda args, kw, get: _dispatch_fx_fn(torch.cat, args, kw, get),
    torch.concat: lambda args, kw, get: _dispatch_fx_fn(torch.concat, args, kw, get),
    operator.getitem: lambda args, kw, get: _dispatch_fx_fn(operator.getitem, args, kw, get),
}
if hasattr(F, 'rms_norm'):
    _FUNCTIONAL_KERNEL_MAP[F.rms_norm] = lambda args, kw, get: _dispatch_fx_fn(F.rms_norm, args, kw, get)


def _copy_linear_params(src: nn.Linear, dst: Linear) -> Linear:
    dst.to(device=src.weight.device, dtype=src.weight.dtype)
    with torch.no_grad():
        if dst.parameterization == 'ntk':
            if dst.W_std and dst.W_std > 0:
                dst.weight.copy_(src.weight * ((src.in_features ** 0.5) / dst.W_std))
            else:
                dst.weight.zero_()
            if src.bias is not None and dst.bias is not None:
                if dst.b_std and dst.b_std > 0:
                    dst.bias.copy_(src.bias / dst.b_std)
                else:
                    dst.bias.zero_()
        else:
            dst.weight.copy_(src.weight)
            if src.bias is not None and dst.bias is not None:
                dst.bias.copy_(src.bias)
    dst.weight.requires_grad_(src.weight.requires_grad)
    if src.bias is not None and dst.bias is not None:
        dst.bias.requires_grad_(src.bias.requires_grad)
    return dst


def _copy_conv_params(src: nn.Module, dst: nn.Module) -> Any:
    dst.to(device=src.weight.device, dtype=src.weight.dtype)
    with torch.no_grad():
        if getattr(dst, 'parameterization', 'ntk') == 'ntk':
            if getattr(src, 'transposed', False):
                fan_in = src.in_channels * math.prod(src.kernel_size)
            else:
                fan_in = src.in_channels * math.prod(src.kernel_size)
            if dst.W_std and dst.W_std > 0:
                dst.weight.copy_(src.weight * ((fan_in ** 0.5) / dst.W_std))
            else:
                dst.weight.zero_()
            if src.bias is not None and dst.bias is not None:
                if dst.b_std and dst.b_std > 0:
                    dst.bias.copy_(src.bias / dst.b_std)
                else:
                    dst.bias.zero_()
        else:
            dst.weight.copy_(src.weight)
            if src.bias is not None and dst.bias is not None:
                dst.bias.copy_(src.bias)
    dst.weight.requires_grad_(src.weight.requires_grad)
    if src.bias is not None and dst.bias is not None:
        dst.bias.requires_grad_(src.bias.requires_grad)
    return dst


# Core Conversions
def _convert_linear(m: nn.Linear) -> Linear:
    cfg = get_conversion_config()
    w_std, b_std = extract_weight_bias_std(m.weight, m.bias, fan_in=m.in_features)
    out = Linear(
        in_features=m.in_features,
        out_features=m.out_features,
        W_std=w_std,
        b_std=b_std,
        parameterization=cfg.parameterization,
        channel_axis=-1,
    )
    return _copy_linear_params(m, out)


def _convert_embedding(m: nn.Embedding) -> Embedding:
    cfg = get_conversion_config()
    w_std, _ = extract_weight_bias_std(m.weight, None, fan_in=1.0)
    out = Embedding(
        num_embeddings=m.num_embeddings,
        embedding_dim=m.embedding_dim,
        padding_idx=m.padding_idx,
        W_std=w_std,
        parameterization=cfg.parameterization,
    )
    out.to(device=m.weight.device, dtype=m.weight.dtype)
    with torch.no_grad():
        if cfg.parameterization == 'ntk':
            if w_std > 0:
                out.weight.copy_(m.weight / w_std)
            else:
                out.weight.zero_()
        else:
            out.weight.copy_(m.weight)
    out.weight.requires_grad_(m.weight.requires_grad)
    return out


def _convert_multihead_attention(m: nn.MultiheadAttention) -> MultiheadAttention:
    out = MultiheadAttention(
        embed_dim=m.embed_dim,
        num_heads=m.num_heads,
        dropout=m.dropout,
        bias=m.in_proj_bias is not None,
        add_bias_kv=m.bias_k is not None,
        add_zero_attn=m.add_zero_attn,
        kdim=m.kdim,
        vdim=m.vdim,
        batch_first=m.batch_first,
        device=m.out_proj.weight.device,
        dtype=m.out_proj.weight.dtype,
    )
    out.load_state_dict(m.state_dict())
    for (n, p_src), (_, p_dst) in zip(m.named_parameters(), out.named_parameters()):
        p_dst.requires_grad_(p_src.requires_grad)
    return out


def _convert_relu(m: nn.ReLU) -> ReLU:
    return ReLU()


def _convert_leaky_relu(m: nn.LeakyReLU) -> LeakyReLU:
    return LeakyReLU(negative_slope=m.negative_slope)


def _convert_gelu(m: nn.GELU) -> GELU:
    return GELU(approximate=m.approximate)


def _convert_silu(m: nn.SiLU) -> SiLU:
    return SiLU(inplace=getattr(m, 'inplace', False))


def _convert_tanh(m: nn.Tanh) -> Tanh:
    return Tanh()


def _convert_abs(m: nn.Module) -> Abs:
    return Abs()


def _convert_erf(m: nn.Module) -> Erf:
    a = getattr(m, 'a', 1.0)
    b = getattr(m, 'b', 1.0)
    c = getattr(m, 'c', 0.0)
    return Erf(a=a, b=b, c=c)


def _convert_sigmoid(m: nn.Sigmoid) -> SigmoidLike:
    return SigmoidLike()


def _convert_conv1d(m: nn.Conv1d) -> Conv1d:
    cfg = get_conversion_config()
    fan_in = m.in_channels * math.prod(m.kernel_size)
    w_std, b_std = extract_weight_bias_std(m.weight, m.bias, fan_in=fan_in)
    padding_val = 'VALID'
    if m.padding == 'same' or (isinstance(m.padding, tuple) and any(p > 0 for p in m.padding)):
        padding_val = 'SAME'
    out = Conv1d(
        in_channels=m.in_channels,
        out_channels=m.out_channels,
        kernel_size=m.kernel_size[0],
        strides=m.stride[0],
        padding=padding_val,
        W_std=w_std,
        b_std=b_std,
        parameterization=cfg.parameterization,
    )
    return _copy_conv_params(m, out)


def _convert_conv2d(m: nn.Conv2d) -> Conv2d:
    cfg = get_conversion_config()
    fan_in = m.in_channels * math.prod(m.kernel_size)
    w_std, b_std = extract_weight_bias_std(m.weight, m.bias, fan_in=fan_in)
    padding_val = 'VALID'
    if m.padding == 'same' or (isinstance(m.padding, tuple) and any(p > 0 for p in m.padding)):
        padding_val = 'SAME'
    out = Conv2d(
        in_channels=m.in_channels,
        out_channels=m.out_channels,
        kernel_size=m.kernel_size,
        strides=m.stride,
        padding=padding_val,
        W_std=w_std,
        b_std=b_std,
        parameterization=cfg.parameterization,
    )
    return _copy_conv_params(m, out)


def _convert_conv3d(m: nn.Conv3d) -> Conv3d:
    cfg = get_conversion_config()
    fan_in = m.in_channels * math.prod(m.kernel_size)
    w_std, b_std = extract_weight_bias_std(m.weight, m.bias, fan_in=fan_in)
    padding_val = 'VALID'
    if m.padding == 'same' or (isinstance(m.padding, tuple) and any(p > 0 for p in m.padding)):
        padding_val = 'SAME'
    out = Conv3d(
        in_channels=m.in_channels,
        out_channels=m.out_channels,
        kernel_size=m.kernel_size,
        strides=m.stride,
        padding=padding_val,
        W_std=w_std,
        b_std=b_std,
        parameterization=cfg.parameterization,
    )
    return _copy_conv_params(m, out)


def _convert_conv_transpose1d(m: nn.ConvTranspose1d) -> ConvTranspose1d:
    cfg = get_conversion_config()
    fan_in = m.in_channels * math.prod(m.kernel_size)
    w_std, b_std = extract_weight_bias_std(m.weight, m.bias, fan_in=fan_in)
    padding_val = 'VALID'
    if m.padding != 0 and m.padding != (0,):
        padding_val = 'SAME'
    out = ConvTranspose1d(
        in_channels=m.in_channels,
        out_channels=m.out_channels,
        kernel_size=m.kernel_size[0],
        strides=m.stride[0],
        padding=padding_val,
        W_std=w_std,
        b_std=b_std,
        parameterization=cfg.parameterization,
    )
    return _copy_conv_params(m, out)


def _convert_conv_transpose2d(m: nn.ConvTranspose2d) -> ConvTranspose2d:
    cfg = get_conversion_config()
    fan_in = m.in_channels * math.prod(m.kernel_size)
    w_std, b_std = extract_weight_bias_std(m.weight, m.bias, fan_in=fan_in)
    padding_val = 'VALID'
    if m.padding != 0 and m.padding != (0, 0):
        padding_val = 'SAME'
    out = ConvTranspose2d(
        in_channels=m.in_channels,
        out_channels=m.out_channels,
        kernel_size=m.kernel_size,
        strides=m.stride,
        padding=padding_val,
        W_std=w_std,
        b_std=b_std,
        parameterization=cfg.parameterization,
    )
    return _copy_conv_params(m, out)


def _convert_conv_transpose3d(m: nn.ConvTranspose3d) -> ConvTranspose3d:
    cfg = get_conversion_config()
    fan_in = m.in_channels * math.prod(m.kernel_size)
    w_std, b_std = extract_weight_bias_std(m.weight, m.bias, fan_in=fan_in)
    padding_val = 'VALID'
    if m.padding != 0 and m.padding != (0, 0, 0):
        padding_val = 'SAME'
    out = ConvTranspose3d(
        in_channels=m.in_channels,
        out_channels=m.out_channels,
        kernel_size=m.kernel_size,
        strides=m.stride,
        padding=padding_val,
        W_std=w_std,
        b_std=b_std,
        parameterization=cfg.parameterization,
    )
    return _copy_conv_params(m, out)


def _convert_avgpool1d_adaptive(m: nn.AdaptiveAvgPool1d) -> AdaptiveAvgPool1d:
    return AdaptiveAvgPool1d()


def _convert_avgpool2d_adaptive(m: nn.AdaptiveAvgPool2d) -> AdaptiveAvgPool2d:
    return AdaptiveAvgPool2d()


def _convert_avgpool3d_adaptive(m: nn.AdaptiveAvgPool3d) -> AdaptiveAvgPool3d:
    return AdaptiveAvgPool3d()


def _convert_avgpool1d(m: nn.AvgPool1d) -> AvgPool1d:
    padding_val = 'VALID'
    if m.padding != 0 and m.padding != (0,):
        padding_val = 'SAME'
    return AvgPool1d(kernel_size=m.kernel_size, stride=m.stride, padding=padding_val)


def _convert_avgpool2d(m: nn.AvgPool2d) -> AvgPool2d:
    padding_val = 'VALID'
    if m.padding != 0 and m.padding != (0, 0):
        padding_val = 'SAME'
    return AvgPool2d(kernel_size=m.kernel_size, stride=m.stride, padding=padding_val)


def _convert_avgpool3d(m: nn.AvgPool3d) -> AvgPool3d:
    padding_val = 'VALID'
    if m.padding != 0 and m.padding != (0, 0, 0):
        padding_val = 'SAME'
    return AvgPool3d(kernel_size=m.kernel_size, stride=m.stride, padding=padding_val)


def _convert_layernorm(m: nn.LayerNorm) -> LayerNorm:
    cfg = get_conversion_config()
    w = m.weight if m.elementwise_affine else None
    b = m.bias if m.elementwise_affine else None
    w_std, b_std = extract_weight_bias_std(w, b, fan_in=1.0)
    out = LayerNorm(
        normalized_shape=m.normalized_shape,
        eps=m.eps,
        elementwise_affine=m.elementwise_affine,
        bias=(m.bias is not None),
        W_std=w_std,
        b_std=b_std,
        parameterization=cfg.parameterization,
    )
    if m.elementwise_affine and m.weight is not None:
        out.to(device=m.weight.device, dtype=m.weight.dtype)
        with torch.no_grad():
            out.weight.copy_(m.weight)
            if m.bias is not None and out.bias is not None:
                out.bias.copy_(m.bias)
        out.weight.requires_grad_(m.weight.requires_grad)
        if m.bias is not None and out.bias is not None:
            out.bias.requires_grad_(m.bias.requires_grad)
    return out


def _convert_rmsnorm(m: nn.Module) -> RMSNorm:
    cfg = get_conversion_config()
    elem_affine = getattr(m, 'elementwise_affine', True)
    w = getattr(m, 'weight', None) if elem_affine else None
    w_std, _ = extract_weight_bias_std(w, None, fan_in=1.0)
    out = RMSNorm(
        normalized_shape=m.normalized_shape,
        eps=getattr(m, 'eps', 1e-6),
        elementwise_affine=elem_affine,
        W_std=w_std,
        parameterization=cfg.parameterization,
    )
    if elem_affine and w is not None and out.weight is not None:
        out.to(device=w.device, dtype=w.dtype)
        with torch.no_grad():
            out.weight.copy_(w)
        out.weight.requires_grad_(w.requires_grad)
    return out


def _convert_dropout(m: nn.Dropout) -> Dropout:
    return Dropout(p=m.p)


def _convert_flatten(m: nn.Flatten) -> Flatten:
    return Flatten(start_dim=m.start_dim, end_dim=m.end_dim)


def _convert_identity(m: nn.Identity) -> Identity:
    return Identity()


# Registering
register_conversion(nn.Linear, _convert_linear)
register_conversion(nn.Embedding, _convert_embedding)
register_conversion(nn.MultiheadAttention, _convert_multihead_attention)
register_conversion(nn.ReLU, _convert_relu)
register_conversion(nn.LeakyReLU, _convert_leaky_relu)
register_conversion(nn.GELU, _convert_gelu)
register_conversion(nn.SiLU, _convert_silu)
register_conversion(nn.Tanh, _convert_tanh)
register_conversion(nn.Sigmoid, _convert_sigmoid)
register_conversion(nn.Conv1d, _convert_conv1d)
register_conversion(nn.Conv2d, _convert_conv2d)
register_conversion(nn.Conv3d, _convert_conv3d)
register_conversion(nn.ConvTranspose1d, _convert_conv_transpose1d)
register_conversion(nn.ConvTranspose2d, _convert_conv_transpose2d)
register_conversion(nn.ConvTranspose3d, _convert_conv_transpose3d)
register_conversion(nn.AdaptiveAvgPool1d, _convert_avgpool1d_adaptive)
register_conversion(nn.AdaptiveAvgPool2d, _convert_avgpool2d_adaptive)
register_conversion(nn.AdaptiveAvgPool3d, _convert_avgpool3d_adaptive)
register_conversion(nn.AvgPool1d, _convert_avgpool1d)
register_conversion(nn.AvgPool2d, _convert_avgpool2d)
register_conversion(nn.AvgPool3d, _convert_avgpool3d)
register_conversion(nn.LayerNorm, _convert_layernorm)
if hasattr(nn, 'RMSNorm'):
    register_conversion(nn.RMSNorm, _convert_rmsnorm)
register_conversion(nn.Dropout, _convert_dropout)
register_conversion(nn.Flatten, _convert_flatten)
register_conversion(nn.Identity, _convert_identity)
register_conversion(Abs, _convert_abs)
register_conversion(Erf, _convert_erf)


def _infer_model_input_reqs(model: Any, x1: torch.Tensor) -> dict:
    """Infers `batch_axis` and `channel_axis` for 3D+ inputs from `model`'s first input-consuming layer."""
    if x1.ndim < 3:
        return {'batch_axis': 0, 'channel_axis': 1}
    target_mod = getattr(model, '_original', model)
    if isinstance(target_mod, nn.Module):
        for m in target_mod.modules():
            if m is target_mod:
                continue
            if isinstance(m, _ConvNd):
                return {'batch_axis': 0, 'channel_axis': 1}
            if isinstance(m, (nn.MultiheadAttention, nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)):
                bf = getattr(m, 'batch_first', True)
                return {'batch_axis': 0 if bf else 1, 'channel_axis': -1}
            if isinstance(m, (nn.Linear, nn.LayerNorm, RMSNorm, RoPE, SwiGLU, nn.Embedding)):
                return {'batch_axis': 0, 'channel_axis': -1}
            if hasattr(nn, 'RMSNorm') and isinstance(m, nn.RMSNorm):
                return {'batch_axis': 0, 'channel_axis': -1}
    return {'batch_axis': 0, 'channel_axis': -1 if x1.ndim == 3 else 1}


def _prepare_entry_input(
    model: Any,
    x1: Union[torch.Tensor, Kernel, TokenInput],
    x2: Optional[torch.Tensor],
    compute_ntk: bool,
    kwargs: dict,
) -> Tuple[Union[Kernel, TokenInput], dict]:
    """Builds either a `TokenInput` (for discrete integer token IDs) or a `Kernel` (for float inputs)."""
    if isinstance(x1, (Kernel, TokenInput)):
        mode_kw = {
            'compute_ntk': compute_ntk,
            'diagonal_batch': getattr(x1, 'diagonal_batch', True),
            'diagonal_spatial': getattr(x1, 'diagonal_spatial', False),
            'dtype': getattr(x1, 'dtype', None) if isinstance(x1, TokenInput) else x1.dtype,
            'seq_len2': None,
        }
        return x1, mode_kw

    inferred = _infer_model_input_reqs(model, x1)
    diag_b = kwargs.get('diagonal_batch', True)
    diag_s = kwargs.get('diagonal_spatial', False)
    b_ax = kwargs.get('batch_axis', inferred['batch_axis'])
    c_ax = kwargs.get('channel_axis', inferred['channel_axis'])
    dtype = kwargs.get('dtype', get_conversion_config().dtype)

    if not x1.is_floating_point() and not x1.is_complex():
        seq_len2 = x2.shape[-1] if x2 is not None else None
        tok = TokenInput(
            x1,
            x2,
            compute_ntk=compute_ntk,
            diagonal_batch=diag_b,
            diagonal_spatial=diag_s,
            batch_axis=b_ax,
            dtype=dtype,
        )
        return tok, {
            'compute_ntk': compute_ntk,
            'diagonal_batch': diag_b,
            'diagonal_spatial': diag_s,
            'dtype': dtype,
            'seq_len2': seq_len2,
        }

    call_kw = dict(kwargs)
    call_kw.setdefault('batch_axis', b_ax)
    call_kw.setdefault('channel_axis', c_ax)
    if dtype is not None:
        call_kw['dtype'] = dtype
    k_in = Kernel.from_inputs(x1, x2, compute_ntk=compute_ntk, **call_kw)
    return k_in, {
        'compute_ntk': compute_ntk,
        'diagonal_batch': k_in.diagonal_batch,
        'diagonal_spatial': k_in.diagonal_spatial,
        'dtype': k_in.dtype,
        'seq_len2': x2.shape[-2] if (x2 is not None and x2.ndim >= 3 and c_ax in (-1, x2.ndim - 1)) else None,
    }


def _unwrap_model_kernel_output(k_out: Any):
    if isinstance(k_out, tuple) and len(k_out) >= 1 and isinstance(k_out[0], Kernel) and all(x is None for x in k_out[1:]):
        return k_out[0]
    return k_out


class LiftedModule(StaxModule):
    final_output: Any

    def __init__(
        self,
        original_model: nn.Module,
        force: bool = False,
        *,
        example_inputs: Optional[Any] = None,
    ):
        import torch.fx
        import warnings

        def init_fn(rng, input_shape):
            return input_shape, ()

        def apply_fn(params, x, **kwargs):
            return self._forward_impl(x, **kwargs)

        def kernel_fn(x1, x2=None, get=None, **kwargs):
            return self._kernel_impl(x1, x2, get, **kwargs)

        super().__init__((init_fn, apply_fn, kernel_fn), input_shape=(1,))
        self.params_list = nn.ParameterList()
        self.registry = nn.ModuleDict()
        self.steps: List[Tuple[str, str, Any]] = []
        self.arg_map: Dict[str, Tuple[List[Any], Dict[str, Any]]] = {}
        self.input_nodes: List[str] = []
        self.final_output = None
        self._original = original_model
        self._use_direct_dispatch = False
        self._example_inputs = example_inputs
        cfg = get_conversion_config()
        self._lift_config = {
            'preserve_weight_std': cfg.preserve_weight_std,
            'parameterization': cfg.parameterization,
            'softmax_mode': cfg.softmax_mode,
            'n_mc_samples': cfg.n_mc_samples,
            'dtype': cfg.dtype,
        }

        traced = None
        try:
            traced = torch.fx.symbolic_trace(original_model)
        except Exception:
            if example_inputs is not None:
                try:
                    ex = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
                    exported = torch.export.export(original_model, ex, strict=False)
                    traced = exported.module()
                except Exception:
                    traced = None
            if traced is None:
                self._use_direct_dispatch = True
                return

        node_to_var = {}
        for node in traced.graph.nodes:
            if node.op == 'placeholder':
                node_id = node.name
                node_to_var[node] = node_id
                self.input_nodes.append(node_id)
                self.arg_map[node_id] = ([], {})
            elif node.op == 'get_attr':
                node_id = node.name
                self.steps.append((node_id, 'get_attr', str(node.target)))
                self.arg_map[node_id] = ([], {})
                node_to_var[node] = node_id
            elif node.op in ['call_module', 'call_function', 'call_method']:
                node_id = node.name
                if node.op == 'call_module':
                    submodule = original_model.get_submodule(str(node.target))
                    sub_type = type(submodule)
                    if sub_type in _CONVERSION_REGISTRY:
                        stax_mod = _CONVERSION_REGISTRY[sub_type](submodule)
                        self.registry[node_id] = stax_mod
                        target = node_id
                    elif isinstance(submodule, (StaxModule, StaxModuleMixin)):
                        self.registry[node_id] = submodule
                        target = node_id
                    elif force:
                        warnings.warn(f"Module {sub_type} unmapped; retaining standard behavior.")
                        self.registry[node_id] = submodule
                        target = node_id
                    else:
                        # Container / composite modules (e.g. TransformerEncoderLayer) fall back cleanly to direct dispatch
                        self._use_direct_dispatch = True
                        self.registry.clear()
                        self.steps.clear()
                        return
                else:
                    target = node.target
                self.steps.append((node_id, node.op, target))
                inputs = [node_to_var[arg] if isinstance(arg, torch.fx.Node) else arg for arg in node.args]
                kwargs_dict = {k: node_to_var[v] if isinstance(v, torch.fx.Node) else v for k, v in node.kwargs.items()}
                self.arg_map[node_id] = (inputs, kwargs_dict)
                node_to_var[node] = node_id
            elif node.op == 'output':
                output_node = node.args[0]
                if isinstance(output_node, torch.fx.Node):
                    self.final_output = node_to_var[output_node]
                elif isinstance(output_node, (tuple, list)):
                    self.final_output = tuple(node_to_var[v] if isinstance(v, torch.fx.Node) else v for v in output_node)
                else:
                    self.final_output = output_node

    def _resolve_attr(self, attr_path: str):
        cur: Any = self._original
        for part in attr_path.split('.'):
            cur = getattr(cur, part)
        return cur

    def visualize(self, example_inputs: Optional[Any] = None):
        """Displays the execution graph using networkx / matplotlib."""
        try:
            dg, _ = map_module_to_graph(self._original, example_inputs=example_inputs or self._example_inputs)
            visualize_graph(dg)
        except ImportError as e:
            raise ImportError(
                "Visualizing execution graphs requires 'networkx' and 'matplotlib'. "
                "Install them via: pip install networkx matplotlib"
            ) from e
        except Exception as e:
            print(f"Could not visualize execution graph explicitly: {e}")

    def _forward_impl(self, x, **kwargs):
        if self._use_direct_dispatch:
            return self._original(x, **kwargs)
        cache = {}
        if len(self.input_nodes) == 1:
            cache[self.input_nodes[0]] = x
        else:
            for i, in_name in enumerate(self.input_nodes):
                cache[in_name] = x[i]
        for node_id, op_type, target in self.steps:
            if op_type == 'get_attr':
                cache[node_id] = self._resolve_attr(target)
                continue
            args_names, call_kwargs = self.arg_map[node_id]
            args = [cache[n] if isinstance(n, str) and n in cache else n for n in args_names]
            res_kwargs = {k: cache[v] if isinstance(v, str) and v in cache else v for k, v in call_kwargs.items()}
            if op_type == 'call_module':
                cache[node_id] = self.registry[target](*args, **res_kwargs)
            elif op_type == 'call_function':
                cache[node_id] = target(*args, **res_kwargs)
            elif op_type == 'call_method':
                cache[node_id] = getattr(args[0], str(target))(*args[1:], **res_kwargs)
        if isinstance(self.final_output, tuple):
            return tuple(cache[v] if isinstance(v, str) and v in cache else v for v in self.final_output)
        return cache[self.final_output] if isinstance(self.final_output, str) and self.final_output in cache else self.final_output

    def _kernel_impl(self, x1, x2=None, get=None, **kwargs):
        cfg_override = dict(self._lift_config)
        for k_cfg in ('preserve_weight_std', 'parameterization', 'softmax_mode', 'n_mc_samples', 'dtype'):
            if k_cfg in kwargs and kwargs[k_cfg] is not None:
                cfg_override[k_cfg] = kwargs.pop(k_cfg)

        with conversion_config(**cfg_override):
            compute_ntk = (get is None) or (get == 'ntk') or (isinstance(get, (tuple, list)) and 'ntk' in get)

            def _run_once(run_kw: dict):
                if self._use_direct_dispatch:
                    entry_in, mode_kw = _prepare_entry_input(self._original, x1, x2, compute_ntk, run_kw)
                    with _KernelDispatchMode(**mode_kw):
                        k_out = _unwrap_model_kernel_output(self._original(entry_in))
                    return _stax.Identity().kernel_fn(k_out, get=get) if get is not None else k_out

                entry_in, mode_kw = _prepare_entry_input(self._original, x1, x2, compute_ntk, run_kw)
                cache = {}
                if len(self.input_nodes) == 1:
                    cache[self.input_nodes[0]] = entry_in
                else:
                    for i, in_name in enumerate(self.input_nodes):
                        cache[in_name] = entry_in[i]

                with _KernelDispatchMode(**mode_kw):
                    for i, (node_id, op_type, target) in enumerate(self.steps):
                        if op_type == 'get_attr':
                            cache[node_id] = self._resolve_attr(target)
                            continue
                        args_n, call_kw = self.arg_map[node_id]
                        args = [cache[n] if isinstance(n, str) and n in cache else n for n in args_n]
                        res_kw = {k: cache[v] if isinstance(v, str) and v in cache else v for k, v in call_kw.items()}
                        is_last = (i == len(self.steps) - 1)
                        layer_get = get if is_last else None
                        if op_type == 'call_module':
                            stax_m = self.registry[target]
                            if hasattr(stax_m, 'inf_kernel'):
                                cache[node_id] = stax_m.inf_kernel(args[0], get=layer_get, **res_kw)
                            elif hasattr(stax_m, 'kernel_fn'):
                                cache[node_id] = stax_m.kernel_fn(args[0], get=layer_get, **res_kw)
                            else:
                                raise NotImplementedError(
                                    f"Module {type(stax_m)} does not support infinite-width kernel computation."
                                )
                        elif op_type == 'call_function':
                            has_kernel_arg = any(
                                isinstance(a, (Kernel, TokenInput, _ChannelSecondMoment, _ChannelMomentScale))
                                or (
                                    isinstance(a, (list, tuple))
                                    and any(isinstance(x, (Kernel, TokenInput, _ChannelSecondMoment, _ChannelMomentScale)) for x in a)
                                )
                                for a in args
                            )
                            if has_kernel_arg and target in _FUNCTIONAL_KERNEL_MAP:
                                cache[node_id] = _FUNCTIONAL_KERNEL_MAP[target](args, res_kw, layer_get)
                            else:
                                res = target(*args, **res_kw)
                                if isinstance(res, Kernel) and layer_get is not None:
                                    res = _stax.Identity().kernel_fn(res, get=layer_get)
                                cache[node_id] = res
                        elif op_type == 'call_method':
                            obj = args[0]
                            method_name = str(target)
                            res = getattr(obj, method_name)(*args[1:], **res_kw)
                            if isinstance(res, Kernel) and layer_get is not None:
                                res = _stax.Identity().kernel_fn(res, get=layer_get)
                            cache[node_id] = res

                if isinstance(self.final_output, tuple):
                    return tuple(cache[v] if isinstance(v, str) and v in cache else v for v in self.final_output)
                return cache[self.final_output] if isinstance(self.final_output, str) and self.final_output in cache else self.final_output

            try:
                return _run_once(kwargs)
            except ValueError as e:
                if not isinstance(x1, Kernel) and kwargs.get('diagonal_spatial', False) and 'diagonal_spatial' in str(e):
                    retry_kw = dict(kwargs)
                    retry_kw['diagonal_spatial'] = False
                    return _run_once(retry_kw)
                raise


def inject(module: nn.Module, input_shape: Optional[tuple] = None):
    if type(module) in _CONVERSION_REGISTRY:
        original_cls = type(module)

        class InjectedModule(original_cls, StaxModuleMixin):
            def forward(self, x, **kwargs):
                if isinstance(x, (Kernel, TokenInput)):
                    return self.inf_kernel(x, **kwargs)
                return original_cls.forward(self, x, **kwargs)

        stax_module = _CONVERSION_REGISTRY[original_cls](module)
        module.__class__ = InjectedModule
        module.setup_stax_module(stax_module, input_shape or getattr(stax_module, 'input_shape', None), register_params=False)
        return module
    for name, child in module.named_children():
        inject(child)
    return module


def make_tangential(module: nn.Module) -> nn.Module:
    if type(module) in _CONVERSION_REGISTRY:
        return _CONVERSION_REGISTRY[type(module)](module)
    if isinstance(module, nn.Sequential):
        return Sequential(*[make_tangential(c) for c in module])
    raise NotImplementedError(f"No conversion for {type(module)}.")


def lift(
    module: torch.nn.Module,
    force: bool = False,
    *,
    preserve_weight_std: Optional[bool] = None,
    parameterization: Optional[str] = None,
    softmax_mode: Optional[str] = None,
    n_mc_samples: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
    example_inputs: Optional[Any] = None,
) -> 'StaxModule':
    with conversion_config(
        preserve_weight_std=preserve_weight_std,
        parameterization=parameterization,
        softmax_mode=softmax_mode,
        n_mc_samples=n_mc_samples,
        dtype=dtype,
    ):
        return LiftedModule(module, force=force, example_inputs=example_inputs)


def infinite_analog(module: torch.nn.Module) -> 'StaxKernelModule':
    """Returns the analytical kernel_fn equivalent of the standard PyTorch module."""
    try:
        tangential = make_tangential(module)
        return StaxKernelModule(tangential.kernel_fn, name=f"Infinite{type(module).__name__}")
    except (NotImplementedError, AttributeError):
        lifting = lift(module)
        return StaxKernelModule(lifting.kernel_fn, name=f"Infinite{type(module).__name__}")


def kernel(
    model: Any,
    x1: Union[torch.Tensor, Kernel],
    x2: Optional[torch.Tensor] = None,
    get: Optional[Any] = ('nngp', 'ntk'),
    *,
    preserve_weight_std: Optional[bool] = None,
    parameterization: Optional[str] = None,
    softmax_mode: Optional[str] = None,
    n_mc_samples: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
    **kwargs,
):
    """
    Computes the infinite-width NNGP / NTK kernel for any PyTorch nn.Module,
    tt.nn module, or tt.stax module without requiring model rewrites.
    """
    with conversion_config(
        preserve_weight_std=preserve_weight_std,
        parameterization=parameterization,
        softmax_mode=softmax_mode,
        n_mc_samples=n_mc_samples,
        dtype=dtype,
    ):
        if hasattr(model, 'inf_kernel'):
            kw_pass = dict(kwargs)
            if isinstance(model, LiftedModule):
                for k_cfg, v_cfg in (
                    ('preserve_weight_std', preserve_weight_std),
                    ('parameterization', parameterization),
                    ('softmax_mode', softmax_mode),
                    ('n_mc_samples', n_mc_samples),
                    ('dtype', dtype),
                ):
                    if v_cfg is not None:
                        kw_pass[k_cfg] = v_cfg
            elif dtype is not None:
                kw_pass['dtype'] = dtype
            return model.inf_kernel(x1, x2, get=get, **kw_pass)

        if hasattr(model, 'kernel_fn'):
            kw_pass = dict(kwargs)
            if dtype is not None:
                kw_pass['dtype'] = dtype
            return model.kernel_fn(x1, x2, get=get, **kw_pass)

        compute_ntk = (get is None) or (get == 'ntk') or (isinstance(get, (tuple, list)) and 'ntk' in get)

        def _exec(run_kw: dict):
            entry_in, mode_kw = _prepare_entry_input(model, x1, x2, compute_ntk, run_kw)
            with _KernelDispatchMode(**mode_kw):
                k_out = _unwrap_model_kernel_output(model(entry_in))
            return _stax.Identity().kernel_fn(k_out, get=get) if get is not None else k_out

        try:
            return _exec(kwargs)
        except ValueError as e:
            if not isinstance(x1, Kernel) and kwargs.get('diagonal_spatial', False) and 'diagonal_spatial' in str(e):
                retry_kw = dict(kwargs)
                retry_kw['diagonal_spatial'] = False
                return _exec(retry_kw)
            raise


def empirical_ntk(
    model: nn.Module,
    x1: torch.Tensor,
    x2: Optional[torch.Tensor] = None,
    *,
    diagonal_outputs: bool = False,
) -> torch.Tensor:
    """
    Computes the finite-width empirical NTK for any PyTorch nn.Module from its current parameters.
    """
    if hasattr(model, 'empirical_ntk') and callable(model.empirical_ntk) and not diagonal_outputs:
        return model.empirical_ntk(x1, x2)
    return compute_empirical_ntk(model, x1, x2, diagonal_outputs=diagonal_outputs)


@dataclasses.dataclass
class LayerKernelInfo:
    """Per-layer infinite-width prefix NNGP, suffix Jacobian sensitivity, and propagated NTK."""
    name: str
    kind: str
    nngp_pre: Optional[torch.Tensor]
    nngp_post: torch.Tensor
    dot_sigma_suf: torch.Tensor
    theta_local: torch.Tensor
    ntk: torch.Tensor
    ntk_unreduced: torch.Tensor
    fan_in: float
    W_std: float
    b_std: Optional[float]


def layer_kernels(
    model: nn.Module,
    x1: torch.Tensor,
    x2: Optional[torch.Tensor] = None,
    *,
    reduction: str = 'sum',
    include_layernorm: bool = True,
    preserve_weight_std: Optional[bool] = None,
    parameterization: Optional[str] = None,
    softmax_mode: Optional[str] = None,
    n_mc_samples: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
    **kwargs,
) -> 'OrderedDict[str, LayerKernelInfo]':
    """
    Extracts per-layer infinite-width `(nngp_pre, dot_sigma_suf, theta_local, ntk)` across all
    parameterized modules of `model` in O(1) passes (1 forward kernel pass + 1 backward pass
    through the linear NTK tangent operator graph).

    Args:
        model: Any PyTorch `nn.Module` (e.g. `NanoGPT`, `nn.TransformerEncoder`, `ResNet`, `MLP`).
        x1: Input tensor (`FloatTensor` or discrete `LongTensor` token IDs).
        x2: Optional second input tensor.
        reduction: `'sum'` (1-backward-pass sum over output spatial/token positions, exact `(B1, B2)`
            layer NTKs summing to `k_out.ntk.sum(spatial)`), `'diag'` (1-backward-pass sum over
            token diagonal `t1 == t2`), or `'full'` (full `(B1, B2, *out_spatial)` per-layer NTK).
        include_layernorm: Whether to include affine `LayerNorm` / `RMSNorm` layers with trainable parameters.
    """
    raw_model = getattr(model, '_original', model)

    # Map parameter storage/data pointers to module names for functional / MHA dispatches
    param_ptr_to_mod: Dict[int, str] = {}
    storage_ptr_to_mod: Dict[int, str] = {}
    for m_name, sub_m in raw_model.named_modules():
        for p_name, p in sub_m.named_parameters(recurse=False):
            if m_name:
                label = m_name if p_name in ('weight', 'bias') else f"{m_name}.{p_name.replace('_weight', '').replace('_bias', '')}"
            else:
                label = p_name
            param_ptr_to_mod.setdefault(p.data_ptr(), label)
            try:
                storage_ptr_to_mod.setdefault(p.untyped_storage().data_ptr(), label)
            except Exception:
                pass

    active_stack: List[Tuple[str, nn.Module]] = []
    hook_handles = []

    for m_name, sub_m in raw_model.named_modules():
        if not m_name:
            continue

        def _pre(mod, inp, _name=m_name):
            active_stack.append((_name, mod))

        def _post(mod, inp, out, _name=m_name):
            if active_stack and active_stack[-1][0] == _name:
                active_stack.pop()

        hook_handles.append(sub_m.register_forward_pre_hook(_pre))
        hook_handles.append(sub_m.register_forward_hook(_post))

    records: List[dict] = []
    name_counts: Dict[str, int] = {}

    def _resolve_layer_name(kind: str, weight: Optional[torch.Tensor]) -> str:
        # Prefer innermost active module if `weight` is directly owned by it (handles weight-tied `wte` vs `lm_head`!)
        if active_stack and weight is not None:
            top_name, top_mod = active_stack[-1]
            for _, p in top_mod.named_parameters(recurse=False):
                if p.data_ptr() == weight.data_ptr():
                    base = top_name
                    break
            else:
                base = param_ptr_to_mod.get(weight.data_ptr())
                if base is None:
                    try:
                        base = storage_ptr_to_mod.get(weight.untyped_storage().data_ptr(), top_name)
                    except Exception:
                        base = top_name
        elif active_stack:
            base = active_stack[-1][0]
        elif weight is not None:
            base = param_ptr_to_mod.get(weight.data_ptr(), kind)
        else:
            base = kind
        return base

    target_b1 = x1.shape[0] if hasattr(x1, 'shape') and len(x1.shape) >= 1 else 1
    target_b2 = (x2.shape[0] if hasattr(x2, 'shape') and len(x2.shape) >= 1 else 1) if x2 is not None else target_b1

    def _recorder(kind: str, k_in: Optional[Kernel], k_out: Kernel, *, weight=None, bias=None, fan_in=1.0, W_std=1.0, b_std=None) -> Kernel:
        if kind in ('layer_norm', 'rms_norm') and not include_layernorm:
            return k_out
        if k_out.ntk is None:
            return k_out

        cfg = get_conversion_config()
        has_w = bool(weight is not None and weight.requires_grad)
        has_b = bool(bias is not None and bias.requires_grad)
        if not has_w and not has_b:
            return k_out

        # Expand broadcast batch-1 kernels (e.g. positional embedding `wpe(pos)` of shape `(1, T, D)`)
        # before attaching the autograd anchor so each `(b1, b2)` pair receives its own suffix gradient!
        if k_out.shape1[k_out.batch_axis] == 1 and (target_b1 > 1 or target_b2 > 1):
            k_out = _broadcast_kernel_batch(k_out, target_b1, target_b2)

        if kind == 'embedding' or k_in is None or k_in.ntk is None:
            theta_local = k_out.ntk.detach()
        elif kind == 'linear':
            if cfg.parameterization == 'standard':
                theta_local = (float(fan_in) * k_in.nngp.detach() if has_w else torch.zeros_like(k_out.ntk))
                if has_b:
                    theta_local = theta_local + 1.0
            else:
                theta_local = ((W_std ** 2) * k_in.nngp.detach() if has_w else torch.zeros_like(k_out.ntk))
                if has_b and b_std is not None:
                    theta_local = theta_local + (b_std ** 2)
        elif kind in ('layer_norm', 'rms_norm'):
            if cfg.parameterization == 'standard':
                b_sq = (b_std ** 2) if (b_std is not None) else 0.0
                nngp_norm = (k_out.nngp.detach() - b_sq) / max(W_std ** 2, 1e-30) if W_std > 0 else torch.zeros_like(k_out.nngp)
                theta_local = (nngp_norm if has_w else torch.zeros_like(k_out.ntk))
                if has_b:
                    theta_local = theta_local + 1.0
            else:
                theta_local = torch.zeros_like(k_out.ntk)
        else:
            # Conv / ConvTranspose: subtract propagated `k_in.ntk` contribution via linearity
            # Since `k_out.ntk` = L(k_in.ntk) + theta_local, compute L(k_in.ntk) from diff on zero-input or re-eval
            if weight is not None and kind == 'conv':
                pad_s = 'SAME' if k_out.nngp.shape == k_in.nngp.shape else 'VALID'
                k_zero = k_in.replace(ntk=torch.zeros_like(k_in.ntk))
                k_only_local = _stax.Conv(
                    weight.shape[0],
                    tuple(weight.shape[2:]),
                    strides=(1,) * (weight.ndim - 2),
                    padding=pad_s,
                    W_std=W_std,
                    b_std=b_std,
                    batch_axis=k_in.batch_axis,
                    channel_axis=k_in.channel_axis,
                    parameterization=cfg.parameterization,
                    has_trainable_weight=has_w,
                    has_trainable_bias=has_b,
                )(k_zero)
                if k_only_local.ntk.shape == k_out.ntk.shape:
                    theta_local = k_only_local.ntk.detach()
                else:
                    theta_local = k_out.ntk.detach()
            else:
                theta_local = k_out.ntk.detach()

        anchor = torch.zeros_like(k_out.ntk, requires_grad=True)
        k_hooked = k_out.replace(ntk=k_out.ntk + anchor)

        layer_name = _resolve_layer_name(kind, weight)
        records.append({
            'name': layer_name,
            'kind': kind,
            'nngp_pre': None if k_in is None else k_in.nngp.detach(),
            'nngp_post': k_out.nngp.detach(),
            'theta_local': theta_local,
            'anchor': anchor,
            'fan_in': float(fan_in),
            'W_std': float(W_std),
            'b_std': b_std,
        })
        return k_hooked

    prev_rec = getattr(_LAYER_KERNEL_HOOK_TLS, 'recorder', None)
    _LAYER_KERNEL_HOOK_TLS.recorder = _recorder
    try:
        with torch.enable_grad():
            with conversion_config(
                preserve_weight_std=preserve_weight_std,
                parameterization=parameterization,
                softmax_mode=softmax_mode,
                n_mc_samples=n_mc_samples,
                dtype=dtype,
            ):
                k_final = kernel(raw_model, x1, x2, get=None, **kwargs)
                if not records:
                    return OrderedDict()

                anchors = [r['anchor'] for r in records]
                ntk_total = k_final.ntk
                red = reduction.lower()

                if red == 'full' and ntk_total.ndim > 2:
                    out_sp_shape = ntk_total.shape[2:]
                    total_sp = math.prod(out_sp_shape)
                    ntk_flat = ntk_total.reshape(ntk_total.shape[0], ntk_total.shape[1], total_sp)
                    per_layer_slices = [[] for _ in records]
                    dot_accum = [torch.zeros_like(r['theta_local']) for r in records]
                    for s_idx in range(total_sp):
                        retain = (s_idx < total_sp - 1)
                        grads = torch.autograd.grad(ntk_flat[:, :, s_idx].sum(), anchors, retain_graph=retain, allow_unused=True)
                        for idx_r, (r, g) in enumerate(zip(records, grads)):
                            g_eff = torch.zeros_like(r['theta_local']) if g is None else g.detach()
                            dot_accum[idx_r] = dot_accum[idx_r] + g_eff
                            contrib = g_eff * r['theta_local']
                            if contrib.ndim > 2:
                                contrib = contrib.sum(dim=tuple(range(2, contrib.ndim)))
                            per_layer_slices[idx_r].append(contrib)
                    full_ntks = [torch.stack(sl, dim=-1).reshape(ntk_total.shape) for sl in per_layer_slices]
                    dot_suf_list = dot_accum
                else:
                    if red == 'diag' and ntk_total.ndim >= 4 and ntk_total.shape[-1] == ntk_total.shape[-2]:
                        seed = torch.diagonal(ntk_total, dim1=-2, dim2=-1).sum()
                    else:
                        seed = ntk_total.sum()
                    grads = torch.autograd.grad(seed, anchors, allow_unused=True)
                    dot_suf_list = [torch.zeros_like(r['theta_local']) if g is None else g.detach() for r, g in zip(records, grads)]
                    full_ntks = None
    finally:
        _LAYER_KERNEL_HOOK_TLS.recorder = prev_rec
        for h in hook_handles:
            h.remove()

    # Aggregate records sharing the same module name (e.g. `MultiheadAttention` Q/K/V chunks on `in_proj`)
    out_dict: 'OrderedDict[str, LayerKernelInfo]' = OrderedDict()
    for idx_r, (r, dot_suf) in enumerate(zip(records, dot_suf_list)):
        unred = dot_suf * r['theta_local']
        if full_ntks is not None:
            ntk_val = full_ntks[idx_r]
        elif ntk_total.ndim == 2:
            ntk_val = unred.sum(dim=tuple(range(2, unred.ndim))) if unred.ndim > 2 else unred
        else:
            ntk_val = unred.sum(dim=tuple(range(2, unred.ndim))) if unred.ndim > 2 else unred

        nm = r['name']
        if nm in out_dict:
            # Same parameter tensor invoked inside same module (e.g. Q, K, V slices of `in_proj_weight`)
            prev_info = out_dict[nm]
            if prev_info.ntk_unreduced.shape == unred.shape and prev_info.kind == r['kind']:
                out_dict[nm] = LayerKernelInfo(
                    name=nm,
                    kind=prev_info.kind,
                    nngp_pre=prev_info.nngp_pre,
                    nngp_post=prev_info.nngp_post,
                    dot_sigma_suf=prev_info.dot_sigma_suf + dot_suf,
                    theta_local=prev_info.theta_local,
                    ntk=prev_info.ntk + ntk_val,
                    ntk_unreduced=prev_info.ntk_unreduced + unred,
                    fan_in=prev_info.fan_in,
                    W_std=prev_info.W_std,
                    b_std=prev_info.b_std,
                )
                continue
            count = name_counts.get(nm, 1)
            name_counts[nm] = count + 1
            nm = f"{nm}#{count}"

        out_dict[nm] = LayerKernelInfo(
            name=nm,
            kind=r['kind'],
            nngp_pre=r['nngp_pre'],
            nngp_post=r['nngp_post'],
            dot_sigma_suf=dot_suf,
            theta_local=r['theta_local'],
            ntk=ntk_val,
            ntk_unreduced=unred,
            fan_in=r['fan_in'],
            W_std=r['W_std'],
            b_std=r['b_std'],
        )

    return out_dict


def optimize_model(model: Any, backend: str = "inductor") -> Any:
    """Wraps kernel with torch.compile if supported."""
    import sys
    if sys.platform == "win32":
        return model
    if hasattr(model, 'kernel_fn'):
        model.kernel_fn = torch.compile(model.kernel_fn, backend=backend)
    return model


def map_module_to_graph(model: torch.nn.Module, example_inputs: Optional[Any] = None):
    import torch.fx
    import networkx as nx
    try:
        traced = torch.fx.symbolic_trace(model)
        dg = nx.DiGraph()
        for node in traced.graph.nodes:
            dg.add_node(node.name, op=node.op, target=str(node.target))
            for input_node in node.all_input_nodes:
                dg.add_edge(input_node.name, node.name)
        return dg, traced
    except Exception:
        if example_inputs is not None:
            ex = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
            exported = torch.export.export(model, ex, strict=False)
            gm = exported.module()
            dg = nx.DiGraph()
            for node in gm.graph.nodes:
                dg.add_node(node.name, op=node.op, target=str(node.target))
                for input_node in node.all_input_nodes:
                    dg.add_edge(input_node.name, node.name)
            return dg, gm
        raise


def visualize_graph(dg, title="Model Architecture Graph (Operational Flow)"):
    import networkx as nx
    import matplotlib.pyplot as plt
    import os, sys
    if sys.platform == "win32" or sys.platform == "win64":
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    try:
        from networkx.drawing.nx_agraph import graphviz_layout
        pos = graphviz_layout(dg, prog='dot', args='-Grankdir=LR')
    except Exception:
        for layer, nodes in enumerate(nx.topological_generations(dg)):
            for node in nodes:
                dg.nodes[node]["layer"] = layer
        pos = nx.multipartite_layout(dg, subset_key="layer", align="vertical")

    color_map = []
    labels = {}
    for node in dg.nodes():
        node_data = dg.nodes[node]
        op = node_data.get('op', '')
        if op == 'placeholder':
            color_map.append('lightgreen')
        elif op == 'output':
            color_map.append('lightcoral')
        elif op == 'call_module':
            color_map.append('skyblue')
        else:
            color_map.append('lightgrey')
        target = node_data.get('target', '')
        if op == 'call_module':
            labels[node] = f"{node}"
        elif op == 'placeholder':
            labels[node] = f"INPUT\n{node}"
        elif op == 'output':
            labels[node] = "OUTPUT"
        else:
            labels[node] = str(target) if target and str(target) != "None" else node

    plt.figure(figsize=(10, 8))
    nx.draw_networkx(dg, pos, labels=labels, node_size=3000, node_color=color_map,
                     font_size=9, font_weight="bold", arrows=True, arrowsize=10, edge_color="gray")
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.show()
