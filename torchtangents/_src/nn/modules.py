import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.nn.modules.conv import _ConvNd
from torch.utils import _pytree as tree
from typing import Callable, Any, Optional, Tuple, Sequence
from ..utils.kernel import Kernel


def compute_empirical_ntk(
    model: nn.Module,
    x1: torch.Tensor,
    x2: Optional[torch.Tensor] = None,
    *,
    diagonal_outputs: bool = False,
) -> torch.Tensor:
    """
    Computes the empirical (finite-width) NTK for any PyTorch nn.Module from its current parameters.

    Args:
        model: Any PyTorch nn.Module (supports both continuous float inputs and discrete LongTensor token IDs).
        x1: Training inputs `(B1, ...)`.
        x2: Testing inputs `(B2, ...)`. If None, computes self-NTK `(x1, x1)`.
        diagonal_outputs: If True, averages over the output channel diagonal `(O, O)` to return
            the scalar-per-channel empirical NTK of shape `(B1, B2)` (for 2D outputs) or
            `(B1, B2, T1, T2, ...)` (for 3D+ sequence/spatial outputs), directly matching `tt.kernel(...).ntk`.

    Returns:
        Empirical NTK tensor of shape `(B1, B2, *zipped_spatial, Out_dim, Out_dim)`
        (or `(B1, B2, *zipped_spatial)` when `diagonal_outputs=True`).
    """
    import torch.func as func
    from ..utils import utils as _utils

    same_inputs = (x2 is None) or (x1 is x2)
    if x2 is None:
        x2 = x1

    params = {k: v for k, v in model.named_parameters() if v.requires_grad}

    def fnet_single(p, x):
        out = func.functional_call(model, p, x.unsqueeze(0))
        if isinstance(out, tuple):
            out = out[0]
        return out.squeeze(0)

    jacobian_fn = func.jacrev(fnet_single, argnums=0)

    from contextlib import nullcontext
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        sdpa_ctx = lambda: sdpa_kernel(SDPBackend.MATH)
    except Exception:
        sdpa_ctx = nullcontext

    was_training = getattr(model, 'training', False)
    if hasattr(model, 'eval'):
        model.eval()
    try:
        with sdpa_ctx():
            with torch.no_grad():
                sample_out1 = fnet_single(params, x1[0])
                sample_out2 = sample_out1 if same_inputs else fnet_single(params, x2[0])
            out_shape1 = tuple(sample_out1.shape)
            out_shape2 = tuple(sample_out2.shape)
            out_ndim = len(out_shape1)
            total_params = sum(p.numel() for p in params.values())
            total_model_params = max(total_params, sum(p.numel() for p in model.parameters()))
            out_elems1 = math.prod(out_shape1)

            # Memory-safe chunked VJP path when full Jacobian `(B * out_elems * P)` exceeds ~25M floats
            if x1.shape[0] * out_elems1 * total_model_params > 25_000_000:
                b1 = x1.shape[0]
                b2 = x2.shape[0]
                out_c = out_shape1[-1]
                sp1 = out_shape1[:-1]
                sp2 = out_shape2[:-1]
                s1_flat = math.prod(sp1) if sp1 else 1
                s2_flat = math.prod(sp2) if sp2 else 1

                def _batched_fnet(p, xb):
                    y = func.functional_call(model, p, xb)
                    if isinstance(y, tuple):
                        y = y[0]
                    return y.reshape(xb.shape[0], -1, out_c)

                if diagonal_outputs:
                    # Exact trace `(1/O) sum_o J_{1,o} J_{2,o}^T` iterating one output channel `o` at a time:
                    # only `B * S` VJPs per channel instead of materializing `B * S * O * P`!
                    gram_accum = torch.zeros((b1, b2, s1_flat, s2_flat), device=x1.device, dtype=sample_out1.dtype)
                    y1, vjp1 = func.vjp(lambda p: _batched_fnet(p, x1), params)
                    if same_inputs:
                        y2, vjp2 = y1, vjp1
                    else:
                        y2, vjp2 = func.vjp(lambda p: _batched_fnet(p, x2), params)

                    eye_bs1 = torch.eye(b1 * s1_flat, device=x1.device, dtype=y1.dtype).reshape(b1 * s1_flat, b1, s1_flat)
                    eye_bs2 = eye_bs1 if same_inputs else torch.eye(b2 * s2_flat, device=x2.device, dtype=y2.dtype).reshape(b2 * s2_flat, b2, s2_flat)

                    # Chunk over `b * s` rows so GPU runs in vectorized batches without exceeding VRAM
                    budget = 256_000_000 if x1.is_cuda else 100_000_000
                    row_chunk = max(1, min(8, max(b1 * s1_flat, b2 * s2_flat), budget // max(total_model_params, 1)))
                    for o_idx in range(out_c):
                        g1_chunks = []
                        for r0 in range(0, b1 * s1_flat, row_chunk):
                            cot1 = torch.zeros((min(row_chunk, b1 * s1_flat - r0), b1, s1_flat, out_c), device=x1.device, dtype=y1.dtype)
                            cot1[..., o_idx] = eye_bs1[r0:r0 + cot1.shape[0]]
                            (g_dict,) = func.vmap(vjp1)(cot1)
                            g1_chunks.append({k: v.reshape(cot1.shape[0], -1) for k, v in g_dict.items()})

                        if same_inputs:
                            g2_chunks = g1_chunks
                        else:
                            g2_chunks = []
                            for r0 in range(0, b2 * s2_flat, row_chunk):
                                cot2 = torch.zeros((min(row_chunk, b2 * s2_flat - r0), b2, s2_flat, out_c), device=x2.device, dtype=y2.dtype)
                                cot2[..., o_idx] = eye_bs2[r0:r0 + cot2.shape[0]]
                                (g_dict,) = func.vmap(vjp2)(cot2)
                                g2_chunks.append({k: v.reshape(cot2.shape[0], -1) for k, v in g_dict.items()})

                        block_rows = []
                        for c1_dict in g1_chunks:
                            block_cols = []
                            for c2_dict in g2_chunks:
                                sub = sum(torch.matmul(c1_dict[k], c2_dict[k].T) for k in params.keys())
                                block_cols.append(sub)
                            block_rows.append(torch.cat(block_cols, dim=1))
                        gram_o = torch.cat(block_rows, dim=0).reshape(b1, s1_flat, b2, s2_flat).permute(0, 2, 1, 3)
                        gram_accum = gram_accum + gram_o / float(out_c)

                    if out_ndim == 1:
                        return gram_accum.squeeze(-1).squeeze(-1)
                    if len(sp1) > 1 or len(sp2) > 1:
                        return _utils.zip_axes(gram_accum.reshape((b1, b2) + sp1 + sp2), 2)
                    return gram_accum

            J1_dict = func.vmap(jacobian_fn, in_dims=(None, 0))(params, x1)
            J2_dict = J1_dict if same_inputs else func.vmap(jacobian_fn, in_dims=(None, 0))(params, x2)
    finally:
        if hasattr(model, 'train'):
            model.train(was_training)

    def flatten_jacs(j_dict, b_sz: int, out_sh: tuple[int, ...]):
        flat_jacs = []
        lead_ndim = 1 + len(out_sh)
        for v in j_dict.values():
            flat_jacs.append(v.reshape(*v.shape[:lead_ndim], -1))
        return torch.cat(flat_jacs, dim=-1)

    J1 = flatten_jacs(J1_dict, x1.shape[0], out_shape1)
    J2 = J1 if same_inputs else flatten_jacs(J2_dict, x2.shape[0], out_shape2)

    if out_ndim == 1:
        if diagonal_outputs:
            return torch.einsum('nop,mop->nm', J1, J2) / float(out_shape1[0])
        return torch.einsum('nop,mqp->nmoq', J1, J2)

    # Sequence / spatial outputs: e.g. (B, T, Out_dim) -> sample out_shape = (T, Out_dim)
    sp1 = out_shape1[:-1]
    sp2 = out_shape2[:-1]
    out_c1 = out_shape1[-1]
    out_c2 = out_shape2[-1]
    J1_s = J1.reshape(x1.shape[0], math.prod(sp1), out_c1, -1)
    J2_s = J1_s if same_inputs else J2.reshape(x2.shape[0], math.prod(sp2), out_c2, -1)

    if diagonal_outputs:
        raw = torch.einsum('nsop,mtop->nmst', J1_s, J2_s) / float(out_c1)
        if len(sp1) > 1 or len(sp2) > 1:
            raw = _utils.zip_axes(raw.reshape((x1.shape[0], x2.shape[0]) + sp1 + sp2), 2)
        return raw

    raw = torch.einsum('nsop,mtqp->nmstoq', J1_s, J2_s)
    if len(sp1) > 1 or len(sp2) > 1:
        unpacked = raw.reshape((x1.shape[0], x2.shape[0]) + sp1 + sp2 + (out_c1, out_c2))
        raw = _utils.zip_axes(unpacked, 2, 2 + len(sp1) + len(sp2))
    return raw


class StaxModuleMixin:
    """Mixin that adds StaxModule capabilities to any nn.Module."""
    kernel_fn: Any
    _init_fn_raw: Any
    _apply_fn_raw: Any
    input_shape: Optional[tuple]
    out_shape: Optional[tuple]
    params_spec: Any
    params_list: nn.ParameterList
    _flat_param_types: list
    
    def setup_stax_module(
        self, 
        stax_obj: Any,
        input_shape: Optional[tuple] = None,
        generator: Optional[torch.Generator] = None,
        register_params: bool = True
    ):
        """
        Manually initializes the StaxModule traits on an existing instance.
        """
        self._setup_stax(stax_obj)
        self.input_shape = input_shape
        
        if register_params and input_shape is not None:
            if generator is None:
                generator = torch.default_generator
                
            out_shape, params = self._init_fn_raw(generator, input_shape)
            self.out_shape = out_shape
            
            # Flatten the parameters tree
            flat_params, self.params_spec = tree.tree_flatten(params)
            
            # Register those that are tensors as parameters, keep track of None or empty
            if not hasattr(self, 'params_list'):
                self.params_list = nn.ParameterList()
            self._flat_param_types = []
            
            for p in flat_params:
                if isinstance(p, torch.Tensor):
                    self.params_list.append(nn.Parameter(p))
                    self._flat_param_types.append('tensor')
                else:
                    self._flat_param_types.append(p)

    def _setup_stax(self, stax_obj: Any):
        """Internal helper to extract stax functions from various formats."""
        if hasattr(stax_obj, 'kernel_fn'):
            self.kernel_fn = stax_obj.kernel_fn
            self._init_fn_raw = getattr(stax_obj.kernel_fn, '_init_fn', None)
            self._apply_fn_raw = getattr(stax_obj.kernel_fn, '_apply_fn', None)
        elif isinstance(stax_obj, (tuple, list)):
            self._init_fn_raw, self._apply_fn_raw, self.kernel_fn = stax_obj[:3]
            self.kernel_fn._init_fn = self._init_fn_raw
            self.kernel_fn._apply_fn = self._apply_fn_raw
        else:
            self.kernel_fn = stax_obj
            self._init_fn_raw = getattr(stax_obj, '_init_fn', None)
            self._apply_fn_raw = getattr(stax_obj, '_apply_fn', None)

        if self._init_fn_raw is None or self._apply_fn_raw is None:
            raise ValueError("Provided stax object is missing init_fn or apply_fn.")

    @property
    def init_fn(self): return self._init_fn_raw
    @property
    def apply_fn(self): return self._apply_fn_raw

    def _reconstruct_params(self):
        if not hasattr(self, 'params_list'):
             raise AttributeError("This module does not have registered functional parameters.")
        flat_params = []
        param_idx = 0
        for p_type in self._flat_param_types:
            if p_type == 'tensor':
                flat_params.append(self.params_list[param_idx])
                param_idx += 1
            else:
                flat_params.append(p_type)
        return tree.tree_unflatten(flat_params, self.params_spec)

    def kernel(self, x1, x2=None, get=('nngp', 'ntk'), **kwargs):
        return self.inf_kernel(x1, x2, get=get, **kwargs)

    def kernels(self, x1, x2=None, get=('nngp', 'ntk'), **kwargs):
        return self.inf_kernel(x1, x2, get=get, **kwargs)

    def inf_kernel(self, x1, x2=None, get=None, **kwargs):
        return self.kernel_fn(x1, x2, get=get, **kwargs)

    def empirical_ntk(self, x1: torch.Tensor, x2: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Computes the empirical (finite-width) NTK from the current network parameters.
        """
        return compute_empirical_ntk(self, x1, x2)

    def ntk_gradient(self, x1: torch.Tensor, x2: Optional[torch.Tensor] = None, mode: str = 'all_pairs', **kwargs) -> torch.Tensor:
        """
        Computes the gradient of the NTK matrix with respect to the input x1.
        """
        import torch.func as func
        
        if mode == 'gram':
            def gram_sum(x_input):
                k_out = self.inf_kernel(x_input, x2, get=('ntk',), **kwargs)
                return k_out.ntk.sum()
                
            return func.grad(gram_sum)(x1)
            
        elif mode == 'all_pairs':
            def ntk_single_row(x1_row):
                out = self.inf_kernel(x1_row.unsqueeze(0), x2, get=('ntk',), **kwargs)
                return out.ntk.squeeze(0)
                
            return func.vmap(func.jacrev(ntk_single_row), randomness='same')(x1)
            
        else:
            raise ValueError(f"Unknown mode '{mode}'. Choose 'all_pairs' or 'gram'.")

    def ntk_hessian(self, x1: torch.Tensor, x2: Optional[torch.Tensor] = None, mode: str = 'all_pairs', **kwargs) -> torch.Tensor:
        """
        Computes the Hessian of the NTK matrix with respect to the input x1.
        """
        import torch.func as func
        
        if mode == 'gram':
            def gram_sum(x_input):
                k_out = self.inf_kernel(x_input, x2, get=('ntk',), **kwargs)
                return k_out.ntk.sum()
                
            return torch.autograd.functional.hessian(gram_sum, x1)
            
        elif mode == 'all_pairs':
            def ntk_single_row(x1_row):
                out = self.inf_kernel(x1_row.unsqueeze(0), x2, get=('ntk',), **kwargs)
                return out.ntk.squeeze(0)
                
            hess_fn = func.jacrev(func.jacrev(ntk_single_row))
            return func.vmap(hess_fn, randomness='same')(x1)
            
        else:
            raise ValueError(f"Unknown mode '{mode}'. Choose 'all_pairs' or 'gram'.")


class StaxModule(nn.Module, StaxModuleMixin):
    """
    A PyTorch nn.Module wrapper for torchtangents.stax layers.
    """
    def __init__(
        self, 
        stax_obj: Any,
        input_shape: tuple,
        generator: Optional[torch.Generator] = None
    ):
        super().__init__()
        self.setup_stax_module(stax_obj, input_shape, generator, register_params=True)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel):
            return self.inf_kernel(x, **kwargs)
        params = self._reconstruct_params()
        return self.apply_fn(params, x, **kwargs)
                

class Sequential(nn.Sequential, StaxModuleMixin):
    def __init__(self, *modules: Any, input_shape: Optional[tuple] = None):
        nn.Sequential.__init__(self, *modules)
        if input_shape is None and len(modules) > 0 and hasattr(modules[0], 'input_shape'):
            input_shape = modules[0].input_shape
            
        from torchtangents import stax
        from ..stax.requirements import StaxKernelModule
        stax_layers = []
        for m in self:
            if hasattr(m, 'kernel_fn'):
                stax_layers.append(StaxKernelModule(m.kernel_fn))
            else:
                stax_layers.append(m)
        
        self.setup_stax_module(stax.Sequential(*stax_layers), input_shape=input_shape, register_params=False)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return super().forward(x)

class Parallel(nn.ModuleList, StaxModuleMixin):
    def __init__(self, *modules: Any, input_shape: Optional[tuple] = None):
        nn.ModuleList.__init__(self, modules)
        if input_shape is None:
            shapes = []
            for m in self:
                if hasattr(m, 'input_shape'): shapes.append(m.input_shape)
            if len(shapes) == len(modules): input_shape = tuple(shapes)

        from torchtangents import stax
        from ..stax.requirements import StaxKernelModule
        stax_layers = []
        for m in self:
            if hasattr(m, 'kernel_fn'): stax_layers.append(StaxKernelModule(m.kernel_fn))
            else: stax_layers.append(m)
                
        self.setup_stax_module(stax.parallel(*stax_layers), input_shape=input_shape, register_params=False)

    def forward(self, inputs, **kwargs):
        if isinstance(inputs, (Kernel, list, tuple)) and any(isinstance(i, Kernel) for i in (inputs if isinstance(inputs, (list, tuple)) else [inputs])):
             return self.inf_kernel(inputs, **kwargs)
        return tuple(m(x, **kwargs) for m, x in zip(self, inputs))

class Repeat(nn.ModuleList, StaxModuleMixin):
    def __init__(self, module: Any, num_repeats: int, input_shape: Optional[tuple] = None):
        import copy
        super().__init__([copy.deepcopy(module) for _ in range(num_repeats)])
        if input_shape is None and hasattr(module, 'input_shape'):
            input_shape = module.input_shape
            
        from torchtangents import stax
        from ..stax.requirements import StaxKernelModule
        l = StaxKernelModule(module.kernel_fn) if hasattr(module, 'kernel_fn') else module
        self.setup_stax_module(stax.repeat(l, num_repeats), input_shape=input_shape, register_params=False)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        for m in self: x = m(x, **kwargs)
        return x

class Linear(nn.Linear, StaxModuleMixin):
    def __init__(self, in_features, out_features, W_std=1.0, b_std=0.0, parameterization='ntk', bias: Optional[bool] = None, channel_axis: int = -1):
        if bias is False:
            b_std = None
        elif bias is True and b_std is None:
            b_std = 1.0
        nn.Linear.__init__(self, in_features, out_features, bias=(b_std is not None))
        self.W_std, self.b_std, self.parameterization = W_std, b_std, parameterization
        self.channel_axis = channel_axis
        from torchtangents import stax
        self.setup_stax_module(
            stax.Linear(out_features, W_std=W_std, b_std=b_std, parameterization=parameterization, channel_axis=channel_axis),
            input_shape=(in_features,),
            register_params=False,
        )
        with torch.no_grad():
            self.weight.normal_(0, 1)
            if self.bias is not None:
                self.bias.normal_(0, 1)

    def inf_kernel(self, x1, x2=None, get=None, **kwargs):
        from torchtangents import stax
        from ..utils.kernel import _get_layer_kernel_recorder, conversion_config
        has_w = bool(self.weight.requires_grad)
        has_b = bool(self.bias is not None and self.bias.requires_grad)
        stax_lin = stax.Linear(
            self.out_features,
            W_std=self.W_std,
            b_std=self.b_std,
            channel_axis=self.channel_axis,
            parameterization=self.parameterization,
            has_trainable_weight=has_w,
            has_trainable_bias=has_b,
        )
        is_k_in = isinstance(x1, Kernel) and x2 is None
        if not isinstance(x1, Kernel) and hasattr(x1, 'ndim') and x1.ndim >= 3 and 'channel_axis' not in kwargs:
            kwargs['channel_axis'] = self.channel_axis
        k_out = stax_lin.kernel_fn(x1, x2, get=get, **kwargs)
        if is_k_in and get is None and isinstance(k_out, Kernel):
            if x1._extra_channel_axes:
                k_out = k_out.replace(_extra_channel_axes=x1._extra_channel_axes)
            rec = _get_layer_kernel_recorder()
            if rec is not None and (has_w or has_b):
                with conversion_config(parameterization=self.parameterization):
                    k_out = rec(
                        'linear',
                        x1,
                        k_out,
                        weight=self.weight,
                        bias=self.bias,
                        fan_in=self.in_features,
                        W_std=self.W_std,
                        b_std=self.b_std,
                    )
        return k_out

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel):
            return self.inf_kernel(x, **kwargs)
        if self.parameterization == 'ntk':
            res = F.linear(x, self.weight, None) * (self.W_std / (self.in_features ** 0.5))
            if self.bias is not None and self.b_std is not None:
                res = res + self.bias * self.b_std
            return res
        return super().forward(x)

class _ConvBase(_ConvNd, StaxModuleMixin):
    def __init__(self, spatial_ndim, in_channels, out_channels, kernel_size, strides=None, padding='SAME', 
                 W_std=1.0, b_std=0.0, parameterization='ntk', is_transpose=False, stride=None, bias: Optional[bool] = None):
        if bias is False:
            b_std = None
        elif bias is True and b_std is None:
            b_std = 1.0
        if strides is None and stride is not None:
            strides = stride
        _k = kernel_size if isinstance(kernel_size, (tuple, list)) else (kernel_size,) * spatial_ndim
        _s = (strides if isinstance(strides, (tuple, list)) else (strides,) * spatial_ndim) if strides is not None else (1,) * spatial_ndim
        if isinstance(padding, str):
            stax_padding = padding.upper()
            py_padding = (0,) * spatial_ndim if stax_padding == 'VALID' else (tuple(k // 2 for k in _k) if stax_padding == 'SAME' else (0,) * spatial_ndim)
        elif isinstance(padding, (int, tuple, list)):
            pad_tuple = padding if isinstance(padding, (tuple, list)) else (padding,) * spatial_ndim
            py_padding = tuple(pad_tuple)
            stax_padding = 'SAME' if any(p > 0 for p in pad_tuple) else 'VALID'
        else:
            py_padding = (0,) * spatial_ndim
            stax_padding = 'VALID'
        
        _ConvNd.__init__(self, in_channels, out_channels, _k, _s, py_padding, (1,)*spatial_ndim, is_transpose, (0,)*spatial_ndim, 1, b_std is not None, 'zeros')
        self.W_std, self.b_std, self.parameterization = W_std, b_std, parameterization
        
        from torchtangents import stax
        stax_fn = stax.ConvTranspose if is_transpose else stax.Conv
        self.setup_stax_module(stax_fn(out_channels, _k, _s, stax_padding, W_std, b_std, parameterization=parameterization), 
                               input_shape=(1, in_channels) + (1,)*spatial_ndim, register_params=False)
        with torch.no_grad():
            self.weight.normal_(0, 1)
            if self.bias is not None: self.bias.normal_(0, 1)

    def _conv_forward(self, input, weight, bias):
        spatial_ndim = len(self.kernel_size)
        if self.transposed:
            fn = {1: F.conv_transpose1d, 2: F.conv_transpose2d, 3: F.conv_transpose3d}[spatial_ndim]
            return fn(input, weight, bias, self.stride, self.padding, self.output_padding, self.groups, self.dilation)
        fn = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}[spatial_ndim]
        return fn(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        if self.parameterization == 'ntk':
            fan_in = self.in_channels * torch.tensor(self.kernel_size).prod().item()
            out = self._conv_forward(x, self.weight, None) * (self.W_std / (fan_in ** 0.5))
            if self.bias is not None and self.b_std is not None:
                b_shape = [1] * out.ndim
                b_shape[1] = out.shape[1]
                out = out + self.bias.view(b_shape) * self.b_std
            return out
        return self._conv_forward(x, self.weight, self.bias)

class Conv1d(_ConvBase): 
    def __init__(self, in_channels, out_channels, kernel_size, strides=None, padding='SAME', W_std=1.0, b_std=0.0, parameterization='ntk', stride=None, bias=None):
        super().__init__(1, in_channels, out_channels, kernel_size, strides, padding, W_std, b_std, parameterization=parameterization, stride=stride, bias=bias)
class Conv2d(_ConvBase): 
    def __init__(self, in_channels, out_channels, kernel_size, strides=None, padding='SAME', W_std=1.0, b_std=0.0, parameterization='ntk', stride=None, bias=None):
        super().__init__(2, in_channels, out_channels, kernel_size, strides, padding, W_std, b_std, parameterization=parameterization, stride=stride, bias=bias)
class Conv3d(_ConvBase): 
    def __init__(self, in_channels, out_channels, kernel_size, strides=None, padding='SAME', W_std=1.0, b_std=0.0, parameterization='ntk', stride=None, bias=None):
        super().__init__(3, in_channels, out_channels, kernel_size, strides, padding, W_std, b_std, parameterization=parameterization, stride=stride, bias=bias)
class ConvTranspose1d(_ConvBase): 
    def __init__(self, in_channels, out_channels, kernel_size, strides=None, padding='SAME', W_std=1.0, b_std=0.0, parameterization='ntk', stride=None, bias=None):
        super().__init__(1, in_channels, out_channels, kernel_size, strides, padding, W_std, b_std, parameterization=parameterization, is_transpose=True, stride=stride, bias=bias)
class ConvTranspose2d(_ConvBase): 
    def __init__(self, in_channels, out_channels, kernel_size, strides=None, padding='SAME', W_std=1.0, b_std=0.0, parameterization='ntk', stride=None, bias=None):
        super().__init__(2, in_channels, out_channels, kernel_size, strides, padding, W_std, b_std, parameterization=parameterization, is_transpose=True, stride=stride, bias=bias)
class ConvTranspose3d(_ConvBase): 
    def __init__(self, in_channels, out_channels, kernel_size, strides=None, padding='SAME', W_std=1.0, b_std=0.0, parameterization='ntk', stride=None, bias=None):
        super().__init__(3, in_channels, out_channels, kernel_size, strides, padding, W_std, b_std, parameterization=parameterization, is_transpose=True, stride=stride, bias=bias)

class ReLU(nn.ReLU, StaxModuleMixin):
    def __init__(self):
        super().__init__()
        from torchtangents import stax
        self.setup_stax_module(stax.ReLU(), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return super().forward(x)

class Identity(nn.Identity, StaxModuleMixin):
    def __init__(self):
        super().__init__()
        from torchtangents import stax
        self.setup_stax_module(stax.Identity(), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return super().forward(x)

class Dropout(nn.Dropout, StaxModuleMixin):
    def __init__(self, p=0.5):
        super().__init__(p)
        from torchtangents import stax
        self.setup_stax_module(stax.Dropout(p), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return super().forward(x)

class Flatten(nn.Flatten, StaxModuleMixin):
    def __init__(self, start_dim=1, end_dim=-1):
        super().__init__(start_dim, end_dim)
        from torchtangents import stax
        self.setup_stax_module(stax.Flatten(), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return super().forward(x)

class _GlobalPoolBase(nn.Module, StaxModuleMixin):
    def __init__(self, spatial_ndim: int, is_avg: bool = True):
        super().__init__()
        self.is_avg = is_avg
        from torchtangents import stax
        layer = stax.GlobalAvgPool() if is_avg else stax.GlobalSumPool()
        self.setup_stax_module(layer, input_shape=(1, 1) + (1,) * spatial_ndim, register_params=False)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        if hasattr(self, 'is_avg') and not self.is_avg:
             return torch.sum(x, dim=tuple(range(2, x.ndim)))
        return torch.mean(x, dim=tuple(range(2, x.ndim)))

class AdaptiveAvgPool1d(_GlobalPoolBase):
    def __init__(self): super().__init__(1, is_avg=True)
class AdaptiveAvgPool2d(_GlobalPoolBase):
    def __init__(self): super().__init__(2, is_avg=True)
class AdaptiveAvgPool3d(_GlobalPoolBase):
    def __init__(self): super().__init__(3, is_avg=True)
class GlobalSumPool1d(_GlobalPoolBase):
    def __init__(self): super().__init__(1, is_avg=False)
class GlobalSumPool2d(_GlobalPoolBase):
    def __init__(self): super().__init__(2, is_avg=False)
class GlobalSumPool3d(_GlobalPoolBase):
    def __init__(self): super().__init__(3, is_avg=False)

class _PoolBase(nn.Module, StaxModuleMixin):
    def __init__(self, spatial_ndim, kernel_size, stride=None, padding="VALID", is_avg=True, normalize_edges=False):
        super().__init__()
        self.kernel_size = kernel_size if isinstance(kernel_size, (tuple, list)) else (kernel_size,) * spatial_ndim
        self.stride = (stride if isinstance(stride, (tuple, list)) else (stride,) * spatial_ndim) if stride is not None else self.kernel_size
        self.padding = padding
        self.is_avg = is_avg
        
        from torchtangents import stax
        if is_avg:
            layer = stax.AvgPool(window_shape=self.kernel_size, strides=self.stride, padding=padding, normalize_edges=normalize_edges)
        else:
            layer = stax.SumPool(window_shape=self.kernel_size, strides=self.stride, padding=padding)
        self.setup_stax_module(layer, input_shape=(1, 1) + (1,) * spatial_ndim, register_params=False)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        p = 0 if self.padding == 'VALID' else tuple(k // 2 for k in self.kernel_size)
        if self.is_avg:
            return F.avg_pool2d(x, self.kernel_size, self.stride, p)
        return F.avg_pool2d(x, self.kernel_size, self.stride, p) * math.prod(self.kernel_size)

class AvgPool1d(_PoolBase):
    def __init__(self, kernel_size, stride=None, padding="VALID", normalize_edges=False):
        super().__init__(1, kernel_size, stride, padding, is_avg=True, normalize_edges=normalize_edges)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        p = 0 if self.padding == 'VALID' else (self.kernel_size[0] // 2,)
        return F.avg_pool1d(x, self.kernel_size, self.stride, p)

class AvgPool2d(_PoolBase):
    def __init__(self, kernel_size, stride=None, padding="VALID", normalize_edges=False):
        super().__init__(2, kernel_size, stride, padding, is_avg=True, normalize_edges=normalize_edges)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        p = 0 if self.padding == 'VALID' else tuple(k // 2 for k in self.kernel_size)
        return F.avg_pool2d(x, self.kernel_size, self.stride, p)

class SumPool1d(_PoolBase):
    def __init__(self, kernel_size, stride=None, padding="VALID"):
        super().__init__(1, kernel_size, stride, padding, is_avg=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        p = 0 if self.padding == 'VALID' else (self.kernel_size[0] // 2,)
        return F.avg_pool1d(x, self.kernel_size, self.stride, p) * self.kernel_size[0]

class SumPool2d(_PoolBase):
    def __init__(self, kernel_size, stride=None, padding="VALID"):
        super().__init__(2, kernel_size, stride, padding, is_avg=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        p = 0 if self.padding == 'VALID' else tuple(k // 2 for k in self.kernel_size)
        return F.avg_pool2d(x, self.kernel_size, self.stride, p) * math.prod(self.kernel_size)

class AvgPool3d(_PoolBase):
    def __init__(self, kernel_size, stride=None, padding="VALID", normalize_edges=False):
        super().__init__(3, kernel_size, stride, padding, is_avg=True, normalize_edges=normalize_edges)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        p = 0 if self.padding == 'VALID' else tuple(k // 2 for k in self.kernel_size)
        return F.avg_pool3d(x, self.kernel_size, self.stride, p)

class SumPool3d(_PoolBase):
    def __init__(self, kernel_size, stride=None, padding="VALID"):
        super().__init__(3, kernel_size, stride, padding, is_avg=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        p = 0 if self.padding == 'VALID' else tuple(k // 2 for k in self.kernel_size)
        return F.avg_pool3d(x, self.kernel_size, self.stride, p) * math.prod(self.kernel_size)

class LayerNorm(nn.LayerNorm, StaxModuleMixin):
    def __init__(self, normalized_shape, eps=1e-12, elementwise_affine=True, bias=True, W_std=1.0, b_std=None, parameterization='ntk'):
        super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine, bias=bias)
        self.W_std = W_std
        self.b_std = b_std
        self.parameterization = parameterization
        norm_ndim = len(self.normalized_shape)
        axes = tuple(range(-norm_ndim, 0))
        from torchtangents import stax
        self.setup_stax_module(
            stax.LayerNorm(axis=axes, eps=eps, channel_axis=-1, W_std=W_std, b_std=b_std, parameterization=parameterization),
            register_params=False,
        )

    def inf_kernel(self, x1, x2=None, get=None, **kwargs):
        from torchtangents import stax
        norm_ndim = len(self.normalized_shape)
        has_w = bool(self.elementwise_affine and self.weight is not None and self.weight.requires_grad)
        has_b = bool(self.elementwise_affine and self.bias is not None and self.bias.requires_grad)
        if isinstance(x1, Kernel):
            ndim = len(x1.shape1)
            axes = tuple(range(ndim - norm_ndim, ndim))
            if (x1.channel_axis % ndim) not in axes:
                axes = (x1.channel_axis % ndim,) + axes
            k_in = x1 if bool(x1.is_gaussian) else x1.replace(is_gaussian=True)
            ln = stax.LayerNorm(
                axis=axes,
                eps=self.eps,
                batch_axis=x1.batch_axis,
                channel_axis=x1.channel_axis,
                W_std=self.W_std,
                b_std=self.b_std,
                parameterization=self.parameterization,
                has_trainable_weight=has_w,
                has_trainable_bias=has_b,
            )
            return ln.kernel_fn(k_in, get=get, **kwargs)
        if hasattr(x1, 'ndim') and x1.ndim >= 3 and 'channel_axis' not in kwargs:
            kwargs['channel_axis'] = -1
        k_in = Kernel.from_inputs(
            x1,
            x2,
            compute_ntk=(get is None) or ('ntk' in get),
            channel_axis=kwargs.pop('channel_axis', -1),
            **kwargs,
        ).replace(is_gaussian=True)
        return self.inf_kernel(k_in, get=get)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel):
            return self.inf_kernel(x, **kwargs)
        return super().forward(x)


_RMSNormBase = getattr(nn, 'RMSNorm', nn.Module)


class RMSNorm(_RMSNormBase, StaxModuleMixin):
    def __init__(self, normalized_shape, eps: Optional[float] = 1e-6, elementwise_affine: bool = True, W_std: float = 1.0, parameterization: str = 'ntk'):
        eff_eps = 1e-6 if eps is None else float(eps)
        if _RMSNormBase is not nn.Module:
            super().__init__(normalized_shape, eps=eff_eps, elementwise_affine=elementwise_affine)
        else:
            nn.Module.__init__(self)
            if isinstance(normalized_shape, int):
                normalized_shape = (normalized_shape,)
            self.normalized_shape = tuple(normalized_shape)
            self.eps = eff_eps
            self.elementwise_affine = elementwise_affine
            if elementwise_affine:
                self.weight = nn.Parameter(torch.ones(self.normalized_shape))
            else:
                self.register_parameter('weight', None)
        self.W_std = W_std
        self.parameterization = parameterization
        norm_ndim = len(self.normalized_shape)
        axes = tuple(range(-norm_ndim, 0))
        from torchtangents import stax
        self.setup_stax_module(
            stax.RMSNorm(axis=axes, eps=eff_eps, channel_axis=-1, W_std=W_std, parameterization=parameterization),
            register_params=False,
        )

    def inf_kernel(self, x1, x2=None, get=None, **kwargs):
        from torchtangents import stax
        eff_eps = 1e-6 if self.eps is None else float(self.eps)
        norm_ndim = len(self.normalized_shape)
        has_w = bool(self.elementwise_affine and self.weight is not None and self.weight.requires_grad)
        if isinstance(x1, Kernel):
            ndim = len(x1.shape1)
            axes = tuple(range(ndim - norm_ndim, ndim))
            if (x1.channel_axis % ndim) not in axes:
                axes = (x1.channel_axis % ndim,) + axes
            k_in = x1 if bool(x1.is_gaussian) else x1.replace(is_gaussian=True)
            rn = stax.RMSNorm(
                axis=axes,
                eps=eff_eps,
                batch_axis=x1.batch_axis,
                channel_axis=x1.channel_axis,
                W_std=self.W_std,
                parameterization=self.parameterization,
                has_trainable_weight=has_w,
            )
            k_out = rn.kernel_fn(k_in, get=get, **kwargs)
            if get is None and isinstance(k_out, Kernel):
                if x1._extra_channel_axes:
                    k_out = k_out.replace(_extra_channel_axes=x1._extra_channel_axes)
                from ..utils.kernel import _get_layer_kernel_recorder, conversion_config
                rec = _get_layer_kernel_recorder()
                if rec is not None and has_w:
                    with conversion_config(parameterization=self.parameterization):
                        k_out = rec('rms_norm', k_in, k_out, weight=self.weight, bias=None, fan_in=1.0, W_std=self.W_std, b_std=None)
            return k_out
        k_in = Kernel.from_inputs(
            x1,
            x2,
            compute_ntk=(get is None) or ('ntk' in get),
            channel_axis=kwargs.pop('channel_axis', -1),
            **kwargs,
        ).replace(is_gaussian=True)
        return self.inf_kernel(k_in, get=get)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel):
            return self.inf_kernel(x, **kwargs)
        if _RMSNormBase is not nn.Module:
            return super().forward(x)
        axes = tuple(range(-len(self.normalized_shape), 0))
        out = x * torch.rsqrt(torch.mean(x ** 2, dim=axes, keepdim=True) + self.eps)
        return (out * self.weight) if self.weight is not None else out


class Embedding(nn.Embedding, StaxModuleMixin):
    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: Optional[int] = None, W_std: float = 1.0, parameterization: str = 'ntk', **kwargs):
        nn.Embedding.__init__(self, num_embeddings, embedding_dim, padding_idx=padding_idx, **kwargs)
        self.W_std = W_std
        self.parameterization = parameterization
        from torchtangents import stax
        self.setup_stax_module(
            stax.Embedding(
                vocab_size=num_embeddings,
                out_dim=embedding_dim,
                W_std=W_std,
                parameterization=parameterization,
                padding_idx=padding_idx,
                channel_axis=-1,
            ),
            input_shape=(1,),
            register_params=False,
        )

    def inf_kernel(self, x1, x2=None, get=None, **kwargs):
        from ..utils.kernel import TokenInput
        from torchtangents import stax
        stax_emb = stax.Embedding(
            vocab_size=self.num_embeddings,
            out_dim=self.embedding_dim,
            W_std=self.W_std,
            parameterization=self.parameterization,
            padding_idx=self.padding_idx,
            channel_axis=-1,
            has_trainable_weight=bool(self.weight.requires_grad),
        )
        if isinstance(x1, TokenInput):
            return stax_emb.kernel_fn(
                x1.x1,
                x1.x2,
                get=get,
                diagonal_batch=x1.diagonal_batch,
                diagonal_spatial=x1.diagonal_spatial,
                dtype=x1.dtype,
            )
        return stax_emb.kernel_fn(x1, x2, get=get, **kwargs)

    def forward(self, x, **kwargs):
        from ..utils.kernel import TokenInput
        if isinstance(x, TokenInput):
            return self.inf_kernel(x, **kwargs)
        out = super().forward(x)
        if self.parameterization == 'ntk' and self.W_std != 1.0:
            out = out * self.W_std
        return out


class MultiheadAttention(nn.MultiheadAttention, StaxModuleMixin):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        add_bias_kv: bool = False,
        add_zero_attn: bool = False,
        kdim: Optional[int] = None,
        vdim: Optional[int] = None,
        batch_first: bool = False,
        device=None,
        dtype=None,
    ):
        nn.MultiheadAttention.__init__(
            self,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias,
            add_bias_kv=add_bias_kv,
            add_zero_attn=add_zero_attn,
            kdim=kdim,
            vdim=vdim,
            batch_first=batch_first,
            device=device,
            dtype=dtype,
        )
        from torchtangents import stax
        b_ax = 0 if batch_first else 1
        self.setup_stax_module(
            stax.GlobalSelfAttention(
                n_chan_out=embed_dim,
                n_chan_key=embed_dim // num_heads,
                n_chan_val=embed_dim // num_heads,
                n_heads=num_heads,
                linear_scaling=False,
                batch_axis=b_ax,
                channel_axis=-1,
            ),
            register_params=False,
        )

    def _mha_kernel(
        self,
        q: Kernel,
        k: Optional[Kernel] = None,
        v: Optional[Kernel] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> Kernel:
        if k is None:
            k = q
        if v is None:
            v = q
        expected_b = 0 if self.batch_first else 1
        if q.batch_axis != expected_b and len(q.shape1) == 3:
            q = q.transpose(0, 1)
            k = k.transpose(0, 1)
            v = v.transpose(0, 1)

        k_out, _ = F.multi_head_attention_forward(
            q, k, v,
            self.embed_dim,
            self.num_heads,
            self.in_proj_weight,
            self.in_proj_bias,
            self.bias_k,
            self.bias_v,
            self.add_zero_attn,
            self.dropout,
            self.out_proj.weight,
            self.out_proj.bias,
            training=self.training,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            attn_mask=attn_mask,
            use_separate_proj_weight=not self._qkv_same_embed_dim,
            q_proj_weight=self.q_proj_weight,
            k_proj_weight=self.k_proj_weight,
            v_proj_weight=self.v_proj_weight,
            is_causal=is_causal,
        )
        return k_out

    def inf_kernel(self, x1, x2=None, get=None, **kwargs):
        from torchtangents import stax
        key = kwargs.pop('key', None)
        value = kwargs.pop('value', None)
        key_padding_mask = kwargs.pop('key_padding_mask', None)
        attn_mask = kwargs.pop('attn_mask', None)
        is_causal = kwargs.pop('is_causal', False)
        kwargs.pop('need_weights', None)
        kwargs.pop('average_attn_weights', None)

        if isinstance(x1, Kernel) and x2 is None:
            k_out = self._mha_kernel(
                x1,
                k=key if isinstance(key, Kernel) else x1,
                v=value if isinstance(value, Kernel) else x1,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                is_causal=is_causal,
            )
            return stax.Identity().kernel_fn(k_out, get=get) if get is not None else k_out

        b_ax = 0 if self.batch_first else 1
        compute_ntk = (get is None) or ('ntk' in get)
        k_in = Kernel.from_inputs(
            x1,
            x2,
            compute_ntk=compute_ntk,
            batch_axis=kwargs.pop('batch_axis', b_ax),
            channel_axis=kwargs.pop('channel_axis', -1),
            **kwargs,
        )
        k_out = self._mha_kernel(
            k_in,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            is_causal=is_causal,
        )
        return stax.Identity().kernel_fn(k_out, get=get) if get is not None else k_out

    def forward(
        self,
        query,
        key=None,
        value=None,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = True,
        attn_mask: Optional[torch.Tensor] = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ):
        if isinstance(query, Kernel):
            k_out = self._mha_kernel(
                query,
                k=key if isinstance(key, Kernel) else query,
                v=value if isinstance(value, Kernel) else query,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                is_causal=is_causal,
            )
            return k_out, None
        if key is None:
            key = query
        if value is None:
            value = query
        return super().forward(
            query,
            key,
            value,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )

class ABReLU(nn.Module, StaxModuleMixin):
    def __init__(self, a, b, do_stabilize=False):
        super().__init__()
        self.a, self.b = a, b
        from torchtangents import stax
        self.setup_stax_module(stax.ABRelu(a, b, do_stabilize), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return self.a * torch.minimum(x, torch.zeros_like(x)) + self.b * torch.maximum(x, torch.zeros_like(x))

class LeakyReLU(nn.LeakyReLU, StaxModuleMixin):
    def __init__(self, negative_slope=0.01, do_stabilize=False):
        super().__init__(negative_slope)
        from torchtangents import stax
        self.setup_stax_module(stax.LeakyReLU(alpha=negative_slope, do_stabilize=do_stabilize), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return super().forward(x)

class Gabor(nn.Module, StaxModuleMixin):
    def __init__(self):
        super().__init__()
        from torchtangents import stax
        self.setup_stax_module(stax.Gabor(), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return torch.exp(-x ** 2) * torch.sin(x)

class GELU(nn.GELU, StaxModuleMixin):
    def __init__(self, approximate='none'):
        super().__init__(approximate=approximate)
        from torchtangents import stax
        self.setup_stax_module(stax.GeLU(approximate=(approximate == 'tanh')), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return super().forward(x)

class Erf(nn.Module, StaxModuleMixin):
    def __init__(self, a=1., b=1., c=0.):
        super().__init__()
        self.a, self.b, self.c = a, b, c
        from torchtangents import stax
        self.setup_stax_module(stax.Erf(a, b, c), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return self.a * torch.erf(self.b * x) + self.c

class Sin(nn.Module, StaxModuleMixin):
    def __init__(self, a=1., b=1., c=0.):
        super().__init__()
        self.a, self.b, self.c = a, b, c
        from torchtangents import stax
        self.setup_stax_module(stax.Sin(a, b, c), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return self.a * torch.sin(self.b * x + self.c)

class Cos(Sin):
    def __init__(self, a=1., b=1., c=0.):
        super().__init__(a, b, c + math.pi / 2)

class Exp(nn.Module, StaxModuleMixin):
    def __init__(self, a=1., b=1.):
        super().__init__()
        self.a, self.b = a, b
        from torchtangents import stax
        self.setup_stax_module(stax.Exp(a, b), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return self.a * torch.exp(self.b * x)

class RBF(nn.Module, StaxModuleMixin):
    def __init__(self, gamma: float = 1.0):
        super().__init__()
        self.gamma = gamma
        from torchtangents import stax
        self.setup_stax_module(stax.Rbf(gamma=gamma), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return math.sqrt(2) * torch.sin(math.sqrt(2 * self.gamma) * x + math.pi / 4)

class Abs(nn.Module, StaxModuleMixin):
    def __init__(self):
        super().__init__()
        from torchtangents import stax
        self.setup_stax_module(stax.Abs(), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return torch.abs(x)

class SigmoidLike(nn.Module, StaxModuleMixin):
    def __init__(self):
        super().__init__()
        from torchtangents import stax
        self.setup_stax_module(stax.Sigmoid_like(), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return torch.sigmoid(x)


class SiLU(nn.SiLU, StaxModuleMixin):
    def __init__(self, inplace: bool = False):
        super().__init__(inplace=inplace)
        from torchtangents import stax
        self.setup_stax_module(stax.SiLU(), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return super().forward(x)


class Tanh(nn.Tanh, StaxModuleMixin):
    def __init__(self):
        super().__init__()
        from torchtangents import stax
        self.setup_stax_module(stax.Tanh(), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return super().forward(x)

class Sign(nn.Module, StaxModuleMixin):
    def __init__(self):
        super().__init__()
        from torchtangents import stax
        self.setup_stax_module(stax.Sign(), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return torch.sign(x)

class Gaussian(nn.Module, StaxModuleMixin):
    def __init__(self, a=1., b=-1.):
        super().__init__()
        self.a, self.b = a, b
        from torchtangents import stax
        self.setup_stax_module(stax.Gaussian(a, b), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return self.a * torch.exp(self.b * x ** 2)

class ExpNormalized(nn.Module, StaxModuleMixin):
    def __init__(self, gamma=1., shift=-1., do_clip=False):
        super().__init__()
        self.gamma, self.shift, self.do_clip = gamma, shift, do_clip
        from torchtangents import stax
        self.setup_stax_module(stax.ExpNormalized(gamma, shift, do_clip), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return torch.exp(self.gamma * (x + self.shift))

class Hermite(nn.Module, StaxModuleMixin):
    def __init__(self, degree):
        super().__init__()
        self.degree = degree
        from torchtangents import stax
        self.setup_stax_module(stax.Hermite(degree), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return x

class Monomial(nn.Module, StaxModuleMixin):
    def __init__(self, degree):
        super().__init__()
        self.degree = degree
        from torchtangents import stax
        self.setup_stax_module(stax.Monomial(degree), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return x ** self.degree

class FanOut(nn.Module, StaxModuleMixin):
    def __init__(self, num):
        super().__init__()
        self.num = num
        from torchtangents import stax
        self.setup_stax_module(stax.FanOut(num), register_params=False)
    def forward(self, x, **kwargs):
        if isinstance(x, Kernel): return self.inf_kernel(x, **kwargs)
        return (x,) * self.num

class FanInSum(nn.Module, StaxModuleMixin):
    def __init__(self):
        super().__init__()
        from torchtangents import stax
        self.setup_stax_module(stax.FanInSum(), register_params=False)
    def forward(self, inputs, **kwargs):
        if any(isinstance(i, Kernel) for i in inputs): return self.inf_kernel(inputs, **kwargs)
        return sum(inputs)


class FanInProd(nn.Module, StaxModuleMixin):
    def __init__(self):
        super().__init__()
        from torchtangents import stax
        self.setup_stax_module(stax.FanInProd(), register_params=False)

    def forward(self, inputs, **kwargs):
        if any(isinstance(i, Kernel) for i in inputs):
            return self.inf_kernel(inputs, **kwargs)
        res = inputs[0]
        for inp in inputs[1:]:
            res = res * inp
        return res


class FanInConcat(nn.Module, StaxModuleMixin):
    def __init__(self, axis: int = -1):
        super().__init__()
        self.axis = axis
        from torchtangents import stax
        self.setup_stax_module(stax.FanInConcat(axis=axis), register_params=False)

    def forward(self, inputs, **kwargs):
        if any(isinstance(i, Kernel) for i in inputs):
            return self.inf_kernel(inputs, **kwargs)
        return torch.cat(list(inputs), dim=self.axis)


class Polynomial(nn.Module, StaxModuleMixin):
    def __init__(self, coef: Sequence[float]):
        super().__init__()
        self.coef = tuple(float(c) for c in coef)
        from torchtangents import stax
        self.setup_stax_module(stax.Polynomial(self.coef), register_params=False)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel):
            return self.inf_kernel(x, **kwargs)
        if len(self.coef) == 0:
            return torch.zeros_like(x)
        res = torch.full_like(x, self.coef[-1])
        for c in reversed(self.coef[:-1]):
            res = res * x + c
        return res


class RectifiedMonomial(nn.Module, StaxModuleMixin):
    def __init__(self, degree: int):
        super().__init__()
        self.degree = int(degree)
        from torchtangents import stax
        self.setup_stax_module(stax.RectifiedMonomial(self.degree), register_params=False)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel):
            return self.inf_kernel(x, **kwargs)
        if self.degree == 0:
            return (x >= 0).to(x.dtype)
        return F.relu(x) ** self.degree


class ReLUSquared(RectifiedMonomial):
    def __init__(self):
        super().__init__(2)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel):
            return self.inf_kernel(x, **kwargs)
        return F.relu(x).square()


class RoPE(nn.Module, StaxModuleMixin):
    """Rotary Position Embedding (`RoPE`) module supporting both finite tensors and `Kernel`s."""

    def __init__(self, dim: int, theta: float = 10000.0, interleaved: bool = False):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE requires an even channel dimension, got {dim}.")
        self.dim = int(dim)
        self.theta = float(theta)
        self.interleaved = bool(interleaved)
        from torchtangents import stax
        self.setup_stax_module(
            stax.RoPE(theta=self.theta, interleaved=self.interleaved, batch_axis=0, channel_axis=-1),
            input_shape=(1, 1, self.dim),
            register_params=False,
        )

    def inf_kernel(self, x1, x2=None, get=None, **kwargs):
        from torchtangents import stax
        if isinstance(x1, Kernel) and x2 is None:
            rope_stax = stax.RoPE(
                theta=self.theta,
                interleaved=self.interleaved,
                batch_axis=x1.batch_axis,
                channel_axis=x1.channel_axis,
            )
            k_out = rope_stax.kernel_fn(x1, get=get, **kwargs)
            if isinstance(k_out, Kernel) and x1._extra_channel_axes:
                k_out = k_out.replace(_extra_channel_axes=x1._extra_channel_axes)
            return k_out
        compute_ntk = (get is None) or (get == 'ntk') or (isinstance(get, (tuple, list)) and 'ntk' in get)
        k_in = Kernel.from_inputs(
            x1,
            x2,
            compute_ntk=compute_ntk,
            channel_axis=kwargs.pop('channel_axis', -1),
            **kwargs,
        ).replace(is_gaussian=True)
        return self.inf_kernel(k_in, get=get)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel):
            return self.inf_kernel(x, **kwargs)
        return self.apply_fn((), x, **kwargs)


RotaryEmbedding = RoPE


class SwiGLU(nn.Module, StaxModuleMixin):
    """SwiGLU gated MLP module `down_proj(SiLU(gate_proj(x)) * up_proj(x))`."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        bias: bool = False,
        W_std: float = 1.0,
        b_std: Optional[float] = 0.0,
        parameterization: str = 'ntk',
    ):
        super().__init__()
        eff_hidden = int(in_features if hidden_features is None else hidden_features)
        eff_out = int(in_features if out_features is None else out_features)
        if bias is False:
            eff_b_std = None
        elif bias is True and b_std is None:
            eff_b_std = 1.0
        else:
            eff_b_std = b_std

        self.in_features = int(in_features)
        self.hidden_features = eff_hidden
        self.out_features = eff_out
        self.W_std = W_std
        self.b_std = eff_b_std
        self.parameterization = parameterization

        self.gate_proj = Linear(
            self.in_features,
            self.hidden_features,
            W_std=W_std,
            b_std=eff_b_std,
            parameterization=parameterization,
            bias=bias,
            channel_axis=-1,
        )
        self.up_proj = Linear(
            self.in_features,
            self.hidden_features,
            W_std=W_std,
            b_std=eff_b_std,
            parameterization=parameterization,
            bias=bias,
            channel_axis=-1,
        )
        self.down_proj = Linear(
            self.hidden_features,
            self.out_features,
            W_std=W_std,
            b_std=eff_b_std,
            parameterization=parameterization,
            bias=bias,
            channel_axis=-1,
        )
        self.act = SiLU()

        from torchtangents import stax
        self.setup_stax_module(
            stax.SwiGLU(
                self.out_features,
                hidden_dim=self.hidden_features,
                W_std=W_std,
                b_std=eff_b_std,
                parameterization=parameterization,
                channel_axis=-1,
            ),
            input_shape=(self.in_features,),
            register_params=False,
        )

    def inf_kernel(self, x1, x2=None, get=None, **kwargs):
        from torchtangents import stax
        if isinstance(x1, Kernel) and x2 is None:
            k_gate = self.act(self.gate_proj(x1))
            k_up = self.up_proj(x1)
            k_out = self.down_proj(k_gate * k_up)
            return stax.Identity().kernel_fn(k_out, get=get) if get is not None else k_out
        compute_ntk = (get is None) or (get == 'ntk') or (isinstance(get, (tuple, list)) and 'ntk' in get)
        k_in = Kernel.from_inputs(
            x1,
            x2,
            compute_ntk=compute_ntk,
            channel_axis=kwargs.pop('channel_axis', -1),
            **kwargs,
        )
        return self.inf_kernel(k_in, get=get)

    def forward(self, x, **kwargs):
        if isinstance(x, Kernel):
            return self.inf_kernel(x, **kwargs)
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))
