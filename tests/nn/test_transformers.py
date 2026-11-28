import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchtangents as tt


# ---------------------------------------------------------------------------
# Standard Idiomatic NanoGPT Architecture (unmodified PyTorch!)
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, bias: bool = False):
        super().__init__()
        assert n_embd % n_head == 0
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.n_head = n_head
        self.n_embd = n_embd

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class NanoGPTMLP(nn.Module):
    def __init__(self, n_embd: int, mlp_ratio: int = 2, bias: bool = False):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, mlp_ratio * n_embd, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(mlp_ratio * n_embd, n_embd, bias=bias)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class NanoGPTBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, mlp_ratio: int = 2, bias: bool = False):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd, bias=bias)
        self.attn = CausalSelfAttention(n_embd, n_head, bias=bias)
        self.ln_2 = nn.LayerNorm(n_embd, bias=bias)
        self.mlp = NanoGPTMLP(n_embd, mlp_ratio=mlp_ratio, bias=bias)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class NanoGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int = 16,
        block_size: int = 32,
        n_layer: int = 1,
        n_head: int = 32,
        n_embd: int = 2048,
        mlp_ratio: int = 2,
        bias: bool = False,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(0.0)
        self.h = nn.ModuleList([
            NanoGPTBlock(n_embd, n_head, mlp_ratio=mlp_ratio, bias=bias)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd, bias=bias)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        if tie_weights:
            self.wte.weight = self.lm_head.weight

        # Standard GPT-2 / NanoGPT initialization including 1/sqrt(2 * n_layer) on residual c_proj!
        with torch.no_grad():
            nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.wpe.weight, mean=0.0, std=0.02)
            for name, p in self.named_parameters():
                if name.endswith("c_attn.weight") or name.endswith("c_fc.weight"):
                    nn.init.normal_(p, mean=0.0, std=0.02)
                elif name.endswith("c_proj.weight"):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))
                elif name.endswith(".bias") and not ("ln_" in name):
                    nn.init.zeros_(p)

    def forward(self, idx):
        b, t = idx.size()
        if t > self.block_size:
            raise ValueError(f"Sequence length {t} exceeds block_size {self.block_size}")
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        tok_emb = self.wte(idx)
        pos_emb = self.wpe(pos)
        x = self.drop(tok_emb + pos_emb)
        for block in self.h:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)


def _rel_frob_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((torch.linalg.norm(a - b) / torch.linalg.norm(b)).item())


def test_nanogpt_shapes_causality_and_layer_kernels_additivity():
    """Verifies NanoGPT on discrete LongTensor(4, 32) runs through tt.kernel, tt.lift, and tt.layer_kernels."""
    torch.manual_seed(0)
    idx1 = torch.randint(0, 16, (4, 32), dtype=torch.long)
    idx2 = torch.randint(0, 16, (3, 32), dtype=torch.long)

    model = NanoGPT(vocab_size=16, block_size=32, n_layer=2, n_head=4, n_embd=64, bias=True, tie_weights=True)

    # 1. Self & cross kernels on (4, 32) and (3, 32)
    k_self = tt.kernel(model, idx1)
    k_cross = tt.kernel(model, idx1, idx2)
    lifted = tt.lift(model)
    k_lifted = lifted.kernels(idx1, idx2)

    assert k_self.nngp.shape == (4, 4, 32, 32)
    assert k_self.ntk.shape == (4, 4, 32, 32)
    assert k_cross.nngp.shape == (4, 3, 32, 32)
    assert k_cross.ntk.shape == (4, 3, 32, 32)
    assert torch.allclose(k_cross.nngp, k_lifted.nngp, atol=1e-5)
    assert torch.allclose(k_cross.ntk, k_lifted.ntk, atol=1e-5)

    # 2. Strict causal masking check: mutating future tokens t >= 16 must NOT change kernel at t < 16!
    idx_mod = idx1.clone()
    idx_mod[:, 16:] = (idx_mod[:, 16:] + 7) % 16
    k_mod = tt.kernel(model, idx_mod)
    assert torch.allclose(k_self.nngp[:, :, :16, :16], k_mod.nngp[:, :, :16, :16], atol=1e-6)
    assert torch.allclose(k_self.ntk[:, :, :16, :16], k_mod.ntk[:, :, :16, :16], atol=1e-6)

    # 3. O(1)-pass `tt.layer_kernels` exact additivity: sum of per-layer NTKs == total NTK!
    lk = tt.layer_kernels(model, idx1)
    assert "wte" in lk and "wpe" in lk and "h.0.attn.c_attn" in lk and "lm_head" in lk
    summed_layer_ntk = sum(info.ntk for info in lk.values())
    expected_summed_ntk = k_self.ntk.sum(dim=(-2, -1))
    assert torch.allclose(summed_layer_ntk, expected_summed_ntk, rtol=1e-5, atol=1e-4)


def test_nanogpt_wide_monte_carlo_empirical_ntk_parity():
    """Verifies `tt.kernel(nanogpt, idx)` and `tt.layer_kernels(nanogpt, idx)` match wide
    Monte Carlo `tt.empirical_ntk` to within < 2% relative Frobenius error without high VRAM use.
    """
    import gc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    vocab_size = 32
    idx_32 = torch.randint(0, vocab_size, (2, 32), dtype=torch.long, device=device)
    idx = idx_32[:, :8].contiguous()  # causal prefix of (2, 32): identical analytical kernel on [:, :, :8, :8]!

    n_mc_models = 32
    n_embd = 768
    n_head = 16
    emp_ntk_accum = None
    emp_head_only_accum = None
    ana_ntk_accum = None
    ana_lk_sum_accum = None
    ana_mlp_proj_accum = None

    try:
        for seed in range(n_mc_models):
            torch.manual_seed(100 + seed)
            wide_gpt = NanoGPT(
                vocab_size=vocab_size,
                block_size=32,
                n_layer=1,
                n_head=n_head,
                n_embd=n_embd,
                mlp_ratio=2,
                bias=False,
                tie_weights=True,
            ).to(device)

            emp_k = tt.empirical_ntk(wide_gpt, idx, diagonal_outputs=True).detach()
            emp_ntk_accum = emp_k if emp_ntk_accum is None else (emp_ntk_accum + emp_k)

            k_seed = tt.kernel(wide_gpt, idx).ntk.detach()
            ana_ntk_accum = k_seed if ana_ntk_accum is None else (ana_ntk_accum + k_seed)

            lk_seed = tt.layer_kernels(wide_gpt, idx)
            lk_seed_sum = sum(info.ntk.detach() for info in lk_seed.values())
            ana_lk_sum_accum = lk_seed_sum if ana_lk_sum_accum is None else (ana_lk_sum_accum + lk_seed_sum)
            mlp_seed = lk_seed["h.0.mlp.c_proj"].ntk.detach()
            ana_mlp_proj_accum = mlp_seed if ana_mlp_proj_accum is None else (ana_mlp_proj_accum + mlp_seed)

            # Also measure isolated c_proj (MLP) layer empirical NTK across Monte Carlo seeds
            for name, p in wide_gpt.named_parameters():
                p.requires_grad_(name == "h.0.mlp.c_proj.weight")
            emp_mlp_proj = tt.empirical_ntk(wide_gpt, idx, diagonal_outputs=True).detach()
            emp_head_only_accum = emp_mlp_proj if emp_head_only_accum is None else (emp_head_only_accum + emp_mlp_proj)
            for p in wide_gpt.parameters():
                p.requires_grad_(True)

        emp_ntk_mean = emp_ntk_accum / n_mc_models
        emp_mlp_proj_mean = emp_head_only_accum / n_mc_models
        ana_ntk_mean = ana_ntk_accum / n_mc_models
        ana_lk_sum_mean = ana_lk_sum_accum / n_mc_models
        ana_mlp_proj_mean = ana_mlp_proj_accum / n_mc_models

        # Verify causal prefix restriction on full (2, 32) matches direct (2, 8) analytical kernel!
        k_inf_32 = tt.kernel(wide_gpt, idx_32)
        k_inf_8 = tt.kernel(wide_gpt, idx)
        assert torch.allclose(k_inf_32.ntk[:, :, :8, :8], k_inf_8.ntk, rtol=1e-4, atol=1e-4)

        rel_err_total = _rel_frob_error(ana_ntk_mean, emp_ntk_mean)
        assert rel_err_total < 0.02, f"Expected < 2% relative NTK error on wide NanoGPT (d={n_embd}), got {rel_err_total:.4%}"

        # Verify `tt.layer_kernels(wide_gpt, idx)` exact additivity on (2, 32) and Monte Carlo parity!
        lk_32 = tt.layer_kernels(wide_gpt, idx_32)
        assert torch.allclose(
            sum(info.ntk for info in lk_32.values()),
            k_inf_32.ntk.sum(dim=(-2, -1)),
            rtol=1e-5,
            atol=1e-3,
        )

        rel_err_lk_sum = _rel_frob_error(ana_lk_sum_mean, emp_ntk_mean.sum(dim=(-2, -1)))
        assert rel_err_lk_sum < 0.02, f"Expected < 2% relative layer_kernels sum error, got {rel_err_lk_sum:.4%}"

        rel_err_mlp_proj = _rel_frob_error(ana_mlp_proj_mean, emp_mlp_proj_mean.sum(dim=(-2, -1)))
        assert rel_err_mlp_proj < 0.02, f"Expected < 2% relative error on h.0.mlp.c_proj layer NTK, got {rel_err_mlp_proj:.4%}"
    finally:
        wide_gpt = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def test_pytorch_transformer_encoder_3d_float_inputs():
    """Verifies unmodified `nn.TransformerEncoder` (`MultiheadAttention(batch_first=True)` + `LayerNorm`)
    on 3D float inputs `(4, 16, 64)` and wide empirical NTK parity.
    """
    torch.manual_seed(7)
    x1 = torch.randn(4, 16, 64)
    x2 = torch.randn(3, 16, 64)

    enc_layer = nn.TransformerEncoderLayer(
        d_model=64,
        nhead=4,
        dim_feedforward=128,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)

    k_self = tt.kernel(encoder, x1)
    k_cross = tt.kernel(encoder, x1, x2)
    lifted_enc = tt.lift(encoder)
    k_lifted = lifted_enc.kernels(x1, x2)

    assert k_self.nngp.shape == (4, 4, 16, 16)
    assert k_self.ntk.shape == (4, 4, 16, 16)
    assert k_cross.nngp.shape == (4, 3, 16, 16)
    assert k_cross.ntk.shape == (4, 3, 16, 16)
    assert torch.allclose(k_cross.nngp, k_lifted.nngp, atol=1e-5)
    assert torch.allclose(k_cross.ntk, k_lifted.ntk, atol=1e-5)

    # Also verify diagonal_spatial=True auto-retries cleanly with diagonal_spatial=False!
    k_retry = tt.kernel(encoder, x1, diagonal_spatial=True)
    assert torch.allclose(k_retry.ntk, k_self.ntk, atol=1e-5)

    # Layer kernels additivity on nn.TransformerEncoder
    lk = tt.layer_kernels(encoder, x1)
    assert len(lk) > 0
    assert torch.allclose(sum(v.ntk for v in lk.values()), k_self.ntk.sum(dim=(-2, -1)), rtol=1e-5, atol=1e-4)


def test_vit_patchify_and_llama_rmsnorm_rope_swiglu():
    """Verifies ViT Conv2d patchify (`flatten(2).transpose(1, 2)` + `pos_embed` + `.mean(dim=1)`)
    and Llama-style `RMSNorm` + `RoPE` + `SwiGLU` (`F.silu(gate) * up`) blocks.
    """
    torch.manual_seed(11)

    # 1. Mini-ViT
    class MiniViT(nn.Module):
        def __init__(self, dim: int = 64, heads: int = 4, num_classes: int = 3):
            super().__init__()
            self.patch_embed = nn.Conv2d(3, dim, kernel_size=4, stride=4)
            self.pos_embed = nn.Parameter(torch.randn(1, 4, dim) * 0.02)
            self.norm1 = nn.LayerNorm(dim)
            self.attn = CausalSelfAttention(dim, heads)
            self.norm2 = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, num_classes)

        def forward(self, img):
            x = self.patch_embed(img).flatten(2).transpose(1, 2)  # (B, 4, D)
            x = x + self.pos_embed
            x = x + self.attn(self.norm1(x))
            x = self.norm2(x).mean(dim=1)  # (B, D)
            return self.head(x)

    vit = MiniViT()
    imgs = torch.randn(3, 3, 8, 8)
    k_vit = tt.kernel(vit, imgs)
    lk_vit = tt.layer_kernels(vit, imgs)
    assert k_vit.nngp.shape == (3, 3)
    assert k_vit.ntk.shape == (3, 3)
    # Note: pos_embed Parameter also contributes; check all hooked module layers are finite & positive diag
    assert torch.all(torch.isfinite(k_vit.ntk))
    assert torch.all(torch.diag(k_vit.ntk) > 0)
    assert len(lk_vit) >= 5

    # 2. Llama-style RMSNorm + RoPE + SwiGLU block
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    class LlamaBlock(nn.Module):
        def __init__(self, dim: int = 64, heads: int = 4):
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.norm1 = tt.nn.RMSNorm(dim)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)
            self.norm2 = tt.nn.RMSNorm(dim)
            self.gate_proj = nn.Linear(dim, 2 * dim, bias=False)
            self.up_proj = nn.Linear(dim, 2 * dim, bias=False)
            self.down_proj = nn.Linear(2 * dim, dim, bias=False)

        def forward(self, x):
            B, T, C = x.size()
            h = self.norm1(x)
            q = self.q_proj(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)

            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, device=x.device).float() / self.head_dim))
            freqs = torch.outer(torch.arange(T, device=x.device).float(), inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1).view(1, 1, T, self.head_dim)
            cos, sin = emb.cos(), emb.sin()

            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
            x = x + self.o_proj(attn_out)

            h2 = self.norm2(x)
            x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
            return x

    llama_blk = LlamaBlock()
    seq_in = torch.randn(3, 8, 64)
    k_llama = tt.kernel(llama_blk, seq_in)
    lk_llama = tt.layer_kernels(llama_blk, seq_in)
    assert k_llama.nngp.shape == (3, 3, 8, 8)
    assert k_llama.ntk.shape == (3, 3, 8, 8)
    assert torch.allclose(sum(v.ntk for v in lk_llama.values()), k_llama.ntk.sum(dim=(-2, -1)), rtol=1e-5, atol=1e-4)


def test_unhandled_torch_op_raises_not_implemented():
    """Verifies unhandled math ops on Kernel fail loudly with NotImplementedError instead of unwrapping _raw."""
    k = tt.stax.Kernel.from_inputs(torch.randn(3, 8))
    with pytest.raises(NotImplementedError):
        torch.linalg.svd(k)


def test_relu_squared_and_rectified_monomial_all_interfaces():
    """Verifies ReLU^2 across stax, nn, F.relu(x)**2 / .pow(2) / .square() / r*r, lift, layer_kernels, and MC parity."""
    torch.manual_seed(21)
    x1 = torch.randn(4, 12, requires_grad=True)
    x2 = torch.randn(3, 12)

    # 1. stax.ReLUSquared vs stax.RectifiedMonomial(2) vs nn.ReLUSquared
    stax_net = tt.stax.Sequential(tt.stax.Linear(64), tt.stax.ReLUSquared(), tt.stax.Linear(2))
    stax_rm2 = tt.stax.Sequential(tt.stax.Linear(64), tt.stax.RectifiedMonomial(2), tt.stax.Linear(2))
    nn_net = tt.nn.Sequential(tt.nn.Linear(12, 64), tt.nn.ReLUSquared(), tt.nn.Linear(64, 2))

    k_stax = stax_net(x1, x2)
    k_rm2 = stax_rm2(x1, x2)
    k_nn = nn_net.inf_kernel(x1, x2)
    assert torch.allclose(k_stax.nngp, k_rm2.nngp, atol=1e-6)
    assert torch.allclose(k_stax.ntk, k_rm2.ntk, atol=1e-6)
    assert torch.allclose(k_stax.nngp, k_nn.nngp, atol=1e-6)
    assert torch.allclose(k_stax.ntk, k_nn.ntk, atol=1e-6)

    # Smoothness / differentiability check on division-free J_2 formula (including self-kernel theta=0!)
    grad_self = nn_net.ntk_gradient(x1, None, mode="gram")
    assert grad_self.shape == x1.shape
    assert torch.all(torch.isfinite(grad_self))

    # 2. All idiomatic PyTorch ways of writing ReLU^2 must agree identically in tt.kernel, tt.lift, and tt.layer_kernels
    class PowMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(12, 64)
            self.fc2 = nn.Linear(64, 3)

        def forward(self, x):
            return self.fc2(F.relu(self.fc1(x)) ** 2)

    class SquareMethodMLP(nn.Module):
        def __init__(self, base: PowMLP):
            super().__init__()
            self.fc1 = base.fc1
            self.fc2 = base.fc2
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.fc2(self.relu(self.fc1(x)).square())

    class SelfMulMLP(nn.Module):
        def __init__(self, base: PowMLP):
            super().__init__()
            self.fc1 = base.fc1
            self.fc2 = base.fc2

        def forward(self, x):
            r = F.relu(self.fc1(x))
            return self.fc2(r * r)

    m_pow = PowMLP()
    m_sq = SquareMethodMLP(m_pow)
    m_mul = SelfMulMLP(m_pow)

    k_pow = tt.kernel(m_pow, x1.detach(), x2)
    k_sq = tt.kernel(m_sq, x1.detach(), x2)
    k_mul = tt.kernel(m_mul, x1.detach(), x2)
    k_lift_pow = tt.lift(m_pow).kernels(x1.detach(), x2)
    k_lift_sq = tt.lift(m_sq).kernels(x1.detach(), x2)
    k_lift_mul = tt.lift(m_mul).kernels(x1.detach(), x2)

    for k_cand in (k_sq, k_mul, k_lift_pow, k_lift_sq, k_lift_mul):
        assert torch.allclose(k_pow.nngp, k_cand.nngp, atol=1e-6)
        assert torch.allclose(k_pow.ntk, k_cand.ntk, atol=1e-6)

    # Layer kernels exact additivity
    k_pow_self = tt.kernel(m_pow, x1.detach())
    lk_pow = tt.layer_kernels(m_pow, x1.detach())
    assert set(lk_pow.keys()) == {"fc1", "fc2"}
    assert torch.allclose(sum(v.ntk for v in lk_pow.values()), k_pow_self.ntk, rtol=1e-5, atol=1e-5)

    # 3. Wide Monte Carlo empirical NTK parity on ReLU^2 MLP
    x_mc = torch.randn(3, 8)
    emp_acc = None
    ana_acc = None
    n_mc = 48
    for s in range(n_mc):
        torch.manual_seed(500 + s)
        m_wide = nn.Sequential(nn.Linear(8, 1024, bias=False), tt.nn.ReLUSquared(), nn.Linear(1024, 2, bias=False))
        # Match standard-parameterization analytical kernel
        nn.init.normal_(m_wide[0].weight, 0.0, 1.0 / math.sqrt(8))
        nn.init.normal_(m_wide[2].weight, 0.0, 1.0 / math.sqrt(1024))
        emp_k = tt.empirical_ntk(m_wide, x_mc, diagonal_outputs=True).detach()
        ana_k = tt.kernel(m_wide, x_mc).ntk.detach()
        emp_acc = emp_k if emp_acc is None else (emp_acc + emp_k)
        ana_acc = ana_k if ana_acc is None else (ana_acc + ana_k)
    rel_err = _rel_frob_error(ana_acc / n_mc, emp_acc / n_mc)
    assert rel_err < 0.05, f"Expected < 5% MC relative NTK error for ReLU^2 MLP, got {rel_err:.4%}"


def test_custom_handrolled_rmsnorm_and_complex_rope_and_swiglu():
    """Verifies HuggingFace-style hand-rolled RMSNorm, Meta-style complex RoPE (`view_as_complex`/`polar`/`view_as_real`),
    `stax.RoPE` / `nn.RoPE`, and `stax.SwiGLU` / `nn.SwiGLU` across `tt.kernel`, `tt.lift`, and `tt.layer_kernels`.
    """
    torch.manual_seed(33)

    # 1. Hand-rolled LlamaRMSNorm (with mixed-precision .to(float32) / .to(input_dtype)) & sqrt-division RMSNorm
    class HandRolledLlamaRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.linspace(0.8, 1.2, dim))
            self.eps = eps

        def forward(self, hidden_states):
            input_dtype = hidden_states.dtype
            hidden_states = hidden_states.to(torch.float32)
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
            return self.weight * hidden_states.to(input_dtype)

    class DivSqrtRMSNorm(nn.Module):
        def __init__(self, weight: nn.Parameter, eps: float = 1e-6):
            super().__init__()
            self.weight = weight
            self.eps = eps

        def forward(self, x):
            rms = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
            return (x / rms) * self.weight

    dim = 32
    custom_rms = HandRolledLlamaRMSNorm(dim, eps=1e-5)
    div_rms = DivSqrtRMSNorm(custom_rms.weight, eps=1e-5)
    tt_rms = tt.nn.RMSNorm(dim, eps=1e-5, parameterization='standard')
    with torch.no_grad():
        tt_rms.weight.copy_(custom_rms.weight)
    w_rms = float(torch.sqrt(torch.mean(custom_rms.weight.detach() ** 2)).item())
    tt_rms.W_std = w_rms

    x_seq1 = torch.randn(3, 6, dim)
    x_seq2 = torch.randn(2, 4, dim)

    k_custom = tt.kernel(custom_rms, x_seq1, x_seq2)
    k_div = tt.kernel(div_rms, x_seq1, x_seq2)
    k_tt_rms = tt.kernel(tt_rms, x_seq1, x_seq2)
    k_lift_rms = tt.lift(custom_rms).kernels(x_seq1, x_seq2)

    for k_cand in (k_div, k_tt_rms, k_lift_rms):
        assert torch.allclose(k_custom.nngp, k_cand.nngp, atol=1e-5)
        assert torch.allclose(k_custom.ntk, k_cand.ntk, atol=1e-5)

    # 2. RoPE equivalence: stax.RoPE == nn.RoPE == real rotate_half == Meta complex view_as_complex/polar/view_as_real
    rope_mod = tt.nn.RoPE(dim=dim, theta=10000.0, interleaved=False)
    rope_interleaved = tt.nn.RoPE(dim=dim, theta=10000.0, interleaved=True)
    assert rope_mod(x_seq1).shape == x_seq1.shape
    assert rope_interleaved(x_seq1).shape == x_seq1.shape

    class ComplexRoPEWrapper(nn.Module):
        def __init__(self, d: int, theta: float = 10000.0):
            super().__init__()
            self.d = d
            self.theta = theta

        def forward(self, x):
            t_len = x.size(-2)
            inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.d, 2, device=x.device, dtype=torch.float32) / self.d))
            freqs = torch.outer(torch.arange(t_len, device=x.device, dtype=torch.float32), inv_freq)
            freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
            xq_ = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
            return torch.view_as_real(xq_ * freqs_cis).flatten(-2).type_as(x)

    complex_rope = ComplexRoPEWrapper(dim)
    k_rope_nn = rope_mod.inf_kernel(x_seq1, x_seq2)
    k_rope_inter = rope_interleaved.inf_kernel(x_seq1, x_seq2)
    k_rope_complex = tt.kernel(complex_rope, x_seq1, x_seq2)
    assert torch.allclose(k_rope_nn.nngp, k_rope_inter.nngp, atol=1e-5)
    assert torch.allclose(k_rope_nn.nngp, k_rope_complex.nngp, atol=1e-5)
    assert torch.allclose(k_rope_nn.ntk, k_rope_complex.ntk, atol=1e-5)

    # 3. stax.SwiGLU & nn.SwiGLU consistency + layer_kernels additivity
    swiglu_nn = tt.nn.SwiGLU(in_features=dim, hidden_features=64, out_features=dim, bias=False, parameterization='ntk')
    swiglu_stax = tt.stax.SwiGLU(out_dim=dim, hidden_dim=64, b_std=None, parameterization='ntk')
    assert swiglu_nn(x_seq1).shape == x_seq1.shape
    k_swi_nn = swiglu_nn.inf_kernel(x_seq1, x_seq2)
    k_swi_stax = swiglu_stax(x_seq1, x_seq2, channel_axis=-1)
    assert torch.allclose(k_swi_nn.nngp, k_swi_stax.nngp, atol=1e-5)
    assert torch.allclose(k_swi_nn.ntk, k_swi_stax.ntk, atol=1e-5)

    k_swi_self = tt.kernel(swiglu_nn, x_seq1)
    lk_swi = tt.layer_kernels(swiglu_nn, x_seq1)
    assert set(lk_swi.keys()) == {"gate_proj", "up_proj", "down_proj"}
    assert torch.allclose(sum(v.ntk for v in lk_swi.values()), k_swi_self.ntk.sum(dim=(-2, -1)), rtol=1e-5, atol=1e-4)

    # 4. Full Meta-Llama block combining hand-rolled RMSNorm + complex RoPE + SwiGLU
    class MetaLlamaBlock(nn.Module):
        def __init__(self, d: int = 32, heads: int = 4):
            super().__init__()
            self.heads = heads
            self.head_dim = d // heads
            self.norm1 = HandRolledLlamaRMSNorm(d)
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.norm2 = HandRolledLlamaRMSNorm(d)
            self.gate_proj = nn.Linear(d, 2 * d, bias=False)
            self.up_proj = nn.Linear(d, 2 * d, bias=False)
            self.down_proj = nn.Linear(2 * d, d, bias=False)

        def forward(self, x):
            B, T, C = x.size()
            h = self.norm1(x)
            xq = self.q_proj(h).view(B, T, self.heads, self.head_dim)
            xk = self.k_proj(h).view(B, T, self.heads, self.head_dim)
            xv = self.v_proj(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)

            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, device=x.device).float() / self.head_dim))
            freqs = torch.outer(torch.arange(T, device=x.device).float(), inv_freq)
            freqs_cis = torch.polar(torch.ones_like(freqs), freqs).view(1, T, 1, self.head_dim // 2)

            xq_out = torch.view_as_real(torch.view_as_complex(xq.float().reshape(B, T, self.heads, -1, 2)) * freqs_cis).flatten(3).type_as(x).transpose(1, 2)
            xk_out = torch.view_as_real(torch.view_as_complex(xk.float().reshape(B, T, self.heads, -1, 2)) * freqs_cis).flatten(3).type_as(x).transpose(1, 2)

            attn = F.scaled_dot_product_attention(xq_out, xk_out, xv, is_causal=True)
            x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, C))
            h2 = self.norm2(x)
            return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

    meta_blk = MetaLlamaBlock(d=dim, heads=4)
    k_meta = tt.kernel(meta_blk, x_seq1)
    k_meta_cross = tt.kernel(meta_blk, x_seq1, x_seq2)
    lk_meta = tt.layer_kernels(meta_blk, x_seq1)
    assert k_meta.ntk.shape == (3, 3, 6, 6)
    assert k_meta_cross.ntk.shape == (3, 2, 6, 4)
    assert "norm1" in lk_meta and "norm2" in lk_meta and "q_proj" in lk_meta and "down_proj" in lk_meta
    assert torch.allclose(sum(v.ntk for v in lk_meta.values()), k_meta.ntk.sum(dim=(-2, -1)), rtol=1e-5, atol=1e-4)


@pytest.mark.skipif(__import__("sys").platform == "win32", reason="torch.compile requires Linux / WSL2")
def test_torch_compile_modern_layers():
    """Verifies RMSNorm + RoPE + SwiGLU + ReLUSquared compile cleanly under torch.compile."""
    torch.manual_seed(77)
    x1 = torch.randn(3, 6, 16)
    x2 = torch.randn(2, 6, 16)
    net = tt.stax.Sequential(
        tt.stax.Linear(16, channel_axis=-1),
        tt.stax.RMSNorm(),
        tt.stax.RoPE(),
        tt.stax.SwiGLU(16, hidden_dim=32),
        tt.stax.ReLUSquared(),
        tt.stax.Linear(4, channel_axis=-1),
    )
    # Warm static shape cache, then compile
    k_eager = net(x1, x2, channel_axis=-1)
    compiled_fn = torch.compile(lambda a, b: net(a, b, channel_axis=-1))
    k_comp = compiled_fn(x1, x2)
    assert torch.allclose(k_eager.nngp, k_comp.nngp, rtol=1e-4, atol=1e-5)
    assert torch.allclose(k_eager.ntk, k_comp.ntk, rtol=1e-4, atol=1e-5)
