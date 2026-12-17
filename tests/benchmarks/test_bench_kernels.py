"""CodSpeed benchmarks for infinite-width kernel evaluation, lifting and prediction.

Run with: pytest tests/benchmarks --codspeed
Inputs are kept small so each benchmark stays fast under CPU simulation.
"""

import pytest
import torch
import torch.nn as nn

import torchtangents as tt
from torchtangents import stax

pytest.importorskip("pytest_codspeed")


def _mlp_stax(depth=10, width=512):
    layers = []
    for _ in range(depth):
        layers += [stax.Linear(width), stax.ReLU()]
    layers.append(stax.Linear(10))
    return stax.Sequential(*layers)


def _cnn_stax():
    return stax.Sequential(
        stax.Conv(32, (3, 3), padding="SAME"),
        stax.ReLU(),
        stax.Conv(64, (3, 3), padding="SAME"),
        stax.ReLU(),
        stax.Conv(128, (3, 3), padding="SAME"),
        stax.ReLU(),
        stax.AvgPool((2, 2)),
        stax.Flatten(),
        stax.Linear(10),
    )


def _wide_resnet_stax():
    def block(channels, strides=(1, 1), channel_mismatch=False):
        main = stax.Sequential(
            stax.ReLU(), stax.Conv(channels, (3, 3), strides, padding="SAME"),
            stax.ReLU(), stax.Conv(channels, (3, 3), padding="SAME"))
        shortcut = stax.Identity() if not channel_mismatch else stax.Conv(
            channels, (3, 3), strides, padding="SAME")
        return stax.Sequential(stax.FanOut(2), stax.parallel(main, shortcut), stax.FanInSum())

    return stax.Sequential(
        stax.Conv(16, (3, 3), padding="SAME"),
        block(16, channel_mismatch=True),
        block(32, (2, 2), channel_mismatch=True),
        block(64, (2, 2), channel_mismatch=True),
        stax.AvgPool((2, 2)),
        stax.Flatten(),
        stax.Linear(10, 1.0, 0.0),
    )


def _transformer_stax(d_model=64, n_heads=4, n_layers=2):
    def block():
        attn = stax.Sequential(
            stax.LayerNorm(axis=-1, channel_axis=-1),
            stax.GlobalSelfAttention(
                n_chan_out=d_model, n_chan_key=d_model, n_chan_val=d_model,
                n_heads=n_heads, channel_axis=-1,
            ),
            stax.Linear(d_model, channel_axis=-1),
        )
        mlp = stax.Sequential(
            stax.LayerNorm(axis=-1, channel_axis=-1),
            stax.Linear(2 * d_model, channel_axis=-1),
            stax.GeLU(),
            stax.Linear(d_model, channel_axis=-1),
        )
        return stax.Sequential(
            stax.FanOut(2), stax.parallel(attn, stax.Identity()), stax.FanInSum(),
            stax.FanOut(2), stax.parallel(mlp, stax.Identity()), stax.FanInSum(),
        )

    layers = [stax.Linear(d_model, channel_axis=-1)]
    layers += [block() for _ in range(n_layers)]
    layers += [
        stax.LayerNorm(axis=-1, channel_axis=-1),
        stax.GlobalAvgPool(channel_axis=-1),
        stax.Linear(10, channel_axis=-1),
    ]
    return stax.Sequential(*layers)


@pytest.fixture
def mlp_inputs():
    torch.manual_seed(0)
    return torch.randn(32, 64), torch.randn(32, 64)


@pytest.fixture
def image_inputs():
    torch.manual_seed(0)
    return torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)


# --- Infinite-width NNGP / NTK with the stateless stax API -------------------

def test_stax_mlp_ntk(benchmark, mlp_inputs):
    model = _mlp_stax()
    x1, x2 = mlp_inputs
    out = benchmark(lambda: model(x1, x2, get=("nngp", "ntk")))
    assert out.ntk.shape == (32, 32)


def test_stax_cnn_ntk(benchmark, image_inputs):
    model = _cnn_stax()
    x1, x2 = image_inputs
    out = benchmark(lambda: model(x1, x2, get=("nngp", "ntk")))
    assert out.ntk.shape == (2, 2)


def test_stax_wide_resnet_ntk(benchmark, image_inputs):
    model = _wide_resnet_stax()
    x1, x2 = image_inputs
    out = benchmark(lambda: model(x1, x2, get=("nngp", "ntk")))
    assert out.ntk.shape == (2, 2)


def test_stax_transformer_ntk(benchmark):
    torch.manual_seed(0)
    x1, x2 = torch.randn(4, 8, 16), torch.randn(4, 8, 16)
    model = _transformer_stax()
    out = benchmark(lambda: model(x1, x2, get=("nngp", "ntk")))
    assert out.ntk.shape == (4, 4)


# --- Stateful tt.nn models and lifting of vanilla PyTorch models ---------------

def _tt_nn_mlp():
    return tt.nn.Sequential(
        tt.nn.Linear(64, 256), tt.nn.ReLU(),
        tt.nn.Linear(256, 256), tt.nn.GELU(),
        tt.nn.Linear(256, 10),
    )


def _vanilla_mlp():
    return nn.Sequential(
        nn.Linear(64, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.GELU(),
        nn.Linear(256, 10),
    )


def test_nn_mlp_inf_kernel(benchmark, mlp_inputs):
    torch.manual_seed(0)
    model = _tt_nn_mlp()
    x1, x2 = mlp_inputs
    out = benchmark(lambda: model.inf_kernel(x1, x2, get=("nngp", "ntk")))
    assert out.ntk.shape == (32, 32)


def test_lift_mlp(benchmark):
    torch.manual_seed(0)
    model = _vanilla_mlp()
    lifted = benchmark(lambda: tt.lift(model))
    assert lifted is not None


def test_kernel_vanilla_mlp(benchmark, mlp_inputs):
    """tt.kernel on an unmodified nn.Module: lifting plus kernel evaluation."""
    torch.manual_seed(0)
    model = _vanilla_mlp()
    x1, x2 = mlp_inputs
    out = benchmark(lambda: tt.kernel(model, x1, x2, get=("nngp", "ntk")))
    assert out.ntk.shape == (32, 32)


def test_empirical_ntk_mlp(benchmark):
    torch.manual_seed(0)
    model = _tt_nn_mlp()
    x1, x2 = torch.randn(8, 64), torch.randn(8, 64)
    out = benchmark(lambda: tt.empirical_ntk(model, x1, x2))
    assert out.shape[:2] == (8, 8)


# --- Closed-form infinite-width training and inference ------------------------

@pytest.fixture
def train_test_kernels():
    torch.manual_seed(0)
    model = _mlp_stax(depth=3)
    x_train, x_test = torch.randn(64, 16, dtype=torch.float64), torch.randn(16, 16, dtype=torch.float64)
    y_train = torch.randn(64, 2, dtype=torch.float64)
    k_tr_tr = model(x_train, None, get=("nngp", "ntk"))
    k_te_tr = model(x_test, x_train, get=("nngp", "ntk"))
    return k_tr_tr, k_te_tr, y_train


def test_gp_inference(benchmark, train_test_kernels):
    k_tr_tr, k_te_tr, y_train = train_test_kernels

    def run():
        predict_fn = tt.predict.gp_inference(k_tr_tr, y_train, diag_reg=1e-4)
        return predict_fn(get="ntk", k_test_train=k_te_tr).mean

    y_pred = benchmark(run)
    assert y_pred.shape == (16, 2)


def test_gradient_descent_mse(benchmark, train_test_kernels):
    k_tr_tr, k_te_tr, y_train = train_test_kernels

    def run():
        predict_fn = tt.predict.gradient_descent_mse(k_tr_tr, y_train, diag_reg=1e-4)
        fx_train_0 = torch.zeros_like(y_train)
        fx_test_0 = torch.zeros(k_te_tr.ntk.shape[0], y_train.shape[1], dtype=y_train.dtype)
        return predict_fn(10.0, fx_train_0, fx_test_0, k_test_train=k_te_tr)

    fx_train_t, fx_test_t = benchmark(run)
    assert fx_test_t.shape == (16, 2)
