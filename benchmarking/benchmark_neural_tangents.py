import os
import sys
import gc
import time
import csv
import logging
import warnings
import numpy as np

# Set stdout encoding to utf-8 for proper +/- symbol rendering across OSes
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Suppress TF, tf2jax, and Neural Tangents warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
logging.getLogger("tensorflow").setLevel(logging.ERROR)

import jax
import jax.numpy as jnp
import neural_tangents.stax as jax_stax
import argparse
from tqdm import tqdm


def get_device_name(dev):
    """Return a human-readable platform name for a JAX device."""
    if dev.platform == 'cpu':
        return 'CPU'
    if hasattr(dev, 'device_kind') and dev.device_kind:
        return dev.device_kind
    return f"{dev.platform.upper()} ({dev.id})"


def get_device_peak_mem_gb(dev):
    """Return peak memory allocated on device in GB, or 0.0 if unsupported."""
    if hasattr(dev, 'memory_stats'):
        try:
            stats = dev.memory_stats()
            if stats:
                if 'peak_bytes_in_use' in stats:
                    return stats['peak_bytes_in_use'] / (1024 ** 3)
                elif 'bytes_in_use' in stats:
                    return stats['bytes_in_use'] / (1024 ** 3)
        except Exception:
            pass
    return 0.0


def reset_device_peak_mem(dev):
    """Reset device peak memory stats if supported."""
    if hasattr(dev, 'reset_peak_memory_stats'):
        try:
            dev.reset_peak_memory_stats()
        except Exception:
            pass


def clear_device_cache(dev=None):
    """Clear Python garbage, JAX compilation caches, and reset device peak memory stats."""
    gc.collect()
    if hasattr(jax, 'clear_caches'):
        try:
            jax.clear_caches()
        except Exception:
            pass
    if dev is not None:
        reset_device_peak_mem(dev)


def _build_transformer_jax(d_model=256, n_heads=8, n_layers=4, num_classes=10):
    def TransformerBlock_jax():
        AttnBranch = jax_stax.serial(
            jax_stax.LayerNorm(),
            jax_stax.GlobalSelfAttention(
                n_chan_out=d_model,
                n_chan_key=d_model,
                n_chan_val=d_model,
                n_heads=n_heads,
            ),
            jax_stax.Dense(d_model),
        )
        AttnRes = jax_stax.serial(
            jax_stax.FanOut(2),
            jax_stax.parallel(AttnBranch, jax_stax.Identity()),
            jax_stax.FanInSum(),
        )
        MlpBranch = jax_stax.serial(
            jax_stax.LayerNorm(),
            jax_stax.Dense(2 * d_model),
            jax_stax.Gelu(),
            jax_stax.Dense(d_model),
        )
        MlpRes = jax_stax.serial(
            jax_stax.FanOut(2),
            jax_stax.parallel(MlpBranch, jax_stax.Identity()),
            jax_stax.FanInSum(),
        )
        return jax_stax.serial(AttnRes, MlpRes)

    blocks = [jax_stax.Dense(d_model)]
    for _ in range(n_layers):
        blocks.append(TransformerBlock_jax())
    blocks.extend([
        jax_stax.LayerNorm(),
        jax_stax.GlobalAvgPool(),
        jax_stax.Dense(num_classes),
    ])
    return jax_stax.serial(*blocks)


def save_results_to_csv(out_path, results, framework, model, batch_size, input_dim):
    """Export benchmark telemetry and configuration to CSV."""
    parent_dir = os.path.dirname(out_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    fieldnames = [
        'Framework',
        'Platform',
        'Model',
        'BatchSize',
        'InputDim',
        'Format',
        'Precision',
        'TotalTimeMean_ms',
        'TotalTimeStd_ms',
        'TimePerEntryMean_ms',
        'TimePerEntryStd_ms',
        'TimeMean_ms',
        'TimeStd_ms',
        'MemoryMean_GB',
        'MemoryStd_GB',
        'TotalTimeCompiledMean_ms',
        'TotalTimeCompiledStd_ms',
        'TimePerEntryCompiledMean_ms',
        'TimePerEntryCompiledStd_ms',
        'TimeCompiledMean_ms',
        'TimeCompiledStd_ms',
        'MemoryCompiledMean_GB',
        'MemoryCompiledStd_GB',
        'Speedup',
        'MemReduction',
    ]

    def parse_stat(val):
        if isinstance(val, (tuple, list)):
            mean, std = val
            if isinstance(mean, (float, int)):
                return mean, std
            return mean, ""
        elif isinstance(val, (float, int)):
            return val, ""
        return val, ""

    rows = []
    for r in results:
        tt_mean, tt_std = parse_stat(r.get('TimeTotal'))
        te_mean, te_std = parse_stat(r.get('TimeEntry'))
        m_mean, m_std = parse_stat(r.get('Memory'))

        ttc_mean, ttc_std = "", ""
        tec_mean, tec_std = "", ""
        mc_mean, mc_std = "", ""
        speedup = ""
        mem_reduction = ""

        if r.get('TimeTotalCompiled') is not None or r.get('TimeEntryCompiled') is not None:
            ttc_mean, ttc_std = parse_stat(r.get('TimeTotalCompiled'))
            tec_mean, tec_std = parse_stat(r.get('TimeEntryCompiled'))
            mc_mean, mc_std = parse_stat(r.get('MemoryCompiled'))
            if isinstance(tt_mean, (float, int)) and isinstance(ttc_mean, (float, int)) and ttc_mean > 0:
                speedup = f"{tt_mean / ttc_mean:.2f}x"
            elif isinstance(te_mean, (float, int)) and isinstance(tec_mean, (float, int)) and tec_mean > 0:
                speedup = f"{te_mean / tec_mean:.2f}x"
            if isinstance(m_mean, (float, int)) and isinstance(mc_mean, (float, int)) and mc_mean > 0 and m_mean > 0:
                mem_reduction = f"{m_mean / mc_mean:.2f}x"

        row = {
            'Framework': framework,
            'Platform': r['Platform'],
            'Model': model,
            'BatchSize': batch_size,
            'InputDim': input_dim,
            'Format': r['Format'],
            'Precision': r['Precision'],
            'TotalTimeMean_ms': tt_mean,
            'TotalTimeStd_ms': tt_std,
            'TimePerEntryMean_ms': te_mean,
            'TimePerEntryStd_ms': te_std,
            'TimeMean_ms': te_mean,
            'TimeStd_ms': te_std,
            'MemoryMean_GB': m_mean,
            'MemoryStd_GB': m_std,
            'TotalTimeCompiledMean_ms': ttc_mean,
            'TotalTimeCompiledStd_ms': ttc_std,
            'TimePerEntryCompiledMean_ms': tec_mean,
            'TimePerEntryCompiledStd_ms': tec_std,
            'TimeCompiledMean_ms': tec_mean,
            'TimeCompiledStd_ms': tec_std,
            'MemoryCompiledMean_GB': mc_mean,
            'MemoryCompiledStd_GB': mc_std,
            'Speedup': speedup,
            'MemReduction': mem_reduction,
        }
        rows.append(row)

    with open(out_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[INFO] Benchmark results saved to: {out_path}")


def run_benchmark(device, dtype, matmul_precision='default', batch_size=128, input_dim=64,
                  model_type='mlp', use_compile=False, num_iters=None, warmup_iters=None,
                  pbar=None, format_label=""):
    clear_device_cache(device)
    times_entry = []
    times_total = []
    mems = []
    try:
        # Enable x64 mode when benchmarking float64, otherwise disable to prevent truncation to float32
        is_f64 = (dtype == jnp.float64)
        jax.config.update("jax_enable_x64", is_f64)

        if matmul_precision != 'default':
            jax.config.update("jax_default_matmul_precision", matmul_precision)
        else:
            jax.config.update("jax_default_matmul_precision", None)

        with jax.default_device(device):
            key1 = jax.random.PRNGKey(101)
            key2 = jax.random.PRNGKey(202)

            if model_type == 'mlp':
                layers = []
                # Deep MLP - 10 layers
                for _ in range(10):
                    layers.append(jax_stax.Dense(512))
                    layers.append(jax_stax.Relu())
                layers.append(jax_stax.Dense(10))
                _, _, kernel_fn = jax_stax.serial(*layers)

                x_1 = jax.random.normal(key1, (batch_size, input_dim), dtype=dtype)
                x_2 = jax.random.normal(key2, (batch_size, input_dim), dtype=dtype)

            elif model_type == 'cnn':
                spatial = input_dim
                _, _, kernel_fn = jax_stax.serial(
                    jax_stax.Conv(32, (3, 3), padding='SAME'),
                    jax_stax.Relu(),
                    jax_stax.Conv(64, (3, 3), padding='SAME'),
                    jax_stax.Relu(),
                    jax_stax.Conv(128, (3, 3), padding='SAME'),
                    jax_stax.Relu(),
                    jax_stax.AvgPool((2, 2)),
                    jax_stax.Flatten(),
                    jax_stax.Dense(10)
                )
                # NHWC format expected by Neural Tangents
                x_1 = jax.random.normal(key1, (batch_size, spatial, spatial, 3), dtype=dtype)
                x_2 = jax.random.normal(key2, (batch_size, spatial, spatial, 3), dtype=dtype)

            elif model_type == 'resnet':
                def WideResnetBlock_jax(channels, strides=(1, 1), channel_mismatch=False):
                    Main = jax_stax.serial(
                        jax_stax.Relu(), jax_stax.Conv(channels, (3, 3), strides, padding='SAME'),
                        jax_stax.Relu(), jax_stax.Conv(channels, (3, 3), padding='SAME'))
                    Shortcut = jax_stax.Identity() if not channel_mismatch else jax_stax.Conv(
                        channels, (3, 3), strides, padding='SAME')
                    return jax_stax.serial(jax_stax.FanOut(2),
                                           jax_stax.parallel(Main, Shortcut),
                                           jax_stax.FanInSum())

                def WideResnetGroup_jax(n, channels, strides=(1, 1)):
                    blocks = []
                    blocks += [WideResnetBlock_jax(channels, strides, channel_mismatch=True)]
                    for _ in range(n - 1):
                        blocks += [WideResnetBlock_jax(channels, (1, 1))]
                    return jax_stax.serial(*blocks)

                def WideResnet_jax(block_size, k, num_classes):
                    return jax_stax.serial(
                        jax_stax.Conv(16, (3, 3), padding='SAME'),
                        WideResnetGroup_jax(block_size, int(16 * k)),
                        WideResnetGroup_jax(block_size, int(32 * k), (2, 2)),
                        WideResnetGroup_jax(block_size, int(64 * k), (2, 2)),
                        jax_stax.AvgPool((8, 8)),
                        jax_stax.Flatten(),
                        jax_stax.Dense(num_classes, 1., 0.))

                _, _, kernel_fn = WideResnet_jax(block_size=1, k=1, num_classes=10)

                spatial = input_dim
                x_1 = jax.random.normal(key1, (batch_size, spatial, spatial, 3), dtype=dtype)
                x_2 = jax.random.normal(key2, (batch_size, spatial, spatial, 3), dtype=dtype)

            elif model_type == 'transformer':
                seq_len = input_dim
                _, _, kernel_fn = _build_transformer_jax(d_model=256, n_heads=8, n_layers=4, num_classes=10)
                x_1 = jax.random.normal(key1, (batch_size, seq_len, 64), dtype=dtype)
                x_2 = jax.random.normal(key2, (batch_size, seq_len, 64), dtype=dtype)

            def _raw_get_ntk(a, b):
                res = kernel_fn(a, b, get='ntk')
                if hasattr(res, 'ntk'):
                    return res.ntk
                return res

            if use_compile:
                try:
                    _get_ntk = jax.jit(_raw_get_ntk)
                except Exception as e:
                    if pbar is not None:
                        eff_i = num_iters if num_iters is not None else 20
                        pbar.update(eff_i)
                    return (f"Compilation Error: {e}", 0.0), (f"Compilation Error: {e}", 0.0), (0.0, 0.0)
            else:
                _get_ntk = _raw_get_ntk

            # Warmup
            if warmup_iters is None:
                warmup_iters = 1 if (device.platform == 'cpu' and model_type in ('cnn', 'resnet', 'transformer')) else 3
            if num_iters is None:
                num_iters = 5 if (device.platform == 'cpu' and model_type in ('cnn', 'resnet', 'transformer')) else 20

            for _ in range(warmup_iters):
                out = _get_ntk(x_1, x_2)
                if hasattr(out, 'block_until_ready'):
                    out.block_until_ready()

            reset_device_peak_mem(device)

            # Benchmark per-iteration timing & memory
            times_entry = []
            times_total = []
            mems = []
            entries = batch_size * batch_size

            for _ in range(num_iters):
                reset_device_peak_mem(device)

                t0 = time.perf_counter()
                out = _get_ntk(x_1, x_2)
                if hasattr(out, 'block_until_ready'):
                    out.block_until_ready()
                t1 = time.perf_counter()

                mem_gb = get_device_peak_mem_gb(device)
                mems.append(mem_gb)

                time_total_ms = (t1 - t0) * 1000.0
                time_entry_ms = time_total_ms / entries
                times_total.append(time_total_ms)
                times_entry.append(time_entry_ms)

                if pbar is not None:
                    pbar.update(1)
                    postfix = {
                        "prec": format_label,
                        "total_ms": f"{time_total_ms:.3f}",
                        "ms/entry": f"{time_entry_ms:.5f}"
                    }
                    if device.platform != 'cpu':
                        postfix["mem_gb"] = f"{mem_gb:.3f}"
                    pbar.set_postfix(postfix)

            time_entry_mean = float(np.mean(times_entry))
            time_entry_std = float(np.std(times_entry, ddof=1)) if len(times_entry) > 1 else 0.0

            time_total_mean = float(np.mean(times_total))
            time_total_std = float(np.std(times_total, ddof=1)) if len(times_total) > 1 else 0.0

            mem_mean = float(np.mean(mems)) if mems else 0.0
            mem_std = float(np.std(mems, ddof=1)) if len(mems) > 1 else 0.0

            return (time_entry_mean, time_entry_std), (time_total_mean, time_total_std), (mem_mean, mem_std)

    except RuntimeError as e:
        if pbar is not None:
            eff_i = num_iters if num_iters is not None else 20
            remaining = eff_i - len(times_entry)
            if remaining > 0:
                pbar.update(remaining)
        err_lower = str(e).lower()
        if "out of memory" in err_lower or "resourceexhausted" in err_lower:
            return ("OOM", 0.0), ("OOM", 0.0), (0.0, 0.0)
        else:
            return (f"Error: {e}", 0.0), (f"Error: {e}", 0.0), (0.0, 0.0)
    except Exception as e:
        if pbar is not None:
            eff_i = num_iters if num_iters is not None else 20
            remaining = eff_i - len(times_entry)
            if remaining > 0:
                pbar.update(remaining)
        err_lower = str(e).lower()
        if "out of memory" in err_lower or "resourceexhausted" in err_lower:
            return ("OOM", 0.0), ("OOM", 0.0), (0.0, 0.0)
        return (f"Error: {e}", 0.0), (f"Error: {e}", 0.0), (0.0, 0.0)
    finally:
        jax.config.update("jax_enable_x64", False)
        jax.config.update("jax_default_matmul_precision", None)
        clear_device_cache(device)


def main():
    parser = argparse.ArgumentParser(description='Run Google Neural Tangents (JAX) benchmarks.')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size for N_train and N_test')
    parser.add_argument('--input_dim', type=int, default=None, help='Input feature dimension, spatial size for CNNs, or sequence length for Transformers')
    parser.add_argument('--model', type=str, choices=['mlp', 'cnn', 'resnet', 'transformer'], default='mlp', help='Model architecture to benchmark')
    parser.add_argument('-n', '--num_iters', '--iters', type=int, default=None, dest='num_iters', help='Number of benchmark iterations')
    parser.add_argument('--warmup_iters', type=int, default=None, help='Number of warmup iterations')
    parser.add_argument('--skip_cpu', action='store_true', help='Skip CPU benchmarking')
    parser.add_argument('--compile', '--jit', action='store_true', dest='compile', help='Also run and compare with jax.jit compilation')
    parser.add_argument('--compile_only', '--jit_only', action='store_true', dest='compile_only', help='Only run jax.jit compiled benchmarks (skips uncompiled runs)')
    parser.add_argument('--precisions', nargs='+', type=str, default=['FP16', 'BF16', 'FP32', 'TF32', 'FP64'], help='Precisions to benchmark (choices: FP16, BF16, FP32, TF32, FP64)')
    parser.add_argument('-o', '--out', type=str, default=None, help='Path to output CSV file to save benchmark results')
    args = parser.parse_args()
    selected_precisions = {p.upper() for p in args.precisions}

    # Model-specific defaults if not explicitly provided (matches OPT2026 paper configs)
    if args.batch_size is None:
        if args.model == 'mlp':
            args.batch_size = 128
        elif args.model == 'transformer':
            args.batch_size = 16
        else:
            # cnn & resnet default to batch_size=4
            args.batch_size = 4
    if args.input_dim is None:
        if args.model == 'mlp':
            args.input_dim = 64
        else:
            # cnn & resnet default to 32x32 spatial; transformer defaults to seq_len=32
            args.input_dim = 32

    cpu_device = jax.devices('cpu')[0]

    gpu_device = None
    try:
        gpu_devices = jax.devices('gpu')
        if gpu_devices:
            gpu_device = gpu_devices[0]
            print(f"JAX GPU device is available: {get_device_name(gpu_device)}")
    except Exception:
        pass

    if gpu_device is None:
        print("JAX GPU device is not available (running with CPU backend).")

    # Note: Neural Tangents internally upcasts float16/bfloat16 inputs to float32
    # via `x.astype(jax.dtypes.canonicalize_dtype(jnp.float64))` in `_inputs_to_kernel`.
    # Therefore, FP16 and BF16 in Neural Tangents execute computation in float32 precision.
    # float64 requires dynamic toggling of jax_enable_x64 (otherwise JAX silently truncates to float32).
    configs = [
        cfg for cfg in [
            {'format': 'FP', 'precision': 16, 'dtype': jnp.float16, 'matmul_precision': 'default'},
            {'format': 'FP', 'precision': 32, 'dtype': jnp.float32, 'matmul_precision': 'default'},
            {'format': 'FP', 'precision': 64, 'dtype': jnp.float64, 'matmul_precision': 'default'},
        ]
        if f"{cfg['format']}{cfg['precision']}" in selected_precisions
    ]

    gpu_configs = [
        cfg for cfg in [
            {'format': 'FP', 'precision': 16, 'dtype': jnp.float16, 'matmul_precision': 'default'},
            {'format': 'BF', 'precision': 16, 'dtype': jnp.bfloat16, 'matmul_precision': 'default'},
            {'format': 'FP', 'precision': 32, 'dtype': jnp.float32, 'matmul_precision': 'highest'},
            {'format': 'TF', 'precision': 32, 'dtype': jnp.float32, 'matmul_precision': 'tensorfloat32'},
            {'format': 'FP', 'precision': 64, 'dtype': jnp.float64, 'matmul_precision': 'default'},
        ]
        if f"{cfg['format']}{cfg['precision']}" in selected_precisions
    ]

    results = []

    if not args.skip_cpu:
        eff_iters = args.num_iters if args.num_iters is not None else (5 if args.model in ('cnn', 'resnet', 'transformer') else 20)
        run_uncompiled = not args.compile_only
        run_compiled = args.compile or args.compile_only
        runs_per_config = (1 if run_uncompiled else 0) + (1 if run_compiled else 0)
        total_cpu_iters = len(configs) * eff_iters * runs_per_config
        if args.compile_only:
            format_info = f"{eff_iters} iters (jax.jit only)"
        elif args.compile:
            format_info = f"{eff_iters} iters x 2 (uncompiled + jax.jit)"
        else:
            format_info = f"{eff_iters} iters"
        print(f"Running benchmarks for CPU... (model={args.model}, batch_size={args.batch_size}, input_dim={args.input_dim}, {format_info})")
        with tqdm(total=total_cpu_iters, desc="Benchmarking CPU", unit="iter") as pbar:
            for cfg in configs:
                label = f"{cfg['format']}{cfg['precision']}"

                res_entry, res_total, mem = None, None, None
                if run_uncompiled:
                    clear_device_cache(cpu_device)
                    uncomp_desc = f"CPU ({label} uncompiled)" if args.compile else f"CPU ({label})"
                    pbar.set_description(uncomp_desc)
                    res_entry, res_total, mem = run_benchmark(
                        cpu_device, cfg['dtype'], cfg['matmul_precision'],
                        args.batch_size, args.input_dim, args.model,
                        use_compile=False, num_iters=args.num_iters, warmup_iters=args.warmup_iters,
                        pbar=pbar, format_label=label
                    )
                    clear_device_cache(cpu_device)

                res_entry_compiled, res_total_compiled, mem_compiled = None, None, None
                if run_compiled:
                    clear_device_cache(cpu_device)
                    pbar.set_description(f"CPU ({label} jax.jit)")
                    res_entry_compiled, res_total_compiled, mem_compiled = run_benchmark(
                        cpu_device, cfg['dtype'], cfg['matmul_precision'],
                        args.batch_size, args.input_dim, args.model,
                        use_compile=True, num_iters=args.num_iters, warmup_iters=args.warmup_iters,
                        pbar=pbar, format_label=f"{label}-jit"
                    )
                    clear_device_cache(cpu_device)

                results.append({
                    'Platform': 'CPU',
                    'Format': cfg['format'],
                    'Precision': cfg['precision'],
                    'TimeEntry': res_entry,
                    'TimeTotal': res_total,
                    'Memory': mem,
                    'TimeEntryCompiled': res_entry_compiled,
                    'TimeTotalCompiled': res_total_compiled,
                    'MemoryCompiled': mem_compiled
                })

    if gpu_device is not None:
        gpu_name = get_device_name(gpu_device)
        eff_iters = args.num_iters if args.num_iters is not None else 20
        run_uncompiled = not args.compile_only
        run_compiled = args.compile or args.compile_only
        runs_per_config = (1 if run_uncompiled else 0) + (1 if run_compiled else 0)
        total_gpu_iters = len(gpu_configs) * eff_iters * runs_per_config
        if args.compile_only:
            format_info = f"{eff_iters} iters (jax.jit only)"
        elif args.compile:
            format_info = f"{eff_iters} iters x 2 (uncompiled + jax.jit)"
        else:
            format_info = f"{eff_iters} iters"
        print(f"Running benchmarks for {gpu_name}... (model={args.model}, batch_size={args.batch_size}, input_dim={args.input_dim}, {format_info})")
        with tqdm(total=total_gpu_iters, desc=f"Benchmarking {gpu_name}", unit="iter") as pbar:
            for cfg in gpu_configs:
                label = f"{cfg['format']}{cfg['precision']}"

                # Uncompiled benchmark
                res_entry, res_total, mem = None, None, None
                if run_uncompiled:
                    clear_device_cache(gpu_device)
                    uncomp_desc = f"{gpu_name} ({label} uncompiled)" if args.compile else f"{gpu_name} ({label})"
                    pbar.set_description(uncomp_desc)
                    res_entry, res_total, mem = run_benchmark(
                        gpu_device, cfg['dtype'], cfg['matmul_precision'],
                        args.batch_size, args.input_dim, args.model,
                        use_compile=False, num_iters=args.num_iters, warmup_iters=args.warmup_iters,
                        pbar=pbar, format_label=label
                    )
                    clear_device_cache(gpu_device)

                # Compiled benchmark if requested
                res_entry_compiled, res_total_compiled, mem_compiled = None, None, None
                if run_compiled:
                    clear_device_cache(gpu_device)
                    pbar.set_description(f"{gpu_name} ({label} jax.jit)")
                    res_entry_compiled, res_total_compiled, mem_compiled = run_benchmark(
                        gpu_device, cfg['dtype'], cfg['matmul_precision'],
                        args.batch_size, args.input_dim, args.model,
                        use_compile=True, num_iters=args.num_iters, warmup_iters=args.warmup_iters,
                        pbar=pbar, format_label=f"{label}-jit"
                    )
                    clear_device_cache(gpu_device)

                results.append({
                    'Platform': gpu_name,
                    'Format': cfg['format'],
                    'Precision': cfg['precision'],
                    'TimeEntry': res_entry,
                    'TimeTotal': res_total,
                    'Memory': mem,
                    'TimeEntryCompiled': res_entry_compiled,
                    'TimeTotalCompiled': res_total_compiled,
                    'MemoryCompiled': mem_compiled
                })

    if not results:
        print("No benchmarks were run.")
        return

    # Calculate size of Platform name for table formatting
    platform_width = max(20, max(len(r['Platform']) for r in results))

    def format_stat(val, prec=6):
        if isinstance(val, (tuple, list)):
            mean, std = val
            if isinstance(mean, (float, int)) and isinstance(std, (float, int)):
                return f"{mean:.{prec}f} ± {std:.{prec}f}"
            return str(mean)
        if isinstance(val, (float, int)):
            return f"{val:.{prec}f}"
        return str(val)

    def get_mean(val):
        if isinstance(val, (tuple, list)):
            return val[0]
        return val

    print(f"\n--- Neural Tangents Performance Table ({args.model.upper()}) ---")

    if args.compile_only:
        print(f"| {'Platform':<{platform_width}} | {'Format':<6} | {'Prec':<4} | {'Compiled Total (ms)':<24} | {'Compiled/entry (ms)':<24} | {'Memory (GB)':<16} |")
        print(f"| :{'-'*(platform_width-1)} | :{'-'*5} | :{'-'*3} | :{'-'*23} | :{'-'*23} | :{'-'*15} |")
    elif args.compile:
        # Grouped Header with Mean ± Std
        print(f"| {'Platform':<{platform_width}} | {'Format':<6} | {'Prec':<4} | {'Uncomp Total (ms)':<22} | {'Uncomp/entry (ms)':<22} | {'(GB)':<14} | {'Comp Total (ms)':<22} | {'Comp/entry (ms)':<22} | {'(GB)':<14} | {'Speedup':<8} | {'Mem Reduct':<10} |")
        print(f"| :{'-'*(platform_width-1)} | :{'-'*5} | :{'-'*3} | :{'-'*21} | :{'-'*21} | :{'-'*13} | :{'-'*21} | :{'-'*21} | :{'-'*13} | :{'-'*7} | :{'-'*9} |")
    else:
        # Standard Header with Mean ± Std
        print(f"| {'Platform':<{platform_width}} | {'Format':<6} | {'Prec':<4} | {'Total Time (ms)':<24} | {'ms / entry':<24} | {'Memory (GB)':<16} |")
        print(f"| :{'-'*(platform_width-1)} | :{'-'*5} | :{'-'*3} | :{'-'*23} | :{'-'*23} | :{'-'*15} |")

    current_platform = None
    for r in results:
        # Platform display optimization
        plat_display = r['Platform'] if r['Platform'] != current_platform else ""
        if r['Platform'] != current_platform and current_platform is not None:
            if args.compile_only:
                print(f"| {'-'*platform_width} | {'-'*6} | {'-'*4} | {'-'*24} | {'-'*24} | {'-'*16} |")
            elif args.compile:
                print(f"| {'-'*platform_width} | {'-'*6} | {'-'*4} | {'-'*22} | {'-'*22} | {'-'*14} | {'-'*22} | {'-'*22} | {'-'*14} | {'-'*8} | {'-'*10} |")
            else:
                print(f"| {'-'*platform_width} | {'-'*6} | {'-'*4} | {'-'*24} | {'-'*24} | {'-'*16} |")

        total_time_str = format_stat(r['TimeTotal'], prec=4)
        entry_time_str = format_stat(r['TimeEntry'], prec=6)
        mem_str = format_stat(r['Memory'], prec=3)

        if args.compile_only:
            comp_total_time_str = format_stat(r['TimeTotalCompiled'], prec=4)
            comp_entry_time_str = format_stat(r['TimeEntryCompiled'], prec=6)
            mem_comp_str = format_stat(r['MemoryCompiled'], prec=3)
            print(f"| {plat_display:<{platform_width}} | {r['Format']:<6} | {r['Precision']:<4} | {comp_total_time_str:<24} | {comp_entry_time_str:<24} | {mem_comp_str:<16} |")
        elif args.compile:
            if r.get('TimeTotalCompiled') is not None or r.get('TimeEntryCompiled') is not None:
                comp_total_time_str = format_stat(r['TimeTotalCompiled'], prec=4)
                comp_entry_time_str = format_stat(r['TimeEntryCompiled'], prec=6)
                mem_comp_str = format_stat(r['MemoryCompiled'], prec=3)
                speedup = "--"
                mem_reduction = "--"
                t_uncomp = get_mean(r['TimeTotal'])
                t_comp = get_mean(r['TimeTotalCompiled'])
                if isinstance(t_uncomp, (float, int)) and isinstance(t_comp, (float, int)) and t_comp > 0:
                    speedup = f"{t_uncomp / t_comp:.2f}x"

                m_uncomp = get_mean(r['Memory'])
                m_comp = get_mean(r['MemoryCompiled'])
                if isinstance(m_uncomp, (float, int)) and isinstance(m_comp, (float, int)) and m_comp > 0 and m_uncomp > 0:
                    mem_reduction = f"{m_uncomp / m_comp:.2f}x"

                print(f"| {plat_display:<{platform_width}} | {r['Format']:<6} | {r['Precision']:<4} | {total_time_str:<22} | {entry_time_str:<22} | {mem_str:<14} | {comp_total_time_str:<22} | {comp_entry_time_str:<22} | {mem_comp_str:<14} | {speedup:<8} | {mem_reduction:<10} |")
            else:
                print(f"| {plat_display:<{platform_width}} | {r['Format']:<6} | {r['Precision']:<4} | {total_time_str:<22} | {entry_time_str:<22} | {mem_str:<14} | {'N/A':<22} | {'N/A':<22} | {'N/A':<14} | {'--':<8} | {'--':<10} |")
        else:
            print(f"| {plat_display:<{platform_width}} | {r['Format']:<6} | {r['Precision']:<4} | {total_time_str:<24} | {entry_time_str:<24} | {mem_str:<16} |")

        current_platform = r['Platform']

    if args.out:
        save_results_to_csv(args.out, results, 'NeuralTangents', args.model, args.batch_size, args.input_dim)


if __name__ == "__main__":
    main()
