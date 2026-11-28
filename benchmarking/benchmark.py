import os
import sys
import gc
import time
import csv
import logging
import warnings
import numpy as np
import torch
import torch.nn as nn
import torchtangents as tt
from torchtangents import stax
import argparse
from tqdm import tqdm


# Set stdout encoding to utf-8 for proper +/- symbol rendering across OSes
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Suppress internal PyTorch Inductor / compiler deprecation warnings and sympy range fallbacks
warnings.filterwarnings('ignore', category=FutureWarning, module=r'.*torch\._inductor.*')
warnings.filterwarnings('ignore', category=FutureWarning, message=r'.*torch\._prims_common\.check.*')
logging.getLogger("torch.utils._sympy.interp").setLevel(logging.ERROR)
logging.getLogger("torch.utils._sympy").setLevel(logging.ERROR)

torch._dynamo.config.cache_size_limit = 64  # Allow more metadata variants


def clear_cuda_cache(device=None):
    """Thoroughly free Python garbage, flush CUDA memory allocator cache, and reset peak stats."""
    gc.collect()
    if torch.cuda.is_available():
        if device is not None and getattr(device, 'type', None) == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.reset_peak_memory_stats(device)
        else:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.reset_peak_memory_stats()


def _build_transformer_tt(d_model=256, n_heads=8, n_layers=4, num_classes=10):
    def TransformerBlock_tt():
        AttnBranch = stax.Sequential(
            stax.LayerNorm(axis=-1, channel_axis=-1),
            stax.GlobalSelfAttention(
                n_chan_out=d_model,
                n_chan_key=d_model,
                n_chan_val=d_model,
                n_heads=n_heads,
                channel_axis=-1,
            ),
            stax.Linear(d_model, channel_axis=-1),
        )
        AttnRes = stax.Sequential(
            stax.FanOut(2),
            stax.parallel(AttnBranch, stax.Identity()),
            stax.FanInSum(),
        )
        MlpBranch = stax.Sequential(
            stax.LayerNorm(axis=-1, channel_axis=-1),
            stax.Linear(2 * d_model, channel_axis=-1),
            stax.GeLU(),
            stax.Linear(d_model, channel_axis=-1),
        )
        MlpRes = stax.Sequential(
            stax.FanOut(2),
            stax.parallel(MlpBranch, stax.Identity()),
            stax.FanInSum(),
        )
        return stax.Sequential(AttnRes, MlpRes)

    blocks = [stax.Linear(d_model, channel_axis=-1)]
    for _ in range(n_layers):
        blocks.append(TransformerBlock_tt())
    blocks.extend([
        stax.LayerNorm(axis=-1, channel_axis=-1),
        stax.GlobalAvgPool(channel_axis=-1),
        stax.Linear(num_classes, channel_axis=-1),
    ])
    return stax.Sequential(*blocks)


def run_benchmark(device, dtype, use_tf32=False, batch_size=128, input_dim=64, model_type='mlp', use_compile=False, num_iters=None, warmup_iters=None, pbar=None, format_label=""):
    clear_cuda_cache(device)
    times_entry = []
    times_total = []
    mems = []
    try:
        if device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = use_tf32
            torch.backends.cudnn.allow_tf32 = use_tf32
            if hasattr(torch, 'set_float32_matmul_precision'):
                torch.set_float32_matmul_precision('high' if use_tf32 else 'highest')

        if model_type == 'mlp':
            layers = []
            # Deep MLP - 10 layers
            for _ in range(10):
                layers.append(stax.Linear(512))
                layers.append(stax.ReLU())
            layers.append(stax.Linear(10))
            tt_model = stax.Sequential(*layers)

            x_1 = torch.randn(batch_size, input_dim, device=device, dtype=dtype)
            x_2 = torch.randn(batch_size, input_dim, device=device, dtype=dtype)

        elif model_type == 'cnn':
            # Deep CNN
            spatial = input_dim
            tt_model = stax.Sequential(
                stax.Conv(32, (3, 3), padding='SAME'),
                stax.ReLU(),
                stax.Conv(64, (3, 3), padding='SAME'),
                stax.ReLU(),
                stax.Conv(128, (3, 3), padding='SAME'),
                stax.ReLU(),
                stax.AvgPool((2, 2)),
                stax.Flatten(),
                stax.Linear(10)
            )
            x_1 = torch.randn(batch_size, 3, spatial, spatial, device=device, dtype=dtype)
            x_2 = torch.randn(batch_size, 3, spatial, spatial, device=device, dtype=dtype)

        elif model_type == 'resnet':
            def WideResnetBlock_tt(channels, strides=(1, 1), channel_mismatch=False):
                Main = stax.Sequential(
                    stax.ReLU(), stax.Conv(channels, (3, 3), strides, padding='SAME'),
                    stax.ReLU(), stax.Conv(channels, (3, 3), padding='SAME'))
                Shortcut = stax.Identity() if not channel_mismatch else stax.Conv(
                    channels, (3, 3), strides, padding='SAME')
                return stax.Sequential(stax.FanOut(2),
                                       stax.parallel(Main, Shortcut),
                                       stax.FanInSum())

            def WideResnetGroup_tt(n, channels, strides=(1, 1)):
                blocks = []
                blocks += [WideResnetBlock_tt(channels, strides, channel_mismatch=True)]
                for _ in range(n - 1):
                    blocks += [WideResnetBlock_tt(channels, (1, 1))]
                return stax.Sequential(*blocks)

            def WideResnet_tt(block_size, k, num_classes):
                return stax.Sequential(
                    stax.Conv(16, (3, 3), padding='SAME'),
                    WideResnetGroup_tt(block_size, int(16 * k)),
                    WideResnetGroup_tt(block_size, int(32 * k), (2, 2)),
                    WideResnetGroup_tt(block_size, int(64 * k), (2, 2)),
                    stax.AvgPool((8, 8)),
                    stax.Flatten(),
                    stax.Linear(num_classes, 1., 0.))

            tt_model = WideResnet_tt(block_size=1, k=1, num_classes=10)

            spatial = input_dim
            x_1 = torch.randn(batch_size, 3, spatial, spatial, device=device, dtype=dtype)
            x_2 = torch.randn(batch_size, 3, spatial, spatial, device=device, dtype=dtype)

        elif model_type == 'transformer':
            seq_len = input_dim
            tt_model = _build_transformer_tt(d_model=256, n_heads=8, n_layers=4, num_classes=10)
            x_1 = torch.randn(batch_size, seq_len, 64, device=device, dtype=dtype)
            x_2 = torch.randn(batch_size, seq_len, 64, device=device, dtype=dtype)

        def _get_ntk(a, b):
            # In TorchTangents stax, the module is directly callable to compute kernels
            return tt_model(a, b, get=('ntk',)).ntk

        if use_compile:
            try:
                # Populate static shape caches eagerly once so torch._dynamo traces a pure read-only graph
                with torch.no_grad():
                    _ = _get_ntk(x_1, x_2)
                # 'max-autotune' requires Triton, which is often missing on Windows
                # We catch the error to provide a clear explanation.
                _get_ntk = torch.compile(_get_ntk, mode="max-autotune", dynamic=False)
            except Exception as e:
                if pbar is not None:
                    eff_i = num_iters if num_iters is not None else 20
                    pbar.update(eff_i)
                return (f"Compilation Error: {e}", 0.0), (f"Compilation Error: {e}", 0.0), (0.0, 0.0)

        # Warmup
        if warmup_iters is None:
            warmup_iters = 1 if (device.type == 'cpu' and model_type in ('cnn', 'resnet', 'transformer')) else 3
        if num_iters is None:
            num_iters = 5 if (device.type == 'cpu' and model_type in ('cnn', 'resnet', 'transformer')) else 20
        for _ in range(warmup_iters):
            _ = _get_ntk(x_1, x_2)

        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        # Benchmark per-iteration timing & memory
        times_entry = []
        times_total = []
        mems = []
        entries = batch_size * batch_size

        for _ in range(num_iters):
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)

            t0 = time.perf_counter()
            _ = _get_ntk(x_1, x_2)

            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                mems.append(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
            else:
                mems.append(0.0)

            t1 = time.perf_counter()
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
                if device.type == 'cuda':
                    postfix["mem_gb"] = f"{mems[-1]:.3f}"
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
        if use_compile:
            try:
                torch._dynamo.reset()
            except Exception:
                pass
        if "out of memory" in str(e).lower():
            return ("OOM", 0.0), ("OOM", 0.0), (0.0, 0.0)
        else:
            return (f"Error: {e}", 0.0), (f"Error: {e}", 0.0), (0.0, 0.0)
    except Exception as e:
        if pbar is not None:
            eff_i = num_iters if num_iters is not None else 20
            remaining = eff_i - len(times_entry)
            if remaining > 0:
                pbar.update(remaining)
        if use_compile:
            try:
                torch._dynamo.reset()
            except Exception:
                pass
        return (f"Error: {e}", 0.0), (f"Error: {e}", 0.0), (0.0, 0.0)
    finally:
        clear_cuda_cache(device)


def save_results_to_csv(out_path, results, framework, model, batch_size, input_dim):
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


def main():
    parser = argparse.ArgumentParser(description='Run TorchTangents benchmarks.')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size for N_train and N_test')
    parser.add_argument('--input_dim', type=int, default=None, help='Input feature dimension, spatial size for CNNs, or sequence length for Transformers')
    parser.add_argument('--model', type=str, choices=['mlp', 'cnn', 'resnet', 'transformer'], default='mlp', help='Model architecture to benchmark')
    parser.add_argument('-n', '--num_iters', '--iters', type=int, default=None, dest='num_iters', help='Number of benchmark iterations')
    parser.add_argument('--warmup_iters', type=int, default=None, help='Number of warmup iterations')
    parser.add_argument('--skip_cpu', action='store_true', help='Skip CPU benchmarking')
    parser.add_argument('--compile', action='store_true', help='Also run and compare with torch.compile using max-autotune (can be slow to compile on first run)')
    parser.add_argument('--compile_only', action='store_true', help='Only run torch.compile benchmarks (skips uncompiled runs)')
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

    devices = [torch.device('cpu')]
    if torch.cuda.is_available():
        devices.append(torch.device('cuda'))
        print(f"CUDA is available. GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA is not available.")

    configs = [
        cfg for cfg in [
            {'format': 'FP', 'precision': 16, 'dtype': torch.float16, 'tf32': False},
            {'format': 'FP', 'precision': 32, 'dtype': torch.float32, 'tf32': False},
            {'format': 'FP', 'precision': 64, 'dtype': torch.float64, 'tf32': False},
        ]
        if f"{cfg['format']}{cfg['precision']}" in selected_precisions
    ]

    cuda_configs = [
        cfg for cfg in [
            {'format': 'FP', 'precision': 16, 'dtype': torch.float16, 'tf32': False},
            {'format': 'BF', 'precision': 16, 'dtype': torch.bfloat16, 'tf32': False},
            {'format': 'FP', 'precision': 32, 'dtype': torch.float32, 'tf32': False},
            {'format': 'TF', 'precision': 32, 'dtype': torch.float32, 'tf32': True},
            {'format': 'FP', 'precision': 64, 'dtype': torch.float64, 'tf32': False},
        ]
        if f"{cfg['format']}{cfg['precision']}" in selected_precisions
    ]

    results = []

    if not args.skip_cpu and not args.compile_only:
        eff_iters = args.num_iters if args.num_iters is not None else (5 if args.model in ('cnn', 'resnet', 'transformer') else 20)
        total_cpu_iters = len(configs) * eff_iters
        print(f"Running benchmarks for CPU... (model={args.model}, batch_size={args.batch_size}, input_dim={args.input_dim}, iters={eff_iters})")
        with tqdm(total=total_cpu_iters, desc="Benchmarking CPU", unit="iter") as pbar:
            for cfg in configs:
                label = f"{cfg['format']}{cfg['precision']}"
                pbar.set_description(f"CPU ({label})")
                res_entry, res_total, mem = run_benchmark(
                    torch.device('cpu'), cfg['dtype'], cfg['tf32'],
                    args.batch_size, args.input_dim, args.model,
                    num_iters=args.num_iters, warmup_iters=args.warmup_iters,
                    pbar=pbar, format_label=label
                )
                results.append({
                    'Platform': 'CPU',
                    'Format': cfg['format'],
                    'Precision': cfg['precision'],
                    'TimeEntry': res_entry,
                    'TimeTotal': res_total,
                    'Memory': mem,
                    'TimeEntryCompiled': None,
                    'TimeTotalCompiled': None,
                    'MemoryCompiled': None
                })

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        eff_iters = args.num_iters if args.num_iters is not None else 20
        valid_cuda_configs = [
            cfg for cfg in cuda_configs
            if not (cfg['dtype'] == torch.bfloat16 and not torch.cuda.is_bf16_supported())
        ]
        run_uncompiled = not args.compile_only
        run_compiled = args.compile or args.compile_only
        runs_per_config = (1 if run_uncompiled else 0) + (1 if run_compiled else 0)
        total_cuda_iters = len(valid_cuda_configs) * eff_iters * runs_per_config

        if args.compile_only:
            format_info = f"{eff_iters} iters (torch.compile only)"
        elif args.compile:
            format_info = f"{eff_iters} iters x 2 (uncompiled + compiled)"
        else:
            format_info = f"{eff_iters} iters"

        print(f"Running benchmarks for {gpu_name}... (model={args.model}, batch_size={args.batch_size}, input_dim={args.input_dim}, {format_info})")
        with tqdm(total=total_cuda_iters, desc=f"Benchmarking {gpu_name}", unit="iter") as pbar:
            for cfg in valid_cuda_configs:
                label = f"{cfg['format']}{cfg['precision']}"

                # Uncompiled benchmark
                res_entry, res_total, mem = None, None, None
                if run_uncompiled:
                    clear_cuda_cache(torch.device('cuda'))
                    uncomp_desc = f"{gpu_name} ({label} uncompiled)" if args.compile else f"{gpu_name} ({label})"
                    pbar.set_description(uncomp_desc)
                    res_entry, res_total, mem = run_benchmark(
                        torch.device('cuda'), cfg['dtype'], cfg['tf32'],
                        args.batch_size, args.input_dim, args.model,
                        use_compile=False, num_iters=args.num_iters, warmup_iters=args.warmup_iters,
                        pbar=pbar, format_label=label
                    )
                    clear_cuda_cache(torch.device('cuda'))

                # Compiled benchmark if requested
                res_entry_comp, res_total_comp, mem_comp = None, None, None
                if run_compiled:
                    clear_cuda_cache(torch.device('cuda'))
                    comp_desc = f"{gpu_name} ({label} compiled)"
                    pbar.set_description(comp_desc)
                    res_entry_comp, res_total_comp, mem_comp = run_benchmark(
                        torch.device('cuda'), cfg['dtype'], cfg['tf32'],
                        args.batch_size, args.input_dim, args.model,
                        use_compile=True, num_iters=args.num_iters, warmup_iters=args.warmup_iters,
                        pbar=pbar, format_label=f"{label}-comp"
                    )
                    clear_cuda_cache(torch.device('cuda'))

                results.append({
                    'Platform': gpu_name,
                    'Format': cfg['format'],
                    'Precision': cfg['precision'],
                    'TimeEntry': res_entry,
                    'TimeTotal': res_total,
                    'Memory': mem,
                    'TimeEntryCompiled': res_entry_comp,
                    'TimeTotalCompiled': res_total_comp,
                    'MemoryCompiled': mem_comp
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

    print(f"\n--- Performance Table ({args.model.upper()}) ---")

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
                # Fallback for CPU or cases where compiled failed/was skipped
                print(f"| {plat_display:<{platform_width}} | {r['Format']:<6} | {r['Precision']:<4} | {total_time_str:<22} | {entry_time_str:<22} | {mem_str:<14} | {'N/A':<22} | {'N/A':<22} | {'N/A':<14} | {'--':<8} | {'--':<10} |")
        else:
            print(f"| {plat_display:<{platform_width}} | {r['Format']:<6} | {r['Precision']:<4} | {total_time_str:<24} | {entry_time_str:<24} | {mem_str:<16} |")

        current_platform = r['Platform']

    if args.out:
        save_results_to_csv(args.out, results, 'TorchTangents', args.model, args.batch_size, args.input_dim)


if __name__ == "__main__":
    main()
