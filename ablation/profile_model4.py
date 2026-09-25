import argparse
import importlib
import os
import sys
import time
import types
from collections import OrderedDict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ["CUDA_VISIBLE_DEVICES"] = "7"

torch = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Profile params, FLOPs, inference time, and GPU memory for model.Network."
    )
    parser.add_argument("--model-module", default="ablation.model4", help="Python module that contains the model.")
    parser.add_argument("--model-class", default="Network", help="Model class name in --model-module.")
    parser.add_argument("--checkpoint", default="", help="Optional checkpoint path.")
    parser.add_argument("--num-points", type=int, default=2048, help="Input point number for x_part.")
    parser.add_argument("--image-size", type=int, default=224, help="Square image size for view input.")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup forward passes before timing.")
    parser.add_argument("--iters", type=int, default=100, help="Timed forward passes.")
    parser.add_argument("--train-warmup", type=int, default=5, help="Warmup training steps before timing.")
    parser.add_argument("--train-iters", type=int, default=20, help="Timed training steps.")
    parser.add_argument("--skip-training", action="store_true", help="Skip training-step profiling.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Profiling device. auto uses CUDA when available. this model's DGCNN forward path expects CUDA.",
    )
    parser.add_argument(
        "--flops-backend",
        default="profiler",
        choices=["profiler", "thop", "none"],
        help="FLOPs backend. profiler is dependency-free; thop requires pip package thop.",
    )
    return parser.parse_args()


def format_count(value):
    if value is None:
        return "N/A"
    units = [("", 1), ("K", 1e3), ("M", 1e6), ("G", 1e9), ("T", 1e12)]
    abs_value = abs(float(value))
    suffix, scale = units[0]
    for unit_suffix, unit_scale in units:
        if abs_value >= unit_scale:
            suffix, scale = unit_suffix, unit_scale
    return f"{value / scale:.3f}{suffix}"


def format_bytes(value):
    if value is None:
        return "N/A"
    units = [("B", 1), ("KB", 1024), ("MB", 1024 ** 2), ("GB", 1024 ** 3)]
    abs_value = abs(float(value))
    suffix, scale = units[0]
    for unit_suffix, unit_scale in units:
        if abs_value >= unit_scale:
            suffix, scale = unit_suffix, unit_scale
    return f"{value / scale:.3f} {suffix}"


def build_model(module_name, class_name, device):
    module = importlib.import_module(module_name)
    model_cls = getattr(module, class_name)
    model = model_cls().to(device)
    model.eval()
    return model


def install_cpu_utils_shim():
    utils_shim = types.ModuleType("utils")

    def farthest_point_sample(*_args, **_kwargs):
        raise RuntimeError("farthest_point_sample needs CUDA; CPU forward is skipped by this profiler.")

    utils_shim.farthest_point_sample = farthest_point_sample
    sys.modules.setdefault("utils", utils_shim)
    sys.modules.setdefault("decoder.utils.utils", utils_shim)


def extract_state_dict(checkpoint):
    for key in ("model_state_dict", "model", "state_dict"):
        if isinstance(checkpoint, dict) and key in checkpoint:
            return checkpoint[key]
    return checkpoint


def normalize_state_dict_keys(state_dict):
    normalized = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        normalized[key] = value
    return normalized


def load_checkpoint(model, checkpoint_path, device):
    if not checkpoint_path:
        return
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = normalize_state_dict_keys(extract_state_dict(checkpoint))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Checkpoint: {checkpoint_path}")
    if missing:
        print(f"  missing keys: {len(missing)}")
    if unexpected:
        print(f"  unexpected keys: {len(unexpected)}")


def count_parameters(model):
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total, trainable


def zero_model_grad(model):
    try:
        model.zero_grad(set_to_none=True)
    except TypeError:
        model.zero_grad()


def tensor_tree_loss(outputs):
    if torch.is_tensor(outputs):
        if outputs.is_floating_point():
            return outputs.float().sum()
        return None
    if isinstance(outputs, (tuple, list)):
        losses = [tensor_tree_loss(output) for output in outputs]
        losses = [loss for loss in losses if loss is not None]
        if losses:
            return sum(losses)
    if isinstance(outputs, dict):
        losses = [tensor_tree_loss(output) for output in outputs.values()]
        losses = [loss for loss in losses if loss is not None]
        if losses:
            return sum(losses)
    return None


def tensor_tree_mean_square_loss(outputs):
    if torch.is_tensor(outputs):
        if outputs.is_floating_point():
            return outputs.float().pow(2).mean()
        return None
    if isinstance(outputs, (tuple, list)):
        losses = [tensor_tree_mean_square_loss(output) for output in outputs]
        losses = [loss for loss in losses if loss is not None]
        if losses:
            return sum(losses)
    if isinstance(outputs, dict):
        losses = [tensor_tree_mean_square_loss(output) for output in outputs.values()]
        losses = [loss for loss in losses if loss is not None]
        if losses:
            return sum(losses)
    return None


def count_used_parameters(model, inputs, device):
    zero_model_grad(model)
    try:
        with torch.enable_grad():
            outputs = run_once(model, inputs)
            loss = tensor_tree_loss(outputs)
            if loss is None:
                return None, "no floating-point tensor output was found for backward."
            loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize()

        all_params = 0
        trainable_params = 0
        used_params = 0
        used_trainable_params = 0
        unused_params = 0
        unused_names = []

        for name, param in model.named_parameters():
            numel = param.numel()
            all_params += numel
            if param.requires_grad:
                trainable_params += numel

            if param.grad is not None:
                used_params += numel
                if param.requires_grad:
                    used_trainable_params += numel
            else:
                unused_params += numel
                unused_names.append(name)

        return {
            "all": all_params,
            "trainable": trainable_params,
            "used": used_params,
            "used_trainable": used_trainable_params,
            "unused": unused_params,
            "unused_names": unused_names,
        }, "used parameters are counted by grad is not None after one forward/backward."
    except Exception as exc:
        return None, f"used-parameter backward check failed: {exc}"
    finally:
        zero_model_grad(model)
        if device.type == "cuda":
            torch.cuda.empty_cache()


def make_inputs(args, device):
    x_part = torch.randn(args.batch_size, 3, args.num_points, device=device)
    view = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=device)
    return x_part, view


def run_once(model, inputs):
    return model(*inputs)


def optimizer_zero_grad(optimizer):
    try:
        optimizer.zero_grad(set_to_none=True)
    except TypeError:
        optimizer.zero_grad()


def make_training_optimizer(model):
    return torch.optim.Adam(
        filter(lambda param: param.requires_grad, model.parameters()),
        lr=0.0,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )


def training_step(model, inputs, optimizer):
    model.train()
    optimizer_zero_grad(optimizer)
    outputs = run_once(model, inputs)
    loss = tensor_tree_mean_square_loss(outputs)
    if loss is None:
        raise RuntimeError("no floating-point tensor output was found for training loss.")
    loss.backward()
    optimizer.step()
    return loss


def profile_flops_with_profiler(model, inputs, device):
    if not hasattr(torch, "profiler"):
        return None, "torch.profiler is not available in this PyTorch version."

    try:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.no_grad():
            with torch.profiler.profile(
                    activities=activities,
                    with_flops=True,
                    record_shapes=False,
                    profile_memory=False,
            ) as prof:
                model(*inputs)
                if device.type == "cuda":
                    torch.cuda.synchronize()
        flops = sum(getattr(event, "flops", 0) or 0 for event in prof.key_averages())
        if flops == 0:
            return None, "profiler returned 0 FLOPs; this PyTorch build may not support FLOPs counting."
        return flops, "PyTorch profiler FLOPs; custom CUDA ops and unsupported ops may be omitted."
    except Exception as exc:
        return None, f"profiler FLOPs failed: {exc}"


def profile_flops_with_thop(model, inputs):
    try:
        from thop import profile
    except ImportError:
        return None, "thop is not installed. Install it with: pip install thop"

    try:
        macs, _ = profile(model, inputs=inputs, verbose=False)
        return 2 * macs, "THOP estimate: FLOPs are reported as 2 x MACs; unsupported custom ops may be omitted."
    except Exception as exc:
        return None, f"THOP FLOPs failed: {exc}"


def profile_flops(model, inputs, device, backend):
    if backend == "none":
        return None, "FLOPs profiling skipped."
    if backend == "thop":
        return profile_flops_with_thop(model, inputs)
    return profile_flops_with_profiler(model, inputs, device)


def profile_training_flops(model, inputs, device, backend):
    if backend == "none":
        return None, "training FLOPs profiling skipped."
    if backend != "profiler":
        return None, "training FLOPs are only supported with --flops-backend profiler."
    if not hasattr(torch, "profiler"):
        return None, "torch.profiler is not available in this PyTorch version."

    optimizer = make_training_optimizer(model)
    try:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(
                activities=activities,
                with_flops=True,
                record_shapes=False,
                profile_memory=False,
        ) as prof:
            training_step(model, inputs, optimizer)
            if device.type == "cuda":
                torch.cuda.synchronize()
        flops = sum(getattr(event, "flops", 0) or 0 for event in prof.key_averages())
        if flops == 0:
            return None, "profiler returned 0 FLOPs; this PyTorch build may not support FLOPs counting."
        return flops, "Profiler estimate for forward + backward + Adam step; custom CUDA ops may be omitted."
    except Exception as exc:
        return None, f"training FLOPs failed: {exc}"
    finally:
        optimizer_zero_grad(optimizer)
        zero_model_grad(model)
        model.eval()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    index = int(round((len(values) - 1) * q))
    return values[index]


def benchmark_inference(model, inputs, device, warmup, iters):
    with torch.no_grad():
        for _ in range(warmup):
            run_once(model, inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
            timings = []
            for _ in range(iters):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                run_once(model, inputs)
                end.record()
                torch.cuda.synchronize()
                timings.append(start.elapsed_time(end))
        else:
            timings = []
            for _ in range(iters):
                start = time.perf_counter()
                run_once(model, inputs)
                timings.append((time.perf_counter() - start) * 1000.0)
    return {
        "mean_ms": sum(timings) / len(timings),
        "min_ms": min(timings),
        "max_ms": max(timings),
        "p50_ms": percentile(timings, 0.50),
        "p90_ms": percentile(timings, 0.90),
    }


def benchmark_training(model, inputs, device, warmup, iters):
    optimizer = make_training_optimizer(model)
    try:
        for _ in range(warmup):
            training_step(model, inputs, optimizer)
        if device.type == "cuda":
            torch.cuda.synchronize()
            timings = []
            for _ in range(iters):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                training_step(model, inputs, optimizer)
                end.record()
                torch.cuda.synchronize()
                timings.append(start.elapsed_time(end))
        else:
            timings = []
            for _ in range(iters):
                start = time.perf_counter()
                training_step(model, inputs, optimizer)
                timings.append((time.perf_counter() - start) * 1000.0)
        return {
            "mean_ms": sum(timings) / len(timings),
            "min_ms": min(timings),
            "max_ms": max(timings),
            "p50_ms": percentile(timings, 0.50),
            "p90_ms": percentile(timings, 0.90),
        }
    finally:
        optimizer_zero_grad(optimizer)
        zero_model_grad(model)
        model.eval()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def profile_gpu_memory(model, inputs):
    with torch.no_grad():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline_allocated = torch.cuda.memory_allocated()
        baseline_reserved = torch.cuda.memory_reserved()
        run_once(model, inputs)
        torch.cuda.synchronize()
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
    return {
        "baseline_allocated": baseline_allocated,
        "baseline_reserved": baseline_reserved,
        "peak_allocated": peak_allocated,
        "peak_reserved": peak_reserved,
        "extra_peak_allocated": max(0, peak_allocated - baseline_allocated),
        "extra_peak_reserved": max(0, peak_reserved - baseline_reserved),
    }


def profile_training_memory(model, inputs):
    optimizer = make_training_optimizer(model)
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline_allocated = torch.cuda.memory_allocated()
        baseline_reserved = torch.cuda.memory_reserved()
        training_step(model, inputs, optimizer)
        torch.cuda.synchronize()
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        return {
            "baseline_allocated": baseline_allocated,
            "baseline_reserved": baseline_reserved,
            "peak_allocated": peak_allocated,
            "peak_reserved": peak_reserved,
            "extra_peak_allocated": max(0, peak_allocated - baseline_allocated),
            "extra_peak_reserved": max(0, peak_reserved - baseline_reserved),
        }
    finally:
        optimizer_zero_grad(optimizer)
        zero_model_grad(model)
        model.eval()
        torch.cuda.empty_cache()


def print_outputs(outputs):
    if not isinstance(outputs, (tuple, list)):
        outputs = [outputs]
    print("Output shapes:")
    for index, output in enumerate(outputs):
        if torch.is_tensor(output):
            print(f"  output[{index}]: {tuple(output.shape)}")
        else:
            print(f"  output[{index}]: {type(output).__name__}")


def main():
    global torch
    args = parse_args()
    args.batch_size = 1
    import torch as torch_module
    torch = torch_module

    os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_upinet_profile")

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. model4 forward also expects CUDA in DGCNN.")

    device = torch.device(args.device)
    if device.type == "cpu":
        install_cpu_utils_shim()

    model = build_model(args.model_module, args.model_class, device)
    load_checkpoint(model, args.checkpoint, device)

    total_params, trainable_params = count_parameters(model)

    if device.type == "cpu":
        print("\n===== Model Profile =====")
        print(f"Model: {args.model_module}.{args.model_class}")
        print("Device: cpu")
        print(f"Input x_part: ({args.batch_size}, 3, {args.num_points})")
        print(f"Input view:   ({args.batch_size}, 3, {args.image_size}, {args.image_size})")
        print("\nParameters:")
        print("  used total:     N/A")
        print("  used trainable: N/A")
        print(f"  all defined:    {total_params:,} ({format_count(total_params)})")
        print(f"  all trainable:  {trainable_params:,} ({format_count(trainable_params)})")
        print("  note: used-parameter check needs a CUDA forward/backward.")
        print("\nFLOPs:")
        print("  forward FLOPs: N/A")
        print("  note: skipped because this repo's DGCNN forward path hardcodes CUDA.")
        print("\nInference time:")
        print("  N/A: run on a CUDA device for this model.")
        print("\nGPU memory:")
        print("  N/A: run with --device cuda to measure GPU memory.")
        print("\nTraining step cost:")
        print("  N/A: run on a CUDA device to measure training forward/backward/optimizer cost.")
        return

    inputs = make_inputs(args, device)
    used_param_stats, used_param_note = count_used_parameters(model, inputs, device)

    with torch.no_grad():
        outputs = run_once(model, inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()

    print("\n===== Model Profile =====")
    print(f"Model: {args.model_module}.{args.model_class}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Input x_part: ({args.batch_size}, 3, {args.num_points})")
    print(f"Input view:   ({args.batch_size}, 3, {args.image_size}, {args.image_size})")
    print_outputs(outputs)

    print("\nParameters:")
    if used_param_stats is None:
        print("  used total:     N/A")
        print("  used trainable: N/A")
        print(f"  all defined:    {total_params:,} ({format_count(total_params)})")
        print(f"  all trainable:  {trainable_params:,} ({format_count(trainable_params)})")
    else:
        print(
            f"  used total:     {used_param_stats['used']:,} "
            f"({format_count(used_param_stats['used'])})"
        )
        print(
            f"  used trainable: {used_param_stats['used_trainable']:,} "
            f"({format_count(used_param_stats['used_trainable'])})"
        )
        print(
            f"  all defined:    {used_param_stats['all']:,} "
            f"({format_count(used_param_stats['all'])})"
        )
        print(
            f"  unused:         {used_param_stats['unused']:,} "
            f"({format_count(used_param_stats['unused'])})"
        )
        if used_param_stats["unused_names"]:
            print(f"  unused tensors: {len(used_param_stats['unused_names'])}")
            for name in used_param_stats["unused_names"][:20]:
                print(f"    - {name}")
            if len(used_param_stats["unused_names"]) > 20:
                print(f"    ... {len(used_param_stats['unused_names']) - 20} more")
    print(f"  note: {used_param_note}")

    print("\nFLOPs:", flush=True)
    flops, flops_note = profile_flops(model, inputs, device, args.flops_backend)
    print(f"  forward FLOPs: {format_count(flops)}")
    print(f"  note: {flops_note}")

    print("\nInference time:", flush=True)
    timing = benchmark_inference(model, inputs, device, args.warmup, args.iters)
    print(f"  warmup/iters: {args.warmup}/{args.iters}")
    print_time_stats(timing)
    print(f"  throughput: {args.batch_size * 1000.0 / timing['mean_ms']:.3f} samples/s")

    print("\nGPU memory:", flush=True)
    memory = profile_gpu_memory(model, inputs) if device.type == "cuda" else None
    if memory is None:
        print("  N/A: run with --device cuda to measure GPU memory.")
    else:
        print_memory_stats(memory)

    print("\nTraining step cost:", flush=True)
    if args.skip_training:
        print("  skipped by --skip-training")
    else:
        train_flops, train_flops_note = profile_training_flops(
            model, inputs, device, args.flops_backend
        )
        train_timing = benchmark_training(
            model, inputs, device, args.train_warmup, args.train_iters
        )
        train_memory = profile_training_memory(model, inputs)
        print("  scope: model.train() + dummy loss + backward + Adam step")
        print(f"  warmup/iters: {args.train_warmup}/{args.train_iters}")
        print(f"  training FLOPs: {format_count(train_flops)}")
        print(f"  FLOPs note: {train_flops_note}")
        print("  time:")
        print_time_stats(train_timing)
        print(f"  throughput: {args.batch_size * 1000.0 / train_timing['mean_ms']:.3f} samples/s")
        print("  memory:")
        print_memory_stats(train_memory)
        print("  note: real Chamfer loss, FPS data preprocessing, and dataloader time are not included.")


def print_time_stats(stats):
    print(f"  mean: {stats['mean_ms']:.3f} ms")
    print(f"  p50:  {stats['p50_ms']:.3f} ms")
    print(f"  p90:  {stats['p90_ms']:.3f} ms")
    print(f"  min:  {stats['min_ms']:.3f} ms")
    print(f"  max:  {stats['max_ms']:.3f} ms")


def print_memory_stats(memory):
    print(f"  baseline allocated:    {format_bytes(memory['baseline_allocated'])}")
    print(f"  peak allocated:        {format_bytes(memory['peak_allocated'])}")
    print(f"  extra peak allocated:  {format_bytes(memory['extra_peak_allocated'])}")
    print(f"  baseline reserved:     {format_bytes(memory['baseline_reserved'])}")
    print(f"  peak reserved:         {format_bytes(memory['peak_reserved'])}")
    print(f"  extra peak reserved:   {format_bytes(memory['extra_peak_reserved'])}")


if __name__ == "__main__":
    main()
