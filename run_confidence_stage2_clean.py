import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


DATASET = "data/Aircraft_67"
DEFAULT_PYTHON = ""


def q(value):
    return f'"{value}"'


def resolve_python_exe(cli_value):
    if cli_value:
        return str(cli_value)
    if DEFAULT_PYTHON and os.path.exists(DEFAULT_PYTHON):
        return DEFAULT_PYTHON
    return sys.executable


def run(cmd):
    print("\n" + "=" * 90)
    print("RUN:", cmd)
    print("TIME:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 90)
    ret = subprocess.run(cmd, shell=True)
    return ret.returncode == 0


def detect_gpu_memory_state():
    try:
        out = subprocess.check_output(
            "nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits",
            shell=True,
            text=True,
            timeout=10,
        )
        records = []
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                total_str, used_str = [part.strip() for part in line.split(",", 1)]
                records.append((int(total_str), int(used_str)))
            except ValueError:
                continue
        if not records:
            return 0, 0
        total_mib, used_mib = max(records, key=lambda item: item[0])
        return total_mib, used_mib
    except Exception:
        return 0, 0


def resolve_runtime_profile(chunk_size, empty_cache_interval, reserve_mib, budget_cap_mib):
    total_mib, used_mib = detect_gpu_memory_state()
    effective_budget_mib = max(0, min(int(budget_cap_mib), int(total_mib) - int(used_mib) - int(reserve_mib)))
    if effective_budget_mib >= 22000:
        auto_chunk = 245760
        auto_cache = 120
        profile = "23G_safe"
    elif effective_budget_mib >= 18000:
        auto_chunk = 196608
        auto_cache = 100
        profile = "18G_safe"
    elif effective_budget_mib >= 14000:
        auto_chunk = 131072
        auto_cache = 80
        profile = "14G_safe"
    else:
        auto_chunk = 65536
        auto_cache = 50
        profile = "safe"

    if int(chunk_size) <= 0:
        chunk_size = auto_chunk
    if int(empty_cache_interval) < 0:
        empty_cache_interval = auto_cache
    return int(chunk_size), int(empty_cache_interval), profile, total_mib, used_mib, effective_budget_mib


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def save_source_fingerprint(out_dir):
    files = [
        "train.py",
        "arguments/__init__.py",
        "run_confidence_stage2_clean.py",
    ]
    fp = {}
    for p in files:
        if os.path.exists(p):
            fp[p] = sha256(p)
    with open(Path(out_dir) / "source_fingerprint.json", "w", encoding="utf-8") as f:
        json.dump(fp, f, indent=2, ensure_ascii=False)


def read_metric(path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not data:
        return None

    def method_rank(name):
        m = re.search(r"(\d+)$", str(name))
        return int(m.group(1)) if m else -1

    method = max(data.keys(), key=method_rank)
    val = data.get(method, {})
    if not isinstance(val, dict):
        return None
    if {"PSNR", "SSIM", "LPIPS"}.issubset(val.keys()):
        return val
    return None


def normalize_extra_train_args(extra_train_args, args):
    tokens = []
    if isinstance(extra_train_args, str):
        if extra_train_args:
            tokens.extend(shlex.split(extra_train_args))
    else:
        for item in extra_train_args:
            tokens.extend(shlex.split(item))

    filtered = []
    for tok in tokens:
        if tok == "--no_quiet":
            args.no_quiet = True
            continue
        if tok == "--quiet":
            continue
        filtered.append(tok)
    return " ".join(filtered)


def checkpoint_schedule(interval, total_iterations):
    interval = int(interval)
    total_iterations = int(total_iterations)
    if interval <= 0:
        return []
    pts = list(range(interval, total_iterations + 1, interval))
    if total_iterations not in pts:
        pts.append(total_iterations)
    return sorted(set(pts))


def find_latest_checkpoint(out_dir):
    pattern = re.compile(r"^chkpnt(\d+)\.pth$")
    best_iter = -1
    best_path = None
    if not out_dir.exists():
        return None, 0
    for item in out_dir.iterdir():
        m = pattern.match(item.name)
        if m is None:
            continue
        cur_iter = int(m.group(1))
        if cur_iter > best_iter:
            best_iter = cur_iter
            best_path = item
    if best_path is None:
        return None, 0
    return best_path, best_iter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="output/ours_noapp_confinv_stage2_clean_1600")
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--resolution", type=int, default=1600)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--python_exe", default="")
    parser.add_argument("--chunk_size", type=int, default=0)
    parser.add_argument("--empty_cache_interval", type=int, default=-1)
    parser.add_argument("--gpu_reserve_mib", type=int, default=1024)
    parser.add_argument("--gpu_budget_cap_mib", type=int, default=23000)
    parser.add_argument("--checkpoint_interval", type=int, default=5000)
    parser.add_argument("--progress_log_interval", type=int, default=3000)
    parser.add_argument("--confidence_tail_photo", type=float, default=0.012)
    parser.add_argument("--confidence_tail_chroma", type=float, default=0.005)
    parser.add_argument("--confidence_tail_scale", type=float, default=0.001)
    parser.add_argument("--confidence_tail_start_iter", type=int, default=18000)
    parser.add_argument("--confidence_tail_ramp_end_iter", type=int, default=25000)
    parser.add_argument("--confidence_tail_end_iter", type=int, default=30000)
    parser.add_argument("--late_color_start_iter", type=int, default=25001)
    parser.add_argument("--use_confidence_focus", action="store_true")
    parser.add_argument("--confidence_focus_beta", type=float, default=0.0)
    parser.add_argument("--confidence_focus_start_iter", type=int, default=27001)
    parser.add_argument("--confidence_focus_end_iter", type=int, default=30000)
    parser.add_argument("--confidence_focus_ramp_end_iter", type=int, default=0)
    parser.add_argument("--confidence_focus_interval", type=int, default=6)
    parser.add_argument("--confidence_focus_downsample", type=int, default=8)
    parser.add_argument("--confidence_focus_quantile", type=float, default=0.90)
    parser.add_argument("--confidence_focus_temperature", type=float, default=0.35)
    parser.add_argument("--confidence_focus_residual_sigma", type=float, default=0.02)
    parser.add_argument("--confidence_focus_spec_strength", type=float, default=0.45)
    parser.add_argument("--confidence_focus_conf_min", type=float, default=0.15)
    parser.add_argument("--confidence_focus_highlight_kernel", type=int, default=9)
    parser.add_argument("--confidence_focus_min_intensity", type=float, default=0.05)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--no_quiet", action="store_true")
    parser.add_argument("--extra_train_args", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_source_fingerprint(out_dir)
    latest_ckpt, latest_iter = (None, 0) if args.restart else find_latest_checkpoint(out_dir)

    extra = normalize_extra_train_args(args.extra_train_args, args)
    quiet = "" if args.no_quiet else "--quiet"
    chunk_size, empty_cache_interval, gpu_profile, total_mib, used_mib, effective_budget_mib = resolve_runtime_profile(
        args.chunk_size, args.empty_cache_interval, args.gpu_reserve_mib, args.gpu_budget_cap_mib
    )
    ckpt_iters = checkpoint_schedule(args.checkpoint_interval, args.iterations)
    ckpt_str = ""
    if ckpt_iters:
        ckpt_str = "--checkpoint_iterations " + " ".join(str(x) for x in ckpt_iters)

    resume_args = ""
    if latest_ckpt is not None and latest_iter < int(args.iterations):
        resume_args = f'--start_checkpoint {q(str(latest_ckpt))} '

    py = q(resolve_python_exe(args.python_exe))
    base_args = (
        f"--iterations {int(args.iterations)} --sh_degree 3 "
        "--lambda_dssim 0.45 --lambda_normal 0.005 --lambda_dist 0.0 "
        "--densify_grad_threshold 0.00011 --densify_until_iter 15000 "
        "--strict_two_stage --refine_start_iter 18000 --stage2_lambda_dssim 0.45 "
        f"--disable_stage2_reset_opacity --disable_gui --empty_cache_interval {int(empty_cache_interval)} "
        f"--progress_log_interval {int(args.progress_log_interval)} "
        "--use_neural_color "
        f"--color_chunk_size {int(chunk_size)} "
        f"--test_iterations {int(args.iterations)} --save_iterations {int(args.iterations)} "
        "--disable_tensorboard "
        "--use_robust_photo --photo_charb_sigma 0.01 --photo_charb_power 0.5 "
        "--use_ngf_photo --lambda_ngf 0.05 --ngf_start_iter 2000 "
        "--ngf_downsample 4 --ngf_interval 2 --ngf_epsilon 0.05 "
        f"--late_color_only --late_color_start_iter {int(args.late_color_start_iter)} --late_color_network_lr 0.0005 "
        "--use_confidence_invariant_tail "
        f"--lambda_confidence_tail_photo {float(args.confidence_tail_photo)} "
        f"--lambda_confidence_tail_chroma {float(args.confidence_tail_chroma)} "
        f"--lambda_confidence_tail_scale {float(args.confidence_tail_scale)} "
        f"--confidence_tail_start_iter {int(args.confidence_tail_start_iter)} "
        f"--confidence_tail_ramp_end_iter {int(args.confidence_tail_ramp_end_iter)} "
        f"--confidence_tail_end_iter {int(args.confidence_tail_end_iter)} "
        "--confidence_tail_interval 4 "
        "--confidence_tail_downsample 8 "
        "--confidence_tail_residual_sigma 0.02 "
        "--confidence_tail_spec_strength 0.45 "
        "--confidence_tail_conf_min 0.10 "
        "--confidence_tail_highlight_kernel 9 "
        "--confidence_tail_min_intensity 0.05 "
        "--confidence_tail_min_scale 0.85 "
        "--confidence_tail_max_scale 1.18"
    )

    if bool(args.use_confidence_focus) and float(args.confidence_focus_beta) > 0.0:
        base_args += (
            " --use_confidence_focus "
            f"--confidence_focus_beta {float(args.confidence_focus_beta)} "
            f"--confidence_focus_start_iter {int(args.confidence_focus_start_iter)} "
            f"--confidence_focus_end_iter {int(args.confidence_focus_end_iter)} "
            f"--confidence_focus_ramp_end_iter {int(args.confidence_focus_ramp_end_iter)} "
            f"--confidence_focus_interval {int(args.confidence_focus_interval)} "
            f"--confidence_focus_downsample {int(args.confidence_focus_downsample)} "
            f"--confidence_focus_quantile {float(args.confidence_focus_quantile)} "
            f"--confidence_focus_temperature {float(args.confidence_focus_temperature)} "
            f"--confidence_focus_residual_sigma {float(args.confidence_focus_residual_sigma)} "
            f"--confidence_focus_spec_strength {float(args.confidence_focus_spec_strength)} "
            f"--confidence_focus_conf_min {float(args.confidence_focus_conf_min)} "
            f"--confidence_focus_highlight_kernel {int(args.confidence_focus_highlight_kernel)} "
            f"--confidence_focus_min_intensity {float(args.confidence_focus_min_intensity)}"
        )

    train_cmd = (
        f"{py} train.py -s {q(str(args.dataset))} -m {q(str(out_dir))} -r {int(args.resolution)} --eval "
        f"{base_args} {ckpt_str} {resume_args} {extra} {quiet}"
    )
    render_cmd = f"{py} render.py -m {q(str(out_dir))} -r {int(args.resolution)} --iteration {int(args.iterations)} --eval --skip_mesh {quiet}"
    mt_cmd = f"{py} metrics.py -m {q(str(out_dir))} --mode train"
    ms_cmd = f"{py} metrics.py -m {q(str(out_dir))} --mode test"

    with open(out_dir / "command_log.txt", "w", encoding="utf-8") as f:
        f.write("framework=confidence_stage2_clean\n")
        f.write(f"python_exe={resolve_python_exe(args.python_exe)}\n")
        f.write(f"latest_checkpoint={str(latest_ckpt) if latest_ckpt is not None else ''}\n")
        f.write(f"gpu_profile={gpu_profile}\n")
        f.write(f"gpu_total_mib={total_mib}\n")
        f.write(f"gpu_used_at_launch_mib={used_mib}\n")
        f.write(f"gpu_reserve_mib={int(args.gpu_reserve_mib)}\n")
        f.write(f"gpu_budget_cap_mib={int(args.gpu_budget_cap_mib)}\n")
        f.write(f"gpu_effective_budget_mib={effective_budget_mib}\n")
        f.write(f"resolved_chunk_size={chunk_size}\n")
        f.write(f"resolved_empty_cache_interval={empty_cache_interval}\n")
        f.write(train_cmd + "\n")
        f.write(render_cmd + "\n")
        f.write(mt_cmd + "\n")
        f.write(ms_cmd + "\n")

    if not run(train_cmd):
        raise SystemExit(1)
    if not run(render_cmd):
        raise SystemExit(1)
    if not run(mt_cmd):
        raise SystemExit(1)
    shutil.copy2(out_dir / "results.json", out_dir / "results_train.json")
    if (out_dir / "per_view.json").exists():
        shutil.copy2(out_dir / "per_view.json", out_dir / "per_view_train.json")
    if not run(ms_cmd):
        raise SystemExit(1)
    shutil.copy2(out_dir / "results.json", out_dir / "results_test.json")
    if (out_dir / "per_view.json").exists():
        shutil.copy2(out_dir / "per_view.json", out_dir / "per_view_test.json")

    tr = read_metric(out_dir / "results_train.json")
    te = read_metric(out_dir / "results_test.json")
    print("\n" + "=" * 90)
    print("FRAMEWORK: confidence_stage2_clean")
    if tr:
        print("TRAIN  PSNR={:.7f}  SSIM={:.7f}  LPIPS={:.7f}".format(tr["PSNR"], tr["SSIM"], tr["LPIPS"]))
    if te:
        print("TEST   PSNR={:.7f}  SSIM={:.7f}  LPIPS={:.7f}".format(te["PSNR"], te["SSIM"], te["LPIPS"]))
    print("Saved:", out_dir)
    print("=" * 90)


if __name__ == "__main__":
    main()
