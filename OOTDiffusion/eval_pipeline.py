# -*- coding: utf-8 -*-
"""
eval_pipeline.py —— OOTDiffusion 批量评测管线

功能：
  1. 遍历 VITON-HD（或 DressCode 格式）测试集，逐对调用 OOTDiffusion 生成试穿图
  2. 逐样本计算指标：SSIM / PSNR / LPIPS / Masked-SSIM / Masked-LPIPS
  3. 全部完成后汇总为 CSV，并计算 FID（生成集 vs GT 集）
  4. 断点续跑：每样本落盘 result.json，已完成的自动跳过
  5. 单图失败容错：失败记录到 failures.json，不中断整个批次

用法示例（--data-dir 默认指向 data/viton_hd，可省略）：
  # 先小批量验证链路（5 张）
  python eval_pipeline.py --limit 5

  # 全量评测（test 集 2032 张，约需 16 小时，支持中断后续跑）
  python eval_pipeline.py --split test

  # 只重新计算指标（不重新生成，用于调整指标算法后）
  python eval_pipeline.py --metrics-only

  # 只算 FID（生成图已就绪）
  python eval_pipeline.py --fid-only
"""
import os
import sys
import json
import time
import argparse
import traceback
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image
import torch

# ---------------------------------------------------------------------------
# 路径设置：让脚本能 import 项目内部模块
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).absolute().parent      # .../OOTDiffusion
DATA_ROOT = PROJECT_ROOT.parent / "data"             # .../毕业论文项目/data
RUN_DIR = PROJECT_ROOT / "run"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(RUN_DIR))

from utils_ootd import get_mask_location
from preprocess.openpose.run_openpose import OpenPose
from preprocess.humanparsing.run_parsing import Parsing
from ootd.inference_ootd_hd import OOTDiffusionHD
from ootd.inference_ootd_dc import OOTDiffusionDC
from gpu_lock import acquire_gpu_lock, release_gpu_lock

# 指标库
from skimage.metrics import structural_similarity as ssim_func
from skimage.metrics import peak_signal_noise_ratio as psnr_func
import lpips
import torchvision.transforms.functional as TF

try:
    from tqdm import tqdm
    HAS_TQDM = True
except Exception:
    HAS_TQDM = False

CATEGORY_DICT = ["upperbody", "lowerbody", "dress"]
CATEGORY_DICT_UTILS = ["upper_body", "lower_body", "dresses"]
# 用于 masked 指标的服装区域 label（ATR 解析格式）
GARMENT_LABELS = {
    "upper_body": [4, 7],   # upper_clothes, dress
    "lower_body": [6, 5, 12, 13],  # pants, skirt, left_leg, right_leg
    "dresses": [4, 5, 6, 7],
}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# ===========================================================================
# 模型管理（单 GPU 分时复用：openpose/parsing 与扩散模型交替占用 GPU）
# ===========================================================================
class ModelManager:
    def __init__(self, gpu_id=0):
        self.gpu_id = gpu_id
        self.device = f"cuda:{gpu_id}"
        self.openpose = OpenPose(gpu_id)
        self.parsing = Parsing(gpu_id)
        self._ootd = {}

    def get_ootd(self, model_type):
        other = "dc" if model_type == "hd" else "hd"
        if other in self._ootd:
            del self._ootd[other]
            torch.cuda.empty_cache()
        if model_type not in self._ootd:
            cls = OOTDiffusionHD if model_type == "hd" else OOTDiffusionDC
            self._ootd[model_type] = cls(self.gpu_id)
        return self._ootd[model_type]

    def free_preprocess_gpu(self):
        try:
            self.openpose.preprocessor.to("cpu")
        except Exception:
            pass
        torch.cuda.empty_cache()

    def load_preprocess_gpu(self):
        try:
            self.openpose.preprocessor.to(self.device)
        except Exception:
            pass


# ===========================================================================
# 单样本生成（完全复用 gradio 的 process_hd / process_dc 逻辑）
# ===========================================================================
def generate_one(mm, vton_path, garm_path, model_type, category_idx,
                 n_steps, image_scale, seed):
    ootd = mm.get_ootd(model_type)
    mm.load_preprocess_gpu()

    garm_img = Image.open(garm_path).convert("RGB").resize((768, 1024))
    vton_img = Image.open(vton_path).convert("RGB").resize((768, 1024))

    with torch.no_grad():
        keypoints = mm.openpose(vton_img.resize((384, 512)))
        model_parse, _ = mm.parsing(vton_img.resize((384, 512)))
        mm.free_preprocess_gpu()

        mask, mask_gray = get_mask_location(
            model_type, CATEGORY_DICT_UTILS[category_idx], model_parse, keypoints
        )
        mask = mask.resize((768, 1024), Image.NEAREST)
        mask_gray = mask_gray.resize((768, 1024), Image.NEAREST)
        masked_vton_img = Image.composite(mask_gray, vton_img, mask)

        images = ootd(
            model_type=model_type,
            category=CATEGORY_DICT[category_idx],
            image_garm=garm_img,
            image_vton=masked_vton_img,
            mask=mask,
            image_ori=vton_img,
            num_samples=1,
            num_steps=n_steps,
            image_scale=image_scale,
            seed=seed,
        )
    return images[0]  # num_samples=1


# ===========================================================================
# 指标计算
# ===========================================================================
def _to_np(img):
    return np.array(img.convert("RGB").resize((768, 1024), Image.BILINEAR))


def _load_parse_mask(parse_path, category_key):
    """从 GT image-parse 提取服装区域二值 mask，resize 到 768x1024。"""
    if not parse_path or not Path(parse_path).exists():
        return None
    parse = np.array(Image.open(parse_path))
    if parse.ndim == 3:
        parse = parse[..., 0]
    labels = GARMENT_LABELS.get(category_key, [4, 7])
    mask = np.isin(parse, labels).astype(np.float32)
    mask = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize(
        (768, 1024), Image.NEAREST), dtype=np.float32) / 255.0
    return mask


_lpips_model = None
def get_lpips_model(device="cuda"):
    global _lpips_model
    if _lpips_model is None:
        _lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    return _lpips_model


def _lpips_score(gen_np, gt_np, device):
    """gen_np/gt_np: uint8 (H,W,3)，归一化到 [-1,1] 计算 LPIPS。"""
    def to_tensor(x):
        t = torch.from_numpy(x.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        return t * 2 - 1
    model = get_lpips_model(device)
    with torch.no_grad():
        g = to_tensor(gen_np).to(device)
        r = to_tensor(gt_np).to(device)
        val = model(g, r)
    return float(val.item())


def compute_metrics(gen_img, gt_img, parse_path, category_key, device="cuda"):
    gen = _to_np(gen_img)
    gt = _to_np(gt_img)

    # --- 全图指标 ---
    # SSIM 用彩色（channel_axis=2），与 run/eval_metrics.py 口径一致，便于两条链路交叉验证
    ssim_full, ssim_map = ssim_func(gen, gt, channel_axis=2, data_range=255, full=True)
    # 彩色 ssim_map 形状为 (H,W,3)，对通道取均值得到单通道相似度图，供 masked 指标使用
    if ssim_map.ndim == 3:
        ssim_map = ssim_map.mean(axis=2)
    psnr_val = psnr_func(gt, gen, data_range=255.0)
    lpips_val = _lpips_score(gen, gt, device)

    result = {
        "ssim": round(float(ssim_full), 6),
        "psnr": round(float(psnr_val), 6),
        "lpips": round(float(lpips_val), 6),
    }

    # --- Masked 指标（仅服装区域） ---
    mask = _load_parse_mask(parse_path, category_key)
    if mask is not None and mask.sum() > 0:
        masked_ssim = float((ssim_map * mask).sum() / mask.sum())
        # masked LPIPS：非服装区域置黑，使差异为 0
        gen_m = (gen * mask[..., None]).astype(np.uint8)
        gt_m = (gt * mask[..., None]).astype(np.uint8)
        masked_lpips = _lpips_score(gen_m, gt_m, device)
        result["masked_ssim"] = round(masked_ssim, 6)
        result["masked_lpips"] = round(masked_lpips, 6)
        result["mask_area_ratio"] = round(float(mask.mean()), 6)
    else:
        result["masked_ssim"] = None
        result["masked_lpips"] = None
        result["mask_area_ratio"] = None
    return result


# ===========================================================================
# 数据读取
# ===========================================================================
def find_file(directory, stem):
    """在 directory 中找与 stem 同名（任意图像扩展名）的文件。"""
    d = Path(directory)
    for ext in IMG_EXTS:
        cand = d / f"{stem}{ext}"
        if cand.exists():
            return cand
    # 兜底：模糊匹配
    for f in d.iterdir():
        if f.is_file() and f.stem == stem:
            return f
    return None


def load_pairs(data_dir, split, limit=None):
    """读取 pairs.txt，返回 [(vton_path, garm_path, vton_name, garm_name, gt_parse_path), ...]"""
    data_dir = Path(data_dir)
    split_dir = data_dir / split
    pairs_file = data_dir / f"{split}_pairs.txt"
    if not pairs_file.exists():
        raise FileNotFoundError(f"未找到 {pairs_file}")

    items = []
    with open(pairs_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            vton_name, garm_name = parts[0], parts[1]
            vton_path = find_file(split_dir / "image", Path(vton_name).stem)
            garm_path = find_file(split_dir / "cloth", Path(garm_name).stem)
            parse_path = find_file(split_dir / "image-parse", Path(vton_name).stem)
            if vton_path and garm_path:
                items.append((vton_path, garm_path, vton_name, garm_name, parse_path))
    if limit and limit > 0:
        items = items[:limit]
    return items


# ===========================================================================
# 主循环：生成 + 逐样本指标（断点续跑）
# ===========================================================================
def run_generation(mm, items, out_dir, args):
    gen_dir = out_dir / "generated"
    metric_dir = out_dir / "metrics_per_sample"
    gen_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)
    failures_path = out_dir / "failures.json"
    failures = {}
    if failures_path.exists():
        try:
            failures = json.load(open(failures_path, "r", encoding="utf-8"))
        except Exception:
            failures = {}

    # 启动前固化清单，运行中不再变化
    total = len(items)
    iterator = tqdm(items, desc="生成") if HAS_TQDM else items
    done = 0
    skipped = 0

    for vton_path, garm_path, vton_name, garm_name, parse_path in iterator:
        stem = Path(vton_name).stem
        metric_file = metric_dir / f"{stem}.json"
        gen_file = gen_dir / f"{stem}.png"

        # 断点续跑：指标 json 已存在则跳过
        if metric_file.exists() and not args.redo_metrics:
            skipped += 1
            done += 1
            continue

        try:
            # 与插件/Gradio 共用 GPU 锁；逐样本加锁，避免整批评测长时间独占 GPU
            gpu_lock_h = acquire_gpu_lock(300.0)
            if gpu_lock_h is None:
                raise RuntimeError("GPU 正被其他进程占用（插件后端/Gradio 正在推理）")
            try:
                t0 = time.time()
                gen_img = generate_one(
                    mm, vton_path, garm_path, args.model_type, args.category_idx,
                    args.num_steps, args.image_scale, args.seed,
                )
                elapsed = time.time() - t0
                gen_img.save(gen_file)

                metrics = compute_metrics(
                    gen_img, Image.open(vton_path), parse_path,
                    CATEGORY_DICT_UTILS[args.category_idx],
                    device=mm.device,
                )
            finally:
                release_gpu_lock(gpu_lock_h)
            record = {
                "vton_name": vton_name,
                "garm_name": garm_name,
                "output": str(gen_file.relative_to(out_dir)),
                "seed": args.seed,
                "num_steps": args.num_steps,
                "image_scale": args.image_scale,
                "elapsed_sec": round(elapsed, 2),
                "metrics": metrics,
                "status": "ok",
            }
            with open(metric_file, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
            if stem in failures:
                del failures[stem]
            done += 1
            if done % 10 == 0:
                print(f"[进度] {done}/{total} (跳过 {skipped})  最新 {stem}: "
                      f"SSIM={metrics.get('ssim')} LPIPS={metrics.get('lpips')}",
                      flush=True)
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:200]}"
            failures[stem] = {"vton_name": vton_name, "garm_name": garm_name,
                              "error": err, "traceback": traceback.format_exc()[:1000]}
            print(f"[失败] {stem}: {err}", flush=True)
            # 清理可能的半成品
            for p in (gen_file, metric_file):
                if p.exists():
                    try:
                        p.unlink()
                    except Exception:
                        pass
            done += 1
            torch.cuda.empty_cache()
            continue

        # 周期性保存 failures
        if done % 20 == 0:
            with open(failures_path, "w", encoding="utf-8") as f:
                json.dump(failures, f, ensure_ascii=False, indent=2)

    with open(failures_path, "w", encoding="utf-8") as f:
        json.dump(failures, f, ensure_ascii=False, indent=2)
    print(f"生成阶段完成：{done} 处理，{skipped} 跳过，{len(failures)} 失败", flush=True)
    return failures


# ===========================================================================
# FID 辅助：收集与生成图配对的 GT 子集，保证两个分布对等
# ===========================================================================
def _collect_paired_gt(gen_dir, gt_image_dir, out_dir):
    """把与生成图（按 stem 配对）对应的 GT 复制到临时目录，返回该目录；无可用 GT 返回 None。

    背景：FID 要求两个分布同类对等。若生成集只是 test 集的子集/单类别，却拿全 test 集
    GT 去比，分布差异会被放大，FID 失真偏高。故 GT 集只取与生成图配对的那部分。
    """
    gen_dir = Path(gen_dir)
    gt_image_dir = Path(gt_image_dir)
    stems = {p.stem for p in gen_dir.iterdir()
             if p.is_file() and p.suffix.lower() in IMG_EXTS}
    if not stems:
        return None
    gt_subset = Path(out_dir) / "_fid_gt_subset"
    gt_subset.mkdir(parents=True, exist_ok=True)
    # 清理上次残留，避免历史文件污染本次分布
    for old in gt_subset.iterdir():
        try:
            if old.is_file():
                old.unlink()
        except Exception:
            pass
    count = 0
    for stem in stems:
        gt = find_file(gt_image_dir, stem)
        if gt is not None and gt.exists():
            shutil.copy(gt, gt_subset / f"{stem}{gt.suffix}")
            count += 1
    if count == 0:
        return None
    print(f"[FID] 配对 GT 子集: {count} 张 ↔ 生成集 {len(stems)} 张（已复制到 {gt_subset}）",
          flush=True)
    return gt_subset


# ===========================================================================
# 汇总：聚合逐样本指标 → CSV + 均值 + FID
# ===========================================================================
def aggregate(out_dir, data_dir, split, args):
    metric_dir = out_dir / "metrics_per_sample"
    records = []
    for jf in sorted(metric_dir.glob("*.json")):
        try:
            records.append(json.load(open(jf, "r", encoding="utf-8")))
        except Exception:
            continue

    if not records:
        print("没有可用的逐样本指标记录，跳过汇总。")
        return

    # --- CSV ---
    import csv
    csv_path = out_dir / "summary.csv"
    metric_keys = ["ssim", "psnr", "lpips", "masked_ssim", "masked_lpips", "mask_area_ratio"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["vton_name", "garm_name", "seed", "num_steps", "elapsed_sec"] + metric_keys)
        for r in records:
            m = r.get("metrics", {})
            w.writerow([r.get("vton_name"), r.get("garm_name"), r.get("seed"),
                        r.get("num_steps"), r.get("elapsed_sec")] +
                       [m.get(k) for k in metric_keys])

    # --- 均值统计 ---
    summary = {"n_samples": len(records), "metrics_mean": {}, "metrics_std": {}}
    for k in metric_keys:
        vals = [r["metrics"].get(k) for r in records if r["metrics"].get(k) is not None]
        if vals:
            summary["metrics_mean"][k] = round(float(np.mean(vals)), 6)
            summary["metrics_std"][k] = round(float(np.std(vals)), 6)
    summary["n_failures"] = len(json.load(open(out_dir / "failures.json", "r", encoding="utf-8"))) \
        if (out_dir / "failures.json").exists() else 0

    # --- FID ---
    # GT 集只取与生成图配对的子集（而非全 test 集），保证两个分布对等
    fid_val = None
    gen_dir = out_dir / "generated"
    gt_image_dir = Path(data_dir) / split / "image"
    if gen_dir.exists() and gt_image_dir.exists() and any(gen_dir.iterdir()):
        gt_subset = _collect_paired_gt(gen_dir, gt_image_dir, out_dir)
        if gt_subset is not None:
            try:
                from cleanfid import fid
                print(f"计算 FID（生成集 {gen_dir} vs 配对 GT 子集 {gt_subset}）...", flush=True)
                fid_val = fid.compute_fid(
                    str(gen_dir), str(gt_subset), mode="clean",
                    num_workers=0, device=torch.device("cuda"), verbose=True,
                )
                summary["fid"] = round(float(fid_val), 4)
                summary["fid_n_gen"] = len([p for p in gen_dir.iterdir() if p.is_file()])
                summary["fid_n_gt"] = len([p for p in gt_subset.iterdir() if p.is_file()])
            except Exception as e:
                print(f"FID 计算失败: {e}", flush=True)
                summary["fid_error"] = str(e)[:200]
        else:
            print("未找到与生成图配对的 GT，跳过 FID。", flush=True)
            summary["fid_error"] = "no paired GT found for generated images"

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 50)
    print("评测汇总报告")
    print("=" * 50)
    print(f"样本数       : {summary['n_samples']}")
    print(f"失败数       : {summary['n_failures']}")
    for k in metric_keys:
        mean = summary["metrics_mean"].get(k)
        std = summary["metrics_std"].get(k)
        if mean is not None:
            print(f"{k:18s}: {mean:.6f} ± {std:.6f}")
    if fid_val is not None:
        print(f"{'FID':18s}: {fid_val:.4f}  ← 越低越好")
    print(f"详细 CSV     : {csv_path}")
    print(f"汇总 JSON    : {out_dir / 'summary.json'}")
    print("=" * 50)


def _latest_run_dir(out_dir):
    """返回 out_dir 下最近修改的 run 子目录；不存在则 None。

    供 --fid-only / --metrics-only 在未指定 --run-name 时自动定位已有输出，
    避免新建空目录导致静默空跑（gen_dir 为空 → 全部样本被跳过）。
    """
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return None
    subs = [d for d in out_dir.iterdir() if d.is_dir()]
    if not subs:
        return None
    return max(subs, key=lambda d: d.stat().st_mtime)


# ===========================================================================
# 入口
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="OOTDiffusion 批量评测管线")
    ap.add_argument("--data-dir", default=str(DATA_ROOT / "viton_hd"),
                    help="数据集根目录（含 test/train 与 pairs.txt）")
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--out-dir", default=str(DATA_ROOT / "eval_outputs"),
                    help="输出根目录，每次运行在其下建子目录")
    ap.add_argument("--model-type", default="hd", choices=["hd", "dc"])
    ap.add_argument("--category", default="Upper-body",
                    choices=["Upper-body", "Lower-body", "Dress"])
    ap.add_argument("--num-steps", type=int, default=20)
    ap.add_argument("--image-scale", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 对（0=全量）")
    ap.add_argument("--run-name", default=None, help="自定义输出子目录名（默认自动生成）")
    ap.add_argument("--metrics-only", action="store_true",
                    help="不生成，只对已有生成图重算指标并汇总")
    ap.add_argument("--fid-only", action="store_true", help="只算 FID")
    ap.add_argument("--redo-metrics", action="store_true",
                    help="重新生成并覆盖已有指标（默认跳过已完成）")
    args = ap.parse_args()

    cat_map = {"Upper-body": 0, "Lower-body": 1, "Dress": 2}
    args.category_idx = cat_map[args.category]

    # 输出子目录：--fid-only / --metrics-only 需要已有生成结果，
    # 未指定 --run-name 时自动选 out-dir 下最近的 run 子目录，避免新建空目录导致静默空跑。
    need_existing = args.fid_only or args.metrics_only
    if args.run_name:
        run_dir = Path(args.out_dir) / args.run_name
    elif need_existing:
        run_dir = _latest_run_dir(Path(args.out_dir))
        if run_dir is None:
            sys.exit(f"[错误] --fid-only/--metrics-only 需要已有输出目录，但 "
                     f"{Path(args.out_dir)} 下无 run 子目录。请用 --run-name 指定。")
    else:
        ts = datetime.now().strftime("%m%d_%H%M")
        run_dir = Path(args.out_dir) / f"{args.model_type}_n{args.num_steps}_s{args.seed}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {run_dir}", flush=True)
    if need_existing and not (run_dir / "generated").exists():
        print(f"[警告] {run_dir / 'generated'} 不存在，可能没有生成图可供处理。", flush=True)

    if args.fid_only:
        aggregate(run_dir, args.data_dir, args.split, args)
        return

    items = load_pairs(args.data_dir, args.split, args.limit)
    print(f"待测配对: {len(items)} 对", flush=True)

    if args.metrics_only:
        # 只重算指标：遍历已生成的图，重新算 metrics 并写 json
        metric_dir = run_dir / "metrics_per_sample"
        metric_dir.mkdir(parents=True, exist_ok=True)
        gen_dir = run_dir / "generated"
        cat_key = CATEGORY_DICT_UTILS[args.category_idx]
        device = "cuda"
        for vton_path, garm_path, vton_name, garm_name, parse_path in tqdm(items, desc="重算指标") if HAS_TQDM else items:
            stem = Path(vton_name).stem
            gen_file = gen_dir / f"{stem}.png"
            if not gen_file.exists():
                continue
            metrics = compute_metrics(Image.open(gen_file), Image.open(vton_path),
                                      parse_path, cat_key, device=device)
            record = {"vton_name": vton_name, "garm_name": garm_name,
                      "output": str(gen_file.relative_to(run_dir)),
                      "seed": args.seed, "num_steps": args.num_steps,
                      "metrics": metrics, "status": "ok"}
            with open(metric_dir / f"{stem}.json", "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
        aggregate(run_dir, args.data_dir, args.split, args)
        return

    # 默认：生成 + 指标 + 汇总
    # 模型构造本身也会占显存，先拿锁，避免和正在推理的插件/Gradio 同时加载。
    gpu_lock_h = acquire_gpu_lock(300.0)
    if gpu_lock_h is None:
        raise RuntimeError("GPU 正被其他进程占用（插件后端/Gradio 正在推理），请稍后再试")
    try:
        mm = ModelManager(gpu_id=0)
    finally:
        release_gpu_lock(gpu_lock_h)
    try:
        run_generation(mm, items, run_dir, args)
    finally:
        torch.cuda.empty_cache()
    aggregate(run_dir, args.data_dir, args.split, args)


if __name__ == "__main__":
    main()
