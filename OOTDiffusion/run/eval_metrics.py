"""
eval_metrics.py
对 OOTDiffusion 在 VITON-HD test 子集上的生成结果计算评测指标：
  - SSIM   (生成图 vs GT=模特原图, 逐张取平均)
  - LPIPS  (生成图 vs GT, 逐张取平均, 越低越好)
  - CLIP   图像相似度 (生成图 vs GT, 余弦相似度, 越高越好)
  - FID    (生成图分布 vs GT 分布, 越低越好)
并输出对比网格图 (Model | Garment | Generated | GT)。

用法:
  python eval_metrics.py
"""
import os, sys, json, argparse, shutil
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

# 路径定位（基于脚本位置，可移植；项目移动后无需改）
RUN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RUN_DIR.parent              # .../OOTDiffusion
DATA_ROOT = PROJECT_ROOT.parent / "data"   # .../毕业论文项目/data


def load_rgb(path, size=None):
    img = Image.open(path).convert('RGB')
    if size:
        img = img.resize(size, Image.BICUBIC)
    return img


def _find_img(directory, stem):
    """在 directory 中按 stem 查找任意常见图像扩展名的文件，返回 Path 或 None。

    用于兼容两种生成结果命名：batch_infer_viton 输出全名 .jpg，
    eval_pipeline 输出 stem.png。统一按 stem 匹配避免空集。
    """
    d = Path(directory)
    for ext in ('.jpg', '.jpeg', '.png', '.bmp'):
        cand = d / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def to_lpips_tensor(im, device):
    t = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 127.5 - 1.0
    return t.unsqueeze(0).to(device)


# ---------------- FID ----------------
def compute_fid(gen_dir, gt_dir, device):
    """标准 FID：cleanfid 的 InceptionV3 (pytorch_fid 官方权重)，
    从本地加载权重以绕过受限网络；与 pytorch_fid/cleanfid(legacy) 数值可比。"""
    import scipy
    import cleanfid.inception_pytorch as cip
    from torchvision import transforms

    WEIGHTS = str(DATA_ROOT / "eval" / "pt_inception-2015-12-05-6726825d.pth")
    # monkeypatch：把在线下载替换为本地加载，模型构造时会调用此函数
    cip.load_state_dict_from_url = lambda url, *a, **k: torch.load(WEIGHTS, map_location='cpu')
    print(f'[FID] loading local inception weights: {WEIGHTS}')
    model = cip.InceptionV3(output_blocks=(3,), resize_input=False,
                            normalize_input=True, use_fid_inception=True).to(device).eval()

    tf = transforms.Compose([
        transforms.Resize(299), transforms.CenterCrop(299),
        transforms.ToTensor(),  # [0,1]，模型内部再归一化到 [-1,1]
    ])

    def extract(d):
        feats = []
        for p in sorted(Path(d).glob('*')):
            if p.suffix.lower() not in ('.jpg', '.png', '.jpeg'):
                continue
            im = Image.open(p).convert('RGB')
            with torch.no_grad():
                x = tf(im).unsqueeze(0).to(device)
                f = model(x)[0].view(x.shape[0], -1).cpu().numpy()  # (1,2048)
            feats.append(f)
        return np.concatenate(feats, 0)

    f1 = extract(gen_dir)
    f2 = extract(gt_dir)
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1 = np.cov(f1, rowvar=False)
    s2 = np.cov(f2, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = scipy.linalg.sqrtm(s1.dot(s2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    score = float(diff.dot(diff) + np.trace(s1 + s2 - 2 * covmean))
    print(f'[FID] done (N_gen={len(f1)}, N_gt={len(f2)}): {score:.4f}')
    return score, 'InceptionV3 (pytorch_fid weights, local)'


# ---------------- grid ----------------
def make_grid(pairs, gen, test_img, test_cloth, save_path, n=12):
    sel = pairs[:n]
    cols = ['Model (input)', 'Garment (input)', 'Generated (OOTD)', 'GT (model)']
    cw, ch = 256, 341  # 768:1024 aspect
    pad = 10
    label_h = 26
    W = 4 * cw + 5 * pad
    H = len(sel) * ch + (len(sel) + 1) * pad + label_h + 6
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for ci, col in enumerate(cols):
        draw.text((pad + ci * (cw + pad) + cw // 2 - 70, 6), col, fill=(0, 0, 0))
    for ri, (m, g) in enumerate(sel):
        y = label_h + 6 + pad + ri * (ch + pad)
        # 生成图按 stem 查找（兼容 .png 命名）；数据集 GT/cloth 仍用全名 m/g
        gen_path = _find_img(gen, Path(m).stem)
        imgs = [load_rgb(test_img / m, (cw, ch)),
                load_rgb(test_cloth / g, (cw, ch)),
                load_rgb(gen_path, (cw, ch)) if gen_path is not None
                else Image.new('RGB', (cw, ch), (200, 200, 200)),
                load_rgb(test_img / m, (cw, ch))]
        for ci, im in enumerate(imgs):
            x = pad + ci * (cw + pad)
            canvas.paste(im, (x, y))
    canvas.save(save_path, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', default=str(DATA_ROOT / 'eval' / 'generated'))
    ap.add_argument('--data', default=str(DATA_ROOT / 'viton_hd'))
    ap.add_argument('--out', default=str(DATA_ROOT / 'eval'))
    ap.add_argument('--grid_n', type=int, default=12)
    args = ap.parse_args()

    gen = Path(args.gen)
    data = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test_img = data / 'test' / 'image'
    test_cloth = data / 'test' / 'cloth'

    pairs_all = [l.split() for l in open(data / 'test_pairs.txt', encoding='utf-8') if l.strip()]
    # 同时支持 .jpg/.jpeg/.png，并按 stem（去扩展名）匹配：
    # 兼容 eval_pipeline.py 输出的 stem.png（原逻辑只认 *.jpg 全名，会得到空集）
    gen_stems = {p.stem for p in gen.iterdir()
                 if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
    eval_pairs = [(m, g) for (m, g) in pairs_all if Path(m).stem in gen_stems]
    print(f'[INFO] evaluating {len(eval_pairs)} generated samples')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ---------- per-sample: SSIM / LPIPS / CLIP ----------
    from skimage.metrics import structural_similarity as ssim
    import lpips
    from transformers import CLIPModel, CLIPProcessor

    CLIP_PATH = str(PROJECT_ROOT / 'checkpoints' / 'clip-vit-large-patch14')
    print('[INFO] loading LPIPS(alex) + CLIP-ViT-L/14 ...')
    lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
    clip_model = CLIPModel.from_pretrained(CLIP_PATH).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained(CLIP_PATH)

    ssim_vals, lpips_vals, clip_vals = [], [], []
    rows = []
    processed = 0
    for m, g in eval_pairs:
        # 生成图按 stem 查找（兼容 .png / .jpg 命名）：
        # eval_pipeline 输出 stem.png，batch_infer_viton 输出全名 .jpg。
        # 找不到则跳过该样本并告警，避免单文件缺失导致整体崩溃（此前用 gen/m 全名会 FileNotFoundError）。
        pred_path = _find_img(gen, Path(m).stem)
        if pred_path is None:
            print(f'  [skip] 未找到生成图，跳过: {Path(m).stem}  (gen dir: {gen})')
            continue
        gt_full = load_rgb(test_img / m)
        pred_full = load_rgb(pred_path)
        # SSIM at native 768x1024
        s = ssim(np.array(gt_full), np.array(pred_full), channel_axis=2, data_range=255)
        # LPIPS / CLIP at 256
        gt256 = load_rgb(test_img / m, (256, 256))
        pred256 = load_rgb(pred_path, (256, 256))
        with torch.no_grad():
            d = lpips_fn(to_lpips_tensor(pred256, device), to_lpips_tensor(gt256, device)).item()
            feats = clip_model.get_image_features(
                **clip_proc(images=[pred256, gt256], return_tensors='pt').to(device))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            c = (feats[0] @ feats[1]).item()
        ssim_vals.append(s); lpips_vals.append(d); clip_vals.append(c)
        rows.append({'model': m, 'cloth': g,
                     'ssim': round(float(s), 4), 'lpips': round(float(d), 4),
                     'clip': round(float(c), 4)})
        processed += 1
        if processed % 10 == 0 or processed == 1:
            print(f'  metric {processed}/{len(eval_pairs)}: SSIM={s:.4f} LPIPS={d:.4f} CLIP={c:.4f}')

    # ---------- FID ----------
    gt_ref = out / '_gt_ref'
    gt_ref.mkdir(exist_ok=True)
    # 按 stem 在 test/image 中找配对 GT（兼容生成图为 stem.png 的情况），
    # 保证 FID 的 GT 集与生成集一一配对、分布对等
    for stem in sorted(gen_stems):
        src = _find_img(test_img, stem)
        if src is not None:
            shutil.copy(src, gt_ref / f"{stem}{src.suffix}")
    fid_score, fid_method = compute_fid(gen, gt_ref, device)

    # ---------- summary ----------
    summary = {
        'n_samples': len(ssim_vals),  # 实际成功计算的样本数（缺失生成图的样本已跳过）
        'fid_method': fid_method,
        'FID': round(float(fid_score), 4),
        'SSIM_mean': round(float(np.mean(ssim_vals)), 4),
        'SSIM_std': round(float(np.std(ssim_vals)), 4),
        'LPIPS_mean': round(float(np.mean(lpips_vals)), 4),
        'LPIPS_std': round(float(np.std(lpips_vals)), 4),
        'CLIP_sim_mean': round(float(np.mean(clip_vals)), 4),
        'CLIP_sim_std': round(float(np.std(clip_vals)), 4),
    }
    with open(out / 'metrics_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(out / 'metrics_per_sample.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    # text report
    report = (
        "===== OOTDiffusion-HD 评测报告 (VITON-HD test 子集) =====\n"
        f"样本数 N = {summary['n_samples']}\n"
        f"FID 方法: {summary['fid_method']}\n\n"
        f"FID           = {summary['FID']:.4f}   (越低越好)\n"
        f"SSIM  (均值)  = {summary['SSIM_mean']:.4f} +/- {summary['SSIM_std']:.4f}   (越高越好, 0~1)\n"
        f"LPIPS (均值)  = {summary['LPIPS_mean']:.4f} +/- {summary['LPIPS_std']:.4f}   (越低越好, 0~1)\n"
        f"CLIP  相似度  = {summary['CLIP_sim_mean']:.4f} +/- {summary['CLIP_sim_std']:.4f}   (越高越好, 余弦)\n"
    )
    with open(out / 'metrics_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    print('\n' + report)

    # ---------- comparison grid ----------
    grid_path = out / 'comparison_grid.png'
    make_grid(eval_pairs, gen, test_img, test_cloth, grid_path, n=args.grid_n)
    print(f'grid saved -> {grid_path}')


if __name__ == '__main__':
    main()
