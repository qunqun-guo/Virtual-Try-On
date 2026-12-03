"""
batch_infer_viton.py
批量推理 VITON-HD test 子集，用 OOTDiffusion-HD 生成试穿结果图。
与 run/gradio_ootd.py 的 process_hd 完全一致的预处理 + 推理流程，
确保评测的是端到端真实效果。支持断点续传（已生成的跳过）。

用法:
  python batch_infer_viton.py --n 50
  python batch_infer_viton.py --n 50 --offset 0   # 续跑
"""
import os, sys, time, argparse, traceback
from pathlib import Path
import torch
from PIL import Image

RUN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RUN_DIR.parent              # .../OOTDiffusion
DATA_ROOT = PROJECT_ROOT.parent / "data"   # .../毕业论文项目/data
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(RUN_DIR))

from preprocess.openpose.run_openpose import OpenPose
from preprocess.humanparsing.run_parsing import Parsing
from utils_ootd import get_mask_location
from ootd.inference_ootd_hd import OOTDiffusionHD

CATEGORY_DICT = ['upperbody', 'lowerbody', 'dress']
CATEGORY_DICT_UTILS = ['upper_body', 'lower_body', 'dresses']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(DATA_ROOT / 'viton_hd'))
    ap.add_argument('--out', default=str(DATA_ROOT / 'eval' / 'generated'))
    ap.add_argument('--n', type=int, default=50, help='number of pairs to infer')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--scale', type=float, default=2.0)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    data = Path(args.data)
    test = data / 'test'
    pairs = [l.split() for l in open(data / 'test_pairs.txt', encoding='utf-8') if l.strip()]
    pairs = pairs[args.offset: args.offset + args.n]
    print(f'[INFO] {len(pairs)} pairs to infer (offset={args.offset}, n={args.n})')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print('[INFO] loading OpenPose (GPU) + Parsing (CPU onnx) ...')
    openpose = OpenPose(0)
    parsing = Parsing(0)  # CPU onnxruntime, no GPU mem
    print('[INFO] loading OOTDiffusion-HD model (cpu offload) ...')
    model = OOTDiffusionHD(0)
    model_type = 'hd'
    category = 0  # upperbody

    t0 = time.time()
    done = 0
    for i, (model_name, garm_name) in enumerate(pairs):
        save_path = out / model_name
        if save_path.exists():
            print(f'[{i+1}/{len(pairs)}] skip (exists): {model_name}')
            done += 1
            continue
        try:
            vton_img = Image.open(test / 'image' / model_name).convert('RGB').resize((768, 1024))
            garm_img = Image.open(test / 'cloth' / garm_name).convert('RGB').resize((768, 1024))

            # ---- preprocess on GPU ----
            try:
                openpose.preprocessor.to('cuda:0')
            except Exception:
                pass
            keypoints = openpose(vton_img.resize((384, 512)))
            model_parse, _ = parsing(vton_img.resize((384, 512)))
            # free openpose GPU memory before OOTD UNet/VAE (8GB card)
            try:
                openpose.preprocessor.to('cpu')
            except Exception:
                pass
            torch.cuda.empty_cache()

            mask, mask_gray = get_mask_location(model_type, CATEGORY_DICT_UTILS[category], model_parse, keypoints)
            mask = mask.resize((768, 1024), Image.NEAREST)
            mask_gray = mask_gray.resize((768, 1024), Image.NEAREST)
            masked_vton_img = Image.composite(mask_gray, vton_img, mask)

            imgs = model(
                model_type=model_type, category=CATEGORY_DICT[category],
                image_garm=garm_img, image_vton=masked_vton_img, mask=mask, image_ori=vton_img,
                num_samples=1, num_steps=args.steps, image_scale=args.scale, seed=args.seed,
            )
            imgs[0].save(save_path)
            done += 1
            elapsed = time.time() - t0
            eta = (elapsed / done) * (len(pairs) - done) if done else 0
            print(f'[{i+1}/{len(pairs)}] {model_name} <- {garm_name}  '
                  f'done={done} elapsed={elapsed:.0f}s ETA={eta:.0f}s')
        except Exception as e:
            traceback.print_exc()
            print(f'[!] FAILED {model_name}: {e}')
    print(f'ALL DONE. generated {done}/{len(pairs)} into {out}')


if __name__ == '__main__':
    main()
