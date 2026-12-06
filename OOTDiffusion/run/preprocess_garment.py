# -*- coding: utf-8 -*-
"""
服装图预处理（为 OOTDiffusion 推理准备干净的服装输入）

解决的问题：
  电商服装图通常是「白底 + logo/文字水印 + 功能图标」的详情图，直接送入模型会被
  当成服装特征编码，导致生成结果出现杂色、扭曲、鬼影（见测试 image.png / image1.png）。

处理流程：
  1. rembg (U2Net) 语义去背景  -> 白底、边框文字、外围图标变为透明并去除
  2. 自动裁剪掉透明边缘        -> 得到纯服装的紧边界
  3. 等比缩放到 768x1024 画布内（留边距）
  4. 居中贴到统一浅灰背景      -> 与训练分布一致，轮廓清晰无干扰

用法：
  命令行：  python preprocess_garment.py 输入.jpg 输出.png
  作为模块：from preprocess_garment import preprocess_garment_image
"""

import os
# 首次运行 rembg 会从 HuggingFace 下载 u2net.onnx（约 176MB）。
# 不在此处硬编码镜像——避免海外/无镜像环境被迫走不可达的 hf-mirror.com 而下载失败。
# 国内用户如需加速，请在启动前设置环境变量（一键启动脚本 start.ps1 已默认设置，且不覆盖外部配置）：
#   PowerShell: $env:HF_ENDPOINT = "https://hf-mirror.com"
#   cmd:        set HF_ENDPOINT=https://hf-mirror.com

from pathlib import Path
from PIL import Image
import numpy as np
import cv2

# 延迟导入并复用 rembg session：u2net.onnx 约 176MB，
# 若不显式传 session，remove() 每次调用都会重建会话、重载模型（几十~几百 ms/张）。
_remove = None
_session = None


def _get_remove():
    global _remove, _session
    if _remove is None:
        from rembg import remove, new_session
        _remove = remove
        _session = new_session("u2net")
    return _remove, _session


def _keep_largest_component(rgba, thr=210, open_kernel=3, dilate_kernel=3):
    """只保留 alpha 前景中最大的连通域，去掉吊牌/小 logo/购物袋/水印块等次要前景。

    rembg 的 alpha_matting 会在物体间产生半透明阴影/投影连接桥，导致吊牌、购物袋、
    赠品图案与服装主体在低阈值下连成一片。这里提高阈值断开半透明连接，取最大连通域
    作为服装主体，再膨胀回填以保留主体的半透明边缘，避免硬切。

    :param rgba: PIL.Image RGBA
    :param thr: alpha 二值化阈值（越高越能断开半透明连接，默认 200）
    :param open_kernel: 开运算核大小（断开细线），奇数
    :param dilate_kernel: 主体域膨胀核（回收半透明边缘），奇数
    :return: 处理后的 RGBA
    """
    alpha = np.array(rgba.split()[-1])
    _, binary = cv2.threshold(alpha, thr, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if num <= 1:
        return rgba
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    main_mask = (labels == largest).astype(np.uint8) * 255
    # 膨胀主体域，把半透明边缘纳入，避免边缘被硬切
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_kernel, dilate_kernel))
    main_mask = cv2.dilate(main_mask, dk)
    new_alpha = np.where(main_mask > 0, alpha, 0).astype(np.uint8)
    rgba.putalpha(Image.fromarray(new_alpha))
    return rgba


def preprocess_garment_image(img, target_size=(768, 1024), bg_color=(238, 238, 238),
                              margin=40):
    """
    对服装图做去背景 + 居中归一化。

    :param img: PIL.Image（任意模式）
    :param target_size: (宽, 高)，默认模型输入尺寸 768x1024
    :param bg_color: 背景色 RGB，默认浅灰 #eeeeee
    :param margin: 服装与画布边缘的最小留白（像素）
    :return: PIL.Image (RGB)
    """
    remove, session = _get_remove()

    # 1) 去背景：得到 RGBA，alpha 为前景 mask
    #    rembg 2.0.69 默认 u2net 模型；alpha_matting 精细抠毛发/织物边缘
    #    传入复用的 session，避免每张图重载 u2net.onnx
    img = img.convert("RGBA")
    cut = remove(img, session=session, alpha_matting=True, alpha_matting_foreground_threshold=240,
                 alpha_matting_background_threshold=10, alpha_matting_erode_size=10)

    # 1.5) 只保留最大前景连通域：去掉吊牌、小 logo、购物袋、角标等次要前景，
    #      避免它们被模型当成服装特征编码而产生鬼影
    cut = _keep_largest_component(cut)

    # 1.6) 纯透明/近空兜底：rembg 未识别到前景（alpha 全 0 或占比极低）时，
    #      直接回退到原图，避免后续裁剪/缩放后输出空白灰图
    alpha_arr = np.array(cut.getchannel("A"))
    fg_frac = float((alpha_arr > 10).sum()) / alpha_arr.size
    if fg_frac < 0.005:
        print(f"[preprocess] warn: 前景占比仅 {fg_frac*100:.2f}%，回退原图（未抠图）")
        cut = img.convert("RGBA")

    # 2) 裁掉全透明边缘，得到纯服装紧边界
    bbox = cut.getbbox()
    if bbox:
        cut = cut.crop(bbox)

    # 3) 等比缩放到画布内（保留边距）
    W, H = target_size
    max_w = W - 2 * margin
    max_h = H - 2 * margin
    scale = min(max_w / cut.width, max_h / cut.height)
    new_w = max(1, int(cut.width * scale))
    new_h = max(1, int(cut.height * scale))
    cut = cut.resize((new_w, new_h), Image.LANCZOS)

    # 4) 居中贴到统一灰底
    canvas = Image.new("RGBA", (W, H), (*bg_color, 255))
    x = (W - new_w) // 2
    y = (H - new_h) // 2
    canvas.paste(cut, (x, y), cut)  # 用 alpha 作为粘贴 mask

    return canvas.convert("RGB")


def preprocess_garment_file(in_path, out_path=None, **kwargs):
    """从文件路径加载并预处理，保存到 out_path（默认在同目录加 _cleaned 后缀）"""
    in_path = Path(in_path)
    img = Image.open(in_path)
    result = preprocess_garment_image(img, **kwargs)
    if out_path is None:
        out_path = in_path.with_name(in_path.stem + "_cleaned.png")
    result.save(out_path)
    return out_path, result


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法: python preprocess_garment.py <输入图> [输出图]")
        sys.exit(1)
    out = sys.argv[2] if len(sys.argv) > 2 else None
    saved, _ = preprocess_garment_file(sys.argv[1], out)
    print(f"已保存: {saved}")
