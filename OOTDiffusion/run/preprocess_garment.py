# -*- coding: utf-8 -*-
"""
服装图预处理（为 OOTDiffusion 推理准备干净的服装输入）

解决的问题：
  电商服装图通常是「白底 + logo/文字水印 + 功能图标」的详情图，直接送入模型会被
  当成服装特征编码，导致生成结果出现杂色、扭曲、鬼影（见测试 image.png / image1.png）。

处理流程：
  1. rembg (U2Net) 语义去背景  -> 白底、边框文字、外围图标变为透明并去除
  2. 只保留最大前景连通域      -> 去掉吊牌、logo、购物袋等次要前景
  3. 闭合门襟（内衬填色）      -> 敞开摆放露出的深灰内里用主色填平，
                                  避免模型据此生成"敞开的外套"
  4. 弱化白色图案              -> 大块纯白文字/图形降到低对比，
                                  避免模型把它放大成一团白斑
  5. 自动裁剪掉透明边缘        -> 得到纯服装的紧边界
  6. 等比缩放到 768x1024 画布内（留边距）
  7. 居中贴到纯白背景          -> 除服装主体外其余区域全部为白色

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

# 模型输入画布：白色服装用浅灰底（避免白衣服与白底混在一起），
# 其他颜色服装用纯白底。人物图始终使用白底。
MODEL_CANVAS = (768, 1024)
MODEL_BG = (255, 255, 255)
GARMENT_GRAY_BG = (200, 200, 200)
# 衣长估计的经验阈值（基于正面平铺图前景 bbox 的 h/w）
HEM_RATIO_SHORT = 0.58
HEM_RATIO_NORMAL = 0.72
HEM_RATIO_LONG = 0.85
# 长外套下摆参考肩→膝，0.75 约在大腿中部
HEM_RATIO_THIGH = 0.75

# 服装类型参数模板：统一约束 mask 衣长、推理步数、引导强度与候选数。
# coverage 决定重绘区域：upper=只覆盖上半身；thigh=覆盖到大腿；full=连衣裙全身；lower=下装。
GARMENT_PRESETS = {
    "short_jacket": {
        "label": "短外套/夹克",
        "category": "Upper-body", "model_type": "hd", "coverage": "upper",
        "hem_ratio": HEM_RATIO_SHORT,
        "n_steps": 30, "image_scale": 2.0, "candidate_count": 3,
    },
    "shirt": {
        "label": "衬衫/T恤（常规上装）",
        "category": "Upper-body", "model_type": "hd", "coverage": "upper",
        "hem_ratio": HEM_RATIO_LONG,
        "n_steps": 30, "image_scale": 2.0, "candidate_count": 3,
    },
    "long_coat": {
        "label": "风衣/长外套",
        "category": "Upper-body", "model_type": "hd", "coverage": "thigh",
        "hem_ratio": HEM_RATIO_THIGH,
        "n_steps": 35, "image_scale": 2.2, "candidate_count": 3,
    },
    "dress": {
        "label": "连衣裙",
        "category": "Dress", "model_type": "dc", "coverage": "full",
        "hem_ratio": 0.95,
        "n_steps": 30, "image_scale": 2.0, "candidate_count": 3,
    },
    "bottom": {
        "label": "裤子/半身裙",
        "category": "Lower-body", "model_type": "dc", "coverage": "lower",
        "hem_ratio": HEM_RATIO_NORMAL,
        "n_steps": 30, "image_scale": 2.0, "candidate_count": 3,
    },
}


def get_garment_preset(name):
    """按名称取服装类型模板；auto/未知名称返回 None。"""
    if not name or name == "auto":
        return None
    return GARMENT_PRESETS.get(name)


def fit_to_canvas(img, target_size=MODEL_CANVAS, bg_color=MODEL_BG, margin=0):
    """等比缩放并居中贴到统一画布，保留服装原始宽高比（禁止直接拉伸）。"""
    W, H = target_size
    max_w = max(1, W - 2 * margin)
    max_h = max(1, H - 2 * margin)

    if img.mode in ("RGBA", "LA"):
        src = img.convert("RGBA")
        base = Image.new("RGBA", src.size, (*bg_color, 255))
        base.alpha_composite(src)
        src = base.convert("RGB")
    else:
        src = img.convert("RGB")

    scale = min(max_w / float(src.width), max_h / float(src.height))
    new_w = max(1, int(round(src.width * scale)))
    new_h = max(1, int(round(src.height * scale)))
    resized = src.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("RGB", (W, H), bg_color)
    canvas.paste(resized, ((W - new_w) // 2, (H - new_h) // 2))
    return canvas


def _white_border_mask(rgb, thr=235):
    """返回与图像边框连通的近白区域（背景）；用于白底抠图与衣长估计。"""
    white = np.all(rgb >= thr, axis=2).astype(np.uint8)
    if int(white.sum()) == 0:
        return np.zeros(white.shape, dtype=bool)
    _, labels = cv2.connectedComponents(white, connectivity=4)
    border_labels = (set(labels[0, :].tolist()) | set(labels[-1, :].tolist()) |
                     set(labels[:, 0].tolist()) | set(labels[:, -1].tolist()))
    border_labels.discard(0)
    if not border_labels:
        return np.zeros(white.shape, dtype=bool)
    return np.isin(labels, list(border_labels))


def _near_white_bg_cut(img, thr=235, tol=20):
    """纯白/近白底电商图：只抠掉与边框连通的白色背景，保留白底上的白色服装。

    返回 RGBA；不是白底图（边框白色占比不足）时返回 None，由调用方回退 rembg。
    """
    rgb = np.array(img.convert("RGB"))
    border = np.concatenate([
        rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :],
    ], axis=0)
    if float(np.all(border >= thr, axis=1).mean()) < 0.85:
        return None

    # 背景接近纯白（如 255）时必须用严格阈值：宽松阈值（thr - tol = 215）会把
    # 白色/浅色服装的受光面（亮度 220~235，且与边框连通）一并当成背景淹没掉，
    # 实测白衬衫只剩中间一条，模型拿到的不是一件衣服。
    pure_white = float(np.all(border >= 250, axis=1).mean()) >= 0.97
    bg = _white_border_mask(rgb, thr=250 if pure_white else thr - tol)
    if float(bg.mean()) > 0.98:  # 几乎全图判为背景，可能是误判
        return None

    alpha = np.where(bg, 0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.0)  # 轻微羽化，避免硬边
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def estimate_hem_ratio(img, bg_color=MODEL_BG, tol=10, coverage="upper"):
    """根据服装前景 bbox 的 h/w 粗估衣长，返回 hem_ratio 建议值。

    coverage="upper"：下摆参考肩→髋，用于常规上装；
    coverage="thigh"：下摆参考肩→膝，用于风衣/长外套，0.60~0.75 覆盖大腿。
    阈值基于正面平铺图经验值，模特上身图可能偏差，可在前端手动覆盖。
    """
    arr = np.array(img.convert("RGB")).astype(np.int16)
    gray_bg = np.all(np.abs(arr - np.array(bg_color, dtype=np.int16)) < tol, axis=2)
    # 白色画布/白底也视为背景，避免把留白算进服装 bbox
    white_bg = _white_border_mask(arr.astype(np.uint8), thr=235)
    fg = ~(gray_bg | white_bg)
    if fg.mean() < 0.02:  # 浅色服装与灰底接近，无法可靠估计
        return HEM_RATIO_NORMAL if coverage != "thigh" else HEM_RATIO_THIGH

    ys, xs = np.where(fg)
    h = float(ys.max() - ys.min() + 1)
    w = float(xs.max() - xs.min() + 1)
    if w <= 0:
        return HEM_RATIO_NORMAL if coverage != "thigh" else HEM_RATIO_THIGH
    hw = h / w

    if coverage == "thigh":
        if hw < 1.15:
            return 0.60
        if hw < 1.50:
            return 0.68
        return HEM_RATIO_THIGH

    if hw < 1.15:
        return HEM_RATIO_SHORT
    if hw < 1.50:
        return HEM_RATIO_NORMAL
    return HEM_RATIO_LONG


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
    removed = max(0, num - 2)
    if removed > 0:
        print(f"[preprocess] 去除外围 logo/水印/吊牌等碎块 {removed} 个，仅保留服装主体")
    main_mask = (labels == largest).astype(np.uint8) * 255
    # 膨胀主体域，把半透明边缘纳入，避免边缘被硬切
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_kernel, dilate_kernel))
    main_mask = cv2.dilate(main_mask, dk)
    new_alpha = np.where(main_mask > 0, alpha, 0).astype(np.uint8)
    rgba.putalpha(Image.fromarray(new_alpha))
    return rgba


def _silhouette_and_layers(rgba):
    """返回 (rgb float32, 轮廓 bool, 亮度, 饱和度)。"""
    rgb = np.array(rgba.convert("RGB")).astype(np.float32)
    alpha = np.array(rgba.getchannel("A"))
    sil = alpha > 10
    lum = rgb.mean(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    return rgb, sil, lum, sat


def _fabric_reference(rgb, sil, lum, sat, dark_lum=85.0, sat_min=26.0):
    """取"布料主色"：优先深色/有色布料的中位色，退化时用整体前景中位色。

    深灰内衬（亮度 ~100、饱和度 ~0）与白色图案（亮度 >180）都不满足条件，
    因此不会被算进主色，主色始终代表真正的衣身布料。
    """
    fabric = sil & ((lum < dark_lum) | (sat > sat_min))
    pool = rgb[fabric] if int(fabric.sum()) > 500 else rgb[sil]
    if pool.size == 0:
        return np.array([128.0, 128.0, 128.0], np.float32)
    return np.median(pool, axis=0).astype(np.float32)


def _group_mask(region, close_px=15):
    """把碎块（如一行字母）按邻近关系合并成一整块，用于面积/形状判断。"""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1,) * 2)
    return cv2.dilate(region.astype(np.uint8), k) > 0


def _fill_placket_gap(rgba, max_gap_ratio=0.25, min_depth_ratio=0.15,
                      side_px_ratio=0.02, side_min_px=6, min_area_ratio=0.004,
                      seam_blur=1.5):
    """补上敞开摆放的两片前襟之间的镂空（透明缝隙）。

    去背后，左右前襟之间的空隙是透明的，贴到浅灰画布上就成了一条浅色"内搭"。
    服装编码器据此认为这件衣服是敞开的，生成时模特前襟敞开，而开口处没有内搭
    可画，就被画成皮肤，表现为"露胸口"。

    做法：逐行检查非实心像素（透明或半透明），若一段这样的像素左右两侧紧邻的都是
    实心布料，且宽度不超过衣服宽度的 max_gap_ratio，就判定为门襟缝隙，用左右两侧
    布料的镜像纹理补上并设为不透明。顶部 min_depth_ratio 高度（领窝）不处理，
    保留正常的领口。
    """
    alpha = np.array(rgba.getchannel("A"))
    sil = alpha > 180  # 实心布料；半透明像素多出现在缝隙边缘，也视为待补
    if int(sil.sum()) < 100:
        return rgba, 0.0
    ys, xs = np.where(sil)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    gw, gh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    d = max(side_min_px, int(round(side_px_ratio * gw)))
    max_gap = max(4, int(max_gap_ratio * gw))
    y_start = y0 + int(min_depth_ratio * gh)

    fill = np.zeros(sil.shape, dtype=bool)
    for y in range(y_start, y1 + 1):
        row_sil = sil[y]
        x = x0
        while x <= x1:
            if row_sil[x]:
                x += 1
                continue
            a = x
            while x <= x1 and not row_sil[x]:
                x += 1
            b = x - 1
            if b - a + 1 > max_gap:
                continue
            left = sil[y, max(0, a - d):a]
            right = sil[y, b + 1:min(sil.shape[1], b + 1 + d)]
            if len(left) and len(right) and left.mean() >= 0.9 and right.mean() >= 0.9:
                fill[y, a:b + 1] = True

    if not fill.any():
        return rgba, 0.0
    # 去掉零碎行段：只保留成片的缝隙
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fill = cv2.morphologyEx(fill.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        fill.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(fill)
    for i in range(1, num):
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_area_ratio * float(sil.sum()):
            keep |= labels == i
    fill = keep
    ratio = float(fill.sum()) / float(sil.sum())
    if ratio <= 0.0:
        return rgba, 0.0

    rgb = np.array(rgba.convert("RGB"))
    fabric_color = np.median(rgb[sil], axis=0)
    top = _inner_top_color(rgb, fill)

    # 门控 1：大面积缝隙 + 内搭色与服装主色差异大 -> 补出来必然是一块异色补丁
    if ratio > 0.08 and top is not None and \
            float(np.linalg.norm(np.asarray(top, dtype=np.float32) - fabric_color)) > 60.0:
        print(f"[preprocess] 跳过补门襟：缝隙占轮廓 {ratio*100:.1f}% > 8%，"
              f"且内搭色 {top.astype(int).tolist()} 与服装主色 "
              f"{fabric_color.astype(int).tolist()} 差异过大")
        return rgba, 0.0
    if ratio > 0.15:
        print(f"[preprocess] 跳过补门襟缝隙：缝隙占轮廓 {ratio*100:.1f}%（>15%），疑似误判")
        return rgba, 0.0

    # 纹理能量：用来优先从有格纹/纹理的一侧取源，避免镜像到平滑内衬
    gray_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    fabric_grad = float(grad[sil].mean())

    out = rgb.copy()
    H, W = fill.shape
    for y in range(H):
        xs_f = np.where(fill[y])[0]
        if len(xs_f) == 0:
            continue
        # 每行可能有多段，逐段做镜像：左半取左侧布料，右半取右侧布料
        segs = np.split(xs_f, np.where(np.diff(xs_f) > 1)[0] + 1)
        for seg in segs:
            a, b = int(seg[0]), int(seg[-1])
            for x in seg:
                xl, xr = 2 * a - 1 - int(x), 2 * b + 1 - int(x)
                # 优先从纹理更强的一侧取源（格纹 vs 平滑内衬）
                left_e = float(grad[y, max(0, a - d):a].mean()) if a > 0 else 0.0
                right_e = float(grad[y, b + 1:min(W, b + 1 + d)].mean()) if b + 1 < W else 0.0
                first, second = (xl, xr) if left_e >= right_e else (xr, xl)
                for src in (first, second):
                    src = int(min(max(src, 0), W - 1))
                    if sil[y, src]:
                        break
                out[y, x] = rgb[y, src]

    # 门控 2：补出来的区域纹理明显弱于服装主体 -> 说明镜像到了内衬/背景，
    # 这样的补丁送入模型会变成一块灰/黑色块，直接放弃补缝。
    fill_grad = float(grad[fill].mean())
    if fabric_grad > 1e-3 and fill_grad < fabric_grad * 0.35:
        print(f"[preprocess] 跳过补门襟：填补区域纹理过弱 "
              f"({fill_grad:.1f} < 服装纹理 {fabric_grad:.1f} * 0.35)")
        return rgba, 0.0

    # 缝隙内部轻微模糊，接缝处再做羽化，避免出现一条生硬的镜像边
    blurred = cv2.GaussianBlur(out, (0, 0), seam_blur)
    inner = cv2.erode(fill.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out[inner] = blurred[inner]
    soft = cv2.GaussianBlur(fill.astype(np.float32), (0, 0), 1.0)
    soft3 = np.clip(soft, 0.0, 1.0)[..., None]
    out = out.astype(np.float32) * soft3 + rgb.astype(np.float32) * (1.0 - soft3)
    out = np.clip(out, 0, 255).astype(np.uint8)

    new_alpha = np.where(fill, 255, alpha).astype(np.uint8)
    res = Image.fromarray(out, "RGB").convert("RGBA")
    res.putalpha(Image.fromarray(new_alpha))
    # 两片前襟之间原本若是浅色内搭（白 T 恤等），记下它的颜色：生成结果里模型把
    # 敞开处画成皮肤时，后处理据此补成同色内搭，而不是凭空合成布料纹理
    if top is not None:
        res.info["inner_top"] = [float(v) for v in top]
    res.info.update({k: v for k, v in (getattr(rgba, "info", {}) or {}).items()
                     if k != "inner_top" or top is None})
    print(f"[preprocess] 补门襟缝隙：{int(fill.sum())} px（占轮廓 {ratio*100:.1f}%），"
          f"缝隙原色 {'内搭 ' + str(top.astype(int).tolist()) if top is not None else '非内搭'}")
    return res, ratio


def _inner_top_color(rgb, mask, lum_min=60.0, sat_max=40.0, min_px=200):
    """前襟之间被填平的区域原本若是纯色内搭（T 恤、针织衫，灰/白/深灰均可），
    返回其中位色；接近黑色或带颜色的（外套内里、印花）返回 None。"""
    if int(mask.sum()) < min_px:
        return None
    c = np.median(rgb[mask].astype(np.float32), axis=0)
    if float(c.mean()) < lum_min or float(c.max() - c.min()) > sat_max:
        print(f"[preprocess] 填平区域原色 {c.astype(int).tolist()}，"
              f"亮度 {float(c.mean()):.0f}，饱和 {float(c.max() - c.min()):.0f}，不按内搭处理")
        return None
    return c


def _fill_inner_lining(rgba, min_area_ratio=0.004, lum_lo=88.0, lum_hi=190.0,
                       sat_max=24.0, ring_ratio=0.45, noise_sigma=4.0,
                       min_extent=0.35, max_total_ratio=0.12):
    """用服装主色填平敞开前襟露出的内衬/内里。

    电商外套常被敞开摆放，正面露出深灰色内里。服装编码器会把这块内里当成
    "这件衣服本来就是敞开的"，于是生成结果里外套敞开、模特胸口皮肤一直露到腰部。
    这里把轮廓内成片的中性灰内衬填成布料主色，让模型看到的是闭合衣身。

    只处理同时满足以下条件的区域，避免误伤浅灰/白色服装和格纹（格纹的浅色条纹
    同样是低饱和中亮度，容易被误判成内衬）：
      - 颜色是中性灰（饱和度低）且亮度落在"内衬灰"区间；
      - 面积占轮廓 ≥ min_area_ratio（碎小斑点不动）；
      - 区域形状紧凑（面积/外接框 ≥ min_extent）：内衬是实心块，
        格纹条纹网络是细长连通域，extent 很低；
      - 四周被真实布料包裹（ring_ratio 以上），即它确实位于衣身内部而非边缘；
      - 总填充面积不超过轮廓的 max_total_ratio（防止大范围误判把整件衣服抹平）。
    """
    rgb, sil, lum, sat = _silhouette_and_layers(rgba)
    area_total = int(sil.sum())
    if area_total < 1000:
        return rgba, 0.0

    neutral = sil & (lum >= lum_lo) & (lum <= lum_hi) & (sat <= sat_max)
    if int(neutral.sum()) < area_total * min_area_ratio:
        return rgba, 0.0

    fabric = sil & ((lum < 85.0) | (sat > 26.0))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        neutral.astype(np.uint8), connectivity=8)

    fill = np.zeros(sil.shape, dtype=bool)
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < area_total * min_area_ratio:
            continue
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if bw <= 0 or bh <= 0 or area / float(bw * bh) < min_extent:
            continue  # 细长/网状（格纹条纹、拉链反光）不动
        comp = labels == i
        ring = (cv2.dilate(comp.astype(np.uint8), k9) > 0) & ~comp & sil
        if int(ring.sum()) == 0:
            continue
        if float(fabric[ring].mean()) < ring_ratio:
            continue  # 周围不是布料（如浅色服装整体），跳过
        fill |= comp

    if not fill.any():
        return rgba, 0.0
    ratio = float(fill.sum()) / area_total
    if ratio > max_total_ratio:
        print(f"[preprocess] 跳过闭合门襟：疑似内衬区域占轮廓 {ratio*100:.1f}%"
              f"（>{max_total_ratio*100:.0f}%），判定为格纹/花纹误判")
        return rgba, 0.0

    color = _fabric_reference(rgb, sil, lum, sat)
    rng = np.random.default_rng(12345)
    noise = rng.normal(0.0, noise_sigma, size=(int(fill.sum()), 3)).astype(np.float32)
    out = rgb.copy()
    out[fill] = np.clip(color[None, :] + noise, 0, 255)

    # 轻微模糊只作用于填充区（把周围布料的纹理带进补丁边缘），弱化硬边，
    # 避免模型学到一个"色块补丁"
    smooth = cv2.GaussianBlur(out, (0, 0), 2.0)
    out_img = np.array(rgba.convert("RGB"))
    out_img[fill] = smooth[fill].astype(np.uint8)

    res = Image.fromarray(out_img, "RGB").convert("RGBA")
    res.putalpha(rgba.getchannel("A"))
    res.info.update(getattr(rgba, "info", {}) or {})
    # 露出的若是浅色内搭（而非深色外套内里），记下颜色供后处理补内搭使用
    top = _inner_top_color(rgb, fill)
    if top is not None:
        res.info["inner_top"] = [float(v) for v in top]
    print(f"[preprocess] 闭合门襟：填充内衬 {int(fill.sum())} px（占轮廓 {ratio*100:.1f}%），主色 {color.astype(int).tolist()}")
    return res, ratio


def _soften_white_graphics(rgba, delta=70.0, sat_max=45.0, keep_hint=0.15,
                           inpaint_radius=7, max_ratio=0.25):
    """把深色服装上明显偏亮、低饱和的区域压回布料色，避免模型把它放大成白斑。

    扩散模型的服装编码器分辨率低，腋袖上的一段白色手写体无法还原，会被糊成
    一大片浅色斑块（实测整只袖子都变成浅蓝白）。这里用 inpaint 按四周布料补齐
    这些区域，再保留 keep_hint 比例的原亮度，让参考图里它只是"深色布料上一点
    很淡的浅色纹路"。

    判据用相对亮度而非绝对白：像素亮度 > 布料主色亮度 + delta 且饱和度低。
    这样不依赖具体阈值去"找白字"，也覆盖高光、反光、浅色描边等情况。
    浅色服装（布料主色本身较亮）直接跳过——它不存在"浅色被放大成白斑"的问题。
    彩色印花饱和度高于 sat_max，不受影响。
    """
    rgb, sil, lum, sat = _silhouette_and_layers(rgba)
    alpha = np.array(rgba.getchannel("A"))
    inner = alpha >= 200
    area_total = int(inner.sum())
    if area_total < 1000:
        return rgba, 0.0

    fabric = inner & ((lum < 85.0) | (sat > 26.0))
    if int(fabric.sum()) < 500:
        return rgba, 0.0
    fabric_lum = float(np.median(lum[fabric]))
    if fabric_lum > 120.0:
        return rgba, 0.0  # 浅色服装，无此问题

    bright = inner & (lum > fabric_lum + delta) & (sat < sat_max)
    ratio = float(bright.sum()) / area_total
    if ratio < 0.002 or ratio > max_ratio:
        return rgba, 0.0

    src = np.array(rgba.convert("RGB"))
    patched = cv2.inpaint(src, bright.astype(np.uint8) * 255,
                          inpaint_radius, cv2.INPAINT_TELEA).astype(np.float32)
    out = src.astype(np.float32)
    out[bright] = patched[bright] + keep_hint * (out[bright] - patched[bright])
    out_img = np.clip(out, 0, 255).astype(np.uint8)

    res = Image.fromarray(out_img, "RGB").convert("RGBA")
    res.putalpha(rgba.getchannel("A"))
    res.info.update(getattr(rgba, "info", {}) or {})
    print(f"[preprocess] 压暗高亮区：布料亮度 {fabric_lum:.0f}，"
          f"inpaint 填补 {int(bright.sum())} px（占轮廓 {ratio*100:.1f}%），保留原亮度 {keep_hint}")
    return res, ratio


def _dominant_garment_color(rgba):
    """用 alpha 中心区域估计服装主色，避免背景和边缘阴影干扰。"""
    alpha = np.array(rgba.getchannel("A"))
    ys, xs = np.where(alpha > 0)
    if len(xs) < 100:
        return np.array([255, 255, 255], dtype=np.float32)
    cx, cy = int(np.median(xs)), int(np.median(ys))
    bw = max(8, int((xs.max() - xs.min()) * 0.25))
    bh = max(8, int((ys.max() - ys.min()) * 0.25))
    core = np.zeros_like(alpha, dtype=bool)
    core[max(0, cy - bh):cy + bh, max(0, cx - bw):cx + bw] = True
    core &= alpha > 0
    rgb = np.array(rgba.convert("RGB")).astype(np.float32)
    return np.median(rgb[core], axis=0)


def _is_white_garment(color):
    """主色接近白色：亮度高且 RGB 通道差异很小。"""
    c = np.asarray(color, dtype=np.float32)
    return bool(c.mean() > 200 and (c.max() - c.min()) < 30)


def _remove_large_offcolor_objects(rgba, dominant, min_ratio=0.02):
    """白色服装专用：剔除购物袋、大块赠品等与服装主色差异很大的大型连通块。

    只对白色服装启用，避免误删彩色服装的正常拼色/图案。
    """
    rgb = np.array(rgba.convert("RGB")).astype(np.int16)
    alpha = np.array(rgba.getchannel("A"))
    total = int((alpha > 0).sum())
    if total < 100:
        return rgba

    dist = np.linalg.norm(rgb - np.asarray(dominant, dtype=np.int16)[None, None, :], axis=2)
    far = ((dist > 80) & (alpha > 0)).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(far, 8)
    removed = 0
    for i in range(1, num):
        if int(stats[i, cv2.CC_STAT_AREA]) <= total * min_ratio:
            continue
        comp = (labels == i).astype(np.uint8)
        # 填掉购物袋内部白色 logo 文字等空洞，再向外扩一点吃掉阴影/描边
        comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        comp = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        alpha[comp > 0] = 0
        removed += int((comp > 0).sum())

    if removed == 0:
        return rgba

    # 清掉残影后再取最大连通域，确保只留下服装主体
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        (alpha > 0).astype(np.uint8), 8)
    if num > 1:
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        alpha = np.where(labels == idx, 255, 0).astype(np.uint8)

    # 白色服装再清一次轮廓凸包之外的异色文字/水印：
    # 只删"远离主色且落在衣服主体凸包外"的像素，衣服内部印花/图案保留。
    fabric = ((dist <= 60) & (alpha > 0)).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(fabric, 8)
    if num > 1:
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        ys, xs = np.where(labels == idx)
        if len(xs) > 20:
            hull = cv2.convexHull(np.stack([xs, ys], axis=1).astype(np.int32))
            hull_mask = np.zeros_like(alpha, dtype=np.uint8)
            cv2.fillPoly(hull_mask, [hull], 255)
            hull_mask = cv2.dilate(
                hull_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
            extern = (alpha > 0) & (hull_mask == 0) & (dist > 50)
            alpha[extern] = 0
            removed += int(extern.sum())

            # 再按"白布主体 bbox + 少量留白"硬裁一次，彻底去掉左侧促销文字/
            # 角标等仍在 alpha 里的外围内容（等价于用户允许的 logo 区域裁剪）。
            pad = 12
            y1 = max(0, int(ys.min()) - pad)
            y2 = min(alpha.shape[0], int(ys.max()) + pad + 1)
            x1 = max(0, int(xs.min()) - pad)
            x2 = min(alpha.shape[1], int(xs.max()) + pad + 1)
            box_mask = np.zeros_like(alpha, dtype=np.uint8)
            box_mask[y1:y2, x1:x2] = 255
            outside = (alpha > 0) & (box_mask == 0)
            alpha[outside] = 0
            removed += int(outside.sum())

    print(f"[preprocess] 白色服装：剔除大型无关物体 {removed} px（购物袋/赠品等）")
    out = rgba.copy()
    out.putalpha(Image.fromarray(alpha, "L"))
    return out


def preprocess_garment_image(img, target_size=(768, 1024), bg_color=None,
                              margin=40, close_placket=True,
                              soften_white_text=True):
    """
    对服装图做去背景 + 去除外围 logo/水印 + 按颜色选底 + 闭合门襟 + 白字弱化。

    :param img: PIL.Image（任意模式）
    :param target_size: (宽, 高)，默认模型输入尺寸 768x1024
    :param bg_color: 背景色 RGB；None 时自动判断：
                     白色服装 -> 浅灰 #eeeeee，其他颜色 -> 纯白 #ffffff
    :param margin: 服装与画布边缘的最小留白（像素）
    :param close_placket: 用主色填平敞开前襟露出的内衬（默认开）
    :param soften_white_text: 弱化大块纯白文字/图案（默认开）
    :return: PIL.Image (RGB)
    """
    # 1) 去背景：纯白底电商图优先用连通域阈值；白衣服会被阈值当成背景，
    #    前景占比明显偏小时回退 rembg 语义分割。
    img = img.convert("RGBA")
    cut = _near_white_bg_cut(img)
    if cut is not None:
        a = np.array(cut.getchannel("A"))
        if float((a > 10).sum()) / a.size < 0.12:
            cut = None
    if cut is None:
        remove, session = _get_remove()
        # rembg 2.0.69 默认 u2net 模型；alpha_matting 精细抠毛发/织物边缘
        # 传入复用的 session，避免每张图重载 u2net.onnx
        cut = remove(img, session=session, alpha_matting=True,
                     alpha_matting_foreground_threshold=240,
                     alpha_matting_background_threshold=10,
                     alpha_matting_erode_size=10)

    # 1.5) 只保留最大前景连通域：去掉吊牌、小 logo、购物袋、角标等次要前景，
    #      避免它们被模型当成服装特征编码而产生鬼影
    cut = _keep_largest_component(cut)

    # 1.55) 服装颜色判断：白色服装剔除购物袋/赠品等大型异色物体，并使用浅灰底；
    #       其他颜色使用纯白底。显式传入 bg_color 时以调用方为准。
    dominant = _dominant_garment_color(cut)
    white_garment = _is_white_garment(dominant)
    if white_garment:
        cut = _remove_large_offcolor_objects(cut, dominant)
    chosen_bg = bg_color if bg_color is not None else (
        GARMENT_GRAY_BG if white_garment else MODEL_BG)
    print(f"[preprocess] 服装主色 RGB={tuple(int(v) for v in dominant)}，"
          f"判定为{'白色' if white_garment else '彩色'}服装，"
          f"输出{'浅灰' if chosen_bg == GARMENT_GRAY_BG else '纯白'}底")

    # 1.6) 纯透明/近空兜底：rembg 未识别到前景（alpha 全 0 或占比极低）时，
    #      直接回退到原图，避免后续裁剪/缩放后输出空白图
    alpha_arr = np.array(cut.getchannel("A"))
    fg_frac = float((alpha_arr > 10).sum()) / alpha_arr.size
    if fg_frac < 0.005:
        print(f"[preprocess] warn: 前景占比仅 {fg_frac*100:.2f}%，回退原图（未抠图）")
        cut = img.convert("RGBA")

    # 1.65) 补门襟缝隙：敞开摆放的两片前襟之间的透明缝隙贴到灰底后像一条浅色内搭，
    #      模型会据此生成敞开的前襟并把开口画成皮肤，这里先用两侧布料镜像补平。
    if close_placket:
        cut, _ = _fill_placket_gap(cut)

    # 1.7) 闭合门襟：敞开摆放露出的内衬用主色填平，
    #      否则模型会据此生成"敞开的外套"，模特胸口皮肤一路露到腰。
    if close_placket:
        cut, _ = _fill_inner_lining(cut)

    # 1.8) 弱化大块纯白文字/图案：模型的服装编码器分辨率低，
    #      会把袖子上的一段白色手写体放大成一团白斑。
    if soften_white_text:
        cut, _ = _soften_white_graphics(cut)

    # 2) 裁掉全透明边缘，得到纯服装紧边界
    bbox = cut.getbbox()
    if bbox:
        cut = cut.crop(bbox)

    # 3) 等比缩放并居中贴到画布（保留原始宽高比，禁止拉伸）
    result = fit_to_canvas(cut, target_size=target_size, bg_color=chosen_bg, margin=margin)
    result.info["bg_color"] = chosen_bg
    inner_top = (getattr(cut, "info", {}) or {}).get("inner_top")
    if inner_top:
        result.info["inner_top"] = list(inner_top)
    return result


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
