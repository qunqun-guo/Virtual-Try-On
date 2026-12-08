# -*- coding: utf-8 -*-
"""人物图去背景 / 背景还原（插件后端与 Gradio 共用）。

流程：
  1. isnet 提取人物 alpha，只保留最大连通域；
  2. 仅填补不与画面边界连通的内部空洞，避免把真实背景填进人物；
  3. 先在白底人物图上跑人体解析，再用「解析非背景区域」约束 alpha，
     去掉肩后衣物、货架、水印等离体背景块；
  4. 清理发丝边缘的高饱和红色残留，腐蚀 1px 去边、羽化 1px 抗锯齿；
  5. 用白底人物图送试穿模型；
  6. 生成完成后，用「人物轮廓 ∪ 服装重绘区」把结果贴回原背景。
"""

import numpy as np
import cv2
from PIL import Image, ImageFilter

_session = None


def _get_session():
    """优先 isnet（人物边缘更干净），不可用时回退 u2net；会话全局复用。"""
    global _session
    if _session is None:
        from rembg import new_session
        try:
            _session = new_session("isnet-general-use")
        except Exception:
            _session = new_session("u2net")
    return _session


def _largest_component(mask):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), 8)
    if num <= 1:
        return mask
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == idx, 255, 0).astype(np.uint8)


def _fill_interior_holes(mask):
    """只填补不接触画面边界的内部空洞。"""
    bg = (mask < 128).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bg, 8)
    h, w = mask.shape
    out = mask.copy()
    for i in range(1, num):
        x, y, ww, hh, area = stats[i]
        if area < 4:
            continue
        if x <= 0 or y <= 0 or x + ww >= w or y + hh >= h:
            continue
        out[labels == i] = 255
    return out


def segment_person(image):
    """返回人物 RGBA 与原始 alpha（未做边缘腐蚀/羽化）。"""
    from rembg import remove

    img = image.convert("RGB")
    raw = remove(img, session=_get_session(), only_mask=True)
    arr = np.array(raw.convert("L")) if isinstance(raw, Image.Image) else np.array(raw)
    arr = (arr > 127).astype(np.uint8) * 255
    arr = _largest_component(arr)
    arr = _fill_interior_holes(arr)

    alpha = Image.fromarray(arr, "L")
    rgba = img.convert("RGBA")
    rgba.putalpha(alpha)
    return rgba, alpha


def composite_on(image, alpha, bg_color=(255, 255, 255)):
    """把人物 alpha 合成到指定纯色底。"""
    rgba = image.convert("RGBA")
    rgba.putalpha(alpha)
    bg = Image.new("RGB", rgba.size, bg_color)
    bg.paste(rgba, (0, 0), rgba)
    return bg


def refine_alpha(original, alpha, model_parse):
    """用人体解析约束 alpha，清理离体背景块与发丝边缘背景色残留。"""
    w, h = alpha.size
    parse = np.array(model_parse.resize((w, h), Image.NEAREST))
    a = np.array(alpha)

    # 解析非背景区域膨胀少量余量，避免把真实头发/手臂裁掉
    pad = max(7, int(round(w * 0.017)))
    region = cv2.dilate((parse != 0).astype(np.uint8) * 255,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                  (pad * 2 + 1, pad * 2 + 1)))
    a = np.minimum(a, region)

    # 发丝/轮廓边缘的高饱和红色残留（背景衣物、货架）直接剔除
    rgb = np.array(original.convert("RGB")).astype(np.int16)
    edge_bg = cv2.dilate((a == 0).astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    hair = parse == 2
    red_fringe = ((rgb[..., 0] > 95) &
                  (rgb[..., 0] - rgb[..., 1] > 38) &
                  (rgb[..., 0] - rgb[..., 2] > 38) & (a > 0))
    a[red_fringe & (hair | edge_bg)] = 0

    # 腐蚀 1px 去边 + 羽化 1px 抗锯齿
    a = cv2.erode(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    a = cv2.GaussianBlur(a, (3, 3), 0)
    return Image.fromarray(a, "L")


def prepare_tryon_person(image, openpose_model, parsing_model):
    """完整的推理前人物准备。

    返回 (白底人物图, 原图, 人物 alpha, 关键点, 人体解析)。
    去背景失败时回退为原图 + 全前景，不阻断推理。
    """
    original = image.convert("RGB").resize((768, 1024))
    try:
        _, alpha_raw = segment_person(original)
        if float((np.array(alpha_raw) > 127).mean()) < 0.02:
            raise ValueError("人物前景占比过低")
        white_cut = composite_on(original, alpha_raw)
        keypoints = openpose_model(white_cut.resize((384, 512)))
        model_parse, _ = parsing_model(white_cut.resize((384, 512)))
        alpha = refine_alpha(original, alpha_raw, model_parse)
        return composite_on(original, alpha), original, alpha, keypoints, model_parse
    except Exception as e:
        print(f"[warn] 人物去背景失败，回退原图推理: {e}")
        fallback = Image.new("L", original.size, 255)
        keypoints = openpose_model(original.resize((384, 512)))
        model_parse, _ = parsing_model(original.resize((384, 512)))
        return original, original, fallback, keypoints, model_parse


def clamp_mask_to_person(mask, alpha, margin_ratio=0.02):
    """把重绘 mask 限制在人物轮廓 + 少量余量内，防止背景混入重绘区。"""
    w, _ = mask.size
    px = max(4, int(round(w * margin_ratio)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px * 2 + 1, px * 2 + 1))
    a = cv2.dilate(np.array(alpha.resize(mask.size, Image.NEAREST)), k)
    out = np.minimum(np.array(mask), a)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return Image.fromarray(out, "L")


def restore_background(result, original, person_alpha, clothing_mask, feather=2):
    """生成结果贴回原背景：人物轮廓 ∪ 服装重绘区 取生成图，其余取原图。"""
    union = np.maximum(np.array(person_alpha), np.array(clothing_mask))
    union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    m = Image.fromarray(union, "L")
    if feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(feather))
    return Image.composite(result, original, m)
