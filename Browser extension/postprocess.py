# -*- coding: utf-8 -*-
"""
虚拟试穿后处理优化模块（路径 A）。

不修改 OOTDiffusion 项目内任何文件，仅在 api_server 推理完成后做像素级增强：

1. preserve_identity  —— 身份/背景保持：把原图中 mask 外的脸、四肢、背景像素
                         原样贴回，只保留模型生成的服装区域，消除潜空间重编码
                         导致的非目标区域漂移（脸变形、背景变色、肢体糊）。
2. feather_mask       —— mask 边界羽化 + 可选膨胀，让服装与皮肤/背景过渡自然，
                         消除硬边拼接痕。
3. score_result / select_best —— 多种子采样时按"服装颜色保留度"打分选优，
                         规避随机差结果，稳定输出质量。
"""
import numpy as np
import cv2
from PIL import Image

# 服装去背后画布底色（preprocess_garment 填充的灰底），评分时排除
_BG_GRAY = 238


def _to_arr(img):
    return np.array(img.convert("RGB"))


def feather_mask(mask, dilate=0, feather=5):
    """把二值 mask 转成 [0,1] 浮点混合权重。

    :param mask: PIL.Image 二值图（255=生成服装区, 0=保留原图）
    :param dilate: 膨胀像素数（>0 时扩大生成区覆盖，避免边缘出现原衣缝隙）
    :param feather: 高斯羽化 sigma（>0 时软化边界，消除拼接痕）
    :return: np.float32 (H,W)，1=用生成图, 0=用原图
    """
    m = np.array(mask)
    if m.ndim == 3:
        m = m[..., 0]
    blend = (m > 127).astype(np.float32)
    if dilate and dilate > 0:
        k = np.ones((3, 3), np.uint8)
        blend = cv2.dilate(blend, k, iterations=int(dilate))
    if feather and feather > 0:
        blend = cv2.GaussianBlur(blend, (0, 0), sigmaX=float(feather))
    return np.clip(blend, 0.0, 1.0).astype(np.float32)


def preserve_identity(original, generated, mask, dilate=0, feather=6):
    """像素级合成：mask 内用生成图，mask 外用原图，边界羽化过渡。

    :param original: PIL.Image 模特原图（与 generated 同尺寸，如 768x1024）
    :param generated: PIL.Image 模型输出
    :param mask: PIL.Image 推理用的二值 mask（255=生成区）
    :return: PIL.Image 合成结果
    """
    gen = _to_arr(generated)
    ori = _to_arr(original)
    h, w = gen.shape[:2]
    # 尺寸兜底：理论上两者都是 768x1024；不一致时以生成图为准
    if ori.shape[:2] != (h, w):
        ori = np.array(original.convert("RGB").resize((w, h)))
    if mask.size != (w, h):
        mask = mask.resize((w, h), Image.NEAREST)

    blend = feather_mask(mask, dilate=dilate, feather=feather)  # (H,W) 1=gen
    blend3 = blend[..., None]  # (H,W,1) 广播到 3 通道
    out = gen.astype(np.float32) * blend3 + ori.astype(np.float32) * (1.0 - blend3)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _non_bg_mask(arr):
    """返回服装区域布尔 mask（排除近灰画布底）。"""
    return ~np.all(np.abs(arr.astype(np.int16) - _BG_GRAY) < 10, axis=2)


def score_result(result, garment_ref):
    """给一张结果图打分：与参考服装图的颜色直方图交叠（越高=服装特征保留越好）。

    仅用于同一次请求内多个候选的相对排序。
    :param result: PIL.Image 生成结果
    :param garment_ref: PIL.Image 预处理后的服装图（灰底）
    :return: float [0,1]
    """
    res = _to_arr(result)
    garm = _to_arr(garment_ref)
    fg = _non_bg_mask(garm)
    if fg.sum() < 50:  # 服装前景过少（纯白图等），退化到全图比较
        a = garm.reshape(-1, 3)
    else:
        a = garm[fg]
    b = res.reshape(-1, 3)
    # 量化到 16 级/通道，减少噪声影响
    a_q = (a // 16).astype(np.int32)
    b_q = (b // 16).astype(np.int32)
    bins = 16
    ha = np.zeros((bins, bins, bins), dtype=np.float64)
    hb = np.zeros((bins, bins, bins), dtype=np.float64)
    np.add.at(ha, (a_q[:, 0], a_q[:, 1], a_q[:, 2]), 1)
    np.add.at(hb, (b_q[:, 0], b_q[:, 1], b_q[:, 2]), 1)
    if ha.sum() == 0 or hb.sum() == 0:
        return 0.0
    ha /= ha.sum()
    hb /= hb.sum()
    return float(np.minimum(ha, hb).sum())


def select_best(results, garment_ref):
    """从多个候选结果中选服装颜色保留最好的一张。

    :param results: list[PIL.Image]
    :param garment_ref: PIL.Image 预处理后的服装图
    :return: (best_index, best_score, scores)
    """
    scores = [score_result(r, garment_ref) for r in results]
    best = int(np.argmax(scores))
    return best, scores[best], scores


def exclude_hand_regions(mask, keypoints, radius_factor=0.7, width_factor=0.5,
                         shift_factor=0.5, hand_rmin=35.0, hand_rmax=90.0):
    """用 OpenPose 关键点把"手部"从重绘 mask 中挖掉，强制手部保留原图，
    避免扩散模型重绘导致的手部变形。

    几何设计（避免误挖袖子/躯干，即防止"衣服没盖住上半身"）：
      以手腕为基准，沿前臂方向（肘→腕）向**手掌外侧**偏移得到手掌中心，
      在该处挖一个椭圆——长轴沿前臂（覆盖手掌长）、短轴垂直（覆盖手掌宽）。
      这样挖空区只落在腕部以远的手掌/手指，不会向上侵吞前臂和袖子，
      也不会侵入躯干（衬衫）区域。

    不依赖脆弱的人体解析手臂标签（parsing 常把手误判进重绘区），
    直接由关键点确定手部位置，确定性更强。

    :param mask: PIL.Image 二值 mask（255=重绘, 0=保留），尺寸为最终输出尺寸
    :param keypoints: openpose 输出 dict，pose_keypoints_2d 为 384x512 尺度坐标
    :param radius_factor: 椭圆长轴(手掌长) = 前臂长 × 该系数
    :param width_factor: 椭圆短轴(手掌宽) = 前臂长 × 该系数
    :param shift_factor: 手掌中心相对腕点向外偏移 = 前臂长 × 该系数
    :return: PIL.Image 修改后的 mask（手部区域置 0）
    """
    if not isinstance(keypoints, dict) or "pose_keypoints_2d" not in keypoints:
        return mask
    pose = np.array(keypoints["pose_keypoints_2d"], dtype=np.float32).reshape((-1, 2))
    if pose.shape[0] < 8:
        return mask
    m = np.array(mask)
    if m.ndim == 3:
        m = m[..., 0].copy()
    else:
        m = m.copy()
    H, W = m.shape[:2]
    # openpose 在 384x512 图上推理，坐标需映射到 mask 尺寸
    sx, sy = W / 384.0, H / 512.0
    p = pose * np.array([sx, sy], dtype=np.float32)  # 映射到 mask 尺度
    # (腕点索引, 肘点索引)
    pairs = [(4, 3), (7, 6)]
    for wi, ei in pairs:
        wrist = p[wi]
        elbow = p[ei]
        if wrist[0] <= 1.0 and wrist[1] <= 1.0:  # 该腕点未检测到
            continue
        v = wrist - elbow
        flen = float(np.hypot(v[0], v[1]))
        if flen < 1.0 or (elbow[0] <= 1.0 and elbow[1] <= 1.0):
            # 无肘点无法定向，退化为以腕为心的小圆
            cv2.circle(m, (int(round(wrist[0])), int(round(wrist[1]))),
                       60, 0, thickness=-1)
            continue
        d = v / flen  # 前臂方向，指向手掌
        # 手掌中心：腕点沿前臂向外偏移
        cx, cy = wrist + shift_factor * flen * d
        a = max(hand_rmin, min(hand_rmax, flen * radius_factor))   # 长轴(手掌长)
        b = max(25.0, min(70.0, flen * width_factor))              # 短轴(手掌宽)
        angle = float(np.degrees(np.arctan2(d[1], d[0])))
        cv2.ellipse(m, (int(round(cx)), int(round(cy))),
                    (int(round(a)), int(round(b))), angle, 0, 360, 0, thickness=-1)
    return Image.fromarray(m)
