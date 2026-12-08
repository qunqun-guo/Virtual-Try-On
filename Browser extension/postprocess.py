# -*- coding: utf-8 -*-
"""
虚拟试穿后处理优化模块（路径 A）。

不修改 OOTDiffusion 项目内任何文件，仅在 api_server 推理完成后做像素级增强。
"""
import numpy as np
import cv2
from PIL import Image

# 服装去背后画布底色（preprocess_garment 填充的灰底），评分时排除
_BG_GRAY = 238


def _to_arr(img):
    return np.array(img.convert("RGB"))


def feather_mask(mask, dilate=0, feather=5, partitioned=True):
    """把二值 mask 转成 [0,1] 浮点混合权重。

    partitioned=True 时按区域使用不同羽化半径：
      - 下摆带（mask 底部约 10% 高度）用较硬边缘，避免下摆发虚；
      - 左右侧边带（各约 12% 宽度）用较软过渡，弱化腰侧/腋下拼接感；
      - 其余区域使用基准半径。
    """
    m = np.array(mask)
    if m.ndim == 3:
        m = m[..., 0]
    binary = (m > 127).astype(np.float32)
    if dilate and dilate > 0:
        k = np.ones((3, 3), np.uint8)
        binary = cv2.dilate(binary, k, iterations=int(dilate))
    if not feather or feather <= 0:
        return np.clip(binary, 0.0, 1.0).astype(np.float32)

    base = cv2.GaussianBlur(binary, (0, 0), sigmaX=float(feather))
    if not partitioned:
        return np.clip(base, 0.0, 1.0).astype(np.float32)

    ys, xs = np.where(binary > 0.5)
    if len(xs) == 0:
        return np.clip(base, 0.0, 1.0).astype(np.float32)

    h = float(max(1, ys.max() - ys.min() + 1))
    w = float(max(1, xs.max() - xs.min() + 1))
    yy = np.arange(binary.shape[0], dtype=np.float32)[:, None]
    xx = np.arange(binary.shape[1], dtype=np.float32)[None, :]

    # 下摆权重 t：mask 底部 10% 高度内为 1，向上平滑到 0
    bottom_band = max(6.0, h * 0.10)
    t = np.clip((yy - (ys.max() - bottom_band)) / bottom_band, 0.0, 1.0)
    # 侧边权重 s：左右各 12% 宽度内为 1，向中间平滑到 0
    side_band = max(8.0, w * 0.12)
    side_dist = np.minimum(xx - xs.min(), xs.max() - xx)
    s = np.clip((side_band - side_dist) / side_band, 0.0, 1.0)

    # 平滑分区权重，避免硬接缝
    smooth_sigma = max(2.0, float(feather))
    t = cv2.GaussianBlur(t, (0, 0), sigmaX=smooth_sigma)
    s = cv2.GaussianBlur(s, (0, 0), sigmaX=smooth_sigma)

    hard = cv2.GaussianBlur(binary, (0, 0), sigmaX=max(1.5, feather * 0.6))
    soft = cv2.GaussianBlur(binary, (0, 0), sigmaX=max(2.0, feather * 1.5))

    # 三档权重按区域平滑混合，保证任意位置权重和为 1
    w_hard = t
    w_soft = s * (1.0 - t)
    w_mid = (1.0 - t) * (1.0 - s)
    blend = hard * w_hard + soft * w_soft + base * w_mid
    return np.clip(blend, 0.0, 1.0).astype(np.float32)


def preserve_identity(original, generated, mask, dilate=0, feather=6):
    """像素级合成：mask 内用生成图，mask 外用原图；边界按区域分区羽化。"""
    gen = _to_arr(generated)
    ori = _to_arr(original)
    h, w = gen.shape[:2]
    if ori.shape[:2] != (h, w):
        ori = np.array(original.convert("RGB").resize((w, h)))
    if mask.size != (w, h):
        mask = mask.resize((w, h), Image.NEAREST)

    blend = feather_mask(mask, dilate=dilate, feather=feather)
    blend3 = blend[..., None]
    out = gen.astype(np.float32) * blend3 + ori.astype(np.float32) * (1.0 - blend3)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _non_bg_mask(arr):
    """返回服装前景 mask，排除浅灰画布底。"""
    return ~np.all(np.abs(arr.astype(np.int16) - _BG_GRAY) < 10, axis=2)


def _histogram_overlap(a, b, bins=16):
    a_q = (a // 16).astype(np.int32)
    b_q = (b // 16).astype(np.int32)
    ha = np.zeros((bins, bins, bins), dtype=np.float64)
    hb = np.zeros((bins, bins, bins), dtype=np.float64)
    np.add.at(ha, (a_q[:, 0], a_q[:, 1], a_q[:, 2]), 1)
    np.add.at(hb, (b_q[:, 0], b_q[:, 1], b_q[:, 2]), 1)
    if ha.sum() == 0 or hb.sum() == 0:
        return 0.0
    ha /= ha.sum()
    hb /= hb.sum()
    return float(np.minimum(ha, hb).sum())


def _mask_array(mask, size):
    """把 mask 统一成指定尺寸的布尔数组；None 或异常时返回 None。"""
    if mask is None:
        return None
    if mask.size != size:
        mask = mask.resize(size, Image.NEAREST)
    arr = np.array(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr > 127


def _garment_foreground(arr):
    """服装前景 mask；白色/浅色服装与灰底接近时，占比过低则退回整图。"""
    fg = _non_bg_mask(arr)
    if fg.mean() < 0.02:
        fg = np.ones(fg.shape, dtype=bool)
    return fg


def _crop_gray_pair(result, garment_ref, mask=None):
    """返回服装前景与生成图对应区域的灰度裁剪（96x128），用于纹理对比。"""
    garm = _to_arr(garment_ref)
    fg = _garment_foreground(garm)
    ys, xs = np.where(fg)
    garm_crop = garm[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    garm_crop = cv2.resize(garm_crop, (96, 128), interpolation=cv2.INTER_AREA)

    res = _to_arr(result)
    h, w = res.shape[:2]
    mask_arr = _mask_array(mask, (w, h))
    if mask_arr is not None and mask_arr.sum() >= 50:
        ys2, xs2 = np.where(mask_arr)
        pad_x = max(1, int((xs2.max() - xs2.min() + 1) * 0.05))
        pad_y = max(1, int((ys2.max() - ys2.min() + 1) * 0.05))
        x1, x2 = max(0, xs2.min() - pad_x), min(w, xs2.max() + 1 + pad_x)
        y1, y2 = max(0, ys2.min() - pad_y), min(h, ys2.max() + 1 + pad_y)
        res_crop = res[y1:y2, x1:x2]
    else:
        # 无 mask 时退回中上部中心裁剪，减少背景干扰
        res_crop = res[int(h * 0.18):int(h * 0.72), int(w * 0.18):int(w * 0.82)]
    res_crop = cv2.resize(res_crop, (96, 128), interpolation=cv2.INTER_AREA)

    return (cv2.cvtColor(garm_crop, cv2.COLOR_RGB2GRAY),
            cv2.cvtColor(res_crop, cv2.COLOR_RGB2GRAY))


def _orientation_hist(gray, bins=18):
    """梯度方向直方图（0~π），用于衡量格纹/条纹方向是否一致。"""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    angle = (np.arctan2(gy, gx) + np.pi) % np.pi
    hist, _ = np.histogram(angle, bins=bins, range=(0.0, np.pi), weights=mag)
    hist = hist.astype(np.float64)
    hist /= (hist.sum() + 1e-6)
    return hist


def _cosine(a, b):
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0


def _orientation_similarity(gray_a, gray_b):
    return _cosine(_orientation_hist(gray_a), _orientation_hist(gray_b))


def _radial_spectrum(gray, bins=24):
    """FFT 径向频谱，去掉直流分量，保留纹理频率分布。"""
    g = gray.astype(np.float32)
    g -= g.mean()
    spec = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    h, w = g.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((yy - cy) / float(h)) ** 2 + ((xx - cx) / float(w)) ** 2)
    idx = np.clip((r * 2 * bins).astype(np.int32), 0, bins - 1)
    prof = np.bincount(idx.ravel(), weights=spec.ravel(), minlength=bins)
    prof = prof[1:]  # 去掉直流
    prof /= (prof.sum() + 1e-6)
    return prof


def _frequency_similarity(gray_a, gray_b):
    """比较纹理频率分布，近似衡量格纹密度是否被放大或抹平。"""
    return _cosine(_radial_spectrum(gray_a), _radial_spectrum(gray_b))


def _edge_density(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    peak = float(mag.max())
    if peak <= 1e-6:
        return 0.0
    return float((mag > peak * 0.15).mean())


def _edge_density_similarity(gray_a, gray_b):
    da, db = _edge_density(gray_a), _edge_density(gray_b)
    return float(1.0 - abs(da - db) / max(da, db, 1e-6))


def _boundary_seam_score(result, original, mask):
    """mask 边界两侧颜色跳变越小，拼接越自然。"""
    if original is None or mask is None:
        return 0.5
    res = _to_arr(result)
    h, w = res.shape[:2]
    ori = np.array(original.convert("RGB").resize((w, h)))
    mask_arr = _mask_array(mask, (w, h))
    if mask_arr is None:
        return 0.5
    binary = mask_arr.astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    boundary = cv2.dilate(binary, k, iterations=2) - cv2.erode(binary, k, iterations=2)
    if boundary.sum() == 0:
        return 0.5
    diff = np.abs(res.astype(np.float32) - ori.astype(np.float32)).mean(axis=2)
    mean_diff = float(diff[boundary > 0].mean())
    return float(np.clip(1.0 - mean_diff / 60.0, 0.0, 1.0))


def score_result(result, garment_ref, original=None, mask=None):
    """综合评估候选：颜色 35%、纹理方向 25%、频率 20%、边缘密度 10%、边界衔接 10%。"""
    res = _to_arr(result)
    garm = _to_arr(garment_ref)
    fg = _garment_foreground(garm)
    a = garm[fg]

    h, w = res.shape[:2]
    mask_arr = _mask_array(mask, (w, h))
    if mask_arr is not None and mask_arr.sum() >= 50:
        b = res[mask_arr]
    else:
        b = res.reshape(-1, 3)

    gray_garm, gray_res = _crop_gray_pair(result, garment_ref, mask)
    color_score = _histogram_overlap(a, b)
    orientation_score = _orientation_similarity(gray_garm, gray_res)
    frequency_score = _frequency_similarity(gray_garm, gray_res)
    edge_score = _edge_density_similarity(gray_garm, gray_res)
    seam_score = _boundary_seam_score(result, original, mask)

    composite = (0.35 * color_score + 0.25 * orientation_score +
                 0.20 * frequency_score + 0.10 * edge_score + 0.10 * seam_score)
    return float(np.clip(composite, 0.0, 1.0))


def select_best(results, garment_ref, original=None, mask=None):
    """从多个候选中选择颜色/纹理方向/频率/边缘/边界衔接综合分数最高的一张。"""
    scores = [score_result(r, garment_ref, original, mask) for r in results]
    best = int(np.argmax(scores))
    return best, scores[best], scores


def exclude_hand_regions(mask, keypoints, radius_factor=0.5, width_factor=0.32,
                         shift_factor=0.35, hand_rmin=20.0, hand_rmax=55.0,
                         hand_bmin=12.0, hand_bmax=34.0, image=None,
                         garment_margin=1.25):
    """用 OpenPose 关键点把手部从重绘 mask 中挖掉。

    椭圆只覆盖腕点之外的手掌区域，不再向上侵入手腕/袖口；
    长外套下摆和袖口可自然延伸，不会因手部保护被横向裁剪。

    image 不为 None 时启用"只挖肤色"模式：椭圆范围内的像素若明显更接近
    服装色而不是手部色，则保留在 mask 内。手臂下垂时袖口正好与手掌重叠，
    纯几何椭圆会把袖口一起挖掉，导致袖口残留原衣物的颜色。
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
    sx, sy = W / 384.0, H / 512.0
    p = pose * np.array([sx, sy], dtype=np.float32)
    pairs = [(4, 3), (7, 6)]
    holes = np.zeros(m.shape, dtype=np.uint8)      # 椭圆覆盖的全部区域
    for wi, ei in pairs:
        wrist = p[wi]
        elbow = p[ei]
        if wrist[0] <= 1.0 and wrist[1] <= 1.0:
            continue
        v = wrist - elbow
        flen = float(np.hypot(v[0], v[1]))
        if flen < 1.0 or (elbow[0] <= 1.0 and elbow[1] <= 1.0):
            cv2.circle(holes, (int(round(wrist[0])), int(round(wrist[1]))),
                       25, 255, thickness=-1)
            continue
        d = v / flen
        cx, cy = wrist + shift_factor * flen * d
        a = max(hand_rmin, min(hand_rmax, flen * radius_factor))
        b = max(hand_bmin, min(hand_bmax, flen * width_factor))
        angle = float(np.degrees(np.arctan2(d[1], d[0])))
        cv2.ellipse(holes, (int(round(cx)), int(round(cy))),
                    (int(round(a)), int(round(b))), angle, 0, 360, 255, thickness=-1)

    cut = holes > 0
    if image is None or not cut.any():
        m[cut] = 0
        return Image.fromarray(m)

    # 只挖肤色：比较每个像素到"手部色"和"服装色"的距离，
    # 明显更像服装的保留（袖口/罗纹边与手掌重叠的情况）。
    rgb = np.array(image.convert("RGB")).astype(np.float32)
    if rgb.shape[:2] != m.shape[:2]:
        rgb = np.array(image.convert("RGB").resize((W, H))).astype(np.float32)
    keep = (m > 127) & ~cut
    if int(keep.sum()) < 100:
        m[cut] = 0
        return Image.fromarray(m)
    garment_color = np.median(rgb[keep], axis=0)
    in_cut = cut & (m > 127)
    hand_color = (np.median(rgb[in_cut], axis=0) if int(in_cut.sum()) > 50
                  else np.array([200.0, 170.0, 150.0], np.float32))

    d_g = np.linalg.norm(rgb - garment_color[None, None, :], axis=2)
    d_h = np.linalg.norm(rgb - hand_color[None, None, :], axis=2)
    restore = cut & (d_g * garment_margin < d_h)
    m[cut & ~restore] = 0
    return Image.fromarray(m)


def exclude_parse_regions(mask, model_parse, protected_labels=(0, 1, 2, 3, 9, 10, 11, 16)):
    """利用人体解析保护头发、鞋子、包和背景，防止它们进入重绘结果。"""
    if model_parse is None:
        return mask
    parse_arr = np.array(model_parse.resize(mask.size, Image.NEAREST))
    if parse_arr.ndim == 3:
        parse_arr = parse_arr[..., 0]
    protected = np.isin(parse_arr, protected_labels)
    m = np.array(mask)
    if m.ndim == 3:
        m = m[..., 0].copy()
    else:
        m = m.copy()
    m[protected] = 0
    return Image.fromarray(m)


def clip_mask_to_human(mask, model_parse, expand_px=6, protected_labels=(0,)):
    """把重绘 mask 裁到人体轮廓内，避免把背景写进重绘区。

    袖子区域是靠"肩→肘→腕"画一条固定宽度的带状 mask 得到的，带状区往往比真实
    袖子宽一圈，外扩部分落在背景上。扩散模型会把那块背景的颜色（浅墙、身后的
    浅色衣服）补进来，表现为"袖子被生成成浅蓝白色的布"。
    这里用人体解析的人体区域（非背景标签）把 mask 收住，再用 expand_px 的松弛量
    保住袖子外缘（解析常把袖子边缘 1~2px 判成背景，交给 expand_mask_by_color 补）。
    """
    if model_parse is None:
        return mask
    m = np.array(mask)
    if m.ndim == 3:
        m = m[..., 0].copy()
    else:
        m = m.copy()
    h, w = m.shape[:2]
    parse_arr = np.array(model_parse.resize((w, h), Image.NEAREST))
    if parse_arr.ndim == 3:
        parse_arr = parse_arr[..., 0]
    human = ~np.isin(parse_arr, protected_labels)
    if int(human.sum()) < 0.02 * human.size:
        return mask  # 解析失败（几乎全判成背景），不做裁剪
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * expand_px + 1,) * 2)
    allowed = cv2.dilate(human.astype(np.uint8), k) > 0
    clipped = int(((m > 127) & ~allowed).sum())
    m[(m > 127) & ~allowed] = 0
    if clipped:
        print(f"[postprocess] mask 裁到人体轮廓：去掉 {clipped} px 背景")
    return Image.fromarray(m)


def expand_mask_by_color(mask, model_img, model_parse, color_threshold=50.0,
                         near_px=15, max_grow_ratio=0.20, allow_bg_expand=True,
                         top_slack=2, bottom_slack=3):
    """补齐人体解析漏标的原上衣像素（如黑色上衣），仅向 mask 邻域小幅扩展。

    只影响 mask 纵向范围内、且与上装种子颜色相近或解析为上装/连衣裙的像素，
    因此不会把下摆以下的原上衣重新拉回重绘区，也不会改变短外套的衣长。

    allow_bg_expand=True（默认）：解析常把袖子/袖口外缘误判成背景(label 0)，
    这些像素既进不了初始 mask，又会被 exclude_parse_regions 保护，
    于是结果图里留下绿色晕边和袖口残留。打开后，只要颜色与原上衣足够接近，
    背景标签的像素也允许并入重绘区；远处背景仍被 near 半径和颜色阈值挡掉。
    """
    if model_parse is None:
        return mask
    m = np.array(mask)
    if m.ndim == 3:
        m = m[..., 0].copy()
    else:
        m = m.copy()
    binary = m > 127
    if binary.sum() < 100:
        return mask

    h, w = binary.shape
    parse_arr = np.array(model_parse.resize((w, h), Image.NEAREST))
    if parse_arr.ndim == 3:
        parse_arr = parse_arr[..., 0]

    orig = np.array(model_img.convert("RGB"))
    if orig.shape[:2] != (h, w):
        orig = np.array(model_img.convert("RGB").resize((w, h)))

    seed_labels = np.isin(parse_arr, (4, 7))
    seed = binary & seed_labels
    if seed.sum() < 50:
        seed = binary
    seed_color = np.median(orig[seed].astype(np.float32), axis=0)
    color_close = np.linalg.norm(
        orig.astype(np.float32) - seed_color[None, None, :], axis=2) < color_threshold

    # 只在 mask 附近扩展，避免颜色阈值把远处的同色区域（裤子/包等）拉进来
    k = np.ones((2 * near_px + 1, 2 * near_px + 1), np.uint8)
    near = cv2.dilate(binary.astype(np.uint8), k) > 0
    # 手臂/腿/裤/裙/鞋/包/头部不参与上装补洞，避免侵入非上衣区域。
    # 背景(label 0)在 allow_bg_expand 下不再一律保护：解析漏标的袖口/袖子外缘
    # 需要靠颜色相似补进来，否则会在结果里留下原衣物的绿色晕边与袖口残留。
    protected = np.isin(parse_arr, (1, 2, 3, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16))
    candidate = near & ~protected & (seed_labels | color_close)
    if not allow_bg_expand:
        candidate &= parse_arr != 0

    # 限制在 mask 当前纵向范围内：不把下摆以下的原上衣重新拉回重绘。
    # bottom_slack 允许越过下沿少量补洞——袖口/罗纹边常被 hand 椭圆和解析漏标切掉，
    # 它们位于 mask 下沿之下；上装覆盖整件原上衣时（UPPER_FULL_COVERAGE）
    # 由调用方把 bottom_slack 调大，此时 mask 下沿就是原衣下摆，多补几行不会改变衣长。
    ys = np.where(binary.any(axis=1))[0]
    if len(ys):
        candidate[:max(0, ys.min() - top_slack), :] = False
        candidate[min(h, ys.max() + bottom_slack + 1):, :] = False

    # 只统计新增像素，避免把已有 mask 面积算进增长上限
    added = candidate & ~binary
    if added.sum() == 0 or added.sum() > binary.sum() * max_grow_ratio:
        return mask

    cand = cv2.morphologyEx(added.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((5, 5), np.uint8)) > 0
    out = np.where(binary | cand, 255, 0).astype(np.uint8)
    return Image.fromarray(out)


def fix_dc_gray_veil(generated, original, mask, lum_delta=18.0,
                     sat_max=22.0, feather=3.0):
    """修复 DC 模型未填满 mask 时残留的灰雾/半透明区域。

    DC 在袖子等区域容易输出低饱和灰阶（127 灰底与生成结果混合），
    表现为衣服外一圈半透明鬼影。这里只替换 mask 内“低饱和且明显比原图亮”
    的像素为原图像素，保留正常生成的服装颜色与纹理。
    """
    gen = _to_arr(generated)
    ori = _to_arr(original)
    m = np.array(mask.convert("L"))
    if m.shape != gen.shape[:2]:
        m = cv2.resize(m, (gen.shape[1], gen.shape[0]), interpolation=cv2.INTER_NEAREST)
    inside = m > 127

    mx = gen.max(axis=2)
    mn = gen.min(axis=2)
    sat = mx - mn
    lum_gen = gen.mean(axis=2)
    lum_ori = ori.mean(axis=2)
    veil = inside & (sat < sat_max) & (lum_gen - lum_ori > lum_delta)

    alpha = veil.astype(np.float32) * 255.0
    alpha = cv2.GaussianBlur(alpha, (0, 0), feather)
    alpha = np.clip(alpha / 255.0, 0.0, 1.0)[..., None]
    out = gen.astype(np.float32) * (1.0 - alpha) + ori.astype(np.float32) * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def recover_uniform_sleeve_color(result, garment, mask, model_parse, coverage,
                                 keypoints=None, lum_max=100.0, sat_max=60.0,
                                 strength=0.9):
    """长外套局部重绘后，若袖子仍有黑色内搭残留，用纯色服装的主色回填。

    只对颜色方差较小的纯色服装生效；格纹/印花因方差大而跳过，
    避免把图案误抹成单一颜色。
    """
    if coverage != "thigh":
        return result
    g = _to_arr(garment).astype(np.float32)
    bg = (np.abs(g - 238.0).max(axis=2) < 12.0) | (g.min(axis=2) > 245.0)
    fg = ~bg
    if fg.mean() < 0.03:
        return result
    colors = g[fg]
    med = np.median(colors, axis=0)
    # 用“接近主色的像素占比”判断纯色/图案：纯色外套占比高，格纹占比低。
    dist = np.linalg.norm(colors - med, axis=1)
    if float((dist < 70.0).mean()) < 0.42:
        return result  # 图案服装，跳过
    target_color = med

    parse = np.array(model_parse)
    arm = np.isin(parse, [14, 15]).astype(np.uint8) * 255
    if int(arm.sum()) == 0:
        arm = np.zeros(parse.shape, dtype=np.uint8)
    else:
        arm = cv2.dilate(arm, np.ones((15, 15), np.uint8), iterations=3)
    arm_img = Image.fromarray(arm).resize(mask.size, Image.NEAREST)
    arm_mask = np.array(arm_img) > 127

    # 解析常把外套袖子并入上衣而不是手臂，这里再用肩-肘-腕几何补一条袖子带。
    if isinstance(keypoints, dict) and "pose_keypoints_2d" in keypoints:
        pose = np.array(keypoints["pose_keypoints_2d"], dtype=np.float32).reshape((-1, 2))
        W, H = mask.size
        pose = pose * np.array([W / 384.0, H / 512.0], dtype=np.float32)
        geom = np.zeros((H, W), dtype=np.uint8)
        for si, ei, wi in ((2, 3, 4), (5, 6, 7)):
            pts = [pose[i] for i in (si, ei, wi)
                   if pose[i][0] > 1 and pose[i][1] > 1]
            if len(pts) >= 2:
                length = float(np.hypot(*(pts[-1] - pts[0])))
                thick = int(max(50, 0.30 * length))
                for a, b in zip(pts[:-1], pts[1:]):
                    cv2.line(geom, tuple(np.int32(a)), tuple(np.int32(b)),
                             255, thick)
        geom = cv2.dilate(geom, np.ones((9, 9), np.uint8), iterations=1)
        arm_mask = arm_mask | (geom > 127)

    arm_mask = arm_mask & (np.array(mask) > 127)

    res = _to_arr(result).astype(np.float32)
    lum = res.mean(axis=2)
    sat = res.max(axis=2) - res.min(axis=2)
    dark = arm_mask & (lum < lum_max) & (sat < sat_max)
    if not dark.any():
        return result

    alpha = cv2.GaussianBlur(dark.astype(np.float32), (0, 0), 2.0) * strength
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    base_lum = max(float(np.median(lum[arm_mask])), 1.0)
    shade = np.clip(lum / base_lum, 0.55, 1.25)[..., None]
    fill = np.clip(target_color[None, None, :] * shade, 0, 255)
    out = res * (1.0 - alpha) + fill * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def build_sleeve_mask(mask, model_parse, keypoints):
    """用解析手臂 + 肩肘腕几何生成袖子局部重绘 mask。"""
    parse = np.array(model_parse)
    arm = np.isin(parse, [14, 15]).astype(np.uint8) * 255
    if int(arm.sum()) > 0:
        arm = cv2.dilate(arm, np.ones((9, 9), np.uint8), iterations=2)
    else:
        arm = np.zeros(parse.shape, dtype=np.uint8)

    if isinstance(keypoints, dict) and "pose_keypoints_2d" in keypoints:
        pose = np.array(keypoints["pose_keypoints_2d"], dtype=np.float32).reshape((-1, 2))
        W, H = mask.size
        pose = pose * np.array([W / 384.0, H / 512.0], dtype=np.float32)
        geom = np.zeros((H, W), dtype=np.uint8)
        for si, ei, wi in ((2, 3, 4), (5, 6, 7)):
            pts = [pose[i] for i in (si, ei, wi)
                   if pose[i][0] > 1 and pose[i][1] > 1]
            if len(pts) >= 2:
                length = float(np.hypot(*(pts[-1] - pts[0])))
                thick = int(max(50, 0.30 * length))
                for a, b in zip(pts[:-1], pts[1:]):
                    cv2.line(geom, tuple(np.int32(a)), tuple(np.int32(b)),
                             255, thick)
        geom = cv2.dilate(geom, np.ones((9, 9), np.uint8), iterations=1)
        arm_img = Image.fromarray(arm).resize(mask.size, Image.NEAREST)
        arm = np.maximum(np.array(arm_img), geom)

    sleeve = Image.fromarray(arm).resize(mask.size, Image.NEAREST)
    sleeve = Image.fromarray(np.minimum(np.array(sleeve), np.array(mask)))
    sleeve = exclude_hand_regions(sleeve, keypoints)
    if int(np.array(sleeve).sum()) == 0:
        return None
    return sleeve


def repaint_sleeves(model, model_type, category, garment, best, mask,
                    model_parse, keypoints, n_steps, image_scale, seed):
    """长外套袖子局部重绘：只对袖子 mask 再跑一次扩散。"""
    sleeve = build_sleeve_mask(mask, model_parse, keypoints)
    if sleeve is None:
        return best
    sleeve_gray = Image.eval(sleeve, lambda v: v // 2)
    masked_sleeve = Image.composite(sleeve_gray, best, sleeve)
    sleeve_imgs = model(
        model_type=model_type,
        category=category,
        image_garm=garment,
        image_vton=masked_sleeve,
        mask=sleeve,
        image_ori=best,
        num_samples=1,
        num_steps=max(int(n_steps), 30),
        image_scale=max(float(image_scale), 2.2),
        seed=seed,
    )
    repaint = sleeve_imgs[0] if isinstance(sleeve_imgs, (list, tuple)) else sleeve_imgs
    a = np.array(sleeve).astype(np.float32) / 255.0
    a = cv2.GaussianBlur(a, (0, 0), 3)[..., None]
    g = np.array(best.convert("RGB")).astype(np.float32)
    r = np.array(repaint.convert("RGB")).astype(np.float32)
    blended = g * (1.0 - a) + r * a
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def _union_mask(a, b):
    """合并两个二值 mask，取并集。"""
    if b is None:
        return a
    return Image.fromarray(np.maximum(np.array(a), np.array(b)).astype(np.uint8))


def build_hem_band_mask(stage1_mask, model_parse, keypoints, top_y, bottom_y,
                        width_ratio=0.60, overlap_ratio=0.04):
    """构造"髋部→目标下摆"的带状重绘 mask，用于长款第二阶段的局部扩散。

    top_y / bottom_y 使用 512 坐标系（与关键点一致），内部换算到 mask 尺寸。
    横向只取首轮 mask 宽度的 60% 作为风衣下摆宽度，避免把手臂/背景一起重绘。
    """
    W, H = stage1_mask.size
    m = np.array(stage1_mask)
    if m.ndim == 3:
        m = m[..., 0]
    ys, xs = np.where(m > 127)
    if len(xs) < 50:
        return None

    cx = (float(xs.min()) + float(xs.max())) / 2.0
    half = max(10.0, (float(xs.max()) - float(xs.min()) + 1) * 0.5 * width_ratio)
    x1 = int(max(0, cx - half))
    x2 = int(min(W, cx + half))

    span = max(1.0, float(bottom_y) - float(top_y))
    top_px = int(max(0, (float(top_y) - overlap_ratio * span) / 512.0 * H))
    bot_px = int(min(H, float(bottom_y) / 512.0 * H))
    if bot_px <= top_px + 8:
        return None

    band = np.zeros((H, W), dtype=np.uint8)
    band[top_px:bot_px, x1:x2] = 255

    if model_parse is not None:
        parse = np.array(model_parse.resize((W, H), Image.NEAREST))
        if parse.ndim == 3:
            parse = parse[..., 0]
        # 背景/头发/头/鞋/包/围巾不参与下摆重绘
        body = ~np.isin(parse, (0, 1, 2, 3, 9, 10, 16, 17))
        band[~body] = 0

    band_img = exclude_hand_regions(Image.fromarray(band), keypoints)
    arr = (np.array(band_img) > 127).astype(np.uint8) * 255
    if int((arr > 0).sum()) < W * H * 0.002:
        return None
    arr = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    arr = cv2.morphologyEx(arr, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return Image.fromarray(arr)


def extend_coat_hem(model, model_type, category, garment, stage1, stage1_mask,
                    model_parse, keypoints, n_steps, image_scale, seed,
                    top_y, bottom_y):
    """长款第二阶段：只对下摆带做一次局部扩散，返回 (结果图, 带状 mask)。

    首轮只生成到髋部，这里把下摆延伸到大腿目标位置，避免一次性生成超长衣物
    产生碎片/半透明。
    """
    band = build_hem_band_mask(stage1_mask, model_parse, keypoints, top_y, bottom_y)
    if band is None:
        return stage1, None

    band_gray = Image.eval(band, lambda v: v // 2)
    masked_stage1 = Image.composite(band_gray, stage1, band)
    imgs = model(
        model_type=model_type,
        category=category,
        image_garm=garment,
        image_vton=masked_stage1,
        mask=band,
        image_ori=stage1,
        num_samples=1,
        num_steps=max(int(n_steps), 30),
        image_scale=max(float(image_scale), 2.2),
        seed=seed,
    )
    repaint = imgs[0] if isinstance(imgs, (list, tuple)) else imgs
    return preserve_identity(stage1, repaint, band, feather=8), band


def assess_quality(result, original, mask, garment):
    """检测服装区的叠影/未替换风险。

    ghost_ratio    : mask 内"仍接近原图、且明显偏离服装主色"的像素占比
    coverage_ratio : mask 内"确实被生成内容替换"的像素占比
    suspect        : 叠影过高或替换率过低，建议重试/更换输入
    """
    if mask is None or garment is None:
        return {"suspect": False, "ghost_ratio": 0.0,
                "coverage_ratio": 1.0, "garment_color_dist": 0.0}

    res = _to_arr(result)
    ori = _to_arr(original)
    h, w = res.shape[:2]
    if ori.shape[:2] != (h, w):
        ori = np.array(original.convert("RGB").resize((w, h)))

    m = _mask_array(mask, (w, h))
    if m is None or int(m.sum()) < 100:
        return {"suspect": False, "ghost_ratio": 0.0,
                "coverage_ratio": 1.0, "garment_color_dist": 0.0}

    core = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(core.sum()) < 50:
        core = m

    diff = np.abs(res.astype(np.float32) - ori.astype(np.float32)).mean(axis=2)
    g = _to_arr(garment)
    fg = _garment_foreground(g)
    garm_color = np.median(g[fg].astype(np.float32), axis=0)
    dist_g = np.linalg.norm(res.astype(np.float32) - garm_color[None, None, :], axis=2)

    unchanged = diff < 10.0
    ghost = unchanged & (dist_g > 60.0) & core
    ghost_ratio = float(ghost.sum()) / max(int(core.sum()), 1)
    coverage_ratio = float(((diff > 10.0) & core).sum()) / max(int(core.sum()), 1)
    garment_color_dist = float(np.linalg.norm(
        res[core].astype(np.float32).mean(axis=0) - garm_color))

    return {
        "suspect": bool(ghost_ratio > 0.30 or coverage_ratio < 0.55),
        "ghost_ratio": round(ghost_ratio, 4),
        "coverage_ratio": round(coverage_ratio, 4),
        "garment_color_dist": round(garment_color_dist, 1),
    }


# 袖子发白颜色修复开关（A/B 用）：
#   True（默认）：把模型补成浅色的袖子拉回服装主色，颜色与衣身一致，
#        代价是纯色回填会损失一部分牛仔纹理，看起来偏"平"。
#   False：保留模型原始输出（袖子明显偏浅），用于对比。
SLEEVE_COLOR_FIX = True


def fix_bright_sleeves(result, garment, mask, model_parse, keypoints=None,
                       lum_delta=40.0, strength=0.95, feather=8.0, sat_max=55.0):
    """深色服装的重绘区被补出发白浅色块时，按服装主色把它压回去。

    成因：重绘区的边缘紧邻背景（浅色墙、身后挂着的浅色衣服），扩散模型会顺着
    边界把背景色继续补进衣服体内，表现为"袖子/下摆变成浅蓝白色的布"。
    实测这是模型的边界延展倾向，换更大的引导强度（image_scale 2.6）、把 mask 裁到
    人体轮廓内都无效，只能在结果层纠正。

    处理方式：只压亮度不做纯色回填（乘法增益），因此布料原有的明暗、褶皱和纹理
    走向都保留，不会出现"纯色平板"或"半透明玻璃"的观感。
    触发条件较严，避免改坏本色浅色的服装：
      - 服装主色本身较暗（亮度 < 120）；
      - 重绘区内存在成片"高亮 + 低饱和"像素（> 8%）。
    """
    res = _to_arr(result).astype(np.float32)
    m = np.array(mask.convert("L")) if isinstance(mask, Image.Image) else np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != res.shape[:2]:
        m = cv2.resize(m.astype(np.uint8), (res.shape[1], res.shape[0]),
                       interpolation=cv2.INTER_NEAREST)
    inside = m > 127
    if int(inside.sum()) < 1000:
        return result

    # 服装主色：服装图前景里偏暗的布料像素
    g = _to_arr(garment).astype(np.float32)
    bg = (np.abs(g - 238.0).max(axis=2) < 12.0) | (g.min(axis=2) > 245.0)
    fg = ~bg
    if int(fg.sum()) < 500:
        return result
    g_lum = g.mean(axis=2)
    dark = fg & (g_lum < 110.0)
    target = np.median(g[dark] if int(dark.sum()) > 300 else g[fg], axis=0)
    target_lum = float(target.mean())
    if target_lum > 120.0:
        return result  # 浅色服装，不处理

    lum = res.mean(axis=2)
    sat = res.max(axis=2) - res.min(axis=2)
    # 高亮 + 低饱和 = 发白的布；皮肤饱和度更高，不会被选中
    bright = inside & (lum > target_lum + lum_delta) & (sat < sat_max)
    ratio = float(bright.sum()) / max(int(inside.sum()), 1)
    if ratio < 0.08:
        return result  # 没有成片的发白区域

    bright_lum = float(np.median(lum[bright]))
    alpha = cv2.GaussianBlur(bright.astype(np.float32), (0, 0), feather)
    alpha = np.clip(alpha * strength, 0.0, 1.0)[..., None]

    # 乘法压暗保留明暗褶皱；再把这个亮度重新染色到服装主色上（只取明暗、取主色的色相），
    # 避免原毛衣的青色被乘法保留下来、袖子偏青绿。
    gain = float(np.clip(target_lum / max(bright_lum, 1.0), 0.15, 1.0))
    dark = res * gain
    dark_lum = dark.mean(axis=2, keepdims=True)
    recolored = target[None, None, :] * (dark_lum / max(target_lum, 1.0))
    dark = 0.45 * dark + 0.55 * recolored
    out = res * (1.0 - alpha) + dark * alpha
    print(f"[postprocess] 发白区域修复：发白像素占重绘区 {ratio*100:.0f}%"
          f"（亮度 {bright_lum:.0f} → 服装主色 {target_lum:.0f}，增益 {gain:.2f}），"
          f"覆盖 {int(bright.sum())} px")
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def finalize_result(result, original, mask, model_type, coverage, garment,
                    model_parse, keypoints=None):
    """统一收尾：DC 灰雾修复 → 袖子颜色修复 → 身份/背景保持。"""
    if model_type == "dc":
        result = fix_dc_gray_veil(result, original, mask)
    if model_type == "hd" and coverage == "thigh":
        result = recover_uniform_sleeve_color(
            result, garment, mask, model_parse, coverage, keypoints=keypoints
        )
    # 上装/长外套通用：模型顺着袖带外侧边界把背景色补进袖子（浅色袖子），
    # 这里把袖子颜色拉回服装主色，褶皱质感保留。
    if model_type == "hd" and SLEEVE_COLOR_FIX:
        result = fix_bright_sleeves(result, garment, mask, model_parse,
                                    keypoints=keypoints)
    return preserve_identity(original, result, mask, dilate=0, feather=6)
