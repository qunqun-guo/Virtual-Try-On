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


# 推理输入背景替换开关：
#   True（默认）：送入扩散模型的人物图，其身后背景先替换成纯白色。
#   False：直接使用原背景（旧行为），用于对比。
WHITEN_BACKGROUND = True

# 人像分割模型（rembg u2net）会话，首次使用时创建并复用
_HUMAN_SEG_SESSION = None


def _parse_array(model_parse, size):
    w, h = size
    pa = np.array(model_parse.resize((w, h), Image.NEAREST))
    return pa[..., 0] if pa.ndim == 3 else pa


def _strip_edge_foreign_colors(rgb, person, pa=None, alpha=None, edge_px=24, touch_px=8,
                               min_px=30, bin_size=16, palette_erode=9, hair_alpha=235):
    """剔除人物轮廓边缘上"颜色不属于人物自身"的色块。

    挂在身后的红色衣物贴着头发和手臂时，人体解析会把它判成头发/手臂，通用分割
    模型也会因为它紧贴人物而把它算进前景，于是这条红边留在白底输入里，
    继续向袖口渗色。人物内部（向内收缩 palette_erode 像素）的颜色构成"人物调色板"，
    轮廓边缘 edge_px 以内的像素若颜色（按 bin_size 量化并容忍相邻色阶）在调色板中
    不存在，且所在色块与轮廓外相连，就视为背景；人物自己的肤色、发色、衣色都在
    调色板里，不会被误删。
    """
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * palette_erode + 1,) * 2)
    interior = cv2.erode(person.astype(np.uint8), k_erode) > 0
    if int(interior.sum()) < 500:
        return person
    k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge_px + 1,) * 2)
    edge = (cv2.dilate(person.astype(np.uint8), k_edge) > 0) & ~interior
    edge &= person

    nb = 256 // bin_size + 1
    c = np.clip(rgb.astype(np.int32) // bin_size, 0, nb - 1)
    idx = (c[..., 0] * nb + c[..., 1]) * nb + c[..., 2]
    palette = np.zeros((nb, nb, nb), dtype=bool)
    palette.flat[np.unique(idx[interior])] = True
    # 容忍相邻色阶：调色板向 26 邻域膨胀一格
    grown = palette.copy()
    p = np.pad(palette, 1)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                grown |= p[1 + dx:1 + dx + nb, 1 + dy:1 + dy + nb, 1 + dz:1 + dz + nb]
    known = grown.flat[idx]
    cand = edge & ~known
    # 发梢旁的深色衣物（暗红、深蓝）与染发颜色接近，调色板分不开；但分割模型对
    # 这些像素的置信度明显低于真发丝（真发边缘 alpha≈255，混入的衣物多在 200 以下），
    # 因此头发标签内、分割置信度偏低的边缘像素也列为候选。
    if pa is not None and alpha is not None:
        cand |= edge & (pa == 2) & (alpha < hair_alpha)
    if int(cand.sum()) < min_px:
        return person

    outside = cv2.dilate((~person).astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * touch_px + 1,) * 2)) > 0
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        cand.astype(np.uint8), connectivity=8)
    out = person.copy()
    for i in range(1, num):
        if int(stats[i, cv2.CC_STAT_AREA]) < min_px:
            continue
        comp = labels == i
        if (comp & outside).any():
            out &= ~comp
    return out


def person_foreground(model_img, model_parse, thr=200):
    """人物前景 mask：人体解析的非背景区域 ∩ 通用分割模型的前景，再剔除边缘上的背景色块。

    人体解析会把与头发重叠的衣架、挂在身后的衣物判成头发或上衣，这些像素
    解析后不是背景，仅靠解析标签无法把它们换成白底，于是继续向袖口渗色。
    rembg 的 u2net 只提取画面主体（人物），用它把这类与人物粘连的背景物体剔掉；
    再与解析结果取交集，避免分割模型把人物边缘（发丝、袖口）裁掉过多。
    分割模型不可用（未下载/推理失败）时退回仅用解析结果。
    """
    if not isinstance(model_parse, Image.Image):
        return None
    w, h = model_img.size
    pa = _parse_array(model_parse, (w, h))
    parse_person = pa != 0
    if int(parse_person.sum()) == 0:
        return None
    person = parse_person
    alpha = None
    try:
        global _HUMAN_SEG_SESSION
        if _HUMAN_SEG_SESSION is None:
            from rembg import new_session
            _HUMAN_SEG_SESSION = new_session("u2net")
        from rembg import remove
        out = remove(model_img.convert("RGB"), session=_HUMAN_SEG_SESSION,
                     post_process_mask=False)
        alpha = np.array(out)[..., 3]
        seg_person = alpha > thr
        if int(seg_person.sum()) < 0.02 * seg_person.size:
            raise RuntimeError("分割结果过小，疑似失败")
        both = parse_person & seg_person
        if int(both.sum()) < 0.5 * int(seg_person.sum()):
            raise RuntimeError("分割结果与人体解析不一致，疑似失败")
        person = both
    except Exception as e:
        print(f"[postprocess] 分割模型不可用，背景替换仅使用人体解析: {str(e)[:80]}")

    person = _strip_edge_foreign_colors(_to_arr(model_img), person, pa,
                                         None if alpha is None else alpha)
    removed = int(parse_person.sum() - person.sum())
    print(f"[postprocess] 人物前景：剔除与人物粘连的背景 {removed} px")
    return person


def whiten_background(model_img, model_parse, color=(255, 255, 255),
                      grow_px=3, feather=2.0):
    """把人物身后的背景替换成纯色，仅用于模型输入；最终合成仍使用原图。

    成因：扩散模型会把重绘区边缘外侧的背景颜色"渗"进衣服。人物身后是白墙时
    袖子发灰发白，身后是彩色衣物时袖子会带上花纹，呈半透明的"玻璃袖"。
    实测（5 件衬衫）把背景换成纯色后，格纹/千鸟格服装的袖子能还原出图案。

    做法：人物前景（见 person_foreground）外扩 grow_px 并轻微羽化后与纯色背景
    合成。与头发重叠的衣物依靠人像分割模型剔除，不再残留在模型输入里。
    """
    if not isinstance(model_parse, Image.Image):
        return model_img
    img = _to_arr(model_img).astype(np.float32)
    h, w = img.shape[:2]
    person = person_foreground(model_img, model_parse)
    if person is None:
        return model_img  # 解析失败时不替换，避免输出纯色图
    if int(person.sum()) == 0:
        return model_img
    # 外扩只用于补回人物边缘的抗锯齿像素；被判定为背景的像素不允许被重新纳入
    pa = _parse_array(model_parse, (w, h))
    removed = (pa != 0) & ~person
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow_px, grow_px))
    person = (cv2.dilate(person.astype(np.uint8), k) > 0) & ~removed
    alpha = cv2.GaussianBlur(person.astype(np.float32), (0, 0), feather)
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    bg = np.array(color, dtype=np.float32)[None, None, :]
    out = img * alpha + bg * (1.0 - alpha)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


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
    """返回服装前景 mask。

    先取画布四边的中位色作为底色，再只排除与边框连通的底色区域。
    这样白衣服配浅灰底、彩衣配白底都能正确保留服装主体与内部印花，
    不会因为衣服颜色接近底色而被误删。
    """
    a = arr.astype(np.int16)
    h, w = a.shape[:2]
    border = np.concatenate(
        [a[0, :, :], a[-1, :, :], a[:, 0, :], a[:, -1, :]], axis=0)
    bg_color = np.median(border, axis=0)
    near_bg = np.all(np.abs(a - bg_color[None, None, :]) < 12, axis=2).astype(np.uint8)
    num, labels = cv2.connectedComponents(near_bg, connectivity=4)
    if num <= 1:
        return np.ones((h, w), dtype=bool)
    border_labels = set(labels[0, :].tolist()) | set(labels[-1, :].tolist()) | \
                    set(labels[:, 0].tolist()) | set(labels[:, -1].tolist())
    border_labels.discard(0)
    bg_mask = (np.isin(labels, list(border_labels))
               if border_labels else np.zeros((h, w), dtype=bool))
    return ~bg_mask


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
# 露胸口修复开关：
#   True（默认）：生成结果里位于领口正下方、被画成皮肤的开敞区域，用两侧衣身/衣领的
#        镜像纹理补平，使前襟看起来是闭合的。
#   False：保留模型原始输出，用于对比。
CLOSE_EXPOSED_CHEST = True


def _skin_rule(rgb, relaxed=False):
    """YCrCb 肤色判据（含亮度下限，排除暗红色布料）。relaxed=True 时只看色度，
    用于收拢阴影里的皮肤，代价是可能把个别米色/浅棕布料误判为皮肤。"""
    ycrcb = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2YCrCb)
    cr, cb = ycrcb[..., 1].astype(np.int32), ycrcb[..., 2].astype(np.int32)
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    if relaxed:
        # 只看色相：处于阴影里的皮肤亮度低、饱和度高，YCrCb 判据会漏，但色相仍是肤色
        hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
        return ((hue <= 25) | (hue >= 165)) & (sat >= 15) & (sat <= 200) & (val >= 50)
    return (cr > 130) & (cr < 185) & (cb > 80) & (cb < 140) & (r > 90) & (r - b > 20) & (r >= g)


def close_exposed_chest(result, original, mask, model_parse, keypoints=None,
                        neck_ratio=0.08, min_px=150, color_dist=60.0, feather=2.0,
                        inner_top=None):
    """把领口正下方露出的胸口皮肤补成衣身/衣领纹理或内搭（消除露肤）。

    成因：服装图若是以敞开方式摆放（或领角外翻），扩散模型会生成"敞开的领口"，
    并把开口内部画成皮肤——它没有内搭可画。实测把服装图的前襟补平、换随机种子、
    换背景、甚至只把这块区域抹灰让模型局部重画，模型都照样画出皮肤，属于模型
    对这类服装的固有倾向，只能在结果层修正。

    判定：颈部以下（下颌再往下 neck_ratio×脸高）、双肩之间、位于重绘区内的肤色像素，
    且与颈部肤色连成一片（面积 ≥ min_px）。双臂、手掌不在肩宽范围内，不受影响。
    修正（两种补法）：
      - inner_top 给定（服装图前襟之间原本是浅色内搭）：这片区域补成同色内搭，
        并沿用原有明暗起伏。结果就是"敞开穿 + 里面一件 T 恤"，不需要合成布料纹理；
      - 未给定（服装图原本是闭合的，敞开是模型自己画的）：每一列用正下方的衣身
        布料向上平移补平，使前襟闭合。纯色服装效果好，花纹服装会有拉伸感。
    """
    if model_parse is None:
        return result, 0
    res = _to_arr(result)
    ori = _to_arr(original)
    h, w = res.shape[:2]
    if ori.shape[:2] != (h, w):
        ori = np.array(original.convert("RGB").resize((w, h)))
    m = np.array(mask.convert("L")) if isinstance(mask, Image.Image) else np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    inside = m > 127
    pa = _parse_array(model_parse, (w, h))

    # 肩宽范围与下颌位置
    sx0, sx1 = None, None
    if isinstance(keypoints, dict) and "pose_keypoints_2d" in keypoints:
        pose = np.array(keypoints["pose_keypoints_2d"], dtype=np.float32).reshape((-1, 2)) * np.array([w / 384.0, h / 512.0])
        if pose.shape[0] > 5 and pose[2][0] > 2 and pose[5][0] > 2:
            sx0, sx1 = float(min(pose[2][0], pose[5][0])), float(max(pose[2][0], pose[5][0]))
    if sx0 is None:
        cols = np.where(inside.any(axis=0))[0]
        if len(cols) == 0:
            return result, 0
        sx0, sx1 = float(cols.min()), float(cols.max())
    sw = max(sx1 - sx0, 1.0)
    cx0, cx1 = int(sx0 + 0.3 * sw), int(sx1 - 0.3 * sw)
    head = (pa == 11)
    head_cols = head[:, max(0, cx0):max(0, cx1) + 1]
    ys = np.where(head_cols.any(axis=1))[0]
    if len(ys) == 0:
        return result, 0
    chin_y, face_top = int(ys.max()), int(ys.min())
    face_h = max(chin_y - face_top, 1)
    y_start = chin_y + max(6, int(neck_ratio * face_h))
    y_end = min(h, chin_y + int(2.5 * face_h))
    box = np.zeros((h, w), dtype=bool)
    box[y_start:y_end, max(0, int(sx0 - 0.05 * sw)):min(w, int(sx1 + 0.05 * sw) + 1)] = True

    # 颈部参考肤色：下颌附近的已知皮肤
    neck = np.zeros((h, w), dtype=bool)
    neck[max(0, chin_y - int(0.3 * face_h)):chin_y + 2, max(0, cx0):max(0, cx1) + 1] = True
    skin_ori = _skin_rule(ori) & neck
    if int(skin_ori.sum()) < 50:
        return result, 0
    ref = np.median(ori[skin_ori].astype(np.float32), axis=0)
    skin = _skin_rule(res) & (np.linalg.norm(res.astype(np.float32) - ref[None, None, :], axis=2) < color_dist)

    cand = skin & inside & box
    if int(cand.sum()) < min_px:
        return result, 0
    # 必须与颈部相连：区域上端落在 y_start 附近的一个带内
    num, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    region = np.zeros((h, w), dtype=bool)
    for i in range(1, num):
        if int(stats[i, cv2.CC_STAT_AREA]) < min_px:
            continue
        comp = labels == i
        top = int(stats[i, cv2.CC_STAT_TOP])
        if top <= y_start + 0.25 * face_h:
            region |= comp
    if not region.any():
        return result, 0
    # 皮肤区域取凸包（V 形下半部分常因阴影漏检），并略向外扩以覆盖肤色边缘
    region_u8 = region.astype(np.uint8)
    cnts, _ = cv2.findContours(region_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(region_u8)
    for c in cnts:
        if cv2.contourArea(c) >= min_px:
            cv2.fillConvexPoly(hull, cv2.convexHull(c), 1)
    hull = cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    region = hull & box & inside

    out = res.copy()
    valid = inside & box
    if inner_top is not None:
        # 内搭区域 = 领口弧线以下的肤色区域。T 恤领口是贴着脖子下缘的弧线（中间最低），
        # 两侧顺着领片内缘走，所以不用凸包（凸包顶边会横切脖子、下沿压到领片）。
        # V 形下半部分处在阴影里，严格肤色判据会漏，用只看色度的宽松判据补收。
        yy = np.arange(h)[:, None]
        xx = np.arange(w)[None, :]
        cx = 0.5 * (sx0 + sx1)
        hw = max(0.5 * (cx1 - cx0), 1.0)
        neck_top = chin_y + max(6, int(neck_ratio * face_h))
        arc = neck_top + 0.30 * face_h * np.clip(1.0 - ((xx - cx) / hw) ** 2, 0.0, 1.0)
        below_arc = yy >= arc
        near = cv2.dilate(region.astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
        # 凸包保证盖满整个 V（含阴影里的皮肤）；色相判据只用来补收凸包外的零星皮肤
        shadow_skin = _skin_rule(res, relaxed=True) & box & inside & near
        tee_region = cv2.morphologyEx((region | shadow_skin).astype(np.uint8), cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        region = (tee_region > 0) & box & inside & below_arc
    filled_px = int(region.sum())

    # 填充：每一列用该列区域正下方的衣身布料向上平移（镜像），格纹/印花可以自然延续；
    # 不去镜像两侧衣领，否则会在中间拼出一个"蝴蝶结"。
    if inner_top is not None:
        # 内搭：以皮肤区域的大尺度明暗（颈部阴影、身体起伏）作为内搭的明暗，
        # 起伏幅度压低并加上细微布料噪声，避免变成一块平涂色块
        gray = cv2.cvtColor(res, cv2.COLOR_RGB2GRAY).astype(np.float32)
        shade = cv2.GaussianBlur(gray, (0, 0), 12.0)
        ref = float(np.median(shade[region]))
        gain = np.clip(shade / max(ref, 1.0), 0.55, 1.3) ** 0.6
        # 领片在内搭上的投影：靠近区域边缘处略暗
        dist_in = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5)
        gain *= 1.0 - 0.12 * np.exp(-dist_in / 6.0)
        col = np.asarray(inner_top, dtype=np.float32)
        grain = cv2.GaussianBlur(np.random.default_rng(7).normal(0.0, 3.0, gray.shape), (0, 0), 0.8)
        tee = np.clip(col[None, None, :] * gain[..., None] + grain[..., None], 0, 255)
        out[region] = tee[region].astype(np.uint8)
        mode = f"内搭 RGB {np.clip(col, 0, 255).astype(int).tolist()}"
    else:
        for x in range(w):
            ys_r = np.where(region[:, x])[0]
            if len(ys_r) == 0:
                continue
            bottom = int(ys_r.max())
            for y in ys_r:
                src_y = bottom + (bottom - y) + 1
                if src_y >= h or region[src_y, x] or not valid[src_y, x]:
                    src_y = bottom + 1
                if src_y >= h:
                    src_y = h - 1
                out[y, x] = res[src_y, x]
        mode = "衣身布料"

    soft = cv2.GaussianBlur(out, (0, 0), 1.5)
    inner = cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out[inner] = soft[inner]
    alpha = cv2.GaussianBlur(region.astype(np.float32), (0, 0), feather)
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    out = np.clip(out.astype(np.float32) * alpha + res.astype(np.float32) * (1.0 - alpha), 0, 255)
    print(f"[postprocess] 露肤修复：领口下方皮肤区域 {filled_px} px，补成{mode}")
    return Image.fromarray(out.astype(np.uint8)), int(skin.sum())


SLEEVE_COLOR_FIX = True


def fix_bright_sleeves(result, garment, mask, model_parse, keypoints=None,
                       lum_delta=40.0, strength=0.95, feather=8.0, sat_max=55.0,
                       max_texture=20.0):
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
    fg = _non_bg_mask(g.astype(np.uint8))
    if int(fg.sum()) < 500:
        return result
    g_lum = g.mean(axis=2)
    # 浅色/白色服装不做"发白区域压暗"：白布本身亮度高，若继续按暗色服装处理，
    # 会把衣服上的深色 logo/印花误当成服装主色，导致整件白衣服被压暗。
    if float(np.median(g_lum[fg])) > 170.0:
        return result
    dark = fg & (g_lum < 110.0)
    target = np.median(g[dark] if int(dark.sum()) > 300 else g[fg], axis=0)
    target_lum = float(target.mean())
    if target_lum > 120.0:
        return result  # 浅色服装，不处理

    # 条纹、字母、印花服装整体纹理很强；这类衣服的发白区域往往就是图案本身，
    # 压暗会把条纹/字母一起抹掉，因此直接跳过。
    g_gray = cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(g_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_gray, cv2.CV_32F, 0, 1, ksize=3)
    g_grad = cv2.magnitude(gx, gy)
    texture = float(np.median(g_grad[fg]))
    if texture > max_texture:
        print(f"[postprocess] 跳过发白区域修复：服装纹理过强（{texture:.1f} > {max_texture}），"
              f"疑似条纹/印花")
        return result

    # 只在袖子区域修复；躯干上的浅色图案/印花保持原样
    if model_parse is not None:
        pa = _parse_array(model_parse, (res.shape[1], res.shape[0]))
        sleeve = cv2.dilate(((pa == 14) | (pa == 15)).astype(np.uint8),
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        if int(sleeve.sum()) < 500:
            sleeve = inside
    else:
        sleeve = inside

    lum = res.mean(axis=2)
    sat = res.max(axis=2) - res.min(axis=2)
    # 高亮 + 低饱和 = 发白的布；皮肤饱和度更高，不会被选中
    bright = inside & sleeve & (lum > target_lum + lum_delta) & (sat < sat_max)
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


def expand_sleeve_mask(mask, model_parse, px=9):
    """只把袖子/手臂区域向外扩 px 像素，覆盖原内搭在袖口外缘残留的一圈光晕。

    与整张 mask 膨胀相比，不会把领口/衣摆一并扩大，避免领口被领子盖住。
    """
    if model_parse is None:
        return mask
    arr = np.array(mask.convert("L")) if isinstance(mask, Image.Image) else np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    h, w = arr.shape
    pa = _parse_array(model_parse, (w, h))
    arm = ((pa == 14) | (pa == 15)).astype(np.uint8) * 255
    if int((arm > 0).sum()) < 50:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px * 2 + 1, px * 2 + 1))
    arm = cv2.dilate(arm, k)
    return Image.fromarray(np.maximum(arr, arm))


def fix_sleeve_halo(result, original, model_parse, ring_px=30, feather=5,
                    sleeve_color=None, mask=None, band_px=36, inner_px=24,
                    keypoints=None, strong_halo=False):
    """把袖缘残留的浅蓝/薄荷/发白光晕替换为袖子主色。

    光晕来源：重绘 mask 只覆盖到服装轮廓附近，模型在袖缘把服装与白底混合，
    生成一圈偏冷或近白的浅色"发光边"；原人物上衣的浅色边也会残留在轮廓外。
    因此检测范围分三部分：
      - 重绘 mask 边界外 band_px、内 inner_px 的环带（偏冷/薄荷色光晕）；
      - 同一环带内侧 30px（近白发光边，仅限袖子区域）；
      - 手臂解析区域外扩 ring_px（短袖裸露手臂旁的袖口残色）。
    近白发光边只在肩-肘-腕胶囊范围内处理，避免把白色衣身/白色下摆染成袖色。
    最后按袖子主色重着色，保留原有明暗褶皱。
    """
    if model_parse is None:
        return result
    res = np.asarray(result.convert("RGB"), dtype=np.float32)
    h, w = res.shape[:2]
    pa = _parse_array(model_parse, (w, h))

    region = np.zeros((h, w), dtype=bool)
    region_near = np.zeros((h, w), dtype=bool)
    if mask is not None:
        m = np.array(mask.convert("L") if isinstance(mask, Image.Image) else mask)
        if m.ndim == 3:
            m = m[..., 0]
        if m.shape != (h, w):
            m = np.array(Image.fromarray((m > 127).astype(np.uint8) * 255).resize(
                (w, h), Image.NEAREST))
        m = m > 127
        if m.any():
            mu = m.astype(np.uint8)
            k_out = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (band_px * 2 + 1, band_px * 2 + 1))
            k_in = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (inner_px * 2 + 1, inner_px * 2 + 1))
            k_near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
            outside = (cv2.dilate(mu, k_out) > 0) & ~m
            region |= outside
            region |= m & ~(cv2.erode(mu, k_in) > 0)
            region_near |= outside
            region_near |= m & ~(cv2.erode(mu, k_near) > 0)
    arms = ((pa == 14) | (pa == 15)).astype(np.uint8)
    if int(arms.sum()) >= 500:
        k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (ring_px * 2 + 1, ring_px * 2 + 1))
        k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        ring = (cv2.dilate(arms, k_ring) > 0) & ~(cv2.erode(arms, k_inner) > 0)
        region |= ring & (pa != 0)
    if not region.any():
        return result

    r = res[..., 0].astype(np.int32)
    g = res[..., 1].astype(np.int32)
    b = res[..., 2].astype(np.int32)
    lum = res.mean(axis=2)
    sat = res.max(axis=2) - res.min(axis=2)
    # 光晕颜色分两类：
    #   浅蓝/浅青——蓝多于红、带一点绿、绿不明显低于蓝（排除偏蓝的挂衣和纯白）；
    #   薄荷绿——绿明显多于红和蓝（原人物薄荷色上衣的残留边）。
    # 亮度和饱和度限制在中间区间，肤色/深色衣身/白墙/白条纹都不会命中。
    cyan = (((b - r) >= 8) & ((g - r) >= 4) & ((g - b) >= -10) &
            (lum > 140) & (lum < 240) & (sat < 75))
    if strong_halo:
        # T恤分支：原上衣是较鲜艳的薄荷绿/青色时，残留边饱和度会超过 75。
        # 放宽饱和度上限，但仍要求绿色明显占优（肤色 R>G 不会命中）。
        mint = (((g - r) >= 8) & ((g - b) >= 2) &
                (lum > 110) & (lum < 250) & (sat < 115))
    else:
        mint = (((g - r) >= 8) & ((g - b) >= 2) &
                (lum > 120) & (lum < 245) & (sat < 75))
    cool = cyan | mint
    if strong_halo:
        # T恤分支补充：偏青的深色残留（绿蓝都高于红）单靠颜色区间容易漏掉。
        # 用原图同位置是否为绿色/青色上衣来判定：原图是绿青、结果也仍偏绿，
        # 说明旧上衣从袖缘透了出来，一并按袖子主色重着色。
        # 原图牛仔裤蓝多绿少、皮肤红大于绿，都不会命中。
        org = np.asarray(original.convert("RGB"), dtype=np.int32)
        if org.shape[:2] != (h, w):
            org = np.asarray(original.convert("RGB").resize((w, h)), dtype=np.int32)
        orig_green = (((org[..., 1] - org[..., 0]) >= 8) &
                      ((org[..., 1] - org[..., 2]) >= -20))
        res_green = (((g - r) >= 6) & ((g - b) >= -20))
        cool = cool | (region & orig_green & res_green)
    halo_cool = region & cool

    # 优先使用服装预处理记录的袖子主色；没有时从生成结果袖内取样，
    # 但如果袖内主要是皮肤（短袖/手臂裸露），就不做修复，避免把袖缘染成肤色。
    if sleeve_color is not None:
        sleeve_color = np.asarray(sleeve_color, dtype=np.float32)
    elif int(arms.sum()) >= 500:
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        inner = cv2.erode(arms, k_er) > 0
        inner_px = res[inner & ~cool]
        if inner_px.shape[0] < 100:
            inner_px = res[inner]
        if inner_px.shape[0] < 50:
            return result
        pr, pg, pb = inner_px[:, 0], inner_px[:, 1], inner_px[:, 2]
        skin_like = (pr - pb > 18) & (pr - pg > 6)
        if float(skin_like.mean()) > 0.5:
            return result
        sleeve_color = np.median(inner_px, axis=0)
    else:
        return result

    # 近白发光边：只在袖区（肩-肘-腕连线胶囊）内处理；白色衣身/白色下摆
    # 因不在胶囊内、或袖色本身接近白色而不会被染色。
    halo_neutral = np.zeros((h, w), dtype=bool)
    if float(sleeve_color.mean()) < 190:
        sleeve_zone = None
        if isinstance(keypoints, dict) and "pose_keypoints_2d" in keypoints:
            pose = np.array(keypoints["pose_keypoints_2d"],
                            dtype=np.float32).reshape((-1, 2))
            pose = pose * np.array([w / 384.0, h / 512.0], dtype=np.float32)
            geom = np.zeros((h, w), dtype=np.uint8)
            for si, ei, wi in ((2, 3, 4), (5, 6, 7)):
                pts = [pose[i] for i in (si, ei, wi)
                       if pose[i][0] > 1 and pose[i][1] > 1]
                if len(pts) >= 2:
                    length = float(np.hypot(*(pts[-1] - pts[0])))
                    thick = int(max(50, 0.35 * length))
                    for a, bb in zip(pts[:-1], pts[1:]):
                        cv2.line(geom, tuple(np.int32(a)), tuple(np.int32(bb)),
                                 255, thick)
            geom = cv2.dilate(geom, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (41, 41)))
            sleeve_zone = geom > 0
        neutral = (lum >= 190) & (sat <= 32)
        if sleeve_zone is not None:
            halo_neutral = region_near & neutral & sleeve_zone

    # 目标色：袖子主色按光晕亮度做明暗调制，保留原有褶皱起伏。
    # 近白发光边只在“向衣身内侧偏移处仍属于衣身”时处理，避免在袖口/肩部
    # 采样落到背景、皮肤上时补出一块纯色。
    ref_lum = float(np.median(lum[halo_cool])) if halo_cool.any() else 128.0
    shade = np.clip(lum / (ref_lum or 1.0), 0.78, 1.22)
    fallback = np.clip(sleeve_color[None, None, :] * shade[..., None], 0, 255)
    target = fallback
    ok = np.zeros((h, w), dtype=bool)
    if mask is not None and m.any():
        cols = np.where(m.any(axis=0))[0]
        xc = int(np.median(cols))
        xs = np.arange(w)
        # 由近到远检查内侧采样点是否落在衣身内：肩部/袖口较窄，先看 20px 处，
        # 落在背景/皮肤上时再退到更远处；采不到衣身的位置不处理近白发光边。
        for shift in (20, 28, band_px + 8):
            idx = np.clip(xs + np.where(xs < xc, shift, -shift), 0, w - 1)
            col = res[:, idx, :]
            good = m[:, idx]
            ir, ig, ib = col[..., 0], col[..., 1], col[..., 2]
            good &= ~((ir - ib > 30) & (ir - ig > 12))   # 皮肤
            good &= col.min(axis=2) < 244                 # 纯白背景
            ok |= good

    halo = halo_cool | (halo_neutral & ok)
    if int(halo.sum()) < 200:
        return result
    alpha = cv2.GaussianBlur((halo * 255).astype(np.uint8),
                             (feather * 2 + 1, feather * 2 + 1), 0)
    alpha = (alpha.astype(np.float32) / 255.0)[..., None]
    out = np.clip(res * (1.0 - alpha) + target * alpha, 0, 255).astype(np.uint8)
    print(f"[postprocess] 袖缘光晕修复：{int(halo.sum())} px，"
          f"目标色 RGB=({int(sleeve_color[0])},{int(sleeve_color[1])},{int(sleeve_color[2])})")
    return Image.fromarray(out)


def finalize_result(result, original, mask, model_type, coverage, garment,
                    model_parse, keypoints=None, inner_top=None, open_front=False,
                    sleeve_color=None, garment_type=None):
    """统一收尾：DC 灰雾修复 → 袖子颜色修复 → 露肤修复 → 身份/背景保持。

    :param inner_top: 服装图前襟之间内搭的颜色（RGB），由服装预处理记录；有时露出的
                      胸口皮肤补成内搭，没有时补成衣身布料使前襟闭合。
    :param open_front: 服装是否为敞开款式；只有敞开款才做领口露肤修复，
                       圆领 T 恤/卫衣不触发，避免在领口补出硬边色块。
    """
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
    # 上装：只有敞开款式才修复领口露肤；圆领 T 恤的领口皮肤是正常的，
    # 强行补一块衣身会在领口留下硬边色块。
    if model_type == "hd" and CLOSE_EXPOSED_CHEST and open_front and coverage in ("upper", "thigh"):
        result, _ = close_exposed_chest(result, original, mask, model_parse,
                                        keypoints=keypoints, inner_top=inner_top)
    out = preserve_identity(original, result, mask, dilate=0, feather=6)
    # 身份保持会在袖缘把原图浅色内搭混回来，因此光晕修复放在最后一步
    if model_type == "hd" and coverage in ("upper", "thigh"):
        out = fix_sleeve_halo(out, original, model_parse,
                              sleeve_color=sleeve_color, mask=mask,
                              keypoints=keypoints,
                              strong_halo=(garment_type == "tshirt"))
    return out
