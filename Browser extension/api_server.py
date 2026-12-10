"""
OOTDiffusion 虚拟换装 - HTTP 推理后端（FastAPI）
供浏览器插件调用。

本文件独立存放于 Browser extension/，【不修改 OOTDiffusion 项目内任何文件】，
仅通过 sys.path 复用其底层推理模块（ootd / preprocess / utils_ootd）。
之所以不直接 import gradio_ootd，是因为该模块在顶层执行 block.launch() 会阻塞。

==================== 启动方式 ====================
（在 OOTDiffusion 目录下用其 venv 运行，保证相对路径/checkpoints 解析正确）

    d:\毕业论文项目\OOTDiffusion\venv\Scripts\python.exe ^
        d:\毕业论文项目\Browser extension\api_server.py

启动后监听 http://127.0.0.1:8000

==================== 接口说明 ====================
GET  /health        健康检查 + 模型加载状态
GET  /docs          FastAPI 自动文档（可在线调试）
POST /api/tryon     虚拟试穿（multipart/form-data）
    model_image : 模特图（必填）
    cloth_image : 服装图（必填）
    garment_type: tshirt | shirt | short_jacket | long_coat | dress | skirt | pants
                  后端唯一数据源：由此派生 category/model_type/coverage/hem_ratio/
                  candidate_count（固定 1）与预处理档位；auto 时回退旧参数逻辑。
    model_type  : auto | hd | dc （默认 auto；选择服装类型后由类型决定，冲突自动纠正）
    n_steps     : int   推理步数（默认随类型模板填充，可手动覆盖）
    image_scale : float 引导强度（默认随类型模板填充，可手动覆盖）
    auto_preprocess : bool  是否对服装图做去背景/去水印/按类型预处理（默认 true）
    seed        : int   随机种子（默认 -1）
    category / coverage / hem_ratio / candidate_count
                : 旧字段，仅为兼容保留；选择服装类型时被模板覆盖。coverage 取值
                  auto | upper | thigh | full | lower；hem_ratio 0.45-0.95
    注：身份/背景保持 + 边界羽化、手部区域保持均为【始终开启】，不提供关闭开关，
        确保每张图自动获得一致的观感优化。
返回: {"image": "<base64 PNG>", "elapsed":..., "category":..., "model_type":...,
       "garment_type":..., "coverage":..., "postprocess":true, "preserve_hands":true,
       "candidate_count":..., "best_score":..., "scores":..., "hem_ratio":...,
       "hem_ratio_source":"auto|manual"}
"""

import io
import os
import sys
import threading
import time
import base64
import traceback
import warnings

import cv2
import numpy as np
from pathlib import Path
from typing import Optional

# pydantic v2 会对 "model_*" 字段名发出保护命名空间警告；这里参数名合法且不影响功能，屏蔽之
warnings.filterwarnings("ignore", message=r"Field .* has conflict with protected namespace")

# ---------------------------------------------------------------------------
# 路径定位：把 OOTDiffusion 项目根加入 sys.path，复用其代码（只读引用）
# ---------------------------------------------------------------------------
EXT_DIR = Path(__file__).resolve().parent               # .../Browser extension
PROJECT_ROOT = EXT_DIR.parent / "OOTDiffusion"          # .../OOTDiffusion
# PROJECT_ROOT：找 ootd / preprocess 包；run/：找同目录下的 utils_ootd.py
# （gradio_ootd.py 运行时靠"脚本目录自动入路径"找到 utils_ootd，本文件不在 run/ 下，需显式加入）
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "run"))

import torch                                            # noqa: E402
from PIL import Image                                   # noqa: E402
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware      # noqa: E402

from utils_ootd import get_mask_location, get_long_coat_pose  # noqa: E402
from utils_ootd import (COVERAGE_FULL, COVERAGE_LOWER, COVERAGE_THIGH,
                        COVERAGE_UPPER, VALID_COVERAGES,
                        UPPER_FULL_COVERAGE)  # noqa: E402
from preprocess.openpose.run_openpose import OpenPose   # noqa: E402
from preprocess.humanparsing.run_parsing import Parsing # noqa: E402
from ootd.inference_ootd_hd import OOTDiffusionHD       # noqa: E402
from ootd.inference_ootd_dc import OOTDiffusionDC       # noqa: E402
from gpu_lock import acquire_gpu_lock, release_gpu_lock  # noqa: E402
from postprocess import (select_best, exclude_hand_regions,
                         exclude_parse_regions, expand_mask_by_color,
                         clip_mask_to_human,
                         repaint_sleeves, finalize_result,
                         expand_sleeve_mask,
                         extend_coat_hem, assess_quality)  # noqa: E402
from person_cutout import (prepare_tryon_person, clamp_mask_to_person,
                           restore_background)  # noqa: E402

# ---------------------------------------------------------------------------
# 模型加载策略（与 gradio_ootd.py 保持一致）：
#   - openpose / parsing：【懒加载】首次推理时才加载（约几百 MB 显存），
#     避免服务启动即占显存，且 /health 能即时响应、启动失败早暴露。
#   - OOTDiffusionHD/DC：首次请求对应类型时懒加载（约 3GB，加载完会释放另一个）。
# ---------------------------------------------------------------------------
openpose_model = None
parsing_model = None
_ootd_models = {}
_model_loaded = {"hd": False, "dc": False}

# GPU 推理是独占资源：
#   - 线程内：_infer_lock 串行化本进程的推理请求（含模型切换），避免并发 OOM 与竞态。
#   - 跨进程：gpu_lock 命名互斥体，防止 Gradio(7860) 与插件后端(8000) 同时抢 GPU。
_infer_lock = threading.Lock()
# 秒：覆盖最慢的单次推理（本机实测首次约 170s），让并发请求排队等待而非立即 429
LOCK_WAIT_TIMEOUT = 300.0
MAX_UPLOAD_BYTES = 20 * 1024 * 1024   # 单张上传上限 20MB
MAX_REQUEST_BYTES = 50 * 1024 * 1024  # 整个 multipart 请求体上限（两张 20MB + 封装开销），Content-Length 早拒
MIN_IMAGE_SIDE = 64        # 图片短边下限（像素），过小视为无效
MAX_IMAGE_PIXELS = 40_000_000  # 解码前像素上限（约 40MP），防止小体积压缩图撑爆内存
_IMAGE_STD_MIN = 2.0       # 灰度标准差下限，低于此视为空白/纯色图
_ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/jpg",
                        "image/webp", "image/bmp", "image/gif"}
# 推理参数范围（前端控件已钳制，此处兜底防止直接调 API 传极端值导致异常/卡死）
N_STEPS_MIN, N_STEPS_MAX = 1, 100
IMAGE_SCALE_MIN, IMAGE_SCALE_MAX = 0.0, 10.0
SEED_MIN = -1
CANDIDATE_MIN, CANDIDATE_MAX = 1, 8   # 多种子候选数（>1 时按服装保留度选优，耗时线性增加）
# 上装下摆位置（肩→髋比例）：默认 0.72，短外套调低、长款调高；非上装类别忽略
HEM_RATIO_MIN, HEM_RATIO_MAX = 0.45, 0.95
HEM_RATIO_DEFAULT = 0.72
# 后处理：mask 膨胀/羽化参数，控制"原图贴回"与"生成服装"的边界过渡
POSTPROCESS_DILATE = 0   # 膨胀像素，>0 会扩大生成区覆盖（避免边缘原衣缝隙）
POSTPROCESS_FEATHER = 6  # 基准羽化 sigma；下摆自动更硬、侧边更软（分区羽化）


class GPUBusyError(RuntimeError):
    """GPU 被其他进程占用（跨进程互斥超时）。"""


def _ensure_preprocess_loaded():
    """首次推理时加载 openpose / parsing（懒加载）；已加载则直接返回。"""
    global openpose_model, parsing_model
    if openpose_model is None:
        print("[api_server] 首次请求：加载 OpenPose / Parsing 预处理模型...")
        openpose_model = OpenPose(0)
        parsing_model = Parsing(0)
        print("[api_server] 预处理模型加载完成")


def _release_ootd_model(model_type):
    """显式释放指定模型的显存（搬 CPU → 删引用 → gc → empty_cache）。

    pipeline 启用了 enable_model_cpu_offload() 会形成循环引用，仅 del 可能延迟回收，
    紧接着加载新模型有 OOM 风险；先 .to('cpu') 把 GPU 参数张量迁走，不等 GC。
    """
    if model_type not in _ootd_models:
        return
    old = _ootd_models.pop(model_type)
    for attr in ("pipe", "image_encoder", "text_encoder"):
        mod = getattr(old, attr, None)
        if mod is not None:
            try:
                mod.to("cpu")
            except Exception:
                pass
    del old
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _model_loaded[model_type] = False


def get_ootd_model(model_type):
    other = "dc" if model_type == "hd" else "hd"
    _release_ootd_model(other)
    if model_type not in _ootd_models:
        cls = OOTDiffusionHD if model_type == "hd" else OOTDiffusionDC
        _ootd_models[model_type] = cls(0)
        _model_loaded[model_type] = True
    return _ootd_models[model_type]


def _free_preprocess_gpu():
    if openpose_model is None:
        return
    try:
        openpose_model.preprocessor.to("cpu")
    except Exception:
        pass
    torch.cuda.empty_cache()


def _load_preprocess_gpu():
    if openpose_model is None:
        return
    try:
        openpose_model.preprocessor.to(f"cuda:{openpose_model.gpu_id}")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 空闲卸载：gpu_lock 只保证“不同时推理”，不负责回收各进程已加载的模型。
# 8000 / 8100 / 7860 各自持有一份权重，长时间空闲仍占显存；这里在无请求时
# 主动卸载，降低多进程同时驻留导致 OOM 的概率。设为 0 可关闭。
# ---------------------------------------------------------------------------
try:
    IDLE_UNLOAD_SECONDS = float(os.environ.get("OOTD_IDLE_UNLOAD_SECONDS", "600"))
except ValueError:
    IDLE_UNLOAD_SECONDS = 600.0
_last_infer_at = time.monotonic()
_infer_active = 0
_infer_state_lock = threading.Lock()
# 保护“模型加载/卸载”这一临界区：插件的 _infer_lock 只在本进程请求间生效，
# mini_api 直接调用 run_tryon 时不会持有它，必须用独立锁防止空闲线程卸载到一半。
_model_lock = threading.Lock()
_idle_thread = None


def _unload_all_models():
    for mt in list(_ootd_models.keys()):
        _release_ootd_model(mt)
    _free_preprocess_gpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _idle_unload_loop():
    while True:
        time.sleep(30)
        if IDLE_UNLOAD_SECONDS <= 0:
            continue
        # 与 run_tryon 的模型加载/推理临界区互斥（插件与 mini_api 都覆盖）
        if not _model_lock.acquire(False):
            continue
        try:
            with _infer_state_lock:
                if _infer_active > 0:
                    continue
                idle = time.monotonic() - _last_infer_at
            if idle < IDLE_UNLOAD_SECONDS:
                continue
            if _ootd_models or openpose_model is not None:
                print(f"[api_server] 空闲 {idle:.0f}s，卸载模型释放显存")
                _unload_all_models()
        finally:
            _model_lock.release()


def _start_idle_watchdog():
    global _idle_thread
    if IDLE_UNLOAD_SECONDS > 0 and _idle_thread is None:
        _idle_thread = threading.Thread(
            target=_idle_unload_loop, name="idle-unload", daemon=True)
        _idle_thread.start()


_start_idle_watchdog()


# 类别映射：前端传 "Upper-body" / "Lower-body" / "Dress"
category_dict = ["upperbody", "lowerbody", "dress"]
category_dict_utils = ["upper_body", "lower_body", "dresses"]
_CATEGORY_MAP = {"Upper-body": 0, "Lower-body": 1, "Dress": 2}


def _prepare_garm(garm_img, auto_preprocess, garment_type="auto"):
    """服装图预处理：开启时先做去背景/去水印，失败回退原图（不阻塞推理），与 gradio_ootd._prepare_garm 对齐。

    garment_type 决定预处理档位（是否闭合门襟、是否弱化白字、是否取样袖子主色）。
    """
    img = garm_img
    if auto_preprocess:
        try:
            from preprocess_garment import preprocess_garment_image
            img = preprocess_garment_image(img, garment_type=garment_type)
        except Exception as e:
            print(f"[warn] 服装图预处理失败，使用原图: {e}")
    # 统一等比 letterbox 到 768x1024，避免直接 resize 拉伸服装比例；
    # 白衣服预处理会标记浅灰底，这里必须沿用，不能重新铺成白底。
    from preprocess_garment import fit_to_canvas
    bg = (getattr(img, "info", {}) or {}).get("bg_color")
    garm = fit_to_canvas(img, bg_color=bg) if bg is not None else fit_to_canvas(img)
    garm.info["bg_color"] = bg
    # 服装预处理记录的内搭颜色要带过去（fit_to_canvas 会生成新的 Image 对象）
    inner_top = (getattr(img, "info", {}) or {}).get("inner_top")
    if inner_top:
        garm.info["inner_top"] = list(inner_top)
    garm.info["open_front"] = bool(
        (getattr(img, "info", {}) or {}).get("open_front", False))
    sleeve_color = (getattr(img, "info", {}) or {}).get("sleeve_color")
    if sleeve_color:
        garm.info["sleeve_color"] = list(sleeve_color)
    return garm


# 实验开关（临时，环境变量 EXP_MASK_FILL）：garment = 整个重绘区用服装主色填充；
# garment_neck = 仅重绘区内的原领口皮肤用服装主色填充。空 = 标准灰底。
EXP_MASK_FILL = os.environ.get("EXP_MASK_FILL", "")


def _exp_mask_fill(masked, mask, garm, vton, model_parse):
    if not EXP_MASK_FILL:
        return masked
    from postprocess import _skin_rule, _parse_array
    g = np.array(garm.convert("RGB")).astype(np.float32)
    fg = ~((np.abs(g - 238.0).max(axis=2) < 12.0) | (g.min(axis=2) > 245.0))
    col = tuple(int(c) for c in np.median(g[fg], axis=0)) if int(fg.sum()) > 500 else (128, 128, 128)
    m = np.array(mask.convert("L")) > 127
    if EXP_MASK_FILL == "garment_neck":
        pa = _parse_array(model_parse, masked.size)
        skin = _skin_rule(np.array(vton.convert("RGB"))) & (pa != 11)
        skin = cv2.dilate(skin.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
        region = skin & m
    else:
        region = m
    layer = Image.new("RGB", masked.size, col)
    return Image.composite(layer, masked, Image.fromarray((region * 255).astype(np.uint8)))


def _read_image_bytes(upload, name):
    """读取上传字节并校验类型/大小；失败抛 HTTPException(400)。

    分块读取：超限立即中断，避免超大文件先整体读入内存再被拒（防内存撑爆）。"""
    ctype = (upload.content_type or "").lower()
    if ctype and ctype not in _ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            400, f"{name} 不支持的图片类型: {ctype}（仅支持 PNG/JPG/WEBP/BMP/GIF）")
    chunks, total = [], 0
    while True:
        chunk = upload.file.read(1024 * 1024)  # 每次 1MB
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                400, f"{name} 过大（>{MAX_UPLOAD_BYTES // 1024}KB 上限）")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(400, f"{name} 为空文件")
    return data


def _decode_image_bytes(data, name):
    """从字节流解码图片，并在 convert 前检查尺寸/像素数。

    Pillow 的 Image.open 只读文件头，img.size 可零解码获得；若先 convert 再校验，
    一张几 MB、数万像素见方的压缩图会在校验前分配数百 MB，两张图叠加可能 OOM。
    """
    try:
        img = Image.open(io.BytesIO(data))
        w, h = img.size
    except Exception as e:                                   # noqa: BLE001
        raise HTTPException(400, f"{name} 解析失败：{e}")
    if w < MIN_IMAGE_SIDE or h < MIN_IMAGE_SIDE:
        raise HTTPException(
            400, f"{name} 尺寸过小（{w}x{h}），请至少 {MIN_IMAGE_SIDE}x{MIN_IMAGE_SIDE}")
    if w * h > MAX_IMAGE_PIXELS:
        raise HTTPException(
            400, f"{name} 分辨率过高（{w}x{h}，上限 {MAX_IMAGE_PIXELS // 1_000_000}MP），"
                 "请压缩后重试")
    try:
        return img.convert("RGB")
    except Exception as e:                                   # noqa: BLE001
        raise HTTPException(400, f"{name} 解码失败：{e}")


def _validate_decoded_image(img, name):
    """解码后校验：尺寸下限 + 非空白（避免纯色/空白图浪费一次推理）。"""
    import numpy as _np
    if img.width < MIN_IMAGE_SIDE or img.height < MIN_IMAGE_SIDE:
        raise HTTPException(
            400, f"{name} 尺寸过小（{img.width}x{img.height}），"
                 f"请至少 {MIN_IMAGE_SIDE}x{MIN_IMAGE_SIDE}")
    if float(_np.array(img.convert("L")).std()) < _IMAGE_STD_MIN:
        raise HTTPException(400, f"{name} 疑似空白/纯色图，无法识别内容，请重新上传")


def _derive_seeds(seed, count):
    """为多种子采样生成候选种子列表。seed=-1 时随机；否则用递增种子保证可复现。"""
    import random as _random
    count = max(1, int(count))
    if count == 1:
        return [seed]
    if seed == -1:
        rng = _random.Random()
        return [rng.randint(0, 2 ** 31 - 1) for _ in range(count)]
    return [seed + i for i in range(count)]


def run_tryon(model_img, garm_img, category, model_type="dc",
              n_steps=25, image_scale=1.5, seed=-1, auto_preprocess=True,
              candidate_count=1, hem_ratio=None, coverage=COVERAGE_UPPER,
              garment_type="auto"):
    """
    执行一次虚拟试穿推理（后处理优化始终开启）。

    始终执行（无开关、不可关闭）：
      ① 手部区域保持：推理前用腕关键点沿前臂方向挖掉手掌重绘区，避免模型重绘导致手部变形；
      ② 身份/背景保持 + mask 边界羽化：mask 外贴回原图像素（脸/四肢/背景不变形）。
    :param candidate_count: 多种子候选数，>1 时生成多张并选服装保留最好的一张（默认 1）
    :return: (PIL.Image 结果图, dict 元数据)
    """
    # 跨进程互斥：防止与 Gradio 等其他进程同时占用 GPU 导致 OOM
    gpu_lock_h = acquire_gpu_lock(LOCK_WAIT_TIMEOUT)
    if gpu_lock_h is None:
        raise GPUBusyError("GPU 正被其他进程占用（如 Gradio 正在推理），请稍后再试")
    global _infer_active, _last_infer_at
    _model_lock.acquire()
    with _infer_state_lock:
        _infer_active += 1
    try:
        cat_idx = _CATEGORY_MAP.get(category, 0)
        _ensure_preprocess_loaded()
        _load_preprocess_gpu()
        with torch.no_grad():
            garm = _prepare_garm(garm_img, auto_preprocess, garment_type)
            if hem_ratio is None:
                # 自动模式：按服装前景宽高比估计衣长；长外套使用肩→膝标尺
                from preprocess_garment import estimate_hem_ratio
                hem_ratio = (estimate_hem_ratio(garm, coverage=coverage)
                             if category == "Upper-body" else HEM_RATIO_DEFAULT)
                hem_ratio_source = "auto"
            else:
                hem_ratio = float(hem_ratio)
                hem_ratio_source = "manual"
            # 人物去背景：rembg 抠图 + 人体解析约束 + 发丝红边清理，
            # 得到边缘干净的白底人物图用于推理，同时保留 alpha 供 mask 约束与背景还原。
            vton_in, vton, person_alpha, keypoints, model_parse = prepare_tryon_person(
                model_img, openpose_model, parsing_model)
            _free_preprocess_gpu()
            # 长款输入校验：膝盖必须真实可见，否则"肩→膝"衣长标尺会落空，
            # 长风衣会被静默生成为短外套。校验在生成前完成，坏输入直接 400。
            long_pose = None
            if coverage == COVERAGE_THIGH:
                long_pose = get_long_coat_pose(keypoints)
                if not long_pose["ok"]:
                    raise ValueError(
                        f"长款需要包含膝盖的全身照：{long_pose['reason']}。"
                        f"请更换照片，或改选常规上装/短外套模板。")
            # 首轮只生成到髋部，第二轮再向下延伸；长款用肩→髋比例作为首轮下摆。
            mask_hem = long_pose["hip_ratio"] if long_pose else hem_ratio
            # get_mask_location 内含关键点边界校验，不足时抛 ValueError
            mask, mask_gray = get_mask_location(
                model_type, category_dict_utils[cat_idx], model_parse, keypoints,
                hem_ratio=mask_hem, coverage=coverage,
            )
            mask = mask.resize((768, 1024), Image.NEAREST)
            # 原毛衣在袖子外缘常残留一圈没被重绘的像素，形成薄荷绿光晕；
            # mask 向外扩 3px 覆盖这圈边缘（随后仍会挖掉手部、裁到人物轮廓内）。
            mask = Image.fromarray(cv2.dilate(
                np.array(mask), np.ones((7, 7), np.uint8)))
            # 袖子外缘再按手臂解析多扩 9px，覆盖原内搭残留的薄荷绿光晕
            mask = expand_sleeve_mask(mask, model_parse, px=9)
            # 手部保持（始终开启）：用腕关键点沿前臂方向定向挖掉手掌重绘区，
            # 避免扩散模型重绘导致手部变形。parsing 常把手误判进重绘区把手画坏，
            # 用关键点定位更可靠；椭圆只挖手掌、不侵吞袖子/躯干。
            mask = exclude_hand_regions(mask, keypoints, image=vton)
            # 再用人体解析保护包、鞋、头发、面部和背景，避免二次生成侵入非服装区域。
            mask = exclude_parse_regions(
                mask,
                model_parse,
                protected_labels=(0, 1, 2, 3, 9, 10, 11, 16),
            )
            # 袖带比真实袖子宽时会把背景写进重绘区（模型会把背景补成浅色袖子），
            # 先裁到人体轮廓内，再由下面的同色扩展把袖子外缘补回来。
            mask = clip_mask_to_human(mask, model_parse)
            # 补齐解析漏标的原上衣像素（如黑色上衣/袖口），只向上装邻域小幅扩展。
            # 上装覆盖整件原上衣时（UPPER_FULL_COVERAGE），mask 下沿就是原衣下摆，
            # 允许向下多补一段：袖口常被 hand 椭圆和解析漏标切掉，留下绿色残留。
            mask = expand_mask_by_color(
                mask, vton, model_parse,
                bottom_slack=60 if (coverage == COVERAGE_UPPER and UPPER_FULL_COVERAGE) else 3,
            )
            # 最后再裁到人物 alpha 轮廓内，禁止重绘区越过人体把背景混进来
            mask = clamp_mask_to_person(mask, person_alpha)
            # mask_gray 与最终 mask 保持一致（127 灰阶 = 重绘区填充）
            mask_gray = Image.eval(mask, lambda v: v // 2)

            # 模型输入固定使用高质量白底人物图（去背景 + 解析约束 + 红边清理）。
            # 旧的 parsing 白底逻辑保留兼容参数，但不再覆盖 rembg 结果。
            masked_vton_img = Image.composite(mask_gray, vton_in, mask)
            masked_vton_img = _exp_mask_fill(masked_vton_img, mask, garm, vton, model_parse)

            # 输入校验通过后才加载 OOTD 模型，避免坏请求白白占用 3GB 显存与加载时间
            ootd_model = get_ootd_model(model_type)

            def _generate(seed_value, scale_value):
                """一轮完整生成：候选采样 → 袖子重绘 → 下摆延伸 → 统一收尾。"""
                local_seeds = _derive_seeds(seed_value, candidate_count)
                results = []
                for sd in local_seeds:
                    images = ootd_model(
                        model_type=model_type,
                        category=category_dict[cat_idx],
                        image_garm=garm,
                        image_vton=masked_vton_img,
                        mask=mask,
                        image_ori=vton_in,
                        num_samples=1,
                        num_steps=n_steps,
                        image_scale=scale_value,
                        seed=sd,
                    )
                    results.append(
                        images[0] if isinstance(images, (list, tuple)) else images)

                local_score = None
                local_scores = None
                if len(results) > 1:
                    best_idx, local_score, local_scores = select_best(
                        results, garm, vton, mask)
                    local_best = results[best_idx]
                else:
                    local_best = results[0]

                # 长外套袖子局部重绘：首轮 HD 常保留原内搭袖子，
                # 用解析手臂区域再做一次局部扩散，让风衣袖子真正覆盖。
                if model_type == "hd" and coverage == COVERAGE_THIGH:
                    try:
                        local_best = repaint_sleeves(
                            ootd_model, model_type, category_dict[cat_idx], garm,
                            local_best, mask, model_parse, keypoints,
                            n_steps, scale_value, local_seeds[0],
                        )
                    except Exception as e:
                        print(f"[warn] 长外套袖子局部重绘失败，保留首轮结果: {e}")

                # 长款两阶段：首轮只到髋部，第二轮把下摆延伸到大腿目标位置。
                local_mask = mask
                if long_pose is not None:
                    target_y = (long_pose["shoulder"] + float(hem_ratio) *
                                (long_pose["knee"] - long_pose["shoulder"]))
                    try:
                        local_best, band = extend_coat_hem(
                            ootd_model, model_type, category_dict[cat_idx], garm,
                            local_best, mask, model_parse, keypoints,
                            n_steps, scale_value, local_seeds[0],
                            long_pose["hip"], target_y,
                        )
                        if band is not None:
                            local_mask = Image.fromarray(
                                np.maximum(np.array(mask),
                                           np.array(band)).astype(np.uint8))
                    except Exception as e:
                        print(f"[warn] 风衣下摆延伸失败，保留首轮结果: {e}")

                # 统一收尾（与 Gradio 共用）：DC 灰雾修复、纯色袖子回填、身份/背景保持
                local_best = finalize_result(
                    local_best, vton, local_mask, model_type, coverage, garm,
                    model_parse, keypoints=keypoints,
                    inner_top=(getattr(garm, "info", {}) or {}).get("inner_top"),
                    open_front=bool((getattr(garm, "info", {}) or {}).get("open_front", False)),
                    sleeve_color=(getattr(garm, "info", {}) or {}).get("sleeve_color"),
                    garment_type=garment_type,
                )
                # 生成后把原背景加回来：人物轮廓 ∪ 服装重绘区取生成图，其余取原图
                local_best = restore_background(
                    local_best, vton, person_alpha, local_mask, feather=2)
                return local_best, local_mask, local_seeds, local_score, local_scores

            best, final_mask, seeds, best_score, scores = _generate(seed, image_scale)
            quality = assess_quality(best, vton, final_mask, garm)
            retried = False
            # 质量门控：单候选且检测到叠影/替换不足时，换种子并提高引导强度重试一次
            if quality["suspect"] and len(seeds) == 1 and model_type == "hd":
                retry_seed = seed + 1 if seed >= 0 else 1
                retry_scale = min(float(image_scale) + 0.3, 3.0)
                best2, mask2, _, score2, scores2 = _generate(retry_seed, retry_scale)
                qa2 = assess_quality(best2, vton, mask2, garm)
                if (qa2["ghost_ratio"], -qa2["coverage_ratio"]) < (
                        quality["ghost_ratio"], -quality["coverage_ratio"]):
                    best, final_mask, quality = best2, mask2, qa2
                    best_score, scores = score2, scores2
                retried = True

        meta = {
            "postprocess": True,
            "candidate_count": len(seeds),
            "preserve_hands": True,
            "seed_used": seeds[0] if len(seeds) == 1 else None,
            "best_score": round(best_score, 4) if best_score is not None else None,
            "scores": [round(s, 4) for s in scores] if scores else None,
            "hem_ratio": round(float(hem_ratio), 3),
            "hem_ratio_source": hem_ratio_source,
            "coverage": coverage,
            "quality": quality,
            "retried": retried,
            "quality_warning": (
                "检测到服装区叠影或替换不足，建议更换光线充足、包含膝盖的全身照，"
                "或提高候选数量后重试" if quality["suspect"] else None),
        }
        return best, meta
    finally:
        # 记录“最近一次推理结束时间”，供空闲卸载线程判断；先减计数再释放 GPU 锁。
        with _infer_state_lock:
            _infer_active = max(0, _infer_active - 1)
            _last_infer_at = time.monotonic()
        # 兜底释放 preprocessor 显存：正常路径已在上方 _free_preprocess_gpu() 释放过，
        # 此处保证 openpose/parsing 抛异常或 get_mask_location 失败时也能搬回 CPU，
        # 避免异常后几百 MB 显存被白占。函数内部有 None 守卫与 try/except，重复调用幂等。
        _free_preprocess_gpu()
        _model_lock.release()
        release_gpu_lock(gpu_lock_h)


# ---------------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------------
app = FastAPI(title="OOTDiffusion Tryon API")

# CORS 收敛：仅允许浏览器插件（chrome-extension:// / extension://）与本机回环访问，
# 方法限定 GET/POST，请求头限定 Content-Type——缩小攻击面，同时不影响插件调用。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_origin_regex=r"(chrome-extension|extension)://.*",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/")
def root():
    return {
        "name": "OOTDiffusion Tryon API",
        "status": "running",
        "endpoint": "/api/tryon",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {"status": "ok",
            "model_loaded": _model_loaded,
            "preprocess_loaded": openpose_model is not None,
            "busy": _infer_lock.locked()}


@app.post("/api/tryon")
def tryon(
    request: Request,
    model_image: UploadFile = File(...),
    cloth_image: UploadFile = File(...),
    category: str = Form("Upper-body"),
    model_type: str = Form("auto"),
    garment_type: str = Form("auto"),
    coverage: str = Form("auto"),
    n_steps: Optional[int] = Form(None),
    image_scale: Optional[float] = Form(None),
    auto_preprocess: bool = Form(True),
    seed: int = Form(-1),
    candidate_count: Optional[int] = Form(None),
    hem_ratio: Optional[float] = Form(None),
):
    # 请求体大小硬限制：Content-Length 超限时直接 413（防 DoS）。
    # 即使 body 先被 Starlette 暂存到磁盘临时文件，也不会再读入应用内存；
    # 无 Content-Length（chunked）的场景由 _read_image_bytes 分块读取兜底，双重保护。
    cl = request.headers.get("content-length")
    if cl is not None and cl.isdigit() and int(cl) > MAX_REQUEST_BYTES:
        raise HTTPException(413, f"请求体过大（{int(cl) // 1024 // 1024}MB > {MAX_REQUEST_BYTES // 1024 // 1024}MB 上限）")

    # 服装类型：后端唯一数据源。7 类模板派生 category/model/coverage/hem_ratio/
    # candidate_count（固定 1）；n_steps/image_scale 未传时用模板默认，前端可手动调整。
    # 旧字段 category/coverage/hem_ratio/candidate_count 仍接收但被模板忽略。
    from preprocess_garment import get_garment_preset
    preset = get_garment_preset(garment_type)
    if garment_type != "auto" and preset is None:
        raise HTTPException(400, f"未知的 garment_type: {garment_type}")
    if preset:
        category = preset["category"]
        model_type = preset["model_type"]  # 类型决定模型，手动选择冲突时自动纠正
        coverage = preset.get("coverage", COVERAGE_UPPER)
        hem_ratio = preset["hem_ratio"]
        candidate_count = preset["candidate_count"]
        if n_steps is None:
            n_steps = preset["n_steps"]
        if image_scale is None:
            image_scale = preset["image_scale"]

    if category not in _CATEGORY_MAP:
        raise HTTPException(400, f"category 必须是 {list(_CATEGORY_MAP)}")
    # 默认 auto：上装用专门训练的 HD，其余类别用 DC，避免上装误用 DC 导致结构失真
    if model_type == "auto":
        model_type = "hd" if category == "Upper-body" else "dc"
    elif model_type not in ("hd", "dc"):
        raise HTTPException(400, "model_type 必须是 auto、hd 或 dc")

    # 遮盖范围：未显式指定时按类别推导；长外套需显式 coverage=thigh 或选择 long_coat 模板
    if coverage == "auto":
        coverage = {
            "Upper-body": COVERAGE_UPPER,
            "Dress": COVERAGE_FULL,
            "Lower-body": COVERAGE_LOWER,
        }.get(category, COVERAGE_UPPER)
    if coverage not in VALID_COVERAGES:
        raise HTTPException(
            400, f"coverage 必须是 auto/{'/'.join(sorted(VALID_COVERAGES))}")
    if category == "Upper-body" and coverage not in (COVERAGE_UPPER, COVERAGE_THIGH):
        raise HTTPException(400, "Upper-body 的 coverage 只能是 upper 或 thigh")
    if category == "Dress" and coverage != COVERAGE_FULL:
        raise HTTPException(400, "Dress 的 coverage 只能是 full")
    if category == "Lower-body" and coverage != COVERAGE_LOWER:
        raise HTTPException(400, "Lower-body 的 coverage 只能是 lower")
    # 未选模板且未传参时使用基础默认值
    if n_steps is None:
        n_steps = 25
    if image_scale is None:
        image_scale = 1.5
    if candidate_count is None:
        candidate_count = 1
    if not (N_STEPS_MIN <= n_steps <= N_STEPS_MAX):
        raise HTTPException(
            400, f"n_steps 必须在 {N_STEPS_MIN}-{N_STEPS_MAX} 之间（收到 {n_steps}）")
    if not (IMAGE_SCALE_MIN <= image_scale <= IMAGE_SCALE_MAX):
        raise HTTPException(
            400, f"image_scale 必须在 {IMAGE_SCALE_MIN}-{IMAGE_SCALE_MAX} 之间（收到 {image_scale}）")
    if seed < SEED_MIN:
        raise HTTPException(400, f"seed 不能小于 {SEED_MIN}（收到 {seed}）")
    if not (CANDIDATE_MIN <= candidate_count <= CANDIDATE_MAX):
        raise HTTPException(
            400, f"candidate_count 必须在 {CANDIDATE_MIN}-{CANDIDATE_MAX} 之间（收到 {candidate_count}）")
    if hem_ratio is not None and not (HEM_RATIO_MIN <= hem_ratio <= HEM_RATIO_MAX):
        raise HTTPException(
            400, f"hem_ratio 必须在 {HEM_RATIO_MIN}-{HEM_RATIO_MAX} 之间（收到 {hem_ratio}）")

    # 上传校验 + 空图校验放在推理锁之前：坏请求不应阻塞真实推理的 GPU 锁
    try:
        model_img = _decode_image_bytes(_read_image_bytes(model_image, "模特图"), "模特图")
        garm_img = _decode_image_bytes(_read_image_bytes(cloth_image, "服装图"), "服装图")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"图片解析失败: {e}")
    _validate_decoded_image(model_img, "模特图")
    _validate_decoded_image(garm_img, "服装图")

    # 并发闸门：占显存前先抢占推理锁，确保 GPU 串行使用（含模型切换），消除 OOM 与竞态
    acquired = _infer_lock.acquire(timeout=LOCK_WAIT_TIMEOUT)
    if not acquired:
        raise HTTPException(429, "服务正忙，已有一个推理正在进行，请等待完成后再试")
    try:
        t0 = time.time()
        try:
            result, meta = run_tryon(model_img, garm_img, category, model_type,
                                     n_steps, image_scale, seed, auto_preprocess,
                                     candidate_count, hem_ratio, coverage,
                                     garment_type)
        except GPUBusyError as e:
            raise HTTPException(429, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(500, f"推理失败: {e}")

        buf = io.BytesIO()
        result.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return {
            "image": b64,
            "elapsed": round(time.time() - t0, 1),
            "category": category,
            "model_type": model_type,
            "garment_type": garment_type,
            "coverage": meta["coverage"],
            "postprocess": meta["postprocess"],
            "candidate_count": meta["candidate_count"],
            "preserve_hands": meta["preserve_hands"],
            "best_score": meta["best_score"],
            "scores": meta["scores"],
            "hem_ratio": meta["hem_ratio"],
            "hem_ratio_source": meta["hem_ratio_source"],
            "quality": meta["quality"],
            "retried": meta["retried"],
            "quality_warning": meta["quality_warning"],
        }
    finally:
        _infer_lock.release()


if __name__ == "__main__":
    import uvicorn
    print(f"[api_server] PROJECT_ROOT = {PROJECT_ROOT}")
    print("[api_server] 启动中，监听 http://127.0.0.1:8000  (首次请求会加载模型约30-60s)")
    uvicorn.run(app, host="127.0.0.1", port=8000)
