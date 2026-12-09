import os
# Disable Gradio's built-in Google Analytics BEFORE importing gradio,
# otherwise the env var is read too late and analytics requests still fire.
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
os.environ['GRADIO_LOCALHOST_CHECK'] = '0'

import gradio as gr
from pathlib import Path
import sys
import traceback
import torch
from PIL import Image, ImageOps, ImageChops
import cv2
import numpy as np

from utils_ootd import get_mask_location, get_long_coat_pose, COVERAGE_UPPER
from preprocess_garment import GARMENT_PRESETS, get_garment_preset

PROJECT_ROOT = Path(__file__).absolute().parents[1].absolute()
sys.path.insert(0, str(PROJECT_ROOT))

# 与浏览器插件后端共用同一套后处理，避免两端效果不一致
EXT_DIR = Path(__file__).absolute().parents[2] / "Browser extension"
sys.path.insert(0, str(EXT_DIR))
from postprocess import (exclude_hand_regions, exclude_parse_regions,
                         expand_mask_by_color, clip_mask_to_human, select_best,
                         repaint_sleeves,
                         finalize_result, extend_coat_hem, assess_quality,
                         expand_sleeve_mask)  # noqa: E402
from person_cutout import (prepare_tryon_person, clamp_mask_to_person,
                           restore_background)  # noqa: E402

import time
from preprocess.openpose.run_openpose import OpenPose
from preprocess.humanparsing.run_parsing import Parsing
from ootd.inference_ootd_hd import OOTDiffusionHD
from ootd.inference_ootd_dc import OOTDiffusionDC
from gpu_lock import acquire_gpu_lock, release_gpu_lock


# Single-GPU setup: lazily load HD/DC models and free the other before switching,
# since both full model sets exceed 8GB VRAM together.
# 预处理模型同样懒加载：启动时不立即创建，首次推理才加载，避免 Gradio 空闲时持续占显存
# （与 api_server.py 懒加载策略一致；两服务同开时 Gradio 不再空载占卡）。
openpose_model = None
parsing_model = None
_ootd_models = {}


def _get_preprocess_models():
    """首次推理时懒加载 OpenPose / Parsing，之后复用同一实例。"""
    global openpose_model, parsing_model
    if openpose_model is None:
        openpose_model = OpenPose(0)
    if parsing_model is None:
        parsing_model = Parsing(0)
    return openpose_model, parsing_model


def _release_ootd_model(model_type):
    """显式释放指定模型的显存：先把子模块搬到 CPU，再删引用、强制 GC、清缓存。

    OOTDiffusion pipeline 启用了 enable_model_cpu_offload()，会在 hook 与
    pipeline 之间形成循环引用；仅 del + empty_cache() 可能因 GC 延迟导致显存
    不能立即回收，紧接着加载新模型就有 OOM 风险。这里显式 .to('cpu') 先把
    GPU 参数张量迁走（不等 GC），再 gc.collect() 彻底断引用。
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


def get_ootd_model(model_type):
    other = 'dc' if model_type == 'hd' else 'hd'
    _release_ootd_model(other)
    if model_type not in _ootd_models:
        cls = OOTDiffusionHD if model_type == 'hd' else OOTDiffusionDC
        _ootd_models[model_type] = cls(0)
    return _ootd_models[model_type]


def _free_preprocess_gpu():
    """Move the openpose model off GPU so the OOTD UNets/VAE have the GPU to themselves."""
    try:
        openpose_model.preprocessor.to("cpu")
    except Exception:
        pass
    torch.cuda.empty_cache()


def _load_preprocess_gpu():
    """Bring the openpose model back to GPU for the next preprocessing pass."""
    try:
        openpose_model.preprocessor.to(f"cuda:{openpose_model.gpu_id}")
    except Exception:
        pass


category_dict = ['upperbody', 'lowerbody', 'dress']
category_dict_utils = ['upper_body', 'lower_body', 'dresses']


def _prepare_garm(garm_img_path, auto_preprocess, garment_type="auto"):
    """加载服装图；开启时按服装类型档位做预处理，失败则回退到原始行为（不阻塞）。"""
    img = Image.open(garm_img_path)
    if auto_preprocess:
        try:
            from preprocess_garment import preprocess_garment_image
            img = preprocess_garment_image(img, garment_type=garment_type)
        except Exception as e:
            print(f"[warn] 服装图预处理失败，使用原图: {e}")
    # 统一等比 letterbox，避免直接 resize 拉伸服装比例；
    # 白衣服预处理会标记浅灰底，这里必须沿用。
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


def process_hd(vton_img, garm_img, n_samples, n_steps, image_scale, seed,
               hem_ratio=0.72, auto_hem=True, auto_preprocess=True, garment_type="auto"):
    model_type = 'hd'
    category = 0 # 0:upperbody; 1:lowerbody; 2:dress
    preset = get_garment_preset(garment_type)
    coverage = preset.get("coverage", "upper") if preset else "upper"
    gpu_lock_h = acquire_gpu_lock(300.0)
    if gpu_lock_h is None:
        raise gr.Error("GPU 正被其他进程占用（如浏览器插件正在推理），请稍后再试")
    try:
        _get_preprocess_models()
        _load_preprocess_gpu()

        with torch.no_grad():
            garm_img = _prepare_garm(garm_img, auto_preprocess, garment_type)
            if auto_hem:
                from preprocess_garment import estimate_hem_ratio
                hem_ratio = estimate_hem_ratio(garm_img, coverage=coverage)
            # 人物去背景：rembg 抠图 + 解析约束 + 发丝红边清理，得到白底人物图
            vton_in, vton_img, person_alpha, keypoints, model_parse = prepare_tryon_person(
                Image.open(vton_img), openpose_model, parsing_model)

            # Free openpose GPU memory before loading/running the OOTD UNets.
            _free_preprocess_gpu()

            # 长款输入校验：膝盖必须真实可见，否则衣长标尺会落空
            long_pose = None
            if coverage == "thigh":
                long_pose = get_long_coat_pose(keypoints)
                if not long_pose["ok"]:
                    raise gr.Error(
                        f"长款需要包含膝盖的全身照：{long_pose['reason']}。"
                        f"请更换照片，或改选常规上装/短外套模板。")
            # 首轮只生成到髋部，第二轮再向下延伸
            mask_hem = long_pose["hip_ratio"] if long_pose else hem_ratio
            mask, _ = get_mask_location(model_type, category_dict_utils[category], model_parse, keypoints,
                                       hem_ratio=mask_hem, coverage=coverage)
            mask = mask.resize((768, 1024), Image.NEAREST)
            # 向外扩 3px 覆盖原毛衣在袖口外缘残留的光晕
            mask = Image.fromarray(cv2.dilate(
                np.array(mask), np.ones((7, 7), np.uint8)))
            mask = expand_sleeve_mask(mask, model_parse, px=9)
            # 与插件后端一致：手部精确保护、固定区域保护、同色上衣扩展
            mask = exclude_hand_regions(mask, keypoints, image=vton_img)
            mask = exclude_parse_regions(mask, model_parse)
            mask = clip_mask_to_human(mask, model_parse)
            mask = expand_mask_by_color(
                mask, vton_img, model_parse,
                bottom_slack=60 if coverage == COVERAGE_UPPER else 3)
            mask = clamp_mask_to_person(mask, person_alpha)
            mask_gray = Image.eval(mask, lambda v: v // 2)

            # 模型输入固定使用高质量白底人物图，最终结果再贴回原背景
            masked_vton_img = Image.composite(mask_gray, vton_in, mask)

            # 输入校验通过后才加载 OOTD 模型，避免坏请求白白占用显存
            ootd_model_hd = get_ootd_model(model_type)

            def _run_once(seed_value, scale_value):
                """一轮完整生成：采样 → 袖子重绘 → 下摆延伸 → 统一收尾。"""
                imgs = ootd_model_hd(
                    model_type=model_type,
                    category=category_dict[category],
                    image_garm=garm_img,
                    image_vton=masked_vton_img,
                    mask=mask,
                    image_ori=vton_in,
                    num_samples=n_samples,
                    num_steps=n_steps,
                    image_scale=scale_value,
                    seed=seed_value,
                )
                if not isinstance(imgs, (list, tuple)):
                    imgs = [imgs]
                if len(imgs) > 1:
                    best_idx, _, _ = select_best(imgs, garm_img, vton_img, mask)
                    cur = imgs[best_idx]
                else:
                    cur = imgs[0]

                if coverage == "thigh":
                    try:
                        cur = repaint_sleeves(
                            ootd_model_hd, model_type, category_dict[category], garm_img,
                            cur, mask, model_parse, keypoints,
                            n_steps, scale_value, seed_value,
                        )
                    except Exception as e:
                        print(f"[warn] 长外套袖子局部重绘失败，保留首轮结果: {e}")

                cur_mask = mask
                if long_pose is not None:
                    target_y = (long_pose["shoulder"] + float(hem_ratio) *
                                (long_pose["knee"] - long_pose["shoulder"]))
                    try:
                        cur, band = extend_coat_hem(
                            ootd_model_hd, model_type, category_dict[category], garm_img,
                            cur, mask, model_parse, keypoints,
                            n_steps, scale_value, seed_value,
                            long_pose["hip"], target_y,
                        )
                        if band is not None:
                            cur_mask = ImageChops.lighter(mask, band)
                    except Exception as e:
                        print(f"[warn] 风衣下摆延伸失败，保留首轮结果: {e}")

                cur = finalize_result(
                    cur, vton_img, cur_mask, model_type, coverage, garm_img,
                    model_parse, keypoints=keypoints,
                    inner_top=(getattr(garm_img, "info", {}) or {}).get("inner_top"),
                    open_front=bool((getattr(garm_img, "info", {}) or {}).get("open_front", False)),
                    sleeve_color=(getattr(garm_img, "info", {}) or {}).get("sleeve_color"),
                )
                # 生成后把原背景加回来
                cur = restore_background(
                    cur, vton_img, person_alpha, cur_mask, feather=2)
                return cur, cur_mask

            best, final_mask = _run_once(seed, image_scale)
            quality = assess_quality(best, vton_img, final_mask, garm_img)
            # 质量门控：单样本且检测到叠影/替换不足时，换种子并提高引导强度重试一次
            if quality["suspect"] and n_samples == 1:
                retry_seed = seed + 1 if seed >= 0 else 1
                retry_scale = min(float(image_scale) + 0.3, 3.0)
                best2, mask2 = _run_once(retry_seed, retry_scale)
                qa2 = assess_quality(best2, vton_img, mask2, garm_img)
                if (qa2["ghost_ratio"], -qa2["coverage_ratio"]) < (
                        quality["ghost_ratio"], -quality["coverage_ratio"]):
                    best, final_mask, quality = best2, mask2, qa2
            if quality["suspect"]:
                gr.Warning("检测到服装区叠影或替换不足，建议更换光线充足、包含膝盖的"
                           "全身照，或提高 Images 数量后重试。")

        return [best]
    except gr.Error:
        raise
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"处理失败: {e}")
    finally:
        release_gpu_lock(gpu_lock_h)

def process_dc(vton_img, garm_img, category, n_samples, n_steps, image_scale, seed,
               hem_ratio=0.72, auto_hem=True, auto_preprocess=True, garment_type="auto"):
    model_type = 'dc'
    category_name = category
    if category == 'Upper-body':
        category = 0
    elif category == 'Lower-body':
        category = 1
    else:
        category =2
    preset = get_garment_preset(garment_type)
    if preset and preset.get("coverage"):
        coverage = preset["coverage"]
    else:
        coverage = {"Upper-body": "upper", "Dress": "full", "Lower-body": "lower"}[category_name]
    gpu_lock_h = acquire_gpu_lock(300.0)
    if gpu_lock_h is None:
        raise gr.Error("GPU 正被其他进程占用（如浏览器插件正在推理），请稍后再试")
    try:
        _get_preprocess_models()
        _load_preprocess_gpu()
        ootd_model_dc = get_ootd_model('dc')

        with torch.no_grad():
            garm_img = _prepare_garm(garm_img, auto_preprocess, garment_type)
            if auto_hem and category == 0:
                from preprocess_garment import estimate_hem_ratio
                hem_ratio = estimate_hem_ratio(garm_img, coverage=coverage)
            # 人物去背景：rembg 抠图 + 解析约束 + 发丝红边清理，得到白底人物图
            vton_in, vton_img, person_alpha, keypoints, model_parse = prepare_tryon_person(
                Image.open(vton_img), openpose_model, parsing_model)

            # Free openpose GPU memory before loading/running the OOTD UNets.
            _free_preprocess_gpu()

            mask, _ = get_mask_location(model_type, category_dict_utils[category], model_parse, keypoints,
                                       hem_ratio=hem_ratio, coverage=coverage)
            mask = mask.resize((768, 1024), Image.NEAREST)
            # 向外扩 3px 覆盖原毛衣在袖口外缘残留的光晕
            mask = Image.fromarray(cv2.dilate(
                np.array(mask), np.ones((7, 7), np.uint8)))
            mask = expand_sleeve_mask(mask, model_parse, px=9)
            mask = exclude_hand_regions(mask, keypoints)
            mask = exclude_parse_regions(mask, model_parse)
            mask = expand_mask_by_color(mask, vton_img, model_parse)
            mask = clamp_mask_to_person(mask, person_alpha)
            mask_gray = Image.eval(mask, lambda v: v // 2)

            masked_vton_img = Image.composite(mask_gray, vton_in, mask)

            images = ootd_model_dc(
                model_type=model_type,
                category=category_dict[category],
                image_garm=garm_img,
                image_vton=masked_vton_img,
                mask=mask,
                image_ori=vton_in,
                num_samples=n_samples,
                num_steps=n_steps,
                image_scale=image_scale,
                seed=seed,
            )

            if not isinstance(images, (list, tuple)):
                images = [images]
            if len(images) > 1:
                best_idx, _, _ = select_best(images, garm_img, vton_img, mask)
                best = images[best_idx]
            else:
                best = images[0]

            best = finalize_result(
                best, vton_img, mask, model_type, coverage, garm_img,
                model_parse, keypoints=keypoints,
                inner_top=(getattr(garm_img, "info", {}) or {}).get("inner_top"),
                open_front=bool((getattr(garm_img, "info", {}) or {}).get("open_front", False)),
                sleeve_color=(getattr(garm_img, "info", {}) or {}).get("sleeve_color"),
            )
            # 生成后把原背景加回来
            best = restore_background(
                best, vton_img, person_alpha, mask, feather=2)

        return [best]
    except gr.Error:
        raise
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"处理失败: {e}")
    finally:
        release_gpu_lock(gpu_lock_h)


block = gr.Blocks().queue()
with block:
    with gr.Row():
        gr.Markdown("# OOTDiffusion Demo")
    with gr.Row():
        gr.Markdown("## Half-body")
    with gr.Row():
        gr.Markdown("***Support upper-body garments***")
    with gr.Row():
        with gr.Column():
            vton_img = gr.Image(label="Model", sources='upload', type="filepath", height=384)
        with gr.Column():
            garm_img = gr.Image(label="Garment", sources='upload', type="filepath", height=384)
        with gr.Column():
            result_gallery = gr.Gallery(label='Output', show_label=False, elem_id="gallery", preview=True, scale=1)   
    with gr.Column():
        run_button = gr.Button(value="Run")
        garment_type_hd = gr.Dropdown(
            label="服装类型模板（上装）",
            choices=[("自动（手动）", "auto")] + [
                (p["label"], k) for k, p in GARMENT_PRESETS.items()
                if p["category"] == "Upper-body"
            ],
            value="auto",
        )
        n_samples = gr.Slider(label="Images", minimum=1, maximum=4, value=1, step=1)
        n_steps = gr.Slider(label="Steps", minimum=20, maximum=40, value=25, step=1)
        # scale = gr.Slider(label="Scale", minimum=1.0, maximum=12.0, value=5.0, step=0.1)
        image_scale = gr.Slider(label="Guidance scale", minimum=1.0, maximum=5.0, value=1.5, step=0.1)
        seed = gr.Slider(label="Seed", minimum=-1, maximum=2147483647, step=1, value=-1)
        hem_ratio = gr.Slider(label="衣长 hem_ratio（上装=肩→髋；长外套=肩→膝，0.75 约大腿中部）",
                              minimum=0.45, maximum=0.95, value=0.72, step=0.01)
        auto_hem = gr.Checkbox(label="自动估计衣长（按服装比例，勾选后忽略上面的滑块）", value=True)
        auto_prep = gr.Checkbox(label="自动预处理服装图（去背景 / 去水印）", value=True)

    ips = [vton_img, garm_img, n_samples, n_steps, image_scale, seed, hem_ratio,
           auto_hem, auto_prep, garment_type_hd]
    run_button.click(fn=process_hd, inputs=ips, outputs=[result_gallery])


    with gr.Row():
        gr.Markdown("## Full-body")
    with gr.Row():
        gr.Markdown("***Support upper-body/lower-body/dresses; garment category must be paired!!!***")
    with gr.Row():
        with gr.Column():
            vton_img_dc = gr.Image(label="Model", sources='upload', type="filepath", height=384)
        with gr.Column():
            garm_img_dc = gr.Image(label="Garment", sources='upload', type="filepath", height=384)
            category_dc = gr.Dropdown(label="Garment category (important option!!!)", choices=["Upper-body", "Lower-body", "Dress"], value="Upper-body")
        with gr.Column():
            result_gallery_dc = gr.Gallery(label='Output', show_label=False, elem_id="gallery", preview=True, scale=1)   
    with gr.Column():
        run_button_dc = gr.Button(value="Run")
        garment_type_dc = gr.Dropdown(
            label="服装类型模板",
            choices=[("自动（手动）", "auto")] + [
                (p["label"], k) for k, p in GARMENT_PRESETS.items()
            ],
            value="auto",
        )
        n_samples_dc = gr.Slider(label="Images", minimum=1, maximum=4, value=1, step=1)
        n_steps_dc = gr.Slider(label="Steps", minimum=20, maximum=40, value=25, step=1)
        # scale_dc = gr.Slider(label="Scale", minimum=1.0, maximum=12.0, value=5.0, step=0.1)
        image_scale_dc = gr.Slider(label="Guidance scale", minimum=1.0, maximum=5.0, value=1.5, step=0.1)
        seed_dc = gr.Slider(label="Seed", minimum=-1, maximum=2147483647, step=1, value=-1)
        hem_ratio_dc = gr.Slider(label="衣长 hem_ratio（上装=肩→髋；长外套=肩→膝，0.75 约大腿中部）",
                                 minimum=0.45, maximum=0.95, value=0.72, step=0.01)
        auto_hem_dc = gr.Checkbox(label="自动估计衣长（按服装比例，勾选后忽略上面的滑块）", value=True)
        auto_prep_dc = gr.Checkbox(label="自动预处理服装图（去背景 / 去水印）", value=True)

    ips_dc = [vton_img_dc, garm_img_dc, category_dc, n_samples_dc, n_steps_dc,
              image_scale_dc, seed_dc, hem_ratio_dc, auto_hem_dc, auto_prep_dc,
              garment_type_dc]
    run_button_dc.click(fn=process_dc, inputs=ips_dc, outputs=[result_gallery_dc])

    # 服装类型模板：只联动参数控件，不改变当前模型的 HD/DC 选择
    def _apply_hd_preset(name, cur_steps, cur_scale, cur_hem):
        preset = get_garment_preset(name)
        if not preset:
            return cur_steps, cur_scale, cur_hem, True
        return preset["n_steps"], preset["image_scale"], preset["hem_ratio"], False

    garment_type_hd.change(
        fn=_apply_hd_preset,
        inputs=[garment_type_hd, n_steps, image_scale, hem_ratio],
        outputs=[n_steps, image_scale, hem_ratio, auto_hem],
    )

    def _apply_dc_preset(name, cur_category, cur_steps, cur_scale, cur_hem):
        preset = get_garment_preset(name)
        if not preset:
            return cur_category, cur_steps, cur_scale, cur_hem, True
        return (preset["category"], preset["n_steps"], preset["image_scale"],
                preset["hem_ratio"], False)

    garment_type_dc.change(
        fn=_apply_dc_preset,
        inputs=[garment_type_dc, category_dc, n_steps_dc, image_scale_dc, hem_ratio_dc],
        outputs=[category_dc, n_steps_dc, image_scale_dc, hem_ratio_dc, auto_hem_dc],
    )

# share=False serves frontend assets (CSS/JS) from the local gradio package
# (./assets/...) instead of the remote S3 CDN. The S3 CDN triggers the
# browser's ORB (Opaque Response Blocking) and breaks page styling.
# 仅监听本机回环地址，避免无认证的 Gradio 服务暴露到局域网被他人触发 GPU 推理。
# 如需远程访问，请自行加 auth 或改用 SSH 端口转发，不要直接改回 0.0.0.0。
block.launch(server_name='127.0.0.1', server_port=7860, share=False, inbrowser=False)
