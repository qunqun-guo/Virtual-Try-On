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
from PIL import Image, ImageOps

from utils_ootd import get_mask_location

PROJECT_ROOT = Path(__file__).absolute().parents[1].absolute()
sys.path.insert(0, str(PROJECT_ROOT))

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


def _prepare_garm(garm_img_path, auto_preprocess):
    """加载服装图；开启时先做去背景/去水印预处理，失败则回退到原始行为（不阻塞）。"""
    img = Image.open(garm_img_path)
    if auto_preprocess:
        try:
            from preprocess_garment import preprocess_garment_image
            img = preprocess_garment_image(img)
        except Exception as e:
            print(f"[warn] 服装图预处理失败，使用原图: {e}")
    return img.resize((768, 1024))


def process_hd(vton_img, garm_img, n_samples, n_steps, image_scale, seed, auto_preprocess=True):
    model_type = 'hd'
    category = 0 # 0:upperbody; 1:lowerbody; 2:dress
    gpu_lock_h = acquire_gpu_lock(300.0)
    if gpu_lock_h is None:
        raise gr.Error("GPU 正被其他进程占用（如浏览器插件正在推理），请稍后再试")
    try:
        _get_preprocess_models()
        _load_preprocess_gpu()
        ootd_model_hd = get_ootd_model(model_type)

        with torch.no_grad():
            garm_img = _prepare_garm(garm_img, auto_preprocess)
            vton_img = Image.open(vton_img).resize((768, 1024))
            keypoints = openpose_model(vton_img.resize((384, 512)))
            model_parse, _ = parsing_model(vton_img.resize((384, 512)))

            # Free openpose GPU memory before loading/running the OOTD UNets.
            _free_preprocess_gpu()

            mask, mask_gray = get_mask_location(model_type, category_dict_utils[category], model_parse, keypoints)
            mask = mask.resize((768, 1024), Image.NEAREST)
            mask_gray = mask_gray.resize((768, 1024), Image.NEAREST)
            
            masked_vton_img = Image.composite(mask_gray, vton_img, mask)

            images = ootd_model_hd(
                model_type=model_type,
                category=category_dict[category],
                image_garm=garm_img,
                image_vton=masked_vton_img,
                mask=mask,
                image_ori=vton_img,
                num_samples=n_samples,
                num_steps=n_steps,
                image_scale=image_scale,
                seed=seed,
            )

        return images
    except gr.Error:
        raise
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"处理失败: {e}")
    finally:
        release_gpu_lock(gpu_lock_h)

def process_dc(vton_img, garm_img, category, n_samples, n_steps, image_scale, seed, auto_preprocess=True):
    model_type = 'dc'
    if category == 'Upper-body':
        category = 0
    elif category == 'Lower-body':
        category = 1
    else:
        category =2
    gpu_lock_h = acquire_gpu_lock(300.0)
    if gpu_lock_h is None:
        raise gr.Error("GPU 正被其他进程占用（如浏览器插件正在推理），请稍后再试")
    try:
        _get_preprocess_models()
        _load_preprocess_gpu()
        ootd_model_dc = get_ootd_model('dc')

        with torch.no_grad():
            garm_img = _prepare_garm(garm_img, auto_preprocess)
            vton_img = Image.open(vton_img).resize((768, 1024))
            keypoints = openpose_model(vton_img.resize((384, 512)))
            model_parse, _ = parsing_model(vton_img.resize((384, 512)))

            # Free openpose GPU memory before loading/running the OOTD UNets.
            _free_preprocess_gpu()

            mask, mask_gray = get_mask_location(model_type, category_dict_utils[category], model_parse, keypoints)
            mask = mask.resize((768, 1024), Image.NEAREST)
            mask_gray = mask_gray.resize((768, 1024), Image.NEAREST)
            
            masked_vton_img = Image.composite(mask_gray, vton_img, mask)

            images = ootd_model_dc(
                model_type=model_type,
                category=category_dict[category],
                image_garm=garm_img,
                image_vton=masked_vton_img,
                mask=mask,
                image_ori=vton_img,
                num_samples=n_samples,
                num_steps=n_steps,
                image_scale=image_scale,
                seed=seed,
            )

        return images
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
        n_samples = gr.Slider(label="Images", minimum=1, maximum=4, value=1, step=1)
        n_steps = gr.Slider(label="Steps", minimum=20, maximum=40, value=25, step=1)
        # scale = gr.Slider(label="Scale", minimum=1.0, maximum=12.0, value=5.0, step=0.1)
        image_scale = gr.Slider(label="Guidance scale", minimum=1.0, maximum=5.0, value=1.5, step=0.1)
        seed = gr.Slider(label="Seed", minimum=-1, maximum=2147483647, step=1, value=-1)
        auto_prep = gr.Checkbox(label="自动预处理服装图（去背景 / 去水印）", value=True)

    ips = [vton_img, garm_img, n_samples, n_steps, image_scale, seed, auto_prep]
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
        n_samples_dc = gr.Slider(label="Images", minimum=1, maximum=4, value=1, step=1)
        n_steps_dc = gr.Slider(label="Steps", minimum=20, maximum=40, value=25, step=1)
        # scale_dc = gr.Slider(label="Scale", minimum=1.0, maximum=12.0, value=5.0, step=0.1)
        image_scale_dc = gr.Slider(label="Guidance scale", minimum=1.0, maximum=5.0, value=1.5, step=0.1)
        seed_dc = gr.Slider(label="Seed", minimum=-1, maximum=2147483647, step=1, value=-1)
        auto_prep_dc = gr.Checkbox(label="自动预处理服装图（去背景 / 去水印）", value=True)

    ips_dc = [vton_img_dc, garm_img_dc, category_dc, n_samples_dc, n_steps_dc, image_scale_dc, seed_dc, auto_prep_dc]
    run_button_dc.click(fn=process_dc, inputs=ips_dc, outputs=[result_gallery_dc])

# share=False serves frontend assets (CSS/JS) from the local gradio package
# (./assets/...) instead of the remote S3 CDN. The S3 CDN triggers the
# browser's ORB (Opaque Response Blocking) and breaks page styling.
# 仅监听本机回环地址，避免无认证的 Gradio 服务暴露到局域网被他人触发 GPU 推理。
# 如需远程访问，请自行加 auth 或改用 SSH 端口转发，不要直接改回 0.0.0.0。
block.launch(server_name='127.0.0.1', server_port=7860, share=False, inbrowser=False)
