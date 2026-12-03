from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).absolute().parents[0].absolute()
sys.path.insert(0, str(PROJECT_ROOT))
import os
import torch
import numpy as np
from PIL import Image
import cv2

import random
import time

from pipelines_ootd.pipeline_ootd import OotdPipeline
from pipelines_ootd.unet_garm_2d_condition import UNetGarm2DConditionModel
from pipelines_ootd.unet_vton_2d_condition import UNetVton2DConditionModel
from diffusers import UniPCMultistepScheduler
from diffusers import AutoencoderKL

import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, CLIPVisionModelWithProjection
from transformers import CLIPTextModel, CLIPTokenizer

_CKPT_ROOT = Path(__file__).absolute().parents[1].absolute() / "checkpoints"
VIT_PATH = str(_CKPT_ROOT / "clip-vit-large-patch14")
VAE_PATH = str(_CKPT_ROOT / "ootd")
UNET_PATH = str(_CKPT_ROOT / "ootd" / "ootd_hd" / "checkpoint-36000")
MODEL_PATH = str(_CKPT_ROOT / "ootd")

class OOTDiffusionHD:

    def __init__(self, gpu_id):
        self.gpu_id = 'cuda:' + str(gpu_id)

        vae = AutoencoderKL.from_pretrained(
            VAE_PATH,
            subfolder="vae",
            torch_dtype=torch.float16,
        )

        unet_garm = UNetGarm2DConditionModel.from_pretrained(
            UNET_PATH,
            subfolder="unet_garm",
            torch_dtype=torch.float16,
            use_safetensors=True,
        )
        unet_vton = UNetVton2DConditionModel.from_pretrained(
            UNET_PATH,
            subfolder="unet_vton",
            torch_dtype=torch.float16,
            use_safetensors=True,
        )

        self.pipe = OotdPipeline.from_pretrained(
            MODEL_PATH,
            unet_garm=unet_garm,
            unet_vton=unet_vton,
            vae=vae,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.gpu_id)

        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config)
        # NOTE: `enable_attention_slicing()` removed -- on torch 2.x it swaps the native
        # SDPA (flash/mem-efficient) kernels for SlicedAttnProcessor which materializes
        # the full attention matrix per slice and OOMs on 8GB GPUs.
        # `enable_slicing()` only splits along the batch dim (no effect for batch=1 after CFG).
        # `enable_tiling()` splits the latent spatially, which actually cuts peak VAE memory.
        self.pipe.vae.enable_tiling()
        # Fix the offload chain so the VAE decode can run with the UNets offloaded.
        # The default seq "text_encoder->unet->vae" does not match unet_garm/unet_vton,
        # leaving both UNets on GPU after their forward passes and OOM-ing the VAE decode.
        self.pipe.model_cpu_offload_seq = "text_encoder->unet_garm->unet_vton->vae"
        self.pipe.enable_model_cpu_offload()

        self.auto_processor = AutoProcessor.from_pretrained(VIT_PATH)
        self.image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            VIT_PATH, torch_dtype=torch.float16
        ).to(self.gpu_id)

        self.tokenizer = CLIPTokenizer.from_pretrained(
            MODEL_PATH,
            subfolder="tokenizer",
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            MODEL_PATH,
            subfolder="text_encoder",
            torch_dtype=torch.float16,
        ).to(self.gpu_id)


    def tokenize_captions(self, captions, max_length):
        inputs = self.tokenizer(
            captions, max_length=max_length, padding="max_length", truncation=True, return_tensors="pt"
        )
        return inputs.input_ids


    def __call__(self,
                model_type='hd',
                category='upperbody',
                image_garm=None,
                image_vton=None,
                mask=None,
                image_ori=None,
                num_samples=1,
                num_steps=20,
                image_scale=1.0,
                seed=-1,
    ):
        if seed == -1:
            random.seed(time.time())
            seed = random.randint(0, 2147483647)
        print('Initial seed: ' + str(seed))
        generator = torch.manual_seed(seed)

        with torch.no_grad():
            # Encoders are moved to CPU after prompt encoding to free GPU memory;
            # bring them back for this call.
            self.image_encoder.to(self.gpu_id)
            self.text_encoder.to(self.gpu_id)

            prompt_image = self.auto_processor(images=image_garm, return_tensors="pt").to(self.gpu_id)
            prompt_image = self.image_encoder(prompt_image.data['pixel_values'].half()).image_embeds
            prompt_image = prompt_image.unsqueeze(1)
            if model_type == 'hd':
                prompt_embeds = self.text_encoder(self.tokenize_captions([""], 2).to(self.gpu_id))[0]
                prompt_embeds[:, 1:] = prompt_image[:]
            elif model_type == 'dc':
                prompt_embeds = self.text_encoder(self.tokenize_captions([category], 3).to(self.gpu_id))[0]
                prompt_embeds = torch.cat([prompt_embeds, prompt_image], dim=1)
            else:
                raise ValueError("model_type must be \'hd\' or \'dc\'!")

            # Free GPU memory for the UNet/VAE stages -- these encoders are
            # not part of the pipe's cpu_offload chain so they would otherwise
            # stay on GPU and OOM the VAE decode on 8GB cards.
            self.image_encoder.to("cpu")
            self.text_encoder.to("cpu")
            torch.cuda.empty_cache()

            images = self.pipe(prompt_embeds=prompt_embeds,
                        image_garm=image_garm,
                        image_vton=image_vton, 
                        mask=mask,
                        image_ori=image_ori,
                        num_inference_steps=num_steps,
                        image_guidance_scale=image_scale,
                        num_images_per_prompt=num_samples,
                        generator=generator,
            ).images

        return images
