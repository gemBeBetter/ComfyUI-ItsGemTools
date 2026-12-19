import json
import math
import os
import re
import random
import string
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# 批量出图 / Image Folder（复刻自 AusBoss AUSBOSS_NODES_ImageFolder）：独立模块、逻辑自包含
try:
    from .itsgem_image_folder import GemImageFolder
except ImportError:  # 以脚本方式单独 import nodes.py 时的回退
    from itsgem_image_folder import GemImageFolder

# Save Image (Advanced) 复刻 + JPG（复刻自 ComfyUI 内置 SaveImageAdvanced）：独立模块，核心零改动
try:
    from .gem_save_image_advanced import GemSaveImageAdvanced
except ImportError:  # 以脚本方式单独 import nodes.py 时的回退
    from gem_save_image_advanced import GemSaveImageAdvanced

# Image Gallery：多图加载预览（文件夹网格 + 选中/整批出线），独立模块、逻辑自包含
try:
    from .gem_image_gallery import GemImageGallery
except ImportError:  # 以脚本方式单独 import nodes.py 时的回退
    from gem_image_gallery import GemImageGallery

try:
    from .text_restore_pipeline import (
        QwenRestorePipeline, CLIP_NAME, UNET_NAME, VAE_NAME, NEGATIVE, CAPTION_STRONG,
        ALIGN_INSTRUCTION, VL_CLIP_NAME,
    )
except ImportError:  # 以脚本方式单独 import nodes.py 时的回退
    from text_restore_pipeline import (  # type: ignore
        QwenRestorePipeline, CLIP_NAME, UNET_NAME, VAE_NAME, NEGATIVE, CAPTION_STRONG,
        ALIGN_INSTRUCTION, VL_CLIP_NAME,
    )

try:
    import folder_paths
except Exception:
    folder_paths = None

try:
    from scipy.ndimage import distance_transform_edt
except Exception as e:
    distance_transform_edt = None
    _SCIPY_IMPORT_ERROR = e
else:
    _SCIPY_IMPORT_ERROR = None


def _smoothstep(x, edge0, edge1):
    """Smooth Hermite interpolation, clamped to [0, 1]."""
    t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gaussian_kernel(size, sigma):
    """Normalized 2D Gaussian kernel as a conv2d weight (1,1,size,size)."""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel = torch.outer(g, g).unsqueeze(0).unsqueeze(0)
    return kernel


def _blur_rgb(x_bhwc, sigma, ksize):
    """Gaussian-blur each RGB channel independently (BHWC in/out)."""
    b, h, w, c = x_bhwc.shape
    k = _gaussian_kernel(ksize, sigma).expand(c, 1, ksize, ksize).to(x_bhwc.device)
    return torch.nn.functional.conv2d(
        x_bhwc.permute(0, 3, 1, 2), k, groups=c, padding=ksize // 2,
    ).permute(0, 2, 3, 1)


class MaskFeather:
    """
    Creates a contour-aware, bidirectional feather from a segmentation MASK.
    Signed distance is positive inside the selected region and negative outside.
    The output mask is a smoothstep transition from 0 to 1 across the chosen
    inner and outer feather widths.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 接口排序规范：image 在上、mask 在下，防止交叉连线、提升工作流可读性
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "inner_feather_px": ("INT", {
                    "default": 2, "min": 0, "max": 128, "step": 1,
                    "tooltip": "Feather distance inside the original selection, in pixels."
                }),
                "outer_feather_px": ("INT", {
                    "default": 6, "min": 0, "max": 128, "step": 1,
                    "tooltip": "Feather distance outside the original selection, in pixels."
                }),
                "threshold": ("FLOAT", {
                    "default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01,
                    "tooltip": "Threshold used to convert the incoming mask into a binary contour."
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    # 输出端排序规范：image（rgba_image）在上、mask（feathered_mask）在下
    RETURN_NAMES = ("rgba_image", "feathered_mask")
    FUNCTION = "feather"
    CATEGORY = "masking/feather"
    DESCRIPTION = (
        "Contour-aware inner/outer feather using a signed Euclidean distance field. "
        "Optionally attaches the feathered mask as alpha to an input image."
    )

    def feather(self, mask, inner_feather_px, outer_feather_px, threshold=0.5, image=None):
        if distance_transform_edt is None:
            raise RuntimeError(
                "MaskFeather requires scipy.ndimage.distance_transform_edt. "
                f"Import error: {_SCIPY_IMPORT_ERROR}"
            )

        # ComfyUI MASK tensors are [B,H,W]. Convert safely to CPU float32.
        masks = mask.detach().to(device="cpu", dtype=torch.float32).numpy()
        if masks.ndim == 2:
            masks = masks[None, ...]
        if masks.ndim != 3:
            raise ValueError(f"Expected MASK shape [B,H,W] or [H,W], got {masks.shape}")

        inner = int(inner_feather_px)
        outer = int(outer_feather_px)
        threshold = float(threshold)
        results = []

        for src in masks:
            binary = src >= threshold

            # Handle degenerate masks without calling EDT on empty/full regions.
            if not binary.any():
                results.append(np.zeros_like(src, dtype=np.float32))
                continue
            if binary.all():
                results.append(np.ones_like(src, dtype=np.float32))
                continue

            # Pixel-center signed distance: positive inside, negative outside.
            # Padding ensures the outside distance is well-defined at image borders.
            padded = np.pad(binary, 1, mode="constant", constant_values=False)
            inside_dist = distance_transform_edt(padded)[1:-1, 1:-1]
            outside_dist = distance_transform_edt(~padded)[1:-1, 1:-1]
            signed = inside_dist - outside_dist

            # Preserve a crisp contour when both widths are zero.
            if inner == 0 and outer == 0:
                alpha = binary.astype(np.float32)
            else:
                # Transition runs from -outer outside to +inner inside.
                # If one side is zero, the transition terminates at the contour.
                lo = -float(outer)
                hi = float(inner)
                if hi <= lo:
                    alpha = binary.astype(np.float32)
                else:
                    t = np.clip((signed - lo) / (hi - lo), 0.0, 1.0)
                    # Smoothstep gives zero slope at both ends.
                    alpha = t * t * (3.0 - 2.0 * t)
                # When a width is zero, keep the transition on the nonzero side
                # while retaining a stable edge at the contour.
                if outer == 0:
                    alpha = np.where(signed < 0, 0.0, alpha)
                if inner == 0:
                    alpha = np.where(signed > 0, 1.0, alpha)

            results.append(np.clip(alpha, 0.0, 1.0).astype(np.float32))

        out_mask = torch.from_numpy(np.stack(results, axis=0))

        # If no image is connected, return a grayscale preview IMAGE as output 2.
        # If image is connected, output RGBA (Comfy IMAGE tensor with 4 channels).
        if image is None:
            preview = out_mask.unsqueeze(-1).repeat(1, 1, 1, 3)
            rgba = preview
        else:
            imgs = image.detach().to(device="cpu", dtype=torch.float32)
            if imgs.ndim != 4:
                raise ValueError(f"Expected IMAGE shape [B,H,W,C], got {tuple(imgs.shape)}")
            if imgs.shape[-1] < 3:
                raise ValueError("Input IMAGE must have at least 3 channels (RGB).")

            if imgs.shape[0] == 1 and out_mask.shape[0] > 1:
                imgs = imgs.repeat(out_mask.shape[0], 1, 1, 1)
            elif out_mask.shape[0] == 1 and imgs.shape[0] > 1:
                out_mask = out_mask.repeat(imgs.shape[0], 1, 1)
            elif imgs.shape[0] != out_mask.shape[0]:
                raise ValueError(
                    f"Batch mismatch: image batch={imgs.shape[0]}, mask batch={out_mask.shape[0]}"
                )

            if imgs.shape[1] != out_mask.shape[1] or imgs.shape[2] != out_mask.shape[2]:
                raise ValueError(
                    "Image and MASK dimensions differ. Resize/align the MASK to the image first. "
                    f"Image={tuple(imgs.shape[1:3])}, MASK={tuple(out_mask.shape[1:3])}"
                )

            rgb = imgs[..., :3].clamp(0.0, 1.0)
            rgba = torch.cat([rgb, out_mask.unsqueeze(-1)], dim=-1)

        # Return tensors on the same device as the incoming mask/image for ComfyUI.
        target_device = image.device if image is not None else mask.device
        return (rgba.to(target_device), out_mask.to(target_device))


class SetImageAlpha:
    """
    Writes a constant alpha value into the input image and outputs it as RGBA.
    RGB channels are preserved; the alpha channel is filled with the given value,
    which controls the image's transparency (1.0 = fully opaque, 0.0 = fully transparent).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "alpha": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Alpha value written into the image's alpha channel. 1.0 = fully opaque, 0.0 = fully transparent."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("rgba_image", "alpha_value")
    FUNCTION = "set_alpha"
    CATEGORY = "image/alpha"
    DESCRIPTION = (
        "Writes a constant alpha into the image's alpha channel and returns the image as RGBA. "
        "The alpha value is also passed through as a FLOAT output for downstream nodes."
    )

    def set_alpha(self, image, alpha):
        imgs = image.detach().to(dtype=torch.float32)
        if imgs.ndim != 4:
            raise ValueError(f"Expected IMAGE shape [B,H,W,C], got {tuple(imgs.shape)}")
        if imgs.shape[-1] < 3:
            raise ValueError("Input IMAGE must have at least 3 channels (RGB).")

        a = torch.full(
            imgs.shape[:3] + (1,),
            float(alpha),
            dtype=torch.float32,
            device=imgs.device,
        )
        rgba = torch.cat([imgs[..., :3].clamp(0.0, 1.0), a], dim=-1)
        return (rgba.to(device=image.device, dtype=image.dtype), float(alpha))


class SetMaskedAlpha:
    """
    Sets a constant alpha value only inside the masked region of an image.
    Pixels where mask >= threshold get `alpha`; all other pixels get `outside_alpha`.
    Returns the RGBA image, the applied alpha channel as a MASK, and the alpha value.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "alpha": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Alpha value applied inside the masked region. 1.0 = fully opaque, 0.0 = fully transparent."
                }),
                "outside_alpha": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Alpha value applied outside the masked region. 0.0 = fully transparent (default)."
                }),
                "threshold": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Mask values >= threshold are treated as 'selected'."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "FLOAT")
    RETURN_NAMES = ("rgba_image", "mask_alpha", "alpha_value")
    FUNCTION = "set_masked_alpha"
    CATEGORY = "image/alpha"
    DESCRIPTION = (
        "Writes a constant alpha into the image only inside the masked region. "
        "Outside the mask it is set to outside_alpha (default 0.0 = fully transparent). "
        "The applied alpha channel is also returned as a MASK and the value as FLOAT."
    )

    def set_masked_alpha(self, image, mask, alpha, outside_alpha=0.0, threshold=0.5):
        imgs = image.detach().to(device="cpu", dtype=torch.float32)
        if imgs.ndim != 4:
            raise ValueError(f"Expected IMAGE shape [B,H,W,C], got {tuple(imgs.shape)}")
        if imgs.shape[-1] < 3:
            raise ValueError("Input IMAGE must have at least 3 channels (RGB).")

        m = mask.detach().to(device="cpu", dtype=torch.float32)
        if m.ndim == 2:
            m = m[None, ...]
        if m.ndim != 3:
            raise ValueError(f"Expected MASK shape [B,H,W] or [H,W], got {m.shape}")

        if imgs.shape[0] == 1 and m.shape[0] > 1:
            imgs = imgs.repeat(m.shape[0], 1, 1, 1)
        elif m.shape[0] == 1 and imgs.shape[0] > 1:
            m = m.repeat(imgs.shape[0], 1, 1)
        elif imgs.shape[0] != m.shape[0]:
            raise ValueError(
                f"Batch mismatch: image batch={imgs.shape[0]}, mask batch={m.shape[0]}"
            )

        if imgs.shape[1] != m.shape[1] or imgs.shape[2] != m.shape[2]:
            raise ValueError(
                "Image and MASK dimensions differ. Resize/align the MASK to the image first. "
                f"Image={tuple(imgs.shape[1:3])}, MASK={tuple(m.shape[1:3])}"
            )

        inside = m >= float(threshold)
        a_channel = torch.where(
            inside,
            torch.full_like(m, float(alpha)),
            torch.full_like(m, float(outside_alpha)),
        )
        rgba = torch.cat([imgs[..., :3].clamp(0.0, 1.0), a_channel.unsqueeze(-1)], dim=-1)
        return (
            rgba.to(device=image.device, dtype=image.dtype),
            a_channel.to(device=mask.device, dtype=mask.dtype),
            float(alpha),
        )


class AdjustColor:
    """
    Reproduces the tone / color adjustment panel found in JianYing (剪映) and
    Photoshop (Camera Raw). Every parameter is a slider with a sensible range
    and a Chinese tooltip describing what it does.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                # ---- 色彩 ----
                "color_temperature": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "色温：负值偏冷（蓝），正值偏暖（黄），0 为原样。"
                }),
                "tint": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "色调：负值偏绿，正值偏品红，0 为原样。"
                }),
                "saturation": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "饱和度：负值降低色彩鲜艳度（-100 变为灰度），正值提高，0 为原样。"
                }),
                "vibrance": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "自然饱和度：智能增强，优先提高低饱和区域并保护肤色，0 为原样。"
                }),
                # ---- 明度 ----
                "brightness": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "亮度：负值变暗，正值变亮，0 为原样。"
                }),
                "contrast": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "对比度：负值降低明暗反差（-100 接近均匀灰），正值增强，0 为原样。"
                }),
                "highlights": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "高光：只调整画面亮部区域，负值压暗高光，正值提亮，0 为原样。"
                }),
                "shadows": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "阴影：只调整画面暗部区域，负值压暗暗部，正值提亮，0 为原样。"
                }),
                "whites": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "白色：调整最亮一档（白场），负值收窄高光，正值提亮，0 为原样。"
                }),
                "blacks": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "黑色：调整最暗一档（黑场），负值加深暗部，正值提亮，0 为原样。"
                }),
                "light_feel": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "光感（剪映特色）：提升画面整体通透感与光线氛围，0 关闭。"
                }),
                "auto_refresh": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "自动刷新：开启后拖动本节点参数，预览自动更新（仅本节点生效，不影响全局自动队列）。"
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "adjust"
    CATEGORY = "image/color"
    DESCRIPTION = (
        "调色：复现剪映/PS 的色调调整面板（色温、色调、饱和度、自然饱和度、"
        "亮度、对比度、高光、阴影、白色、黑色、光感）。全部参数为拖动条，"
        "输出调色后的图片，可接内置 Preview Image 实时预览。"
    )

    def adjust(
        self, image,
        color_temperature=0, tint=0, saturation=0, vibrance=0,
        brightness=0, contrast=0, highlights=0, shadows=0,
        whites=0, blacks=0, light_feel=0, auto_refresh=True,
    ):
        imgs = image.detach().to(device="cpu", dtype=torch.float32)
        if imgs.ndim != 4:
            raise ValueError(f"Expected IMAGE shape [B,H,W,C], got {tuple(imgs.shape)}")
        if imgs.shape[-1] < 3:
            raise ValueError("Input IMAGE must have at least 3 channels (RGB).")

        rgb = imgs[..., :3].clamp(0.0, 1.0)

        # 1) 色温：R/B 通道反向增益（正=暖，负=冷），G 轻微跟随防偏色
        t = float(color_temperature) / 100.0
        if t != 0:
            rgb = torch.stack([
                rgb[..., 0] * (1.0 + 0.25 * t),
                rgb[..., 1] * (1.0 - 0.06 * t),
                rgb[..., 2] * (1.0 - 0.25 * t),
            ], dim=-1)

        # 2) 色调：绿↔品红（负=绿，正=品红）
        tv = float(tint) / 100.0
        if tv != 0:
            rgb = torch.stack([
                rgb[..., 0] * (1.0 + 0.20 * tv),
                rgb[..., 1] * (1.0 - 0.20 * tv),
                rgb[..., 2] * (1.0 + 0.20 * tv),
            ], dim=-1)

        # 3) 饱和度：线性去饱和/增饱和
        sat = float(saturation) / 100.0
        if sat != 0:
            gray = rgb.mean(dim=-1, keepdim=True)
            rgb = gray + (rgb - gray) * (1.0 + sat)

        # 4) 自然饱和度：按像素饱和度加权，低饱和区增益大、肤色区受保护
        vib = float(vibrance) / 100.0
        if vib != 0:
            maxc, _ = torch.max(rgb, dim=-1, keepdim=True)
            minc, _ = torch.min(rgb, dim=-1, keepdim=True)
            denom = maxc + 1e-6
            per_pix_sat = (maxc - minc) / denom
            r = rgb[..., 0:1]
            g = rgb[..., 1:2]
            bch = rgb[..., 2:3]
            skin = ((r > g) & (g > bch) & ((r - bch) > 0.1)).to(rgb.dtype)
            weight = (1.0 - per_pix_sat) * (1.0 - 0.6 * skin)
            gray = rgb.mean(dim=-1, keepdim=True)
            rgb = rgb + (rgb - gray) * (vib * weight)

        # 5) 亮度：线性偏移
        b = float(brightness) / 100.0
        if b != 0:
            rgb = rgb + b * 0.5

        # 6) 对比度：围绕 0.5 缩放
        c = float(contrast) / 100.0
        if c != 0:
            rgb = (rgb - 0.5) * (1.0 + c) + 0.5

        # 7) 高光 / 阴影 / 白色 / 黑色：按亮度分区映射
        h = float(highlights) / 100.0
        s = float(shadows) / 100.0
        w = float(whites) / 100.0
        k = float(blacks) / 100.0
        if h != 0 or s != 0 or w != 0 or k != 0:
            lum = rgb.mean(dim=-1, keepdim=True)
            hi = _smoothstep(lum, 0.5, 1.0)       # 高光权重：亮部
            sh = 1.0 - _smoothstep(lum, 0.0, 0.5)  # 阴影权重：暗部
            wh = _smoothstep(lum, 0.65, 1.0)      # 白场权重：最亮一档
            bk = 1.0 - _smoothstep(lum, 0.0, 0.35)  # 黑场权重：最暗一档
            delta = h * 0.5 * hi + s * 0.5 * sh + w * 0.35 * wh + k * 0.35 * bk
            rgb = rgb + delta

        # 8) 光感：伽马提亮暗部 + 轻微整体增益（通透感）
        g = float(light_feel) / 100.0
        if g > 0:
            strength = g * 0.35
            rgb = rgb ** (1.0 / (1.0 + strength * 0.6))
            rgb = rgb * (1.0 + strength * 0.3)

        out = rgb.clamp(0.0, 1.0)
        return (out.to(device=image.device, dtype=image.dtype),)


class BeforeAfterPreview:
    """
    Real-time preview helper: places the 'before' and 'after' images side by side
    into a single image. Wire Adjust Color's output into 'after', keep the original
    in 'before', and connect the result to ComfyUI's Preview Image — every slider
    move updates the comparison instantly.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "before": ("IMAGE",),
                "after": ("IMAGE",),
                "gap_px": ("INT", {
                    "default": 8, "min": 0, "max": 64, "step": 1,
                    "tooltip": "原图与调色图之间的分隔条宽度（像素），0 表示不分隔。"
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("preview",)
    FUNCTION = "combine"
    CATEGORY = "image/color"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "实时预览：把原图与调色结果左右并排拼成一张图，接到 Preview Image 即可"
        "边拖参数边看前后对比。两张图尺寸不同时会自动把 after 缩放到 before 的尺寸。"
    )

    def combine(self, before, after, gap_px=8):
        import torch.nn.functional as F

        a = before.detach().to(device="cpu", dtype=torch.float32)[..., :3]
        b = after.detach().to(device="cpu", dtype=torch.float32)[..., :3]

        if a.shape[0] == 1 and b.shape[0] > 1:
            a = a.repeat(b.shape[0], 1, 1, 1)
        elif b.shape[0] == 1 and a.shape[0] > 1:
            b = b.repeat(a.shape[0], 1, 1, 1)
        elif a.shape[0] != b.shape[0]:
            raise ValueError(
                f"Batch mismatch: before={a.shape[0]}, after={b.shape[0]}"
            )

        if a.shape[1:3] != b.shape[1:3]:
            # 把 after 缩放到 before 尺寸（等比拉伸）
            b = F.interpolate(
                b.permute(0, 3, 1, 2),
                size=(int(a.shape[1]), int(a.shape[2])),
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1)

        gap = int(gap_px)
        if gap > 0:
            gap_img = torch.full(
                (a.shape[0], a.shape[1], gap, a.shape[3]), 0.5
            )
            out = torch.cat([a, gap_img, b], dim=2)
        else:
            out = torch.cat([a, b], dim=2)
        return (out.to(device=before.device, dtype=before.dtype),)


class AdjustEffect:
    """
    效果调整器：复现剪映/Photoshop 的「效果」面板（锐化、清晰、颗粒、褪色、暗角）。
    全部参数为拖动条，带中文标注说明，可接 Before/After Preview 实时对比。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "sharpen": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "锐化：增强边缘细节清晰度，0 关闭。"
                }),
                "clarity": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "清晰：增强局部对比度（类似 PS 清晰度/剪映清晰），让画面更通透，0 关闭。"
                }),
                "grain": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "颗粒：叠加胶片颗粒噪点，暗部更明显，0 关闭。"
                }),
                "fade": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "褪色：整体降低对比并向灰色偏移（低饱和雾感），0 关闭。"
                }),
                "vignette": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "暗角：正值四周压暗、突出中心；负值四周提亮（亮角），0 关闭。"
                }),
                "auto_refresh": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "自动刷新：开启后拖动本节点参数，预览自动更新（仅本节点生效，不影响全局自动队列）。"
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    CATEGORY = "image/effect"
    DESCRIPTION = (
        "效果：复现剪映/PS 的效果面板（锐化、清晰、颗粒、褪色、暗角）。"
        "全部参数为拖动条，auto_refresh 开启后参数变化自动刷新预览（仅本节点）。"
    )

    def apply(self, image, sharpen=0, clarity=0, grain=0, fade=0, vignette=0, auto_refresh=True):
        import torch.nn.functional as F

        imgs = image.detach().to(device="cpu", dtype=torch.float32)
        if imgs.ndim != 4:
            raise ValueError(f"Expected IMAGE shape [B,H,W,C], got {tuple(imgs.shape)}")
        if imgs.shape[-1] < 3:
            raise ValueError("Input IMAGE must have at least 3 channels (RGB).")

        rgb = imgs[..., :3].clamp(0.0, 1.0)
        B, H, W = rgb.shape[0], int(rgb.shape[1]), int(rgb.shape[2])

        # 1) 清晰（大核 unsharp：中低频局部对比，类似 PS 清晰度）
        cl = float(clarity) / 100.0
        if cl != 0:
            lum4 = rgb.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)  # (B,1,H,W)
            blur = F.conv2d(lum4, _gaussian_kernel(7, 1.2), padding=3)
            rgb = rgb + (lum4 - blur).permute(0, 2, 3, 1) * (cl * 0.6)

        # 2) 锐化（小核 unsharp：边缘细节）
        sh = float(sharpen) / 100.0
        if sh != 0:
            lum4 = rgb.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
            blur = F.conv2d(lum4, _gaussian_kernel(3, 0.8), padding=1)
            rgb = rgb + (lum4 - blur).permute(0, 2, 3, 1) * (sh * 1.2)

        # 3) 颗粒：单通道亮度噪声，暗部更明显
        gr = float(grain) / 100.0
        if gr != 0:
            noise = torch.randn(B, H, W, 1)
            lum_n = rgb.mean(dim=-1, keepdim=True)
            noise = noise * (1.2 - lum_n * 0.8)
            rgb = rgb + noise * (gr * 0.12)

        # 4) 褪色：向中灰偏移、降低对比
        fd = float(fade) / 100.0
        if fd != 0:
            rgb = rgb * (1.0 - fd) + 0.5 * fd

        # 5) 暗角：径向因子（正=压暗四周，负=提亮四周）
        vg = float(vignette) / 100.0
        if vg != 0:
            yy, xx = torch.meshgrid(
                torch.linspace(0.0, 1.0, H),
                torch.linspace(0.0, 1.0, W),
                indexing="ij",
            )
            d2 = ((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 2.0  # 角落=1
            d2 = d2.to(rgb.device).to(rgb.dtype)
            if vg > 0:
                factor = 1.0 - vg * 0.7 * d2
            else:
                factor = 1.0 + (-vg) * 0.5 * d2
            rgb = rgb * factor.unsqueeze(-1)

        return (rgb.clamp(0.0, 1.0).to(device=image.device, dtype=image.dtype),)


class Adjust:
    """
    调色 + 效果 合并节点（一键完成剪映式「调节 + 效果」两套面板）：
    色彩（色温/色调/饱和度/自然饱和度）+ 明度（亮度/对比度/高光/阴影/白色/黑色/光感）
    + 效果（锐化/清晰/颗粒/褪色/暗角）。全部参数为拖动条，auto_refresh 自动刷新预览。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                # ---- 色彩 ----
                "color_temperature": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "色温：负值偏冷（蓝），正值偏暖（黄），0 为原样。"
                }),
                "tint": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "色调：负值偏绿，正值偏品红，0 为原样。"
                }),
                "saturation": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "饱和度：负值降低色彩鲜艳度（-100 变为灰度），正值提高，0 为原样。"
                }),
                "vibrance": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "自然饱和度：智能增强，优先提高低饱和区域并保护肤色，0 为原样。"
                }),
                # ---- 明度 ----
                "brightness": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "亮度：负值变暗，正值变亮，0 为原样。"
                }),
                "contrast": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "对比度：负值降低明暗反差（-100 接近均匀灰），正值增强，0 为原样。"
                }),
                "highlights": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "高光：只调整画面亮部区域，负值压暗高光，正值提亮，0 为原样。"
                }),
                "shadows": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "阴影：只调整画面暗部区域，负值压暗暗部，正值提亮，0 为原样。"
                }),
                "whites": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "白色：调整最亮一档（白场），负值收窄高光，正值提亮，0 为原样。"
                }),
                "blacks": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "黑色：调整最暗一档（黑场），负值加深暗部，正值提亮，0 为原样。"
                }),
                "light_feel": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "光感（剪映特色）：提升画面整体通透感与光线氛围，0 关闭。"
                }),
                # ---- 效果 ----
                "sharpen": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "锐化：增强边缘细节清晰度，0 关闭。"
                }),
                "clarity": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "清晰：增强局部对比度（类似 PS 清晰度/剪映清晰），让画面更通透，0 关闭。"
                }),
                "grain": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "颗粒：叠加胶片颗粒噪点，暗部更明显，0 关闭。"
                }),
                "fade": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "褪色：整体降低对比并向灰色偏移（低饱和雾感），0 关闭。"
                }),
                "vignette": ("FLOAT", {
                    "default": 0, "min": -100, "max": 100, "step": 1,
                    "tooltip": "暗角：正值四周压暗、突出中心；负值四周提亮（亮角），0 关闭。"
                }),
                "auto_refresh": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "自动刷新：开启后拖动本节点参数，预览自动更新（仅本节点生效，不影响全局自动队列）。"
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "adjust"
    CATEGORY = "image/color"
    DESCRIPTION = (
        "调色 + 效果 合并节点：复现剪映「调节 + 效果」两套面板于一个节点"
        "（色温/色调/饱和度/自然饱和度/亮度/对比度/高光/阴影/白色/黑色/光感"
        "+ 锐化/清晰/颗粒/褪色/暗角）。auto_refresh 开启后参数变化自动刷新预览。"
    )

    def adjust(
        self, image,
        color_temperature=0, tint=0, saturation=0, vibrance=0,
        brightness=0, contrast=0, highlights=0, shadows=0,
        whites=0, blacks=0, light_feel=0,
        sharpen=0, clarity=0, grain=0, fade=0, vignette=0,
        auto_refresh=True,
    ):
        import torch.nn.functional as F

        imgs = image.detach().to(device="cpu", dtype=torch.float32)
        if imgs.ndim != 4:
            raise ValueError(f"Expected IMAGE shape [B,H,W,C], got {tuple(imgs.shape)}")
        if imgs.shape[-1] < 3:
            raise ValueError("Input IMAGE must have at least 3 channels (RGB).")

        rgb = imgs[..., :3].clamp(0.0, 1.0)
        B, H, W = rgb.shape[0], int(rgb.shape[1]), int(rgb.shape[2])

        # ================= 调色（与 AdjustColor 一致） =================
        # 1) 色温：R/B 通道反向增益（正=暖，负=冷），G 轻微跟随防偏色
        t = float(color_temperature) / 100.0
        if t != 0:
            rgb = torch.stack([
                rgb[..., 0] * (1.0 + 0.25 * t),
                rgb[..., 1] * (1.0 - 0.06 * t),
                rgb[..., 2] * (1.0 - 0.25 * t),
            ], dim=-1)

        # 2) 色调：绿↔品红（负=绿，正=品红）
        tv = float(tint) / 100.0
        if tv != 0:
            rgb = torch.stack([
                rgb[..., 0] * (1.0 + 0.20 * tv),
                rgb[..., 1] * (1.0 - 0.20 * tv),
                rgb[..., 2] * (1.0 + 0.20 * tv),
            ], dim=-1)

        # 3) 饱和度：线性去饱和/增饱和
        sat = float(saturation) / 100.0
        if sat != 0:
            gray = rgb.mean(dim=-1, keepdim=True)
            rgb = gray + (rgb - gray) * (1.0 + sat)

        # 4) 自然饱和度：按像素饱和度加权，低饱和区增益大、肤色区受保护
        vib = float(vibrance) / 100.0
        if vib != 0:
            maxc, _ = torch.max(rgb, dim=-1, keepdim=True)
            minc, _ = torch.min(rgb, dim=-1, keepdim=True)
            denom = maxc + 1e-6
            per_pix_sat = (maxc - minc) / denom
            r = rgb[..., 0:1]
            g = rgb[..., 1:2]
            bch = rgb[..., 2:3]
            skin = ((r > g) & (g > bch) & ((r - bch) > 0.1)).to(rgb.dtype)
            weight = (1.0 - per_pix_sat) * (1.0 - 0.6 * skin)
            gray = rgb.mean(dim=-1, keepdim=True)
            rgb = rgb + (rgb - gray) * (vib * weight)

        # 5) 亮度：线性偏移
        b = float(brightness) / 100.0
        if b != 0:
            rgb = rgb + b * 0.5

        # 6) 对比度：围绕 0.5 缩放
        c = float(contrast) / 100.0
        if c != 0:
            rgb = (rgb - 0.5) * (1.0 + c) + 0.5

        # 7) 高光 / 阴影 / 白色 / 黑色：按亮度分区映射
        h = float(highlights) / 100.0
        s = float(shadows) / 100.0
        w = float(whites) / 100.0
        k = float(blacks) / 100.0
        if h != 0 or s != 0 or w != 0 or k != 0:
            lum = rgb.mean(dim=-1, keepdim=True)
            hi = _smoothstep(lum, 0.5, 1.0)       # 高光权重：亮部
            sh = 1.0 - _smoothstep(lum, 0.0, 0.5)  # 阴影权重：暗部
            wh = _smoothstep(lum, 0.65, 1.0)      # 白场权重：最亮一档
            bk = 1.0 - _smoothstep(lum, 0.0, 0.35)  # 黑场权重：最暗一档
            delta = h * 0.5 * hi + s * 0.5 * sh + w * 0.35 * wh + k * 0.35 * bk
            rgb = rgb + delta

        # 8) 光感：伽马提亮暗部 + 轻微整体增益（通透感）
        g = float(light_feel) / 100.0
        if g > 0:
            strength = g * 0.35
            rgb = rgb ** (1.0 / (1.0 + strength * 0.6))
            rgb = rgb * (1.0 + strength * 0.3)

        # ================= 效果（与 AdjustEffect 一致） =================
        # 9) 清晰（大核 unsharp：中低频局部对比）
        cl = float(clarity) / 100.0
        if cl != 0:
            lum4 = rgb.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
            blur = F.conv2d(lum4, _gaussian_kernel(7, 1.2), padding=3)
            rgb = rgb + (lum4 - blur).permute(0, 2, 3, 1) * (cl * 0.6)

        # 10) 锐化（小核 unsharp：边缘细节）
        sh2 = float(sharpen) / 100.0
        if sh2 != 0:
            lum4 = rgb.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
            blur = F.conv2d(lum4, _gaussian_kernel(3, 0.8), padding=1)
            rgb = rgb + (lum4 - blur).permute(0, 2, 3, 1) * (sh2 * 1.2)

        # 11) 颗粒：单通道亮度噪声，暗部更明显
        gr = float(grain) / 100.0
        if gr != 0:
            noise = torch.randn(B, H, W, 1)
            lum_n = rgb.mean(dim=-1, keepdim=True)
            noise = noise * (1.2 - lum_n * 0.8)
            rgb = rgb + noise * (gr * 0.12)

        # 12) 褪色：向中灰偏移、降低对比
        fd = float(fade) / 100.0
        if fd != 0:
            rgb = rgb * (1.0 - fd) + 0.5 * fd

        # 13) 暗角：径向因子（正=压暗四周，负=提亮四周）
        vg = float(vignette) / 100.0
        if vg != 0:
            yy, xx = torch.meshgrid(
                torch.linspace(0.0, 1.0, H),
                torch.linspace(0.0, 1.0, W),
                indexing="ij",
            )
            d2 = ((xx - 0.5) ** 2 + (yy - 0.5) ** 2) * 2.0  # 角落=1
            d2 = d2.to(rgb.device).to(rgb.dtype)
            if vg > 0:
                factor = 1.0 - vg * 0.7 * d2
            else:
                factor = 1.0 + (-vg) * 0.5 * d2
            rgb = rgb * factor.unsqueeze(-1)

        out = rgb.clamp(0.0, 1.0)
        return (out.to(device=image.device, dtype=image.dtype),)


class SkinBeauty:
    """
    美颜（皮肤管理）：复现剪映「美颜美体 → 皮肤管理」面板。
    磨皮 / 美白 / 匀肤 / 丰盈 / 祛斑祛痘 / 祛法令纹 / 祛黑眼圈 / 清晰。

    - 内置肤色检测：所有效果默认只作用于皮肤区域（r>g>b、非过亮过暗）。
    - 可选 mask 输入（如 SAM3_Detect 输出的面部/皮肤 mask）：
      传入后效果区域 = 肤色区 ∩ mask，实现「精准分区」美颜（类似剪映单人脸模式）。
    - 未接 mask 时自动检测肤色全局处理。
    - feather 控制区域边缘羽化过渡（0 关闭，默认 20 柔和过渡）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "smooth": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "磨皮：平滑皮肤高频细节（瑕疵、毛孔），0 关闭。"
                }),
                "whiten": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "美白：提亮肤色，同时保护高光不过曝，0 关闭。"
                }),
                "unify": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "匀肤：将肤色不均匀区域向平均肤色统一（去红/去黄斑驳），0 关闭。"
                }),
                "plump": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "丰盈：轻微柔焦 + 高光提升，让皮肤饱满有光泽，0 关闭。"
                }),
                "blemish": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "祛斑祛痘：局部平滑细节密集区域（斑点、痘印），0 关闭。"
                }),
                "wrinkle": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "祛法令纹：在脸部暗部区域做宽幅平滑（法令纹/细纹），0 关闭。"
                }),
                "dark_circle": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "祛黑眼圈：提亮眼部下方暗区，0 关闭。"
                }),
                "clarity": ("FLOAT", {
                    "default": 0, "min": 0, "max": 100, "step": 1,
                    "tooltip": "清晰：增强局部对比度，让皮肤纹理更通透，0 关闭。"
                }),
                "feather": ("FLOAT", {
                    "default": 20, "min": 0, "max": 100, "step": 1,
                    "tooltip": "羽化：美颜区域边缘的过渡柔和度，0 为硬边，越高过渡越柔和。"
                }),
                "auto_refresh": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "自动刷新：开启后拖动本节点参数，预览自动更新（仅本节点生效，不影响全局自动队列）。"
                }),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "beauty"
    CATEGORY = "image/beauty"
    DESCRIPTION = (
        "美颜（皮肤管理）：复现剪映「美颜美体 → 皮肤管理」面板（磨皮、美白、匀肤、"
        "丰盈、祛斑祛痘、祛法令纹、祛黑眼圈、清晰）。内置肤色检测，默认只作用于皮肤；"
        "可选 mask 输入（如 SAM3_Detect 的 MASK）实现精准分区美颜；feather 控制边缘羽化。"
    )

    @staticmethod
    def _gaussian_2d(sigma, ksize):
        """Return a 2D kernel tensor (1,1,k,k) for conv2d."""
        coords = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
        g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g = g / g.sum()
        return torch.outer(g, g).unsqueeze(0).unsqueeze(0)

    @classmethod
    def _resize_mask(cls, mask, H, W, device, dtype):
        """Mask (N,H,W)/(H,W) -> (1,H,W,1), resized to image size, feather-blurred."""
        m = mask.float()
        if m.ndim == 2:
            m = m.unsqueeze(0)
        if m.ndim == 3:
            m = m.unsqueeze(0)  # (1,N,H,W)
        if m.shape[2] != H or m.shape[3] != W:
            m = torch.nn.functional.interpolate(
                m, size=(H, W), mode="bilinear", align_corners=False,
            )
        m = m[0, 0].clamp(0.0, 1.0).to(device=device).to(dtype=dtype)
        return m.unsqueeze(0).unsqueeze(-1)  # (1,H,W,1)

    @staticmethod
    def _feather(region, feather, H, W):
        """Gaussian-feather the region weights. feather 0..100."""
        f = float(feather) / 100.0
        if f <= 0:
            return region
        # sigma 与图像尺寸挂钩：小图也需要过渡带，大图过渡带成比例加宽。
        sigma = 2.0 + f * (0.04 + 0.10 * (max(H, W) / 1024.0))
        ksize = int(round(sigma * 3)) * 2 + 1
        region4 = region.permute(0, 3, 1, 2)
        region4 = torch.nn.functional.conv2d(
            region4, SkinBeauty._gaussian_2d(sigma, ksize).to(region4.device),
            padding=ksize // 2,
        )
        return region4.permute(0, 2, 3, 1).clamp(0.0, 1.0)

    @staticmethod
    def _skin_mask(rgb):
        """Per-pixel skin probability (0..1): warm reddish pixels, not too dark/bright."""
        r = rgb[..., 0:1]
        g = rgb[..., 1:2]
        b = rgb[..., 2:3]
        lum = rgb.mean(dim=-1, keepdim=True)
        warm = (r > g) & (g > b) & ((r - b) > 0.04)
        skin = warm.to(rgb.dtype) * (1.0 - torch.clamp((lum - 0.75) * 4.0, 0.0, 1.0))
        skin = skin * (1.0 - torch.clamp((0.18 - lum) * 6.0, 0.0, 1.0))
        # Blur to soften the hard r>g>b boundary.
        skin4 = skin.permute(0, 3, 1, 2)
        skin4 = torch.nn.functional.conv2d(skin4, _gaussian_kernel(11, 2.2), padding=5)
        return skin4.permute(0, 2, 3, 1).clamp(0.0, 1.0)

    def beauty(self, image, smooth=0, whiten=0, unify=0, plump=0, blemish=0,
               wrinkle=0, dark_circle=0, clarity=0, feather=20, auto_refresh=True,
               mask=None):
        import torch.nn.functional as F

        imgs = image.detach().to(device="cpu", dtype=torch.float32)
        if imgs.ndim != 4:
            raise ValueError(f"Expected IMAGE shape [B,H,W,C], got {tuple(imgs.shape)}")
        if imgs.shape[-1] < 3:
            raise ValueError("Input IMAGE must have at least 3 channels (RGB).")

        rgb = imgs[..., :3].clamp(0.0, 1.0)
        B, H, W = rgb.shape[0], int(rgb.shape[1]), int(rgb.shape[2])
        device = image.device

        # 区域权重 = 肤色区 ∩ 可选外部 mask（SAM3 等），最后整体羽化过渡
        region = self._skin_mask(rgb)                       # (B,H,W,1)
        if mask is not None:
            ext = self._resize_mask(mask, H, W, device, rgb.dtype)  # (1,H,W,1)
            region = region * ext
        region = self._feather(region, feather, H, W)

        out = rgb

        # 1) 磨皮：频率分离平滑（大核模糊低频保留，高频按皮肤区衰减）
        sm = float(smooth) / 100.0
        if sm > 0:
            base = _blur_rgb(out, 4.0, 21)
            out = out - (out - base) * (sm * 0.9) * region

        # 2) 美白：肤色区提亮，高光处减弱
        wt = float(whiten) / 100.0
        if wt > 0:
            lum = out.mean(dim=-1, keepdim=True)
            gain = 1.0 + wt * 0.22 * (1.0 - torch.clamp((lum - 0.7) * 2.5, 0.0, 1.0))
            out = out + out * (gain - 1.0) * region

        # 3) 匀肤：肤色区向平均肤色统一
        uf = float(unify) / 100.0
        if uf > 0:
            wsum = region.sum(dim=(1, 2, 3), keepdim=True) + 1e-6
            avg = (out * region).sum(dim=(1, 2, 3), keepdim=True) / wsum
            out = out + (avg - out) * (uf * 0.5) * region

        # 4) 丰盈：轻微柔焦 + 高光提升（皮肤饱满感）
        pl = float(plump) / 100.0
        if pl > 0:
            soft = _blur_rgb(out, 2.0, 9)
            lum = out.mean(dim=-1, keepdim=True)
            lift = torch.clamp((0.55 - lum) * 1.2, 0.0, 1.0)  # 中暗区高光微提
            out = out + (soft - out) * (pl * 0.35) * region
            out = out + out * (pl * 0.10) * lift * region

        # 5) 祛斑祛痘：细节密集处局部平滑（小核中频衰减）
        bm = float(blemish) / 100.0
        if bm > 0:
            blur = _blur_rgb(out, 1.5, 5)
            detail = (out - blur).abs().mean(dim=-1, keepdim=True)
            spot = torch.clamp((detail - 0.03) * 12.0, 0.0, 1.0)  # 细节越强越平滑
            out = out + (blur - out) * (bm * 0.9) * spot * region

        # 6) 祛法令纹：脸部暗部宽幅平滑
        wr = float(wrinkle) / 100.0
        if wr > 0:
            wide = _blur_rgb(out, 3.2, 15)
            lum = out.mean(dim=-1, keepdim=True)
            dark = 1.0 - torch.clamp((lum - 0.12) * 6.0, 0.0, 1.0)  # 暗部权重
            out = out + (wide - out) * (wr * 0.8) * dark * region

        # 7) 祛黑眼圈：眼部暗区提亮
        dc = float(dark_circle) / 100.0
        if dc > 0:
            lum = out.mean(dim=-1, keepdim=True)
            dark = torch.clamp((0.40 - lum) * 4.0, 0.0, 1.0)
            lift = dc * 0.18 * dark * region
            out = out + lum * lift * 0.5 * (out / (lum + 1e-6))

        # 8) 清晰：局部对比度增强（unsharp）
        cl = float(clarity) / 100.0
        if cl != 0:
            lum4 = out.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
            blur = F.conv2d(lum4, _gaussian_kernel(7, 1.2), padding=3)
            out = out + (lum4 - blur).permute(0, 2, 3, 1) * (cl * 0.5)

        final = out.clamp(0.0, 1.0)
        return (final.to(device=image.device, dtype=image.dtype),)


class LayerComposite:
    """
    图层合成：将一张前景图（带透明通道的 PNG / 可选 mask）叠加到背景图上，
    类似 PS 图层面板 / 剪映画中画。支持混合模式、不透明度与缩放适配。

    - 前景 alpha 优先级：前景 4 通道（RGBA PNG）→ 可选 foreground_mask → 不透明
    - 混合模式：normal / multiply / screen / overlay / soft_light / hard_light
    - fit：stretch 拉伸铺满背景；contain 等比缩放居中（透明区露出背景）
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 接口排序规范：foreground 在上、background 在下
                "foreground": ("IMAGE",),
                "background": ("IMAGE",),
                "blend_mode": (["normal", "multiply", "screen", "overlay", "soft_light", "hard_light"], {
                    "default": "normal",
                    "tooltip": "混合模式：normal 正常叠放；multiply 正片叠底（变暗）；screen 滤色（变亮）；overlay 叠加；soft_light 柔光；hard_light 强光。"
                }),
                "opacity": ("FLOAT", {
                    "default": 100, "min": 0, "max": 100, "step": 1,
                    "tooltip": "前景不透明度：0 完全透明，100 完全不透明。"
                }),
                "fit": (["stretch", "contain"], {
                    "default": "stretch",
                    "tooltip": "前景适配：stretch 拉伸铺满背景；contain 等比缩放居中（透明区露出背景）。"
                }),
                "auto_refresh": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "自动刷新：开启后拖动本节点参数，预览自动更新（仅本节点生效，不影响全局自动队列）。"
                }),
            },
            "optional": {
                "foreground_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "composite"
    CATEGORY = "image/composite"
    DESCRIPTION = (
        "图层合成：将前景图（透明 PNG / mask）叠加到背景图上（PS 图层 / 剪映画中画）。"
        "支持混合模式、不透明度、缩放适配与自动刷新。"
    )

    @staticmethod
    def _blend(bg, fg, mode):
        """Per-pixel blend of fg over bg, each (..., 3) in [0,1]."""
        if mode == "multiply":
            return bg * fg
        if mode == "screen":
            return 1.0 - (1.0 - bg) * (1.0 - fg)
        if mode == "overlay":
            return torch.where(
                bg < 0.5,
                2.0 * bg * fg,
                1.0 - 2.0 * (1.0 - bg) * (1.0 - fg),
            )
        if mode == "soft_light":
            return (1.0 - 2.0 * bg) * fg * fg + 2.0 * bg * fg
        if mode == "hard_light":
            return torch.where(
                fg < 0.5,
                2.0 * bg * fg,
                1.0 - 2.0 * (1.0 - bg) * (1.0 - fg),
            )
        return fg  # normal

    def composite(self, background, foreground, blend_mode="normal", opacity=100,
                  fit="stretch", auto_refresh=True, foreground_mask=None):
        import torch.nn.functional as F

        bg = background.detach().to(device="cpu", dtype=torch.float32)
        fg = foreground.detach().to(device="cpu", dtype=torch.float32)
        if bg.ndim != 4 or fg.ndim != 4:
            raise ValueError("Expected both IMAGE inputs of shape [B,H,W,C].")

        B, BH, BW, C = bg.shape
        fg_rgb = fg[..., :3] if fg.shape[-1] >= 3 else fg
        fg_alpha = fg[..., 3:4] if fg.shape[-1] >= 4 else None

        if fit == "contain":
            # 等比缩放至短边贴合背景，居中，四周透明
            fh, fw = int(fg.shape[1]), int(fg.shape[2])
            scale = min(BH / fh, BW / fw)
            nh, nw = max(1, int(round(fh * scale))), max(1, int(round(fw * scale)))
            if (nh, nw) != (fh, fw):
                fg_rgb = F.interpolate(
                    fg_rgb.permute(0, 3, 1, 2), size=(nh, nw),
                    mode="bilinear", align_corners=False,
                ).permute(0, 2, 3, 1)
                if fg_alpha is not None:
                    fg_alpha = F.interpolate(
                        fg_alpha.permute(0, 3, 1, 2), size=(nh, nw),
                        mode="bilinear", align_corners=False,
                    ).permute(0, 2, 3, 1)
            # 零填充到背景尺寸（居中）
            pad_top = (BH - nh) // 2
            pad_bottom = BH - nh - pad_top
            pad_left = (BW - nw) // 2
            pad_right = BW - nw - pad_left
            fg_rgb = F.pad(fg_rgb, (0, 0, pad_left, pad_right, pad_top, pad_bottom))
            if fg_alpha is not None:
                fg_alpha = F.pad(fg_alpha, (0, 0, pad_left, pad_right, pad_top, pad_bottom))
            elif foreground_mask is not None:
                pass  # mask handled below (will resize to BHxBW directly)
        else:
            # stretch：直接缩放到背景尺寸
            if (int(fg_rgb.shape[1]), int(fg_rgb.shape[2])) != (BH, BW):
                fg_rgb = F.interpolate(
                    fg_rgb.permute(0, 3, 1, 2), size=(BH, BW),
                    mode="bilinear", align_corners=False,
                ).permute(0, 2, 3, 1)
            if fg_alpha is not None and (int(fg_alpha.shape[1]), int(fg_alpha.shape[2])) != (BH, BW):
                fg_alpha = F.interpolate(
                    fg_alpha.permute(0, 3, 1, 2), size=(BH, BW),
                    mode="bilinear", align_corners=False,
                ).permute(0, 2, 3, 1)

        # 外部 mask 作为 alpha 覆盖（优先于内置？内置 alpha 与 mask 相乘更稳）
        if foreground_mask is not None:
            m = foreground_mask.float()
            if m.ndim == 2:
                m = m.unsqueeze(0)
            if m.ndim == 3:
                m = m.unsqueeze(0)
            m = m.permute(0, 1, 2, 3) if m.ndim == 4 else m
            m = F.interpolate(m, size=(BH, BW), mode="bilinear", align_corners=False)
            m = m[0, 0].clamp(0.0, 1.0).unsqueeze(0).unsqueeze(-1)  # (1,BH,BW,1)
            fg_alpha = m if fg_alpha is None else fg_alpha * m

        if fg_alpha is None:
            fg_alpha = torch.ones(B, BH, BW, 1)

        alpha = fg_alpha.clamp(0.0, 1.0) * (float(opacity) / 100.0)
        bg_rgb = bg[..., :3] if bg.shape[-1] >= 3 else bg

        # 需要 alpha 逐 batch 扩展（fg 是单图时 alpha 为 1 张）
        if alpha.shape[0] != B:
            alpha = alpha.expand(B, BH, BW, 1).contiguous()
        if fg_rgb.shape[0] != B:
            fg_rgb = fg_rgb.expand(B, BH, BW, 3).contiguous()

        blended = self._blend(bg_rgb.clamp(0.0, 1.0), fg_rgb.clamp(0.0, 1.0), blend_mode)
        result = blended * alpha + bg_rgb.clamp(0.0, 1.0) * (1.0 - alpha)
        out = result.clamp(0.0, 1.0)
        return (out.to(device=background.device, dtype=background.dtype),)


def _temp_prefix(node: str) -> str:
    """A temp filename prefix unique to one node instance.

    Two copies of the same node in one workflow write previews at the same
    moment; without a per-instance prefix the second would overwrite the
    first and both panels would show the same picture.
    """
    return f"itsgem_{node}_" + "".join(random.choices(string.ascii_lowercase, k=5))


def _first_frame_to_pil(image, source: str = "Preview", keep_alpha: bool = False):
    """First frame of a BHWC float batch as a PIL image, ready to save.

    keep_alpha=True 保留第 4 通道并输出 RGBA，供对比面板在棋盘底上显示真实透明；
    默认 False 仍按老行为剥掉 alpha，普通预览铺在暗底上不会变成"洞"。
    """
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError(f"{source} expected a BHWC IMAGE batch.")
    if int(image.shape[0]) < 1:
        raise ValueError(f"{source} received an empty IMAGE batch.")
    frame = image[0].detach().cpu().float().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    array = frame.numpy()
    if array.shape[-1] == 1:
        array = array[..., 0]
    elif array.shape[-1] == 2:
        # 灰度 + alpha：保留通道，存 LA。
        array = np.ascontiguousarray(array) if keep_alpha else array[..., 0]
        if keep_alpha:
            return Image.fromarray(array, mode="LA")
    elif array.shape[-1] > 3:
        if keep_alpha:
            # RGBA 直通：透明信息必须落到 PNG 里，否则面板看到的是 alpha 底下的原图。
            return Image.fromarray(np.ascontiguousarray(array), mode="RGBA")
        # Drop alpha: the panel composites onto its own dark stage, so a
        # transparent preview would read as a hole rather than as coverage.
        array = array[..., :3]
    return Image.fromarray(array)


def _save_temp_preview(
    image, prefix: str, source: str = "Preview", keep_alpha: bool = False
) -> dict:
    """Write one preview PNG to the temp folder; returns its ui image entry."""
    if folder_paths is None:
        raise RuntimeError(f"{source} requires ComfyUI's folder_paths at runtime.")
    preview = _first_frame_to_pil(image, source, keep_alpha)
    full_output_folder, filename, counter, subfolder, _prefix = (
        folder_paths.get_save_image_path(
            prefix,
            folder_paths.get_temp_directory(),
            preview.width,
            preview.height,
        )
    )
    file = f"{filename}_{counter:05}_.png"
    preview.save(Path(full_output_folder) / file, compress_level=4)
    return {
        "filename": file,
        "subfolder": subfolder,
        "type": "temp",
        "width": preview.width,
        "height": preview.height,
    }


class ImageCompare:
    """
    Image Compare A/B：同一个面板上对比两张图。
    横向滑动面板可把 B 图逐步揭示到指针位置；或点 A/B 按钮整面切换。
    image_a 原样透传，节点可串在流程图中间。
    """

    CATEGORY = "ItsGemTools/Image"

    # 搜索别名：本节点是对比类的主入口（IMAGE，使用频次更高），需排在 Mask Compare A/B 前面。
    # 注意：前端 1.61.17 的搜索高级评分（calcAuxScores）在取 Fuse keys 时会按
    # typeof === 'string' 过滤，数组别名会被丢弃、不参与排序；因此这里把别名拼成单个
    # 空格分隔字符串，并以 "compare" 开头，命中 compare 时进入前缀档位（tier1），
    # 优先于整词档位的 Mask Compare A/B（MASK，使用频次更低）。
    SEARCH_ALIASES = "compare A/B image compare side by side before after 对比 图对比 图像对比"

    def __init__(self):
        self._prefix = _temp_prefix("compare")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "基准图（第一批次）。其首帧作为预览 A，整个批次原样从输出透传。"
                        ),
                    },
                ),
                "image_b": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "对比图（第二批次）。其首帧作为预览 B，通过滑动面板或 A/B 切换揭示。"
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image_a",)
    OUTPUT_TOOLTIPS = ("image_a 原样透传，下游节点可继续处理，同时面板持续对比。",)
    OUTPUT_NODE = True
    FUNCTION = "compare"

    def compare(self, image_a, image_b):
        # keep_alpha=True：对比面板是棋盘底，透明必须真实可见（抠图/透明底流的核心用途）。
        return {
            "ui": {
                "a_images": [_save_temp_preview(image_a, self._prefix, "Compare", keep_alpha=True)],
                "b_images": [_save_temp_preview(image_b, self._prefix, "Compare", keep_alpha=True)],
            },
            "result": (image_a,),
        }


# 全局图像变量表（进程内存储）：Set Image Variable 写入，Get Image Variable 读取。
_IMAGE_STORE = {}
_MISSING = object()  # 哨兵：区分"从未 Set 过"与"Set 过但未连接图像（值为 None）"
_PLACEHOLDER_IMAGE = None
_GET_CACHE_BUSTER = iter(range(1 << 63))  # Get 的 IS_CHANGED 计数器：禁止 ComfyUI 缓存输出


def _placeholder():
    """1x1 黑色占位图：变量未就绪时输出，避免 ComfyUI 因 None 输出中断流程。"""
    global _PLACEHOLDER_IMAGE
    if _PLACEHOLDER_IMAGE is None:
        _PLACEHOLDER_IMAGE = torch.zeros((1, 1, 1, 3), dtype=torch.float32)
    return _PLACEHOLDER_IMAGE


class SetImageVar:
    """
    图像变量（set）：把 image 存入全局变量表，键由 key 指定。
    image 可选：未连接时仅声明变量名（值为空），不报错；
    连接时 image 原样透传输出，可串在流程中任意位置。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "key": ("STRING", {
                    "default": "my_image",
                    "multiline": False,
                    "tooltip": "变量名：后续 Get Image Variable 用相同 key 读取。"
                }),
            },
            "optional": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "set_var"
    CATEGORY = "image/utils"
    # OUTPUT_NODE：ComfyUI 只执行"输出节点可达集"（从 OUTPUT_NODE 沿输入依赖递归构建）。
    # Set 的输出若不连线到任何输出节点，会被当成孤立节点跳过执行，导致变量表永远为空。
    # 标记为 OUTPUT_NODE 后 Set 成为执行根（必执行），且同批就绪时优先于 Get 执行。
    OUTPUT_NODE = True
    DESCRIPTION = (
        "图像变量（set）：把 image 存入全局变量表（键由 key 指定）。image 可不连接（仅声明变量名），"
        "连接时原样透传输出，方便在大型工作流中跨节点传递图片。"
    )

    @classmethod
    def IS_CHANGED(cls, key, image=None):
        # Set 的输入（image + key）每次运行不变时，ComfyUI 默认会缓存跳过执行，
        # 导致进程重启后变量表从未写入、Get 永远读不到。返回递增计数器强制每次执行。
        return next(_GET_CACHE_BUSTER)

    def set_var(self, key, image=None):
        key = str(key).strip()
        if image is None:
            _IMAGE_STORE[key] = None
            return (_placeholder(), {
                "ui": {"info": f"[ItsGemTools] Set Image Variable '{key}': 未连接 image，仅声明变量。"}
            })
        _IMAGE_STORE[key] = image
        return (image,)


class GetImageVar:
    """
    图像变量（get）：按 key 从全局变量表读取 image。
    变量未就绪时不报错中断：先短暂等待 Set 写入（并行时序兜底），
    仍未就绪则输出 1x1 占位黑图并在面板提示原因，流程继续。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "key": ("STRING", {
                    "default": "my_image",
                    "multiline": False,
                    "tooltip": "变量名：与 Set Image Variable 的 key 一致。"
                }),
            },
            "optional": {
                # var_ref：前端扩展在 prompt 层自动把同 key Set 的输出隐形链接到此输入，
                # 仅用于让 ComfyUI 调度器保证"Set 先执行、Get 后读取"（与直接连线行为一致）。
                # 本节点忽略其值；输入口由前端隐藏，画布上不可见。
                "var_ref": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "get_var"
    CATEGORY = "image/utils"
    DESCRIPTION = (
        "图像变量（get）：按 key 读取此前 Set Image Variable 存入的 image。"
        "变量未就绪时输出占位黑图并提示，不会中断工作流。"
    )

    @classmethod
    def IS_CHANGED(cls, key, var_ref=None):
        # Get 的输入只有 key 这个 widget（每次运行不变），若不禁止缓存，
        # ComfyUI 会跳过执行、永远返回上一次的旧输出（变量更新后取不到新图）。
        # 返回递增计数器：每次执行都重新读取全局变量表。
        return next(_GET_CACHE_BUSTER)

    def get_var(self, key, var_ref=None):
        key = str(key).strip()
        img = _IMAGE_STORE.get(key, _MISSING)
        # 无需等待：Set 是 OUTPUT_NODE（执行根），同一运行内必然先于 Get 执行并写入。
        # Set 未执行仅发生在"部分执行/单独运行 Get"时，此时输出占位并提示，不中断流程。
        if img is _MISSING:
            return (_placeholder(), {
                "ui": {"info": f"[ItsGemTools] 变量 '{key}' 尚未由 Set Image Variable 写入，已输出占位黑图。"
                               "（请先放置并执行一次 Set Image Variable(key={key})）"}
            })
        if img is None:
            return (_placeholder(), {
                "ui": {"info": f"[ItsGemTools] 变量 '{key}' 已声明但未连接 image，已输出占位黑图。"}
            })
        return (img,)


class GemLabel:
    """
    纯前端标注节点（Label (ItsGemTools)）的后端空实现。
    实际渲染（透明浮动文字）与双击就地编辑全部由前端扩展
    (web/extensions/itsgemtools_label.js) 完成，本类不参与任何执行逻辑，
    仅用于让后端识别该节点类型，避免工作流加载 / 运行时出现
    "A node type is missing or unavailable" 报错。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {}}

    RETURN_TYPES = ()
    FUNCTION = "noop"
    CATEGORY = "ItsGemTools"

    def noop(self):
        return ()


class GemFastGroupsBypasser:
    """
    纯前端节点（Fast Groups Bypasser (ItsGemTools)）的后端空实现。
    真正的分组枚举、每行开关的绘制与"启用/旁路"切换全部由前端扩展
    (web/extensions/itsgemtools_fast_groups_bypasser.js) 完成，
    本类不参与任何执行逻辑，仅用于让后端认识该节点类型，
    避免工作流加载 / 排队时出现 "A node type is missing or unavailable"。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {}}

    RETURN_TYPES = ()
    FUNCTION = "noop"
    CATEGORY = "ItsGemTools"
    DESCRIPTION = (
        "纯前端「按组快速旁路」节点：把工作流里的分组变成一行行开关，"
        "点一下即旁路/启用整组。不靠连线，靠节点中心点是否落在组框内建立关系。"
    )

    def noop(self):
        return ()


# ============================================================================
# —— Tile Upscale（ItsGemTools 复刻 + 几何配准）——
# 复刻自 ComfyUI-AusBoss 的 Tiled Upscale / Tiled Upscale Stitch 两节点：
# 切块与拼回逻辑与原版完全一致；Stitch 端新增 tile 级亚像素几何配准。
# 背景：QwenImage 2.1 编辑模型 + 自训 LoRA 重绘单个 tile 时，构图常相对
# 源 tile 漂移数像素（尤其人脸特写）。原版只做颜色匹配、直接按 box 坐标
# 放回，接缝处即出现错位 / 重影 / 模糊。本节点用 FFT 相位相关估计每个
# 重绘 tile 相对源 tile 的平移，归位后再混合，从机制上根治偏移；低纹理
# 或位移超限时自动跳过配准，行为退化为原版，不会错误配准。
# 依赖：仅 torch / PIL / numpy（与包内其它节点一致），无 cv2 依赖。
# ============================================================================

# ---- 切块计划（复刻 AusBoss _tile_helpers，纯算术）----
_GEM_TILE_SLACK = 1.125      # tile 可略超 tile_megapixels（网格取整缓冲）
_GEM_SNAP_SLACK = 1.03       # 取整到 32 网格可能再加一点，但不拆图
_GEM_NEAR_ENOUGH = 0.9       # 重绘达到目标尺寸 90% 即按目标尺寸重绘
_GEM_MAX_TILE_ASPECT = 2.2   # 避免细长 tile（单 tile 保持原图形状除外）
# Qwen 防呆模式下的 tile 宽高比上限：收紧到 1.6，逼网格选接近方形的 tile。
# 实测超扁横条（如 2112x960 ≈ 2.2:1）喂给 Qwen 重绘构图保持差、内容变形；
# 竖图多列分块后 tile 落回方形（如 1216x1440），重绘与配准都稳。
_GEM_QWEN_MAX_TILE_ASPECT = 1.6
_GEM_MIN_VISIBLE_GROWTH = 1.6
_GEM_SHRINK_BELOW = 0.97
_GEM_MAX_TILES = 144
_GEM_STITCHER_KIND = "itsgem_tile_stitcher"
# Qwen-Image 2.1 官方硬上限是 2048x2048（4.19 MP）。对齐 AusBoss 的切块口径：
# 它的 tile 上限 = tile_megapixels x 1.125 x 1.03（tile4 即 4.635MP），不做额外的
# 3MP 钳制，因此自然 1x2 宽 tile 保留、无垂直缝切割脸（窄 tile 缺全局上下文才会
# 脑补第二双眼睛）。这里取 4.6MP：自然宽 tile（如 2464x1792=4.415MP）通过，
# 而 tile_megapixels=8 那种翻倍单块（8MP）仍被钳制。可能的小幅漂移由 Stitch 端
# tile-to-tile 配准（AusBoss 没有的安全网）纠正。
_GEM_SAFE_TILE_PX = 4_600_000


def _gem_round_half_up(value):
    return int(math.floor(value + 0.5))


def _gem_snap_to_multiple(value, multiple):
    """就近取整到 multiple 的倍数，且不小于一个 step（尺寸不会塌成 0）。"""
    step = max(1, int(multiple))
    return max(step, _gem_round_half_up(value / step) * step)


def _gem_megapixel_size(width, height, megapixels, multiple):
    """按 megapixels 等比换算尺寸，32 对齐时保持源纵横比（比例误差最小化）。

    旧实现宽高各自就近取整，两次取整会把纵横比带偏（实测 1088x1920 -> 8MP
    得出 2144x3744，比例漂移 +1.06%）；Qwen 参考图被横向拉宽后重绘内容跟着
    变形，纯平移配准救不回来——这是"怎么修都还有偏移"的隐藏来源。
    """
    multiple = max(1, int(multiple))
    w0, h0 = int(width), int(height)
    ratio = w0 / h0
    h_ideal = math.sqrt(float(megapixels) * 1e6 / ratio)
    w_ideal = h_ideal * ratio
    hs = sorted({
        max(multiple, int(math.floor(h_ideal / multiple)) * multiple),
        max(multiple, int(math.ceil(h_ideal / multiple)) * multiple),
    })
    ws = sorted({
        max(multiple, int(math.floor(w_ideal / multiple)) * multiple),
        max(multiple, int(math.ceil(w_ideal / multiple)) * multiple),
    })
    best = None
    for h in hs:
        for w in ws:
            if w <= 0 or h <= 0:
                continue
            ratio_err = abs(w / h - ratio) / ratio
            area_err = (w * h - float(megapixels) * 1e6) / (float(megapixels) * 1e6)
            # 比例误差优先；面积尽量接近目标且不低于目标（允许小幅超出）
            score = (ratio_err, max(0.0, -area_err), abs(area_err))
            if best is None or score < best[0]:
                best = (score, w, h)
    return best[1], best[2]


def _gem_redraw_size(width, height, megapixels, multiple):
    """工作层(redraw)尺寸：宽高各自独立就近 half-up 到 multiple，对齐 AusBoss megapixel_size。

    与 _gem_megapixel_size（比例误差优先枚举）不同：这里刻意复刻 AusBoss 的独立取整，
    保证 tile 网格/boxes 与 AusBoss 完全一致（实测 1088x1920 -> 8MP 得 2144x3744，
    tile2 起点 1728、共享区 288）。redraw 只是内部工作层，最终会 resample 到严格等比的
    result（result_multiple=1），所以这里不追求最小比例误差，也不影响成图零比例误差。
    """
    m = max(1, int(multiple))
    scale = math.sqrt(float(megapixels) * 1e6 / (int(width) * int(height)))
    return (
        _gem_snap_to_multiple(max(1, int(width) * scale), m),
        _gem_snap_to_multiple(max(1, int(height) * scale), m),
    )


def _gem_starts(length, tile, count):
    """count 个 tile 的起始坐标，均匀铺满 length（首尾精确对齐）。"""
    if count <= 1 or tile >= length:
        return [0]
    return [_gem_round_half_up(index * (length - tile) / (count - 1)) for index in range(count)]


def _gem_side(length, count, overlap, multiple):
    """count 列覆盖 length、相邻共享 overlap 时，单边 tile 长度（multiple 倍数）。"""
    if count <= 1:
        return length
    tile = math.ceil((length + (count - 1) * overlap) / count / multiple) * multiple
    return max(multiple, min(length, tile))


def _gem_grid(width, height, cap_pixels, overlap, multiple, max_aspect=_GEM_MAX_TILE_ASPECT):
    """最少数量、最接近正方形的 tile 网格；返回 (columns, rows, tile_w, tile_h)。"""
    for count in range(1, _GEM_MAX_TILES + 1):
        best = None
        for columns in range(1, count + 1):
            if count % columns:
                continue
            rows = count // columns
            tile_width = _gem_side(width, columns, overlap, multiple)
            tile_height = _gem_side(height, rows, overlap, multiple)
            if tile_width * tile_height > cap_pixels:
                continue
            aspect = max(tile_width / tile_height, tile_height / tile_width)
            if count > 1 and aspect > max_aspect:
                continue
            score = (abs(math.log(tile_width / tile_height)), columns)
            if best is None or score < best[0]:
                best = (score, columns, rows, tile_width, tile_height)
        if best is not None:
            return best[1:]
    raise ValueError(
        f"Tiled Upscale would cut this picture into more than {_GEM_MAX_TILES} tiles. "
        "Ask for fewer megapixels or a larger tile size."
    )


def _gem_plan_tiles(
    source_width, source_height, megapixels, tile_megapixels=2.0,
    overlap=128, multiple=32, max_growth=8.0,
    max_aspect=_GEM_MAX_TILE_ASPECT,
    result_multiple=1,
):
    """规划一次放大：返回 result / redraw / tile 尺寸、tile box 列表、实际 overlap。

    megapixels=0 保持原尺寸。redraw 不超过 max_growth × 原图 megapixels 且不小于
    一个 tile；redraw 与目标之间的差距由 Stitch 端普通放大补齐。
    max_aspect 限制单 tile 宽高比（count>1 时），Qwen 防呆模式默认收紧到 1.6。
    result_multiple：成图尺寸的对齐步长，默认 1 = 严格等比（像素级零比例误差，
    before 输出与源图长宽比完全一致）；redraw/tiles 仍按 multiple（默认 32）对齐，
    两者的差距由 Stitch 端补齐。
    """
    width, height = int(source_width), int(source_height)
    if width <= 0 or height <= 0:
        raise ValueError("Tiled Upscale needs a picture larger than 0x0.")
    multiple = max(1, int(multiple))
    result_multiple = max(1, int(result_multiple))
    overlap = max(0, int(overlap))
    tile_mp = float(tile_megapixels)
    if tile_mp <= 0:
        raise ValueError("Tiled Upscale needs a tile size above 0 megapixels.")
    growth = max(1.0, float(max_growth))
    source_mp = width * height / 1e6
    keep_size = float(megapixels) <= 0
    asked_mp = source_mp if keep_size else float(megapixels)

    if keep_size:
        result_width, result_height = width, height
    else:
        result_width, result_height = _gem_megapixel_size(width, height, asked_mp, result_multiple)

    limit_mp = max(tile_mp, growth * source_mp)
    limited = (not keep_size) and limit_mp < asked_mp * _GEM_NEAR_ENOUGH
    if keep_size:
        redraw_width = _gem_snap_to_multiple(width, multiple)
        redraw_height = _gem_snap_to_multiple(height, multiple)
    elif limited:
        redraw_width, redraw_height = _gem_redraw_size(width, height, limit_mp, multiple)
    else:
        redraw_width, redraw_height = _gem_redraw_size(width, height, asked_mp, multiple)

    columns, rows, tile_width, tile_height = _gem_grid(
        redraw_width, redraw_height,
        tile_mp * _GEM_TILE_SLACK * _GEM_SNAP_SLACK * 1e6, overlap, multiple,
        max_aspect,
    )
    xs = _gem_starts(redraw_width, tile_width, columns)
    ys = _gem_starts(redraw_height, tile_height, rows)
    boxes = [(x, y, x + tile_width, y + tile_height) for y in ys for x in xs]
    overlap_x = tile_width - (xs[1] - xs[0]) if len(xs) > 1 else 0
    overlap_y = tile_height - (ys[1] - ys[0]) if len(ys) > 1 else 0

    result_mp = result_width * result_height / 1e6
    growth_per_side = math.sqrt(result_mp / source_mp)
    shrunk = (not keep_size) and growth_per_side < _GEM_SHRINK_BELOW
    return {
        "source": (width, height),
        "source_megapixels": source_mp,
        "asked_megapixels": asked_mp,
        "keep_size": keep_size,
        "result": (result_width, result_height),
        "redraw": (redraw_width, redraw_height),
        "tile": (tile_width, tile_height),
        "columns": len(xs),
        "rows": len(ys),
        "boxes": boxes,
        "overlap": (max(0, overlap_x), max(0, overlap_y)),
        "enlarged": limited,
        "shrunk": shrunk,
        "too_close": (not keep_size)
        and (not shrunk)
        and source_mp >= 1.0
        and growth_per_side < _GEM_MIN_VISIBLE_GROWTH,
        "suggested_megapixels": math.ceil(source_mp * _GEM_MIN_VISIBLE_GROWTH**2 * 2) / 2,
    }


def _gem_plan_tiles_qwen_clamped(
    source_width, source_height, megapixels, tile_megapixels=2.0,
    overlap=128, multiple=32, max_growth=8.0,
    limit_px=_GEM_SAFE_TILE_PX,
    max_aspect=_GEM_QWEN_MAX_TILE_ASPECT,
    result_multiple=1,
):
    """防呆版切块规划：单 tile 面积超过安全工作点时自动调低 tile_megapixels。

    安全上限默认 4.6 MP：对齐 AusBoss 的切块口径（tile_mp x 1.125 x 1.03），
    保留自然 1x2 宽 tile、无垂直缝切脸；官方硬上限 4.19 MP，tile_megapixels=8
    那种翻倍单块仍会被钳。返回
    (plan, effective_tile_megapixels, clamped, orig_max_tile_px, new_max_tile_px)。
    clamped=False 表示原参数本就安全（小图上 tile_megapixels 大但实际单块没超，
    不误钳）；clamped=True 时 effective 为自动降到的安全值，report 会提示。
    max_aspect 默认 1.6：Qwen 防呆模式强制 tile 接近方形（超扁横条会构图变形）。
    result_multiple 默认 1：成图严格等比（零比例误差），redraw/tiles 仍 32 对齐。
    """
    plan = _gem_plan_tiles(
        source_width, source_height, megapixels, tile_megapixels,
        overlap, multiple, max_growth, max_aspect, result_multiple,
    )
    def max_tile_px(p):
        return max((b[2] - b[0]) * (b[3] - b[1]) for b in p["boxes"])
    orig_max = max_tile_px(plan)
    if orig_max <= limit_px:
        return plan, float(tile_megapixels), False, orig_max, orig_max
    effective = float(tile_megapixels)
    for _ in range(24):
        effective *= 0.8
        plan = _gem_plan_tiles(
            source_width, source_height, megapixels, effective,
            overlap, multiple, max_growth, max_aspect, result_multiple,
        )
        new_max = max_tile_px(plan)
        if new_max <= limit_px:
            return plan, effective, True, orig_max, new_max
    return plan, effective, True, orig_max, new_max


def _gem_megapixels_text(value):
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{text} MP"


def _gem_describe_plan(plan):
    """报告这次放大做了什么，一两句话。"""
    source_width, source_height = plan["source"]
    result_width, result_height = plan["result"]
    redraw_width, redraw_height = plan["redraw"]
    tiles = len(plan["boxes"])
    tile_width, tile_height = plan["tile"]
    head = f"{source_width} x {source_height} px ({_gem_megapixels_text(plan['source_megapixels'])})"
    redraw = _gem_megapixels_text(redraw_width * redraw_height / 1e6)
    if tiles == 1:
        how = f"redrawn as one tile of {redraw_width} x {redraw_height} px"
    else:
        how = (
            f"redrawn at {redraw} in {tiles} tiles of "
            f"{tile_width} x {tile_height} px"
        )
    if plan["keep_size"]:
        return f"{head} keeps its size: {how}."
    text = f"{head} to {result_width} x {result_height} px ({_gem_megapixels_text(result_width * result_height / 1e6)}): {how}"
    if plan["enlarged"]:
        text += ", then enlarged the plain way. A picture this small has no more detail to redraw from."
    else:
        text += "."
    if plan.get("shrunk"):
        text += " The picture is larger than the size asked for, so it is made smaller first."
    if plan["too_close"]:
        text += (
            " That is close to the picture's own size, so expect little change: "
            f"ask for {_gem_megapixels_text(plan['suggested_megapixels'])} or more."
        )
    return text


def _gem_rgb(image, who):
    """BHWC float 批，恰好 3 通道。"""
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError(f"{who} expected a BHWC IMAGE batch.")
    image = image.float()
    if image.shape[-1] == 1:
        return image.expand(-1, -1, -1, 3)
    return image[..., :3]


def _gem_model_enlarge(upscale_model, image, width, height):
    """用 ComfyUI 自带 ImageUpscaleWithModel 逐次放大，直到覆盖目标尺寸。"""
    mappings = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", None)
    runner = mappings.get("ImageUpscaleWithModel") if isinstance(mappings, dict) else None
    if runner is None or not hasattr(runner, "execute"):
        raise RuntimeError(
            "Tiled Upscale could not find ComfyUI's Upscale Image (using Model) node. "
            "Update ComfyUI, or unplug the upscale model: the picture is then enlarged the plain way."
        )
    for _ in range(4):
        if image.shape[2] >= width and image.shape[1] >= height:
            break
        before = image.shape[1:3]
        image = runner.execute(upscale_model=upscale_model, image=image).result[0]
        image = _gem_rgb(image, "Tiled Upscale (ItsGemTools)")
        if image.shape[1] <= before[0] or image.shape[2] <= before[1]:
            break  # 1x 模型：再放大也拿不到更多
    return image


# ---- 重采样（复刻 AusBoss _resize_helpers.resample_batch，PIL lanczos）----
_GEM_TORCH_MODES = {
    "bicubic": "bicubic",
    "bilinear": "bilinear",
    "nearest": "nearest-exact",
    "area": "area",
}


def _gem_lanczos_resize(batch, width, height):
    """逐通道 PIL lanczos 浮点重采样（不经 uint8 往返）。"""
    device = batch.device
    array = batch.detach().cpu().numpy().astype(np.float32, copy=False)
    frames = []
    for frame in array:
        channels = [
            np.asarray(
                Image.fromarray(
                    np.ascontiguousarray(frame[:, :, index]), mode="F"
                ).resize((width, height), Image.LANCZOS),
                dtype=np.float32,
            )
            for index in range(frame.shape[-1])
        ]
        frames.append(np.stack(channels, axis=-1))
    result = torch.from_numpy(np.stack(frames, axis=0))
    return result.clamp_(0.0, 1.0).to(device)


def _gem_resample_batch(batch, width, height, interpolation="lanczos"):
    """BHWC 浮点批重采样；尺寸已一致时原样返回（保持位级一致）。"""
    if not isinstance(batch, torch.Tensor) or batch.ndim != 4:
        raise ValueError("Tiled Upscale expected a BHWC batch to resample.")
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError("Tiled Upscale cannot resample to a zero-sized output.")
    if batch.shape[2] == width and batch.shape[1] == height:
        return batch
    batch = batch.float()
    if interpolation == "lanczos":
        return _gem_lanczos_resize(batch, width, height)
    moved = batch.movedim(-1, 1).contiguous()
    kwargs = {}
    if interpolation in ("bilinear", "bicubic"):
        downscale = width < moved.shape[-1] or height < moved.shape[-2]
        kwargs = {"align_corners": False, "antialias": downscale}
    resized = torch.nn.functional.interpolate(
        moved, size=(height, width), mode=_GEM_TORCH_MODES[interpolation], **kwargs
    )
    if interpolation == "bicubic":
        resized = resized.clamp_(0.0, 1.0)
    return resized.movedim(1, -1).contiguous()


# ---- sRGB <-> CIELAB（复刻 AusBoss _color_helpers，纯 torch）----
_GEM_D65 = (0.95047, 1.0, 1.08883)
_GEM_DELTA = 6.0 / 29.0
_GEM_RGB_TO_XYZ = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)
_GEM_XYZ_TO_RGB = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)


def _gem_matrix(rows, like):
    return torch.tensor(rows, dtype=like.dtype, device=like.device)


def _gem_rgb_to_lab(rgb):
    """BHWC sRGB[0,1] -> BHWC CIELAB（L∈[0,100]，a/b 有符号）。"""
    rgb = rgb.clamp(0.0, 1.0)
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ _gem_matrix(_GEM_RGB_TO_XYZ, rgb).T
    scaled = xyz / _gem_matrix([_GEM_D65], rgb)
    f = torch.where(
        scaled > _GEM_DELTA**3,
        scaled.clamp_min(1e-12) ** (1.0 / 3.0),
        scaled / (3.0 * _GEM_DELTA**2) + 4.0 / 29.0,
    )
    fx, fy, fz = f.unbind(-1)
    return torch.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=-1)


def _gem_lab_to_rgb(lab):
    """BHWC CIELAB 回 BHWC sRGB，clamp 到 [0,1]。"""
    lightness, a, b = lab.unbind(-1)
    fy = (lightness + 16.0) / 116.0
    f = torch.stack([fy + a / 500.0, fy, fy - b / 200.0], dim=-1)
    scaled = torch.where(f > _GEM_DELTA, f**3, 3.0 * _GEM_DELTA**2 * (f - 4.0 / 29.0))
    xyz = scaled * _gem_matrix([_GEM_D65], lab)
    linear = (xyz @ _gem_matrix(_GEM_XYZ_TO_RGB, lab).T).clamp_min(0.0)
    srgb = torch.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1.0 / 2.4) - 0.055)
    return srgb.clamp(0.0, 1.0)


# ---- 颜色保持（复刻 AusBoss node_tiled_upscale._keep_colors）----
_GEM_COLOR_CELLS = 32
_GEM_COLOR_FLOOR = 0.5
_GEM_COLOR_GAIN_MAX = 3.0


def _gem_averaged_lab(rgb):
    """小尺寸均值版上的 LAB：细节消失、颜色保留。"""
    height, width = int(rgb.shape[1]), int(rgb.shape[2])
    scale = _GEM_COLOR_CELLS / max(height, width)
    size = (max(2, min(height, round(height * scale))), max(2, min(width, round(width * scale))))
    small = torch.nn.functional.interpolate(rgb.movedim(-1, 1), size=size, mode="area")
    return _gem_rgb_to_lab(small.movedim(1, -1))


def _gem_keep_colors(tile, source, strength):
    """把重绘 tile 的颜色对齐到它来源的源 tile：LAB 每通道直线拟合 gain/offset。"""
    mine, wanted = _gem_averaged_lab(tile), _gem_averaged_lab(source)
    mean = mine.mean(dim=(1, 2), keepdim=True)
    wanted_mean = wanted.mean(dim=(1, 2), keepdim=True)
    variance = ((mine - mean) ** 2).mean(dim=(1, 2), keepdim=True)
    shared = ((mine - mean) * (wanted - wanted_mean)).mean(dim=(1, 2), keepdim=True)
    gain = ((shared + _GEM_COLOR_FLOOR**2) / (variance + _GEM_COLOR_FLOOR**2)).clamp(0.0, _GEM_COLOR_GAIN_MAX)
    matched = _gem_lab_to_rgb((_gem_rgb_to_lab(tile) - mean) * gain + wanted_mean)
    return tile + (matched - tile) * strength


def _gem_ramp(length, rise, fall):
    """沿一边的混合权重：起始 rise 像素上升、末尾 fall 像素下降、中间 1。"""
    weights = torch.ones(length, dtype=torch.float32)
    rise = max(0, min(int(rise), length))
    fall = max(0, min(int(fall), length))
    if rise:
        weights[:rise] = torch.arange(1, rise + 1, dtype=torch.float32) / (rise + 1)
    if fall:
        weights[length - fall:] *= torch.arange(fall, 0, -1, dtype=torch.float32) / (fall + 1)
    return weights


# ---- tile 边缘修复与 tile 间色调拉齐（消除"黑色分隔线格子"）----
# 实测 Qwen 重绘 tile 的左边缘（tile 内 x≈3-4px）自带黑边；窄带独占混合下该边
# 由后写 tile 显示，权重归一化后黑边全强度呈现 -> 竖缝右侧 3-4px 处出现贯穿全图的
# 黑线（over256 x=932 亮度 0.1、over512 x=803-804）。同时 Qwen 各 tile 独立重绘
# 导致 tile 间亮度/色调不齐，均匀背景上拼出"格子"感。两者都在拼接端修复。
_GEM_TILE_EDGE_FIX = 8         # 边缘黑边修复宽度（px）
_GEM_TILE_EDGE_DARK = 0.098    # 边缘比内侧暗超过该值（0..1 灰度域，≈25/255）视为黑边
_GEM_TONE_GAIN_MIN, _GEM_TONE_GAIN_MAX = 0.7, 1.3
_GEM_TONE_BIAS_MAX = 0.18      # 0..1 灰度域


def _gem_fix_tile_edge_band(tile, band=_GEM_TILE_EDGE_FIX, dark_gap=_GEM_TILE_EDGE_DARK):
    """逐边检测 tile 黑边：边缘 band 内**最暗列/行**均值比内侧 band 均值低超过 dark_gap 时，
    用内侧内容复制填充该边，消除 Qwen 重绘 tile 的边缘暗边伪影。

    注意：黑边实测是 1~2px 宽的整列暗带（如 over256 版 x=932 整列亮度 0.3/255），
    用"边缘 band 整体均值"检测会被稀释（8px 带含 1px 黑只低 ~0.07），永不触发；
    必须用"最暗列/行均值"才能抓到窄黑边。"""
    if band <= 0:
        return tile
    b = int(band)
    out = tile.clone()
    gray = tile.mean(dim=3, keepdim=True)
    specs = {
        "left":   ((slice(None), slice(None), slice(0, b), slice(None)),
                   (slice(None), slice(None), slice(b, 2 * b), slice(None)),
                   2),  # 沿宽轴（列）取最暗
        "right":  ((slice(None), slice(None), slice(-b, None), slice(None)),
                   (slice(None), slice(None), slice(-2 * b, -b), slice(None)),
                   2),
        "top":    ((slice(None), slice(0, b), slice(None), slice(None)),
                   (slice(None), slice(b, 2 * b), slice(None), slice(None)),
                   1),  # 沿高轴（行）取最暗
        "bottom": ((slice(None), slice(-b, None), slice(None), slice(None)),
                   (slice(None), slice(-2 * b, -b), slice(None), slice(None)),
                   1),
    }
    for side, (esl, isl, axis) in specs.items():
        i = gray[isl].mean()
        # 边缘带沿列（left/right）或行（top/bottom）取均值，再取最暗
        if axis == 2:
            e = gray[esl].mean(dim=(0, 1, 3)).min()
        else:
            e = gray[esl].mean(dim=(0, 2, 3)).min()
        if i - e > dark_gap:
            out[esl] = tile[isl]
    return out


def _gem_fit_gain_bias(a, b):
    """逐通道 y = gain*x + bias 最小二乘拟合，gain/bias 均在安全范围内 clamp。"""
    a = a.reshape(-1, 3).float()
    b = b.reshape(-1, 3).float()
    mean_a = a.mean(dim=0)
    mean_b = b.mean(dim=0)
    cov = ((a - mean_a) * (b - mean_b)).mean(dim=0)
    var = ((a - mean_a) ** 2).mean(dim=0) + 1e-6
    gain = (cov / var).clamp(_GEM_TONE_GAIN_MIN, _GEM_TONE_GAIN_MAX)
    bias = (mean_b - gain * mean_a).clamp(-_GEM_TONE_BIAS_MAX, _GEM_TONE_BIAS_MAX)
    return gain, bias


def _gem_tone_match(tile, placed, left, top, lefts, tops, band):
    """把当前 tile 的亮度/色调对齐到已拼入的邻接内容（左/上共享区分别做
    逐通道 gain+bias 拟合，按共享区像素数加权平均），消除 Qwen 各 tile
    独立重绘导致的块间亮度/色调不一致（格子感）。

    校正只在接缝附近生效，向 tile 内部平滑衰减（空间衰减场）：共享区往往只占
    tile 一小部分且内容（如暗背景）与 tile 主体（如亮白毛衣）差异很大，若把
    单一 gain/bias 硬套整个 tile，会把不相关的主体错误拉偏（实测行2 tile 用顶部
    暗区拟合出 gain<1，把下部亮毛衣压暗，差异与源亮度成正比、越往下越暗）。
    衰减场在接缝处=1（完全对齐、消除格子感），tile 内部=0（保持重绘原样）。"""
    th, tw = tile.shape[1], tile.shape[2]
    gains, biases, counts = [], [], []
    li = lefts.index(left)
    has_left = li > 0
    if has_left:
        share_x = tw - (left - lefts[li - 1])
        if share_x > 8:
            g, bs = _gem_fit_gain_bias(tile[:, :, :share_x, :],
                                       placed[:, top:top + th, left:left + share_x, :])
            gains.append(g)
            biases.append(bs)
            counts.append(share_x * th)
    ti = tops.index(top)
    has_up = ti > 0
    if has_up:
        share_y = th - (top - tops[ti - 1])
        if share_y > 8:
            g, bs = _gem_fit_gain_bias(tile[:, :share_y, :, :],
                                       placed[:, top:top + share_y, left:left + tw, :])
            gains.append(g)
            biases.append(bs)
            counts.append(share_y * tw)
    if not gains:
        return tile
    w = torch.tensor(counts, dtype=torch.float32, device=tile.device)
    w = (w / w.sum()).view(-1, 1)
    gain = sum(g * w[i] for i, g in enumerate(gains))
    bias = sum(bs * w[i] for i, bs in enumerate(biases))
    corrected = (tile * gain.view(1, 1, 1, 3) + bias.view(1, 1, 1, 3)).clamp(0.0, 1.0)

    # 空间衰减场：接缝边缘 1 → tile 内部 0。reach 取 band 的 2 倍且不少于 96px，
    # 保证接缝对齐平滑，又不波及 tile 内部主体。
    reach = max(int(band) * 2, 96)
    field = torch.zeros((th, tw), dtype=torch.float32, device=tile.device)
    if has_left:
        r = min(reach, tw)
        ramp = torch.linspace(1.0, 0.0, r, dtype=torch.float32, device=tile.device)
        field[:, :r] = torch.maximum(field[:, :r], ramp[None, :].expand(th, -1))
    if has_up:
        r = min(reach, th)
        ramp = torch.linspace(1.0, 0.0, r, dtype=torch.float32, device=tile.device)
        field[:r, :] = torch.maximum(field[:r, :], ramp[:, None].expand(-1, tw))
    field = field[None, :, :, None]
    return tile * (1.0 - field) + corrected * field


def _gem_ramp_edge(length, rise, fall, band):
    """窄带混合权重（消除宽重影带，配合 tile-to-tile 配准使用）。

    语义按行优先处理顺序定义：
    - rise 区（与"先写"的上/左邻居共享）：当前 tile 后写，独占主体——
      紧贴当前 tile 边界的 band 像素内从 0 渐入到 1，其余保持 1。
    - fall 区（与"后写"的下/右邻居共享）：当前 tile 先写，让出主体——
      共享区其余部分为 0，只在紧贴当前 tile 边界的 band 像素内从 1 渐出到 0。
    结果：overlap 区主体由后写的 tile 独占（单侧内容，无双影），两条 band 渐变带
    负责衔接；重影带宽度从 overlap 宽缩到 2×band。配准先把平移归位，剩余内容级
    差异落在 band 渐变带内，肉眼不可见。
    """
    weights = torch.ones(length, dtype=torch.float32)
    rise = max(0, min(int(rise), length))
    fall = max(0, min(int(fall), length))
    band = max(1, int(band))
    if rise:
        g = min(band, rise)
        weights[:g] = torch.linspace(0.0, 1.0, g, dtype=torch.float32)
    if fall:
        g = min(band, fall)
        # 渐变带紧贴 fall 区起点（共享边界），与邻居 rise 渐变对接：
        # 边界处先写 tile 权重=1、后写 tile=0，band 内两者之和恒=1，无 weight=0 黑缝。
        # body 0 区在渐变带之后（更靠近 tile 内侧），不再紧贴边界。
        weights[length - fall:length - fall + g] = torch.linspace(
            1.0, 0.0, g, dtype=torch.float32
        )
        if fall - g > 0:
            weights[length - fall + g:length] = 0.0
    return weights


def _gem_align_vs_placed(tile, placed, left, top, lefts, tops, max_shift):
    """tile-to-tile 配准：把当前重绘 tile 与"已拼入的邻接卡通输出"对齐。

    之前配准拿源照片当参考，Qwen 卡通重绘与照片特征域差异太大（实测 peak 只有
    0.02~0.03），全部 skipped、接缝零修正。这里改为卡通域内对齐：已拼入的
    左/上邻居本就是 Qwen 输出，相位相关峰显著更高，能真正测出平移分量。
    返回 (shift, peak) 或 None；左/上邻居各测一次，取峰更高者。
    """
    tile_h, tile_w = tile.shape[1], tile.shape[2]
    best = None
    # 左邻居（同行前一列）：物理共享区 = 当前 tile 左缘起 share_x 宽，垂直整段
    li = lefts.index(left)
    if li > 0:
        prev_left = lefts[li - 1]
        share_x = tile_w - (left - prev_left)
        if share_x > 0:
            ref = placed[:, top:top + tile_h, left:left + share_x, :]
            tgt = tile[:, :, :share_x, :]
            out = _gem_estimate_shift_with_meta(ref, tgt, max_shift)
            if out is not None and out[0] is not None:
                score = out[1].get("peak", 0.0)
                if best is None or score > best[1]:
                    best = (out[0], score, "left")
    # 上邻居（同列上一行）：物理共享区 = 当前 tile 顶部起 share_y 高，水平整段
    ti = tops.index(top)
    if ti > 0:
        prev_top = tops[ti - 1]
        share_y = tile_h - (top - prev_top)
        if share_y > 0:
            ref = placed[:, top:top + share_y, left:left + tile_w, :]
            tgt = tile[:, :share_y, :, :]
            out = _gem_estimate_shift_with_meta(ref, tgt, max_shift)
            if out is not None and out[0] is not None:
                score = out[1].get("peak", 0.0)
                if best is None or score > best[1]:
                    best = (out[0], score, "up")
    return best


def _gem_shared(starts, size, start):
    """该 tile 与前后邻居共享的像素数。"""
    index = starts.index(start)
    before = starts[index - 1] + size - start if index > 0 else 0
    after = start + size - starts[index + 1] if index + 1 < len(starts) else 0
    return max(0, before), max(0, after)


# ---- 几何配准（新增核心：FFT 相位相关亚像素平移）----
# QwenImage 2.1 编辑模型 + LoRA 重绘 tile 时内容可能相对源 tile 漂移数像素。
# 相位相关在频域估计平移，纯 torch 实现（无 cv2）；低纹理 / 位移超限时判为
# 不可靠返回 None，Stitch 退化为原版行为，不会错误配准。

def _gem_to_gray(tile):
    return tile[..., 0] * 0.299 + tile[..., 1] * 0.587 + tile[..., 2] * 0.114


def _gem_hann2d(height, width, device, dtype):
    """二维汉宁窗：压边缘、抑制 tile 边界截断导致的相位泄漏。"""
    hh = torch.hann_window(height, periodic=False, device=device, dtype=dtype)
    ww = torch.hann_window(width, periodic=False, device=device, dtype=dtype)
    return hh[:, None] * ww[None, :]


def _gem_subpixel_peak(axis, index):
    """沿一维抛物线亚像素：返回 [-0.5, 0.5] 的修正量。

    相位相关是循环的，所以峰落在索引 0 / 末尾时取循环邻居，三点才对称。
    """
    n = len(axis)
    left = axis[index - 1]            # Python 负索引自动取循环前邻
    right = axis[(index + 1) % n]
    denom = left - 2.0 * axis[index] + right
    if abs(float(denom)) < 1e-12:
        return 0.0
    delta = 0.5 * (left - right) / denom
    return max(-0.5, min(0.5, float(delta)))


_GEM_ALIGN_PEAK_RATIO = 2.5   # 峰值/RMS 低于此值 = 低纹理/重绘差异过大，不配准（峰高阈值 0.15 已把关噪声，峰比可放宽）
# 归一化峰高下限。实测四档：不相关噪声伪峰 ≈ 0.02；真实重绘 tile（Qwen 卡通化，
# 2144x1952）峰 ≈ 0.12~0.13 且 ratio 高达 234~258（信号极强，峰高只是被内容一致区摊低）；
# 真实大图（2144x3776 全图）微位移峰 ≈ 0.27。0.15 曾把真实重绘 tile 误杀，取 0.10 在
# 噪声与真实信号之间留足裕度；峰高不过线的 tile 说明重绘差异大到平移模型不适用，宁可不配。
_GEM_ALIGN_MIN_PEAK = 0.10
_GEM_ALIGN_MAX_EDGE = 2048    # 超过此长边才降采样；以内全分辨率估计（精度最高）


def _gem_estimate_shift(reference, target, max_shift):
    """估计 target 相对 reference 的内容位移 (dx, dy)（像素）；不可靠返回 None。"""
    out = _gem_estimate_shift_with_meta(reference, target, max_shift)
    return None if out is None else out[0]


def _gem_estimate_shift_with_meta(reference, target, max_shift):
    """同 _gem_estimate_shift，但返回 (shift, {peak, ratio})；不可靠时返回 None。

    diagnostics 需要知道"为什么 skipped"：真实重绘 tile 的相关峰可能明显低于
    合成测试（卡通化差异大），把实测 peak/ratio 带回诊断，才能精准定阈值而不用盲调。
    """
    h, w = int(reference.shape[1]), int(reference.shape[2])
    ref_gray = _gem_to_gray(reference[0:1]).mean(dim=0)   # (H, W)
    tgt_gray = _gem_to_gray(target[0:1]).mean(dim=0)
    scale = min(1.0, float(_GEM_ALIGN_MAX_EDGE) / max(h, w))
    est_h, est_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    if (est_h, est_w) != (h, w):
        # area 抗锯齿降采样，保留更多高频信息给相关
        ref_gray = torch.nn.functional.interpolate(
            ref_gray[None, None], size=(est_h, est_w), mode="area"
        )[0, 0]
        tgt_gray = torch.nn.functional.interpolate(
            tgt_gray[None, None], size=(est_h, est_w), mode="area"
        )[0, 0]
    window = _gem_hann2d(est_h, est_w, ref_gray.device, ref_gray.dtype)
    a = (ref_gray - ref_gray.mean()) * window
    b = (tgt_gray - tgt_gray.mean()) * window
    cross = torch.fft.rfft2(a) * torch.conj(torch.fft.rfft2(b))
    corr = torch.fft.irfft2(cross / (cross.abs() + 1e-8), s=(est_h, est_w))
    peak_val, peak_idx = corr.reshape(-1).max(0)
    py, px = divmod(int(peak_idx), est_w)
    dx = px + _gem_subpixel_peak(corr[py, :], px)
    dy = py + _gem_subpixel_peak(corr[:, px], py)
    if dx > est_w / 2.0:
        dx -= est_w
    if dy > est_h / 2.0:
        dy -= est_h
    meta = {"peak": float(peak_val), "ratio": float(peak_val) / (corr.std() + 1e-8)}
    # 可靠度：①归一化峰高下限（噪声伪峰仅 ~0.02，真实大图微位移 ~0.27，取 0.15 在两者之间）；
    # ②峰值相对相关面 RMS 的对比度。
    if float(peak_val) < _GEM_ALIGN_MIN_PEAK:
        return (None, meta)
    if meta["ratio"] < _GEM_ALIGN_PEAK_RATIO:
        return (None, meta)
    dx_full, dy_full = dx / scale, dy / scale
    if abs(dx_full) > max_shift or abs(dy_full) > max_shift:
        return (None, meta)
    return (dx_full, dy_full), meta


def _gem_apply_shift(img, dx, dy):
    """grid_sample 平移整张 BHWC tile；边界 border 复制填充。"""
    b, h, w, c = img.shape
    theta = torch.zeros((b, 2, 3), dtype=torch.float32, device=img.device)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = 2.0 * float(dx) / w
    theta[:, 1, 2] = 2.0 * float(dy) / h
    grid = torch.nn.functional.affine_grid(theta, (b, c, h, w), align_corners=False)
    moved = torch.nn.functional.grid_sample(
        img.permute(0, 3, 1, 2), grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    return moved.permute(0, 2, 3, 1)


def _gem_blend_shifted(tile, dx, dy, edge):
    """平移后的 tile 与未平移版在边缘 edge 像素内平滑过渡。

    内部用配准结果（内容归位）；最外圈保持原 tile，避免图像最外缘（无邻居
    覆盖的边）因平移露出拉伸伪影而撕裂。overlap 混合区的权重本身在边界趋 0，
    与这里的过渡叠加后自然无痕。
    """
    moved = _gem_apply_shift(tile, dx, dy)
    b, h, w, c = tile.shape
    edge = max(1, int(edge))
    if 2 * edge < w:
        xw = torch.ones(w, dtype=tile.dtype, device=tile.device)
        xw[:edge] = torch.linspace(0.0, 1.0, edge, dtype=tile.dtype, device=tile.device)
        xw[-edge:] = torch.linspace(1.0, 0.0, edge, dtype=tile.dtype, device=tile.device)
    else:
        xw = torch.linspace(0.0, 1.0, w, dtype=tile.dtype, device=tile.device)
    if 2 * edge < h:
        yw = torch.ones(h, dtype=tile.dtype, device=tile.device)
        yw[:edge] = torch.linspace(0.0, 1.0, edge, dtype=tile.dtype, device=tile.device)
        yw[-edge:] = torch.linspace(1.0, 0.0, edge, dtype=tile.dtype, device=tile.device)
    else:
        yw = torch.linspace(0.0, 1.0, h, dtype=tile.dtype, device=tile.device)
    wmap = (yw[:, None] * xw[None, :]).clamp(0.0, 1.0)   # 内部 1、边缘 0
    return moved * wmap[None, :, :, None] + tile * (1.0 - wmap[None, :, :, None])


class GemTiledUpscale:
    """Tiled Upscale（ItsGemTools 复刻）：按 megapixels 设定成图尺寸并切成 tile。

    与 GemTiledUpscaleStitch 配对使用；Stitch 端自带亚像素几何配准，适配
    QwenImage 2.1 + 自训 LoRA 的重绘漂移。
    """

    CATEGORY = "ItsGemTools/image"
    DESCRIPTION = (
        "按 megapixels 设定成图尺寸，把图切成模型能一次重绘的 tile（32 对齐）。"
        "把 tiles 送进采样器重绘，再接 GemTiledUpscaleStitch 拼回。"
        "Stitch 端自带亚像素几何配准，适配 QwenImage 2.1 + 自训 LoRA。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "要放大并切成 tile 的图。"}),
                "megapixels": ("FLOAT", {
                    "default": 4.0, "min": 0.0, "max": 64.0, "step": 0.05,
                    "tooltip": "成图尺寸（百万像素）。0 = 保持原尺寸。",
                }),
            },
            "optional": {
                "upscale_model": ("UPSCALE_MODEL", {
                    "tooltip": "可选：放大模型，先放大再切 tile；不接则普通 lanczos 放大。",
                }),
                "tile_megapixels": ("FLOAT", {
                    "default": 2.0, "min": 0.25, "max": 16.0, "step": 0.05,
                    "tooltip": "单 tile 最大重绘尺寸。Qwen Image 2.1 / Krea 2 用 2，SDXL 用 1。超过 2048x2048 上限时会被 enforce_qwen_tile_limit 自动调低。",
                }),
                "overlap": ("INT", {
                    "default": 128, "min": 0, "max": 1024, "step": 8,
                    "tooltip": "相邻 tile 共享的像素宽；拼缝在这条带上混合。",
                }),
                "multiple": ("INT", {
                    "default": 32, "min": 1, "max": 256, "step": 1,
                    "tooltip": "每个 tile 的宽高都是它的倍数。32 适配 Qwen Image 2.1。",
                }),
                "max_growth": ("FLOAT", {
                    "default": 8.0, "min": 1.0, "max": 64.0, "step": 0.5,
                    "tooltip": "小图重绘不超过自身 megapixels 的多少倍；超出部分普通放大。",
                }),
                "enforce_qwen_tile_limit": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "防呆：单 tile 超过安全工作点（4.6MP，对齐 AusBoss 口径，官方硬上限 4.19MP）时，自动调低 tile_megapixels 并写入 report 提示；关闭则完全按填的参数切。",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "ITSGEM_TILE_STITCHER", "IMAGE", "INT", "INT", "STRING")
    RETURN_NAMES = ("tiles", "stitcher", "before", "width", "height", "report")
    OUTPUT_IS_LIST = (True, False, False, False, False, False)
    OUTPUT_TOOLTIPS = (
        "The tiles, one after another. Nodes after this run once per tile.",
        "GemTiledUpscaleStitch 拼回所需的 stitcher。",
        "普通放大到成图尺寸的原图：重绘前的对照图。",
        "成图宽（像素）。",
        "成图高（像素）。",
        "这次放大做了什么，一两句话。",
    )
    FUNCTION = "split"

    def split(
        self,
        image,
        megapixels,
        upscale_model=None,
        tile_megapixels=2.0,
        overlap=128,
        multiple=32,
        max_growth=8.0,
        enforce_qwen_tile_limit=True,
    ):
        source = _gem_rgb(image, "Tiled Upscale (ItsGemTools)")
        height, width = int(source.shape[1]), int(source.shape[2])
        if enforce_qwen_tile_limit:
            plan, eff_tile_mp, clamped, orig_px, new_px = _gem_plan_tiles_qwen_clamped(
                width, height, megapixels, tile_megapixels, overlap, multiple, max_growth
            )
        else:
            plan = _gem_plan_tiles(
                width, height, megapixels, tile_megapixels, overlap, multiple, max_growth
            )
            eff_tile_mp, clamped, orig_px, new_px = tile_megapixels, False, 0, 0
        redraw_width, redraw_height = plan["redraw"]
        result_width, result_height = plan["result"]

        enlarged = source
        # 重绘尺寸比原图大 5% 以上才值得跑一次放大模型
        if upscale_model is not None and redraw_width * redraw_height > width * height * 1.05:
            enlarged = _gem_model_enlarge(upscale_model, source, redraw_width, redraw_height)
        base = _gem_resample_batch(enlarged, redraw_width, redraw_height, "lanczos")
        before = _gem_resample_batch(source, result_width, result_height, "lanczos")
        tiles = [
            base[:, top:bottom, left:right, :].contiguous()
            for left, top, right, bottom in plan["boxes"]
        ]
        stitcher = {"kind": _GEM_STITCHER_KIND, "version": 2, "plan": plan, "tiles": tiles}
        report = _gem_describe_plan(plan)
        if clamped:
            report += (
                f" | Qwen 上限防呆: tile_megapixels={tile_megapixels:g} 单块"
                f" {orig_px / 1e6:.3f}MP 超安全工作点 4.6MP（官方硬上限 4.19MP），已自动降为"
                f" {eff_tile_mp:g}（单块 {new_px / 1e6:.3f}MP）"
            )
        return (tiles, stitcher, before, result_width, result_height, report)


class GemTiledUpscaleStitch:
    """Tiled Upscale Stitch（ItsGemTools 复刻）：重绘 tile 拼回 + 几何配准。

    每个重绘 tile 先与源 tile 做 FFT 相位相关亚像素平移估计，归位后再混合，
    消除 QwenImage 2.1 + 自训 LoRA 重绘导致的接缝偏移 / 重影；低纹理或位移
    超限时自动跳过配准，行为与原版一致。
    """

    CATEGORY = "ItsGemTools/image"
    DESCRIPTION = (
        "把 GemTiledUpscale 的 tiles 重绘结果拼回成图。相比原版新增亚像素几何配准"
        "（align_mode=translation）：每个重绘 tile 先与源 tile 配准归位再混合，"
        "根治接缝偏移 / 重影，适配 QwenImage 2.1 + 自训 LoRA。"
    )
    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "tiles": ("IMAGE", {"tooltip": "重绘后的 tiles，按 GemTiledUpscale 给出的顺序。"}),
                "stitcher": ("ITSGEM_TILE_STITCHER", {"tooltip": "GemTiledUpscale 输出的 stitcher。"}),
            },
            "optional": {
                "keep_colors": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "1 保持原图颜色（每 tile 匹配源 tile 颜色）；0 关。",
                }),
                "align_mode": (["translation", "off"], {
                    "default": "translation",
                    "tooltip": "translation：重绘 tile 与源 tile 亚像素平移配准后再混合（默认，适配自训 LoRA）；off：原版行为。",
                }),
                "max_align_shift": ("INT", {
                    "default": 64, "min": 1, "max": 256, "step": 1,
                    "tooltip": "配准位移超过该像素数判为不可靠并跳过，防止错误配准。zoom/重构图漂移大的工作流可调大。",
                }),
                "blend_band": ("INT", {
                    "default": 0, "min": 0, "max": 256, "step": 8,
                    "tooltip": "接缝混合模式。0 = 全带对称渐变（默认、推荐）：共享区两 tile 权重 0↔1 横跨整个 overlap、权重和恒=1，用相邻 tile 平均天然稀释单 tile 随机幻觉（幽灵下巴），配准先对齐几何故无重影，与 AusBoss 一致。>0 = 窄带独占（可选）：后写 tile 独占 overlap 主体、仅边界 band 内衔接，仅在全带确实出现重影且无幻觉时使用，值为渐变带宽。",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "diagnostics")
    OUTPUT_IS_LIST = (True, False)
    OUTPUT_TOOLTIPS = (
        "拼回并调整到目标尺寸的成图。输入多张图时输出列表，各一张成图。",
        "逐 tile 配准诊断：每个 tile 的估计位移 / 跳过原因，排查偏移用。",
    )
    FUNCTION = "stitch"

    def stitch(self, tiles, stitcher, keep_colors=None, align_mode="translation", max_align_shift=64, blend_band=0):
        # INPUT_IS_LIST=True：ComfyUI 会把所有输入（含 widget 标量）包成 list，
        # 统一解包，避免 int(list) 报错、str(list)=="translation" 永远为 False 导致配准静默失效
        if isinstance(keep_colors, (list, tuple)):
            keep_colors = keep_colors[0] if keep_colors else None
        if isinstance(align_mode, (list, tuple)):
            align_mode = align_mode[0] if align_mode else "translation"
        if isinstance(max_align_shift, (list, tuple)):
            max_align_shift = max_align_shift[0] if max_align_shift else 24
        if isinstance(blend_band, (list, tuple)):
            blend_band = blend_band[0] if blend_band else 0
        # 多张图时 Tiled Upscale 每张跑一次：tiles 按图逐段到达，每个 stitcher 对应一段
        stitchers = list(stitcher) if isinstance(stitcher, (list, tuple)) else [stitcher]
        if not stitchers or any(
            not isinstance(item, dict) or item.get("kind") != _GEM_STITCHER_KIND for item in stitchers
        ):
            raise ValueError(
                "Tiled Upscale Stitch (ItsGemTools) needs the stitcher from Tiled Upscale (ItsGemTools). "
                "AusBoss 的 stitcher 不兼容：请把切块与拼回两个节点成对替换。"
            )
        strength = 1.0 if keep_colors is None else max(0.0, min(1.0, float(keep_colors)))
        do_align = align_mode == "translation"
        max_shift = max(1, int(max_align_shift))
        counts = [len(item["plan"]["boxes"]) for item in stitchers]
        expected = sum(counts)

        redrawn = [
            _gem_rgb(tile, "Tiled Upscale Stitch (ItsGemTools)")
            for tile in (tiles if isinstance(tiles, (list, tuple)) else [tiles])
        ]
        if len(redrawn) == 1 and expected > 1 and redrawn[0].shape[0] % expected == 0:
            # tiles 以单个 batch 到达：按切块时的顺序拆回
            per_tile = redrawn[0].shape[0] // expected
            redrawn = list(redrawn[0].split(per_tile, dim=0))
        if len(redrawn) != expected:
            has = f"{len(stitchers)} stitchers have" if len(stitchers) > 1 else "the stitcher has"
            raise ValueError(
                f"Tiled Upscale Stitch (ItsGemTools) got {len(redrawn)} tiles and {has} {expected}. "
                "Send every tile from Tiled Upscale (ItsGemTools) through the same nodes, in order."
            )

        pictures = []
        diagnostics = []
        start = 0
        for item, count in zip(stitchers, counts):
            picture, notes = _gem_join(
                redrawn[start:start + count], item, strength, do_align, max_shift, blend_band
            )
            pictures.append(picture)
            if notes:
                diagnostics.append(f"--- 图 {len(pictures)} ---")
                diagnostics.extend(notes)
            start += count
        return (pictures, "\n".join(diagnostics))


def _gem_join(redrawn, stitcher, strength, do_align, max_shift, blend_band=0):
    """一张图由重绘 tiles 拼回：颜色匹配 +（可选）几何配准 + 接缝混合。

    默认 blend_band=0 用全带对称渐变（_gem_ramp，与 AusBoss _ramp 一致）：共享区两
    tile 权重 0↔1 横跨整个 overlap、权重和恒=1，相邻 tile 平均天然稀释单 tile 随机
    幻觉（幽灵下巴）；配准先对齐几何，避免全带平均错位内容产生重影。
    blend_band>0 时改用窄带独占混合（_gem_ramp_edge）：overlap 主体由后写 tile 独占，
    仅在全带确实出现重影且无幻觉时作为可选。
    配准参考改为已拼入的邻接 tile 输出（卡通域内对齐），修复"照片 vs 卡通"域不匹配
    导致全部 skipped 的问题。
    """
    plan = stitcher["plan"]
    boxes = plan["boxes"]
    sources = stitcher["tiles"]
    redraw_width, redraw_height = plan["redraw"]
    result_width, result_height = plan["result"]
    tile_width, tile_height = plan["tile"]
    lefts = sorted({box[0] for box in boxes})
    tops = sorted({box[1] for box in boxes})
    batch = max(tile.shape[0] for tile in redrawn)
    total = torch.zeros((batch, redraw_height, redraw_width, 3), dtype=torch.float32)
    weight = torch.zeros((redraw_height, redraw_width), dtype=torch.float32)
    # 配准参考：未乘 mask 的原始重绘内容累加 + 覆盖计数。
    # 不能直接拿 total/weight 当参考——窄带混合里先写的邻居在共享区 mask 让出（权重=0），
    # 快照的共享区内容≈0，相位相关测不出位移（实测 peak 只有 0.01~0.02）。
    # 原始累加保证共享区保留邻居的完整内容，卡通域内才能对齐。
    raw_total = torch.zeros_like(total)
    coverage = torch.zeros((redraw_height, redraw_width), dtype=torch.float32)
    diagnostics = []
    band = max(0, int(blend_band))

    # 行优先处理：保证配准参考（已拼入的左/上邻居）与窄带独占方向一致
    order = sorted(range(len(boxes)), key=lambda i: (boxes[i][1], boxes[i][0]))
    for idx in order:
        left, top, right, bottom = boxes[idx]
        tile = _gem_resample_batch(redrawn[idx].cpu(), tile_width, tile_height, "lanczos")
        reference = sources[idx].cpu()
        if reference.shape[0] not in (1, tile.shape[0]):
            reference = reference[:1]
        if strength > 0.0:
            tile = _gem_keep_colors(tile, reference, strength)
        # Qwen 重绘 tile 边缘黑边修复（实测左缘 3-4px 黑边，拼接后成竖缝黑线）
        tile = _gem_fix_tile_edge_band(tile)
        note = None
        placed = raw_total / coverage.clamp_min(1e-6)[None, :, :, None]
        if do_align:
            # 已拼入的邻接卡通输出做参考（原始内容，非 mask 快照；首块无邻居，无配准）
            align_out = _gem_align_vs_placed(tile, placed, left, top, lefts, tops, max_shift)
            if align_out is not None:
                (dx, dy), _, via = align_out
                # 方向语义与旧版一致：估计的是"内容相对参考的位移"，归位取反
                tile = _gem_apply_shift(tile, -dx, -dy)
                note = f"shift=({dx:+.1f},{dy:+.1f}) via {via}"
            else:
                meta = None
                # 首块无邻居时不配准也不判 skipped，单独标注
                if idx == order[0]:
                    note = "n/a(无邻接，起点)"
                else:
                    lv = _gem_estimate_shift_with_meta(
                        placed[:, top:top + tile_height, left:left + tile_width, :], tile, max_shift
                    )
                    meta = lv[1] if lv is not None else None
                    note = "skipped(估计不可靠)"
                    if meta:
                        note = "skipped(peak={:.2f},ratio={:.0f})".format(
                            meta.get("peak", 0.0), meta.get("ratio", 0.0)
                        )
        # 配准归位后，窄带混合下用共享区统计做逐通道 gain+bias 拉齐（tone match），
        # 消除 Qwen 各 tile 独立重绘造成的块间亮度/色调不一致（"格子"感）。
        # band=0（旧全带渐变兼容路径）不做 tone match，保持旧行为。
        if band > 0:
            tile = _gem_tone_match(tile, placed, left, top, lefts, tops, band)
        share_left, share_right = _gem_shared(lefts, tile_width, left)
        share_top, share_bottom = _gem_shared(tops, tile_height, top)
        if band > 0:
            mask = (
                _gem_ramp_edge(tile_height, share_top, share_bottom, band)[:, None]
                * _gem_ramp_edge(tile_width, share_left, share_right, band)[None, :]
            )
        else:
            mask = (
                _gem_ramp(tile_height, share_top, share_bottom)[:, None]
                * _gem_ramp(tile_width, share_left, share_right)[None, :]
            )
        total[:, top:bottom, left:right, :] += tile * mask[None, :, :, None]
        weight[top:bottom, left:right] += mask
        raw_total[:, top:bottom, left:right, :] += tile
        coverage[top:bottom, left:right] += 1.0
        if note:
            diagnostics.append(
                f"tile@({left},{top}) {tile_width}x{tile_height}: {note}"
            )

    merged = total / weight.clamp_min(1e-6)[None, :, :, None]
    return (
        _gem_resample_batch(merged.clamp_(0.0, 1.0), result_width, result_height, "lanczos"),
        diagnostics,
    )


# ============================================================================
# —— Tiled Square Upscale（固定边长正方形切块，QwenImage 2.1 + 自训 LoRA 专用）——
# 为什么另起一个节点：现有 GemTiledUpscale 的网格是"最少 tile 数 + 尽量接近方形"
# 的解，tile 宽高各自独立取整（实测 16MP 目标 + tile_megapixels=2 → 8 块
# 1520x1344，宽高比 1.13），并不是正方形。LoRA 训练切片是 2048x2048，推理时喂
# 非方 tile 属于训练/推理分布不一致，重绘稳定性自然差一截。
# 本节点把 tile 边长钉成一个值 S（默认 2048，与训练切片一致），所有 tile 一律
# S x S，宽高比恒为 1.0。
#
# 切法参考 ComfyUI-SeedVR2 的 tiled_encode / tiled_decode
# （src/models/video_vae_v3/modules/attn_video_vae.py）：
#   · 固定 tile 尺寸 + stride(=tile-overlap) 推进，不为凑整把 tile 改形状；
#   · 只有落在图外的部分才截断（min 到边界），主体永远保持 S；
#   · 合并用"逐 tile 累加 + 计数/权重归一化"。
# 与 SeedVR 的差异（也是必须改的地方）：SeedVR 是纯卷积 VAE，边缘 tile 只剩几十
# 像素也照样能算；Qwen 是扩散模型，tile 尺寸必须恒定，否则又回到分布不一致。
# 所以这里把起点在 [0, L-S] 内均分：每个 tile 都是完整 S x S、全部落在图内、首尾
# 贴边，且每轴相邻重叠量处处相等。
# 合并仍复用现有 Tiled Upscale Stitch（同 kind 的 stitcher 直接连过去即可）：它的
# "加权累加 + 权重归一化"与 SeedVR 的 accumulate/count 归一化等价，而 SeedVR 没有
# 的 tile 级 FFT 配准、块间色调拉齐、边缘黑边修复这边都有，没必要重写一遍。
# ============================================================================
_GEM_SQUARE_QWEN_MAX_SIDE = 2048   # 默认/上限：Qwen-Image 2.1 的 2048 x 2048 硬上限
_GEM_SQUARE_MIN_SIDE = 512         # 下限：再小单块上下文太少，只剩脑补
_GEM_SQUARE_SMALL_SIDE = 1024      # 低于该边长起提示：上下文少、块数多


def _gem_square_axis(length, side, overlap):
    """一轴上 tile 的起点：tile 全长 side、全部落在图内、相邻重叠处处相等。

    与 `_gem_starts` 同源（0 与 length-side 精确贴边、中间等距），先按 stride 求出
    需要的块数再均分：实际重叠 = side - 间距，恒 ≥ 请求的 overlap。
    overlap 最多吃到半个 tile（stride ≥ side/2）：再大只会把块数翻成几百块，
    重叠给到这么多已经没有额外信息量，纯属浪费算力。
    """
    length, side = int(length), int(side)
    if length <= side:
        return [0]
    overlap = max(0, min(int(overlap), side // 2))
    stride = max(1, side - overlap)
    count = 1 + int(math.ceil((length - side) / stride))
    return sorted(set(_gem_starts(length, side, count)))


def _gem_plan_tiles_square(
    source_width, source_height, megapixels, tile_size=2048,
    overlap=128, multiple=32, max_growth=8.0, result_multiple=1,
):
    """规划一次方形切块放大：返回 result / redraw / 正方形 tile 边长 / box 列表。

    与 `_gem_plan_tiles` 的语义对齐：megapixels=0 保持原尺寸；redraw 是内部工作层，
    最终由 Stitch 端重采样到严格等比的 result，所以 redraw 只做 32 对齐。
    tile_size 的上下限由 INPUT_TYPES 约束（512 ~ 2048），这里只做兜底夹取。
    """
    width, height = int(source_width), int(source_height)
    if width <= 0 or height <= 0:
        raise ValueError("Tiled Square Upscale needs a picture larger than 0x0.")
    multiple = max(1, int(multiple))
    result_multiple = max(1, int(result_multiple))
    overlap = max(0, int(overlap))
    growth = max(1.0, float(max_growth))
    asked_side = min(
        _GEM_SQUARE_QWEN_MAX_SIDE,
        max(_GEM_SQUARE_MIN_SIDE, _gem_snap_to_multiple(int(tile_size), multiple)),
    )

    source_mp = width * height / 1e6
    keep_size = float(megapixels) <= 0
    asked_mp = source_mp if keep_size else float(megapixels)

    if keep_size:
        result_width, result_height = width, height
    else:
        result_width, result_height = _gem_megapixel_size(width, height, asked_mp, result_multiple)

    # 工作层至少要装得下一整块方形 tile，否则边长得被迫缩小（会偏离训练尺寸）
    limit_mp = max(asked_side * asked_side / 1e6, growth * source_mp)
    limited = (not keep_size) and limit_mp < asked_mp * _GEM_NEAR_ENOUGH
    if keep_size:
        redraw_width = _gem_snap_to_multiple(width, multiple)
        redraw_height = _gem_snap_to_multiple(height, multiple)
    elif limited:
        redraw_width, redraw_height = _gem_redraw_size(width, height, limit_mp, multiple)
    else:
        redraw_width, redraw_height = _gem_redraw_size(width, height, asked_mp, multiple)

    # 正方形边长：工作层宽高都已是 multiple 的倍数，直接取最小者可天然对齐；
    # 小图（装不下一整块）才会低于 tile_size，这时边长 = 工作层短边
    side = max(1, int(min(asked_side, redraw_width, redraw_height)))

    xs = _gem_square_axis(redraw_width, side, overlap)
    ys = _gem_square_axis(redraw_height, side, overlap)
    boxes = [(x, y, x + side, y + side) for y in ys for x in xs]
    if len(boxes) > _GEM_MAX_TILES:
        raise ValueError(
            f"Tiled Square Upscale would cut this picture into {len(boxes)} square tiles "
            f"({side} x {side} each), above the {_GEM_MAX_TILES} limit. "
            "Ask for a larger tile_size or fewer megapixels."
        )
    overlap_x = side - (xs[1] - xs[0]) if len(xs) > 1 else 0
    overlap_y = side - (ys[1] - ys[0]) if len(ys) > 1 else 0

    # 自检：任何一块不是严格正方形、或超出工作层，都属于规划逻辑被改坏
    for left, top, right, bottom in boxes:
        if right - left != side or bottom - top != side:
            raise RuntimeError("Tiled Square Upscale planned a non-square tile.")
        if right > redraw_width or bottom > redraw_height:
            raise RuntimeError("Tiled Square Upscale planned a tile outside the canvas.")

    result_mp = result_width * result_height / 1e6
    growth_per_side = math.sqrt(result_mp / source_mp)
    shrunk = (not keep_size) and growth_per_side < _GEM_SHRINK_BELOW
    return {
        "source": (width, height),
        "source_megapixels": source_mp,
        "asked_megapixels": asked_mp,
        "keep_size": keep_size,
        "result": (result_width, result_height),
        "redraw": (redraw_width, redraw_height),
        "tile": (side, side),
        "square": True,
        "asked_side": asked_side,
        "columns": len(xs),
        "rows": len(ys),
        "starts_x": xs,
        "starts_y": ys,
        "boxes": boxes,
        "overlap": (max(0, overlap_x), max(0, overlap_y)),
        "enlarged": limited,
        "shrunk": shrunk,
        "too_close": (not keep_size)
        and (not shrunk)
        and source_mp >= 1.0
        and growth_per_side < _GEM_MIN_VISIBLE_GROWTH,
        "suggested_megapixels": math.ceil(source_mp * _GEM_MIN_VISIBLE_GROWTH**2 * 2) / 2,
    }


def _gem_describe_square_plan(plan):
    """报告这次方形切块做了什么，一两句话。"""
    source_width, source_height = plan["source"]
    result_width, result_height = plan["result"]
    redraw_width, redraw_height = plan["redraw"]
    side = plan["tile"][0]
    tiles = len(plan["boxes"])
    overlap_x, overlap_y = plan["overlap"]
    head = f"{source_width} x {source_height} px ({_gem_megapixels_text(plan['source_megapixels'])})"
    if plan["keep_size"]:
        text = f"{head} keeps its size: "
    else:
        text = (
            f"{head} to {result_width} x {result_height} px "
            f"({_gem_megapixels_text(result_width * result_height / 1e6)}): "
        )
    if tiles == 1:
        text += f"redrawn as one square tile of {side} x {side} px."
    else:
        text += (
            f"redrawn at {_gem_megapixels_text(redraw_width * redraw_height / 1e6)} in "
            f"{plan['columns']} x {plan['rows']} = {tiles} square tiles of "
            f"{side} x {side} px (overlap {overlap_x} x {overlap_y} px)."
        )
    if plan["enlarged"]:
        text += " A picture this small has no more detail to redraw from."
    if plan.get("shrunk"):
        text += " The picture is larger than the size asked for, so it is made smaller first."
    if side < _GEM_SQUARE_SMALL_SIDE and tiles > 1:
        # 只做提示、不改参数：边长仍然完全由用户决定，但要把代价说清楚
        text += (
            f" | 提示: 边长 {side} 偏小，{tiles} 块各自缺全局上下文，"
            "人物/结构易脑补变形，单块固定开销也要乘块数"
        )
    if plan["too_close"]:
        text += (
            " That is close to the picture's own size, so expect little change: "
            f"ask for {_gem_megapixels_text(plan['suggested_megapixels'])} or more."
        )
    return text


class GemTiledSquareUpscale:
    """Tiled Square Upscale（ItsGemTools）：所有 tile 都是同一尺寸的正方形。

    与 GemTiledUpscale 的输入输出完全一致（tiles / stitcher / before / width /
    height / report），stitcher 也能直接接现有 GemTiledUpscaleStitch；区别只在
    切块：tile 边长钉死在 tile_size（默认 2048，等于 LoRA 训练切片），不随网格
    缩放成扁矩形，保证 QwenImage 2.1 每块输入都与训练分布一致。
    """

    CATEGORY = "ItsGemTools/image"
    DESCRIPTION = (
        "成图尺寸只由 megapixels 和输入长宽比决定（输出 = 输入 × k，k = √(目标MP ÷ 输入MP)）；"
        "tile_size 只决定「切成几块、每块看多大范围」，不改成图尺寸。"
        "所有 tile 都是同一尺寸的正方形（默认 2048x2048 = 切大、块最少），拼回仍用 GemTiledUpscaleStitch。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "要放大并切成方形 tile 的图。"}),
                "megapixels": ("FLOAT", {
                    "default": 4.0, "min": 0.0, "max": 64.0, "step": 0.05,
                    "tooltip": "成图尺寸（百万像素），0 = 保持原尺寸。"
                               "换算：边倍数 k = √(目标MP ÷ 输入MP)，输出 ≈ 输入宽高 × k。"
                               "例：1088×1920（2.09MP）出 16MP → k=√(16/2.09)=2.77 → 3011×5314。",
                }),
            },
            "optional": {
                "upscale_model": ("UPSCALE_MODEL", {
                    "tooltip": "可选：放大模型，先放大再切 tile；不接则普通 lanczos 放大。",
                }),
                "tile_size": ("INT", {
                    "default": _GEM_SQUARE_QWEN_MAX_SIDE,
                    "min": _GEM_SQUARE_MIN_SIDE, "max": _GEM_SQUARE_QWEN_MAX_SIDE,
                    "step": 32,
                    "tooltip": "切块边长（一定正方形），默认 2048 = 切大、块最少、LoRA 训练切片、Qwen 上限。"
                               "显存吃不下再自己填小：512 ~ 2048。"
                               "它只管「一块看多大范围」：不影响成图尺寸，越小块数越多、接缝越多、单块上下文越少。"
                               "建议逐档降 1536 → 1024 → 768 → 512，别跳档。",
                }),
                "overlap": ("INT", {
                    "default": 128, "min": 0, "max": 1024, "step": 8,
                    "tooltip": "相邻 tile 至少共享的像素；拼缝在这条带上混合。"
                               "为使所有 tile 都是正方形且贴满画面，实际重叠可能更大（见 report）。",
                }),
                "multiple": ("INT", {
                    "default": 32, "min": 1, "max": 256, "step": 1,
                    "tooltip": "成图与工作层尺寸取它的倍数。32 适配 Qwen Image 2.1。",
                }),
                "max_growth": ("FLOAT", {
                    "default": 8.0, "min": 1.0, "max": 64.0, "step": 0.5,
                    "tooltip": "小图重绘不超过自身 megapixels 的多少倍；超出部分普通放大。",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "ITSGEM_TILE_STITCHER", "IMAGE", "INT", "INT", "STRING")
    RETURN_NAMES = ("tiles", "stitcher", "before", "width", "height", "report")
    OUTPUT_IS_LIST = (True, False, False, False, False, False)
    OUTPUT_TOOLTIPS = (
        "方形 tile，一块接一块，尺寸全部相同。后面的节点每块跑一次。",
        "接 GemTiledUpscaleStitch 拼回（与 Tiled Upscale 的 stitcher 同类型）。",
        "普通放大到成图尺寸的原图：重绘前的对照图。",
        "成图宽 = 输入宽 × k，k = √(megapixels ÷ 输入百万像素)，长宽比与输入完全一致。",
        "成图高 = 输入高 × k，k = √(megapixels ÷ 输入百万像素)，长宽比与输入完全一致。",
        "这次切块做了什么，一两句话。",
    )
    FUNCTION = "split"

    def split(
        self,
        image,
        megapixels,
        upscale_model=None,
        tile_size=_GEM_SQUARE_QWEN_MAX_SIDE,
        overlap=128,
        multiple=32,
        max_growth=8.0,
    ):
        source = _gem_rgb(image, "Tiled Square Upscale (ItsGemTools)")
        height, width = int(source.shape[1]), int(source.shape[2])
        plan = _gem_plan_tiles_square(
            width, height, megapixels, tile_size, overlap, multiple, max_growth,
        )
        redraw_width, redraw_height = plan["redraw"]
        result_width, result_height = plan["result"]

        enlarged = source
        if upscale_model is not None and redraw_width * redraw_height > width * height * 1.05:
            enlarged = _gem_model_enlarge(upscale_model, source, redraw_width, redraw_height)
        base = _gem_resample_batch(enlarged, redraw_width, redraw_height, "lanczos")
        before = _gem_resample_batch(source, result_width, result_height, "lanczos")
        tiles = [
            base[:, top:bottom, left:right, :].contiguous()
            for left, top, right, bottom in plan["boxes"]
        ]
        stitcher = {
            "kind": _GEM_STITCHER_KIND,
            "version": 3,
            "square": True,
            "plan": plan,
            "tiles": tiles,
        }
        return (tiles, stitcher, before, result_width, result_height, _gem_describe_square_plan(plan))


# ============================================================
# Color Calibrator (ItsGemTools) —— 复刻自 BlueBox 的 ColorCalibratorBlueBox
# 参考：zhoutingxi/ComfyUI-BlueBox（MIT）nodes/color_calibrator_bluebox.py，
# 仅按算法思路在本包内重写；原版节点保持零改动、互不冲突。
# 算法：自动对比两图检测变化区（阈值 + 开/闭运算 + 膨胀）→ 遮罩外逐通道
#       仿射校色 → 遮罩外锚点测对比度拉伸倍数并围绕编辑图黑场回压全图 →
#       遮罩外低频回贴（高频保留）或原图回贴，输出 image / mask / changed_ratio。
# 依赖：仅 torch / numpy / PIL（ComfyUI 自带）；scipy 缺失时大半径膨胀自动
#       退化为 GPU max_pool（结果一致，仅速度略慢）。
# ============================================================
F = torch.nn.functional

_GEM_CC_MIN_ANCHOR_PCT = 0.02
_GEM_CC_WAVELET_LEVELS = 3
_GEM_CC_WAVELET_SIGMA = 2.0
_GEM_CC_SCALE_CLAMP = (0.5, 2.0)
_GEM_CC_RANGE_CLAMP = (0.3, 3.0)          # 对比度回压倍数 a 的放宽区间
_GEM_CC_RANGE_CLIP_PCT = 0.005            # 测黑/白场的剪切百分比（抗噪）
_GEM_CC_RANGE_DOWNSCALE = 4               # 测范围在 1/4 分辨率上做
_GEM_CC_FEATHER_DOWNSCALE = 4
_GEM_CC_WAVELET_DOWNSCALE = 4             # 低频在 1/4 分辨率上算
_GEM_CC_PREVIEW_MAX_SIDE = 512            # 预览图最大边
_GEM_CC_EDT_MAX_K = 32                    # 超过此半径才考虑半分辨率 EDT


def _gem_cc_to_bhwc(t):
    if t.dim() == 3:
        return t.unsqueeze(0)
    return t


def _gem_cc_split_rgb_alpha(img):
    c = img.shape[-1]
    if c >= 4:
        return img[..., :3], img[..., 3:4]
    if c == 3:
        return img, None
    if c == 1:
        return img.expand(-1, -1, -1, 3), None
    rgb = img[..., :3]
    if rgb.shape[-1] < 3:
        pad = torch.zeros(*rgb.shape[:-1], 3 - rgb.shape[-1],
                          dtype=rgb.dtype, device=rgb.device)
        rgb = torch.cat([rgb, pad], dim=-1)
    return rgb, None


def _gem_cc_merge_rgb_alpha(rgb, alpha):
    if alpha is None:
        return rgb
    return torch.cat([rgb, alpha], dim=-1)


def _gem_cc_mask_to_bhw1(mask, b, h, w):
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    if mask.dim() == 4:
        if mask.shape[-1] == 1:
            m = mask
        elif mask.shape[1] == 1:
            m = mask.permute(0, 2, 3, 1)
        else:
            m = mask[..., :1]
    else:
        m = mask.unsqueeze(-1)
    if m.shape[1] != h or m.shape[2] != w:
        m = F.interpolate(
            m.permute(0, 3, 1, 2), size=(h, w),
            mode="bilinear", align_corners=False,
        ).permute(0, 2, 3, 1)
    if m.shape[0] == 1 and b > 1:
        m = m.expand(b, -1, -1, -1)
    elif m.shape[0] != b:
        m = m[:1].expand(b, -1, -1, -1)
    return m.clamp(0.0, 1.0)


def _gem_cc_gaussian_blur_bhwc(rgb, sigma):
    if sigma <= 0:
        return rgb
    k = int(math.ceil(sigma * 3)) * 2 + 1
    xs = torch.arange(k, dtype=torch.float32, device=rgb.device) - k // 2
    g = torch.exp(-(xs ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    x = rgb.permute(0, 3, 1, 2)
    c = x.shape[1]
    gx = g.view(1, 1, 1, k).repeat(c, 1, 1, 1)
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"), gx, groups=c)
    gy = g.view(1, 1, k, 1).repeat(c, 1, 1, 1)
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), gy, groups=c)
    return x.permute(0, 2, 3, 1)


def _gem_cc_odd(k):
    """强制核大小为奇数，避免 max_pool2d 尺寸漂移。"""
    if k <= 1:
        return k
    return k if (k % 2 == 1) else k + 1


def _gem_cc_morph_open(mask_bhw1, k):
    if k <= 1:
        return mask_bhw1
    k = _gem_cc_odd(k)
    x = mask_bhw1.permute(0, 3, 1, 2)
    x = -F.max_pool2d(-x, kernel_size=k, stride=1, padding=k // 2)
    x = F.max_pool2d(x, kernel_size=k, stride=1, padding=k // 2)
    return x.permute(0, 2, 3, 1)


def _gem_cc_morph_close(mask_bhw1, k):
    if k <= 1:
        return mask_bhw1
    k = _gem_cc_odd(k)
    x = mask_bhw1.permute(0, 3, 1, 2)
    x = F.max_pool2d(x, kernel_size=k, stride=1, padding=k // 2)
    x = -F.max_pool2d(-x, kernel_size=k, stride=1, padding=k // 2)
    return x.permute(0, 2, 3, 1)


def _gem_cc_dilate_pool(mask_bhw1, k):
    """GPU 方形核膨胀，O(HW)，常数极小。k≤32 时与圆核肉眼无差。"""
    if k <= 0:
        return mask_bhw1
    k = _gem_cc_odd(k)
    x = mask_bhw1.permute(0, 3, 1, 2)
    x = F.max_pool2d(x, kernel_size=k, stride=1, padding=k // 2)
    return x.permute(0, 2, 3, 1)


def _gem_cc_dilate_edt_half(mask_bhw1, k, downscale=2):
    """半分辨率 EDT 再上采样，误差 <1px，速度 ×4；scipy 缺失时退化 max_pool。"""
    if k <= 0:
        return mask_bhw1
    B, H, W, _ = mask_bhw1.shape
    sh = max(H // downscale, 1)
    sw = max(W // downscale, 1)
    m = mask_bhw1.permute(0, 3, 1, 2)
    m_small = F.interpolate(m, size=(sh, sw), mode="bilinear", align_corners=False)
    k_small = max(k // downscale, 1)
    device = m_small.device
    outs = []
    for i in range(B):
        arr = m_small[i, 0].detach().cpu().numpy()
        fg = arr > 0.5
        if not fg.any():
            outs.append(torch.zeros_like(m_small[i, 0]))
            continue
        if distance_transform_edt is None:
            return _gem_cc_dilate_pool(mask_bhw1, k)
        dist = distance_transform_edt(~fg)
        outs.append(torch.from_numpy((dist <= k_small).astype(np.float32)))
    out = torch.stack(outs, dim=0).unsqueeze(1).to(device)
    out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
    return out.permute(0, 2, 3, 1).clamp(0, 1)


def _gem_cc_dilate(mask_bhw1, k):
    """统一入口：小半径用 GPU max_pool，大半径用半分辨率 EDT。"""
    if k <= 0:
        return mask_bhw1
    if k <= _GEM_CC_EDT_MAX_K:
        return _gem_cc_dilate_pool(mask_bhw1, k)
    return _gem_cc_dilate_edt_half(mask_bhw1, k, downscale=2)


def _gem_cc_feather_mask_full(mask, radius):
    if radius <= 0:
        return mask
    k = radius * 2 + 1
    sigma = max(radius / 3.0, 0.5)
    xs = torch.arange(k, dtype=torch.float32, device=mask.device) - radius
    g = torch.exp(-(xs ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    x = mask.permute(0, 3, 1, 2)
    gx = g.view(1, 1, 1, k)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), gx)
    gy = g.view(1, 1, k, 1)
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), gy)
    return x.permute(0, 2, 3, 1).clamp(0.0, 1.0)


def _gem_cc_feather_mask_fast(mask_bhw1, radius, downscale=_GEM_CC_FEATHER_DOWNSCALE):
    if radius <= 0:
        return mask_bhw1
    B, H, W, _ = mask_bhw1.shape
    small_h = max(H // downscale, 1)
    small_w = max(W // downscale, 1)
    if small_h < 4 or small_w < 4:
        return _gem_cc_feather_mask_full(mask_bhw1, radius)
    m = mask_bhw1.permute(0, 3, 1, 2)
    m_small = F.interpolate(m, size=(small_h, small_w),
                            mode="bilinear", align_corners=False)
    small_radius = max(radius // downscale, 1)
    m_small = _gem_cc_feather_mask_full(m_small.permute(0, 2, 3, 1), small_radius)
    m_back = F.interpolate(
        m_small.permute(0, 3, 1, 2), size=(H, W),
        mode="bilinear", align_corners=False,
    )
    return m_back.permute(0, 2, 3, 1).clamp(0, 1)


def _gem_cc_gaussian_pyramid(rgb, levels, sigma):
    pyr = [rgb]
    for _ in range(levels):
        pyr.append(_gem_cc_gaussian_blur_bhwc(pyr[-1], sigma))
    low = pyr[-1]
    highs = [pyr[i] - pyr[i + 1] for i in range(len(pyr) - 1)]
    return low, highs


def _gem_cc_compute_affine_params(I0, I1, A):
    """
    A: (B,H,W,1) 前景权重（遮罩外=1，遮罩内=0）
    用加权均值/方差，等价于"只在前景上统计"，但完全不物化布尔索引。
    """
    device = I0.device
    scale = torch.ones(3, device=device)
    shift = torch.zeros(3, device=device)
    w = A.reshape(-1)                            # (N,)
    w_sum = w.sum()
    if w_sum.item() < 32:                        # 只同步一次
        return scale, shift
    inv_n = 1.0 / w_sum
    for c in range(3):
        s = I1[..., c].reshape(-1)
        d = I0[..., c].reshape(-1)
        mu1 = (w * s).sum() * inv_n
        mu0 = (w * d).sum() * inv_n
        var1 = (w * (s - mu1) ** 2).sum() * inv_n
        var0 = (w * (d - mu0) ** 2).sum() * inv_n
        sd1 = torch.sqrt(var1.clamp_min(1e-12))
        sd0 = torch.sqrt(var0.clamp_min(1e-12))
        if sd1.item() < 1e-4:                    # 只同步一次/通道
            scale[c] = 1.0
            shift[c] = mu0 - mu1
        else:
            sc = (sd0 / sd1).clamp(*_GEM_CC_SCALE_CLAMP)
            scale[c] = sc
            shift[c] = mu0 - sc * mu1
    return scale, shift


def _gem_cc_apply_affine(rgb, scale, shift):
    return (rgb * scale.view(1, 1, 1, 3) + shift.view(1, 1, 1, 3)).clamp(0, 1)


def _gem_cc_auto_detect_mask(I0, I1, threshold, expand, open_k, close_k):
    diff = (I0 - I1).abs().max(dim=-1, keepdim=True).values
    mask = (diff > threshold).float()
    if open_k > 1:
        mask = _gem_cc_morph_open(mask, open_k)
    if close_k > 1:
        mask = _gem_cc_morph_close(mask, close_k)
    if expand > 0:
        mask = _gem_cc_dilate(mask, expand)
    return mask.clamp(0, 1)


class GemColorCalibrator:
    """
    Color Calibrator (ItsGemTools)
    复刻 BlueBox ColorCalibratorBlueBox，一个节点内完成：
      1. 若 mask 未接 → 自动对比两图检测变化区作为遮罩
      2. 用遮罩外（严格排除遮罩内）逐通道仿射估计色差
      3. 用遮罩外前后对比估计对比度拉伸倍数，围绕编辑图自身黑场
         把整张编辑图的跨度回压（含遮罩内），找回原图对比度
      4. outside_mode == "edited"：遮罩外高斯金字塔融合（低频原图 + 高频编辑图）
         outside_mode == "original"：遮罩外严格回贴原图
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_original": ("IMAGE",),
                "image_edited": ("IMAGE",),
                "threshold": ("FLOAT", {
                    "default": 0.08, "min": 0.0, "max": 1.0, "step": 0.01,
                }),
                "expand": ("INT", {
                    "default": 48, "min": 0, "max": 128, "step": 1,
                }),
                "open_k": ("INT", {
                    "default": 13, "min": 1, "max": 81, "step": 2,
                }),
                "close_k": ("INT", {
                    "default": 15, "min": 1, "max": 81, "step": 2,
                }),
                "strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                }),
                "outside_mode": (["edited", "original"], {"default": "edited"}),
                "feather": ("INT", {
                    "default": 24, "min": 0, "max": 128, "step": 1,
                }),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }
    RETURN_TYPES = ("IMAGE", "MASK", "FLOAT")
    RETURN_NAMES = ("image", "mask", "changed_ratio")
    FUNCTION = "run"
    CATEGORY = "image/color"

    def run(self, image_original, image_edited,
            threshold, expand, open_k, close_k,
            strength, outside_mode, feather, mask=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        I0_raw = _gem_cc_to_bhwc(image_original).float().to(device)
        I1_raw = _gem_cc_to_bhwc(image_edited).float().to(device)
        I0_rgb, I0_alpha = _gem_cc_split_rgb_alpha(I0_raw)
        I1_rgb, I1_alpha = _gem_cc_split_rgb_alpha(I1_raw)
        B = max(I0_rgb.shape[0], I1_rgb.shape[0])
        if I0_rgb.shape[0] == 1 and B > 1:
            I0_rgb = I0_rgb.expand(B, -1, -1, -1)
            if I0_alpha is not None:
                I0_alpha = I0_alpha.expand(B, -1, -1, -1)
        if I1_rgb.shape[0] == 1 and B > 1:
            I1_rgb = I1_rgb.expand(B, -1, -1, -1)
            if I1_alpha is not None:
                I1_alpha = I1_alpha.expand(B, -1, -1, -1)
        H, W = I1_rgb.shape[1], I1_rgb.shape[2]
        if I0_rgb.shape[1] != H or I0_rgb.shape[2] != W:
            I0_rgb = F.interpolate(
                I0_rgb.permute(0, 3, 1, 2), size=(H, W),
                mode="bilinear", align_corners=False,
            ).permute(0, 2, 3, 1)
            if I0_alpha is not None:
                I0_alpha = F.interpolate(
                    I0_alpha.permute(0, 3, 1, 2), size=(H, W),
                    mode="nearest",
                ).permute(0, 2, 3, 1)
        I0 = I0_rgb
        I1 = I1_rgb
        if mask is None:
            M = _gem_cc_auto_detect_mask(I0, I1, threshold, expand, open_k, close_k)
            if M.shape[0] == 1 and B > 1:
                M = M.expand(B, -1, -1, -1)
        else:
            M = _gem_cc_mask_to_bhw1(mask.to(device), B, H, W)
        M_stat = (M > 0.5).float()
        A = 1.0 - M_stat
        anchor_ratio = A.mean().item()            # 只同步一次
        changed_ratio = M.mean().item()
        if anchor_ratio < _GEM_CC_MIN_ANCHOR_PCT:
            out_rgb = I1.clamp(0, 1)
            out_alpha = I1_alpha if I1_alpha is not None else I0_alpha
            return self._finish(out_rgb, out_alpha, M,
                                changed_ratio=float(changed_ratio),
                                preview_rgb=I0)

        scale, shift = _gem_cc_compute_affine_params(I0, I1, A)
        I1_corr = _gem_cc_apply_affine(I1, scale, shift)
        I1_corr = (I1 * (1.0 - strength) + I1_corr * strength).clamp(0, 1)
        if outside_mode == "edited":
            I1_ranged = self._restore_contrast_by_anchor(I0, I1_corr, A)
            out_rgb = self._wavelet_merge(I0, I1_ranged, M, feather)
        else:
            M_feather = _gem_cc_feather_mask_fast(M, feather) if feather > 0 else M
            I1_ranged = self._restore_contrast_by_anchor(I0, I1_corr, A)
            out_rgb = (M_feather * I1_ranged + (1.0 - M_feather) * I0).clamp(0, 1)
        out_alpha = I1_alpha if I1_alpha is not None else I0_alpha
        return self._finish(out_rgb, out_alpha, M,
                            changed_ratio=float(changed_ratio),
                            preview_rgb=I0)

    def _restore_contrast_by_anchor(self, I0, I1_corr, A):
        """
        用遮罩外（可靠区）对比 I0 与 I1_corr 的主体黑/白场，
        估计编辑图相对原图的对比度拉伸倍数 a，
        然后围绕 I1_corr 自身黑场把整张图的跨度缩回 /a。
        不分通道、无外部参数。围绕编辑图自身黑场而非原图黑场，
        避免遮罩内外原始范围不同时被错误钉到原图绝对范围。
        """
        B, H, W, _ = I0.shape
        ds = _GEM_CC_RANGE_DOWNSCALE
        sh, sw = max(H // ds, 1), max(W // ds, 1)

        def _down(x):
            return F.interpolate(
                x.permute(0, 3, 1, 2), size=(sh, sw),
                mode="bilinear", align_corners=False,
            ).permute(0, 2, 3, 1)

        I0_s = _down(I0)
        I1_s = _down(I1_corr)
        A_s = _down(A)                                  # (B,sh,sw,1)

        def _weighted_q(vals, w, q):
            order = torch.argsort(vals)
            v = vals[order]
            ww = w[order]
            cum = torch.cumsum(ww, 0)
            total = cum[-1]
            if total.item() <= 0:
                return None
            target = total * q
            idx = torch.searchsorted(cum, target).clamp(0, len(v) - 1)
            return v[idx]

        out = I1_corr.clone()
        clip_pct = _GEM_CC_RANGE_CLIP_PCT
        for bi in range(B):
            w = A_s[bi, ..., 0].reshape(-1)
            if w.sum().item() < 32:
                continue
            # 统一（不分通道）：用三通道均值灰度测范围，保证色调关系不变
            g0 = I0_s[bi].mean(dim=-1).reshape(-1)
            g1 = I1_s[bi].mean(dim=-1).reshape(-1)
            L0 = _weighted_q(g0, w, clip_pct)
            H0 = _weighted_q(g0, w, 1.0 - clip_pct)
            L1 = _weighted_q(g1, w, clip_pct)
            H1 = _weighted_q(g1, w, 1.0 - clip_pct)
            if L0 is None or L1 is None:
                continue
            span0 = H0 - L0
            span1 = H1 - L1
            if span0.item() < 1e-3 or span1.item() < 1e-3:
                continue
            a = (span1 / span0).clamp(*_GEM_CC_RANGE_CLAMP)
            # 围绕 I1_corr 自身黑场 L1 反转拉伸倍数，作用于全图（含遮罩内）
            out[bi] = ((I1_corr[bi] - L1) / a + L1).clamp(0, 1)
        return out

    def _wavelet_merge(self, I0, I1_corr, M, feather):
        """
        原算法恒等式：
            out = M*low1 + (1-M)*low0 + Σhighs1
                = I1_corr + (1-M)*(low0 - low1)      # 因为 Σhighs1 = I1_corr - low1
        因此只需在低分辨率上算 low0、low1 两个低频，再做 (low0-low1) 的融合。
        (low0-low1) 是低频差，降采样计算误差极小。
        """
        M_soft = _gem_cc_feather_mask_fast(M, feather) if feather > 0 else M
        B, H, W, _ = I0.shape
        ds = _GEM_CC_WAVELET_DOWNSCALE
        sh, sw = max(H // ds, 1), max(W // ds, 1)

        def _down(x):
            return F.interpolate(
                x.permute(0, 3, 1, 2), size=(sh, sw),
                mode="bilinear", align_corners=False,
            ).permute(0, 2, 3, 1)

        def _up(x):
            return F.interpolate(
                x.permute(0, 3, 1, 2), size=(H, W),
                mode="bilinear", align_corners=False,
            ).permute(0, 2, 3, 1)

        # 低频：1/4 分辨率上算 3 层高斯
        low0_s, _ = _gem_cc_gaussian_pyramid(_down(I0), _GEM_CC_WAVELET_LEVELS, _GEM_CC_WAVELET_SIGMA)
        low1_s, _ = _gem_cc_gaussian_pyramid(_down(I1_corr), _GEM_CC_WAVELET_LEVELS, _GEM_CC_WAVELET_SIGMA)
        M_soft_s = _down(M_soft)
        # (1-M) * (low0 - low1)，在 1/4 分辨率上融合，再上采样
        delta_s = (1.0 - M_soft_s) * (low0_s - low1_s)
        delta = _up(delta_s)
        # out = I1_corr + (1-M)*(low0 - low1)
        out = I1_corr + delta
        return out.clamp(0, 1)

    def _finish(self, out_rgb, out_alpha, M, changed_ratio, preview_rgb=None):
        # 输出与预览统一回 CPU（ComfyUI 期望 CPU IMAGE/MASK）
        out = _gem_cc_merge_rgb_alpha(out_rgb, out_alpha).cpu()
        M_cpu = M.cpu()
        preview_src = preview_rgb.cpu() if preview_rgb is not None else out
        preview = self._save_preview(preview_src, M_cpu)
        return {
            "ui": {"images": preview},
            "result": (out, M_cpu.squeeze(-1), float(changed_ratio)),
        }

    def _save_preview(self, preview_src, M):
        if folder_paths is None:
            return []
        try:
            prefix = _temp_prefix("cc")
            items = []
            # 结果图：最大边 ≤ 512，双线性缩放
            r = preview_src[0, ..., :3].unsqueeze(0)
            if max(r.shape[1], r.shape[2]) > _GEM_CC_PREVIEW_MAX_SIDE:
                scale = _GEM_CC_PREVIEW_MAX_SIDE / max(r.shape[1], r.shape[2])
                nh = max(1, int(round(r.shape[1] * scale)))
                nw = max(1, int(round(r.shape[2] * scale)))
                r = F.interpolate(
                    r.permute(0, 3, 1, 2), size=(nh, nw),
                    mode="bilinear", align_corners=False,
                ).permute(0, 2, 3, 1)
            items.append(_save_temp_preview(r, prefix + "_result", "Color Calibrator"))
            # 遮罩图：最大边 ≤ 512 + NEAREST（保留硬边）
            m = M[0, ..., 0].unsqueeze(0).unsqueeze(-1)
            if max(m.shape[1], m.shape[2]) > _GEM_CC_PREVIEW_MAX_SIDE:
                scale = _GEM_CC_PREVIEW_MAX_SIDE / max(m.shape[1], m.shape[2])
                nh = max(1, int(round(m.shape[1] * scale)))
                nw = max(1, int(round(m.shape[2] * scale)))
                m = F.interpolate(
                    m.permute(0, 3, 1, 2), size=(nh, nw),
                    mode="nearest",
                ).permute(0, 2, 3, 1)
            items.append(_save_temp_preview(m, prefix + "_mask", "Color Calibrator"))
            return items
        except Exception as e:
            print(f"[GemColorCalibrator] 预览保存失败: {e}")
            return []


class GemImageCropByMask:
    """
    Image Crop By Mask (ItsGemTools)

    复刻 KJNodes `Image Crop By Mask`（comfyui-kjnodes / nodes/image_nodes.py ->
    `ImageCropByMask`）：对 batch 内每张图，取对应 mask 非零区域的外接框并裁出。

    与原版刻意不同的只有"原版会直接崩"的三条路径，原版能跑通时行为逐像素一致：
      * 空遮罩（全 0）：返回整帧 + 打印告警，而不是在 `torch.where(...)[0]` 上抛 IndexError；
      * batch 内各项外接框尺寸不同：居中补零到统一尺寸再拼接，而不是 `torch.cat` 抛尺寸错误；
      * mask 分辨率与图不同：最近邻缩放到图尺寸 + 告警，而不是悄悄越界索引。

    无任何 widget、输入输出与原版完全相同，工作流里可把 `ImageCropByMask`
    原位换成 `GemImageCropByMask`。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'image': ('IMAGE',), 'mask': ('MASK',)}}

    RETURN_TYPES = ('IMAGE',)
    RETURN_NAMES = ('image',)
    FUNCTION = 'crop'
    CATEGORY = 'ItsGemTools/image'
    DESCRIPTION = (
        'Crops each image of the batch to the bounding box of the matching mask\'s '
        'non-zero region (same behaviour as KJNodes\' Image Crop By Mask).'
    )

    def crop(self, image, mask):
        # IMAGE: [B,H,W,C]; MASK: [B,H,W]（兼容 [H,W] / [B,H,W,1] / 旧式 list batch）
        if isinstance(image, (list, tuple)):
            image = torch.stack(list(image))
        if not torch.is_tensor(image):
            raise ValueError(f'Expected IMAGE tensor, got {type(image)}')
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.ndim != 4:
            raise ValueError(f'Expected IMAGE shape [B,H,W,C], got {tuple(image.shape)}')

        m = mask if torch.is_tensor(mask) else torch.as_tensor(mask)
        if m.ndim == 4 and m.shape[-1] == 1:
            m = m[..., 0]
        if m.ndim == 2:
            m = m.unsqueeze(0)
        if m.ndim != 3:
            raise ValueError(f'Expected MASK shape [B,H,W] or [H,W], got {tuple(m.shape)}')

        B, H, W, C = image.shape
        if B == 0:
            return (image,)

        # 原版语义：先 round 再判 >0（等价于阈值 0.5 的硬边判定）
        m = m.round().to(device=image.device, dtype=torch.float32)

        if m.shape[1] != H or m.shape[2] != W:
            print(
                f'[GemImageCropByMask] mask {int(m.shape[1])}x{int(m.shape[2])} != image {H}x{W}, '
                'nearest-resizing mask to the image size.'
            )
            m = torch.nn.functional.interpolate(
                m.unsqueeze(1), size=(H, W), mode='nearest',
            ).squeeze(1)

        boxes = []
        for b in range(B):
            mb = m[min(b, m.shape[0] - 1)]
            rows = torch.any(mb > 0, dim=1)
            cols = torch.any(mb > 0, dim=0)
            if not bool(rows.any()) or not bool(cols.any()):
                # 原版此处 IndexError；退化为一整帧，保证整条链路不断
                print(
                    f'[GemImageCropByMask] batch {b}: mask is empty, returning the full frame.'
                )
                boxes.append((0, 0, W, H))
                continue
            ys = torch.where(rows)[0]
            xs = torch.where(cols)[0]
            boxes.append((int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1))

        crops = [image[b:b + 1, y0:y1, x0:x1, :] for b, (x0, y0, x1, y1) in enumerate(boxes)]
        sizes = [(int(c.shape[1]), int(c.shape[2])) for c in crops]
        max_h = max(s[0] for s in sizes)
        max_w = max(s[1] for s in sizes)

        if all(s == (max_h, max_w) for s in sizes):
            # 常规路径：与原版完全一致（直接 cat）
            return (torch.cat(crops, dim=0),)

        # 混合尺寸：居中补零到统一尺寸（原版在这里会因 cat 尺寸不一致而报错）
        print(
            f'[GemImageCropByMask] batch bboxes differ in size {sizes}, '
            f'centred-padding each crop into {max_w}x{max_h}.'
        )
        padded = []
        for crop in crops:
            h, w = int(crop.shape[1]), int(crop.shape[2])
            top = (max_h - h) // 2
            left = (max_w - w) // 2
            canvas = torch.zeros(
                (1, max_h, max_w, C), dtype=crop.dtype, device=crop.device,
            )
            canvas[:, top:top + h, left:left + w, :] = crop
            padded.append(canvas)
        return (torch.cat(padded, dim=0),)


def _gem_list_text_encoders():
    """枚举 text_encoders / clip 目录模型文件（CLIP 下拉）。"""
    if folder_paths is None:
        return [CLIP_NAME]
    names = []
    for t in ("text_encoders", "clip"):
        try:
            names.extend(folder_paths.get_filename_list(t))
        except Exception:
            pass
    names = sorted(set(names))
    return names if names else [CLIP_NAME]


def _gem_list_diffusion():
    """枚举 diffusion_models / unet 目录模型文件（MODEL 下拉）。"""
    if folder_paths is None:
        return [UNET_NAME]
    names = []
    for t in ("diffusion_models", "unet"):
        try:
            names.extend(folder_paths.get_filename_list(t))
        except Exception:
            pass
    names = sorted(set(names))
    return names if names else [UNET_NAME]


def _gem_list_vae():
    """枚举 vae 目录模型文件（VAE 下拉）。"""
    if folder_paths is None:
        return [VAE_NAME]
    try:
        names = sorted(set(folder_paths.get_filename_list("vae")))
    except Exception:
        names = []
    return names if names else [VAE_NAME]


def _llm_roots():
    """folder_paths 注册的全部 LLM 搜索路径（含 extra-model-paths）。"""
    if folder_paths is None:
        return []
    try:
        roots = list(folder_paths.get_folder_paths("LLM"))
    except Exception:
        roots = []
    if not roots:
        roots = [os.path.join(getattr(folder_paths, "models_dir", ""), "LLM")]
    return [r for r in roots if r and os.path.isdir(r)]


def _gem_list_llm_dirs():
    """枚举 LLM 搜索路径下含 config.json 的模型目录（大脑 VL 模型下拉）。

    返回**相对 LLM 根目录**的 posix 路径（如 ``huihui-ai/Huihui-...``），
    便于工作流 JSON 跨机器移植；模型目录可能是 LLM/<组织>/<模型> 两级结构，
    故递归扫描。解析由 :func:`_resolve_llm_dir` 完成，兼容旧 JSON 里的绝对路径。
    """
    rels, seen = [], set()
    for root in _llm_roots():
        for dirpath, _names, files in os.walk(root):
            if "config.json" in files:
                rel = os.path.relpath(dirpath, root).replace(os.sep, "/")
                if rel not in seen:
                    seen.add(rel)
                    rels.append(rel)
    return sorted(rels)


def _resolve_llm_dir(value):
    """把 widget 里的相对路径（或旧 JSON 的绝对路径）解析成存在的绝对目录。

    相对路径在全部 LLM 搜索路径下依次拼接查找；找不到返回 None（由调用方回退
    默认模型目录）。
    """
    if not value:
        return None
    if os.path.isabs(value):
        return value if os.path.isdir(value) else None
    for root in _llm_roots():
        cand = os.path.join(root, *value.split("/"))
        if os.path.isdir(cand):
            return os.path.abspath(cand)
    return None


class GemTextDetectGroups:
    """
    文字区检测 + 自然成组（ItsGemTools）。

    RapidOCR det 出框，按字高比例外扩 pad（避免把邻近行包进裁块），再贪心把
    同栏、纵向相邻、字号相近的单行聚成整组。输出块列表 DETECT_GROUPS 与
    带框预览图。只做检测分组，识字交给下游大脑节点。
    """

    _ENGINE = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "输入图（RGB）"}),
                "min_bh": ("INT", {"default": 8, "min": 0, "max": 100, "step": 1,
                                    "tooltip": "框高下限(px)。调大只保留大字、滤掉条码/标点/噪声小框；调小会纳入碎片小框。漏检小字时调小，误检噪声时调大"}),
                "max_bh": ("INT", {"default": 0, "min": 0, "max": 400, "step": 1,
                                    "tooltip": "框高上限(px)=大字剔除线。超过该字高的标题/刊头大字不纳入检测：不送大脑识别、不进重绘贴回，保留原图。大字本来清晰，修它既浪费算力又容易被整 tile 重写洗坏；0 表示不限。封面类建议 36~40（刊名/主标题剔掉，正文标题留下）"}),
                "pad_y_ratio": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.05,
                                          "tooltip": "上下外扩 = 比例 × 字高。调大框更松、易把邻近行包进同一块；调小易切掉上下笔画"}),
                "pad_x_ratio": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05,
                                          "tooltip": "左右外扩 = 比例 × 字高。中文一个字宽≈字高，0.4 只留半个字的一半，字会贴着切片边缘、看起来像被切掉一半；0.8 才留得住首尾笔画。调大易包进相邻栏文字"}),
                "pad_cap": ("INT", {"default": 24, "min": 0, "max": 40, "step": 1,
                                     "tooltip": "外扩像素封顶，防止大字块按比例外扩过多吞进周边内容。上限 24 时 16px 的字能拿到 12px 留白"}),
                "x_tol": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 4.0, "step": 0.05,
                                     "tooltip": "同一行内的水平间隙容忍(×字高)：相邻两框间隙小于它就算同一条目、并进同一片。一句话里的字间距很小，跨栏目/跨条目的空隙明显更大，这一刀自然落在栏目缝上。调大易把两栏并成一条，调小会把一条标题拆成几截"}),
                "y_gap_ratio": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 4.0, "step": 0.05,
                                           "tooltip": "分组纵向相邻间距(×字高)。调大行距较大的多行也并组；调小只并紧相邻行，行距大的会拆成单块。上限 4 倍字高，分块过碎时往大调"}),
                "bh_tol": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05,
                                      "tooltip": "分组字号相近容差(×字高)。调大混字号也并组；调小字号差得多的行不并组"}),
                "draw_preview": ("BOOLEAN", {"default": True, "tooltip": "预览图上绘制检测框，便于核对框选是否合理"}),
                "group_mode": (["column", "row", "block"], {"default": "column",
                    "tooltip": "合并粒度。column=按字的自然聚集分区（同行按间隙并条目、上下行按重叠并栏），推荐；row=每行一条横向长条；block=在行框基础上把纵向相邻、字号相近的行并成整块（可能跨栏）"}),
                "gap_probe": ("BOOLEAN", {"default": True,
                    "tooltip": "漏检区补检：主检测跑完后，把已经被框覆盖的地方挖掉，剩下的墨迹块逐块放大再检一遍。专治紧贴图形/条纹、或躲在角落里的那几行小字（条码下那串 EAN 数字就是从这一步捞回来的）。关掉会快一些，但会漏这类小字"}),
                "gap_scale": ("INT", {"default": 6, "min": 2, "max": 16, "step": 1,
                    "tooltip": "补检时局部放大倍数。太小检不出（字只有 8px 高），太大容易把条纹糊成一片；6 倍实测最稳"}),
                "gap_pad": ("INT", {"default": 6, "min": 0, "max": 40, "step": 1,
                    "tooltip": "补检裁片的四周留白(px)。字太贴边时给点余量，避免上下笔画被裁掉"})
            }
        }

    RETURN_TYPES = ("DETECT_GROUPS", "IMAGE")
    RETURN_NAMES = ("blocks", "preview")
    FUNCTION = "detect"
    CATEGORY = "ItsGemTools/text"

    @staticmethod
    def _engine():
        if GemTextDetectGroups._ENGINE is None:
            from rapidocr_onnxruntime import RapidOCR
            GemTextDetectGroups._ENGINE = RapidOCR()
        return GemTextDetectGroups._ENGINE

    @staticmethod
    def _extent(box):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        return min(xs), min(ys), max(xs), max(ys)

    @staticmethod
    def _widen_h(ink, box, gap_px, lim_x0, lim_x1, shrink=2):
        """把一行的框沿水平方向扩到同一串字的实际两端。

        det 对小字常常只框到认得出的那一段（条码下 13 位 EAN 它只框住了前 62px，
        实际串宽约 88px），剩下的字就成了"框外漏字"。这里按行内的墨迹列往外走，
        遇到连续空白超过 gap_px 才停 —— 字与字之间的空格（<1 个字宽）不会断开，
        串与串之间的空档才会断开。
        """
        rx0, ry0, rx1, ry1 = box
        y0 = int(max(0, round(ry0 + shrink)))
        y1 = int(max(y0 + 1, round(ry1 - shrink)))
        band = (ink[y0:y1, :] > 0).any(axis=0)
        wband = band.size
        if not band.any():
            return box

        x = int(max(0, min(wband - 1, round(rx1))))
        edge, blank = x, 0
        while x < min(wband - 1, lim_x1):
            x += 1
            if band[x]:
                edge, blank = x, 0
            else:
                blank += 1
                if blank > gap_px:
                    break
        nx1 = max(rx1, edge + 1)

        x = int(max(0, min(wband - 1, round(rx0))))
        edge, blank = x, 0
        while x > max(0, lim_x0):
            x -= 1
            if band[x]:
                edge, blank = x, 0
            else:
                blank += 1
                if blank > gap_px:
                    break
        nx0 = min(rx0, edge)

        return (nx0, ry0, nx1, ry1)

    @classmethod
    def _merge_probe(cls, groups):
        """补检出来的字要"归队"：跟哪个块同一栏、贴得近，就并回那个块。

        条码下那串数字单独成块是 111×11（10:1），一条细长条送进 Qwen 只会被整条重写、
        还容易糊；并回它上面的条码块后整块 115×101（1.1:1），正好落在舒适区，
        连"要不要为它单独切一刀"的问题都没有了。

        并的条件：水平重叠 ≥ 窄者的 50%（同一栏）且垂直间距 ≤ 6×字高。
        """
        probes = [g for g in groups if g.get("probe")]
        if not probes:
            return groups
        for p in probes:
            px0, py0, px1, py1 = p["xyxy"]
            pbh = float(p.get("bh") or 16)
            best, best_score = None, 0.0
            for g in groups:
                if g is p or g.get("merged"):
                    continue
                gx0, gy0, gx1, gy1 = g["xyxy"]
                ov = min(px1, gx1) - max(px0, gx0)
                if ov <= 0:
                    continue
                narrow = min(px1 - px0, gx1 - gx0)
                if narrow <= 0 or ov / narrow < 0.5:
                    continue
                vgap = max(0, max(gy0 - py1, py0 - gy1))
                if vgap > 6.0 * pbh:
                    continue
                score = (ov / narrow) / (1.0 + vgap / 10.0)
                if score > best_score:
                    best, best_score = g, score
            if best is not None:
                best["xyxy"] = [min(px0, best["xyxy"][0]), min(py0, best["xyxy"][1]),
                                max(px1, best["xyxy"][2]), max(py1, best["xyxy"][3])]
                best["bh"] = round(max(float(best["bh"]), pbh), 1)
                best["member_ids"] = list(best.get("member_ids", [])) + list(p.get("member_ids", []))
                best["probe"] = False
                p["merged"] = True
                print(f"[GemTextDetectGroups] 补检块 {p['member_ids']} 并回上级块 {best['member_ids']} "
                      f"-> {best['xyxy']}")
        return [g for g in groups if not g.get("merged")]

    @staticmethod
    def _trim_v(ink, box, thr=0.8):
        """把框的上下收到"只有字的那几行"。

        紧贴图形的小字框常常连带一条条纹进来：那一行几乎整行都是墨（占比 >80%，
        条纹是实心的），字的行只有两三成。按行密度把这种实心行收掉，免得条纹跟着
        进重绘。收得过狠（剩下的行不到原来的 35%）说明这个判据在这块不成立，放弃。
        """
        rx0, ry0, rx1, ry1 = box
        y0, y1 = int(round(ry0)), int(round(ry1))
        x0, x1 = int(max(0, round(rx0))), int(max(1, round(rx1)))
        band = (ink[y0:y1, x0:x1] > 0)
        if band.size == 0 or band.shape[1] == 0:
            return box
        rows = band.mean(axis=1)
        keep = [i for i, r in enumerate(rows) if r <= thr]
        if not keep or len(keep) < band.shape[0] * 0.35:
            return box
        return (rx0, float(y0 + keep[0]), rx1, float(y0 + keep[-1] + 1))

    @classmethod
    def _gap_probe(cls, bgr, singles, min_bh, max_bh, scale, pad,
                   pad_y_ratio, pad_x_ratio, pad_cap, w0, h0):
        """漏检区补检：把已认领的区域挖空，剩下的墨迹逐块放大再检一遍。

        整图一次 det 会漏掉两类字：
          ① 紧贴高强度图形的 —— 条码条纹下面那串 8px 高的 EAN 数字，条纹被 det 当成
             文字行，数字被吞进同一个连通域，rec 判成噪声整块丢弃；
          ② 太小/太挤的 —— 整图里它们占的像素太少。
        换个看法：先挖掉已检出的地方，剩下的墨迹就是"没被认领的字"。逐块裁出来放大
        scale 倍单独检，条纹在局部画面里占比变了，det 就能把它和数字分开。
        """
        import cv2, time, os

        dbg = bool(os.environ.get("GAP_DEBUG"))
        t0 = time.time()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # 墨迹的判据不能用全局 Otsu：这张图上白底黑字区是"暗=字"，蓝底白字区是"亮=字"，
        # 一刀切会把整片蓝底判成墨迹。改用"与局部中值背景差异大"，两个方向都抓得到。
        bg = cv2.medianBlur(gray, 31)
        ink = (cv2.absdiff(gray, bg) > 28).astype(np.uint8) * 255
        for s in singles:
            x0, y0, x1, y1 = s["xyxy"]
            ink[max(0, y0):max(0, min(h0, y1)), max(0, x0):max(0, min(w0, x1))] = 0
        kw = max(3, int(min_bh * 1.5))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
        cnts, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        out = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if dbg:
                print(f"  [gap] cand {x},{y} {w}x{h}")
            if w < 12 or h < 4 or w * h < 200:
                continue
            if w > 0.92 * w0 and h > 0.92 * h0:
                continue
            # 门槛不能按"2 倍多字高"卡：条码那块的候选是 105×60，可 60px 里只有 8px 是字
            # （上面大半是条纹），按 max_bh*2.2 会被当成图形区直接跳过。
            if max_bh and h > max_bh * 4:
                if dbg:
                    print(f"  [gap]   skip: h={h} > {max_bh * 4:.0f}")
                continue
            gx0, gy0 = max(0, x - pad), max(0, y - pad)
            gx1, gy1 = min(w0, x + w + pad), min(h0, y + h + pad)
            crop = bgr[gy0:gy1, gx0:gx1]
            if crop.size == 0:
                continue
            big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
            res, _ = cls._engine()(big, use_det=True, use_cls=True, use_rec=False)
            for entry in (res or []):
                bx = np.array(entry[0], dtype=float)
                bx0, by0 = float(bx[:, 0].min()), float(bx[:, 1].min())
                bx1, by1 = float(bx[:, 0].max()), float(bx[:, 1].max())
                rx0, ry0 = gx0 + bx0 / scale, gy0 + by0 / scale
                rx1, ry1 = gx0 + bx1 / scale, gy0 + by1 / scale
                # 小字常被 det 只框住一半，顺着这一行扩到整串的墨迹尽头
                rx0, ry0, rx1, ry1 = cls._widen_h(ink, (rx0, ry0, rx1, ry1),
                                                  max(6.0, (ry1 - ry0) * 2.0), gx0, gx1)
                rx0, ry0, rx1, ry1 = cls._trim_v(ink, (rx0, ry0, rx1, ry1))
                bh = ry1 - ry0
                if bh < max(3.0, min_bh * 0.7):
                    continue
                # 这里原来还有一道 `bh > max_bh → 跳过`。它是错的：补检本来就是去捡
                # 整图 det 漏掉的字，补出来的字高天然偏大（行被拆开时框会含引号、
                # 含上下伸部），用同一把字号尺子再挡一次，等于把"补检"的意义抵消，
                # 且和主流程"不按字号剔"的口径不一致。要剔也只能在语义层剔，不在字号层。
                cx, cy = (rx0 + rx1) / 2.0, (ry0 + ry1) / 2.0
                dup = False
                for s in singles:
                    sx0, sy0, sx1, sy1 = s["xyxy"]
                    if sx0 <= cx <= sx1 and sy0 <= cy <= sy1:
                        dup = True
                        break
                    iw = min(rx1, sx1) - max(rx0, sx0)
                    ih = min(ry1, sy1) - max(ry0, sy0)
                    if iw > 0 and ih > 0:
                        inter = iw * ih
                        union = (rx1 - rx0) * (ry1 - ry0) + (sx1 - sx0) * (sy1 - sy0) - inter
                        if union > 0 and inter / union > 0.3:
                            dup = True
                            break
                if dup:
                    continue
                py = min(pad_cap, bh * pad_y_ratio)
                px = min(pad_cap, bh * pad_x_ratio)
                out.append({
                    "box": [[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]],
                    "bh": round(bh, 1),
                    "xyxy": [max(0, int(round(rx0 - px))), max(0, int(round(ry0 - py))),
                             min(w0, int(round(rx1 + px))), min(h0, int(round(ry1 + py)))],
                    "probe": True,
                })
        if out:
            print(f"[GemTextDetectGroups] 补检 {len(out)} 框，用时 {time.time() - t0:.1f}s")
        return out

    @classmethod
    def _sort_lines(cls, items, y_tol_ratio=0.6):
        if not items:
            return items
        ann = []
        for it in items:
            x0, y0, x1, y1 = cls._extent(it["box"])
            ann.append((it, (y0 + y1) / 2.0, max(1.0, y1 - y0), x0))
        ann.sort(key=lambda a: a[1])
        lines, cur, ref_y, ref_h = [], [], None, None
        for it, cy, h, x0 in ann:
            if not cur:
                cur, ref_y, ref_h = [it], cy, h
            elif abs(cy - ref_y) <= y_tol_ratio * ref_h:
                cur.append(it)
            else:
                lines.append(cur)
                cur, ref_y, ref_h = [it], cy, h
        if cur:
            lines.append(cur)
        out = []
        for line in lines:
            line.sort(key=lambda it: cls._extent(it["box"])[0])
            out.extend(line)
        return out

    @classmethod
    def _group(cls, items, x_tol, y_gap_ratio, bh_tol):
        """第一级：找"字自然聚集的区域"，把零散框聚成区域框（这里不做比例调整）。

        只用"间距"这一个信号，两步：
          ① 同一行内：相邻两框水平间隙 <= x_tol × 字高，且字号相近 → 同一条目
             （一句话里的字间距很小，跨栏目/跨条目的空隙明显更大，这一刀自然落在栏目缝上）
          ② 上下两行：水平有重叠、字号相近、垂直间隙 <= y_gap_ratio × 字高 → 同一栏的连续几行

        为什么不按顺序只跟"上一组"比：那样同一栏的第二行永远对不上第一行（中间隔着别的栏），
        顶部一栏两行会被拆成两个框，在联系表里看起来就是"碎"。这里改成两两聚合，
        并到不能再并为止，才真正得到"自然聚集区域"。
        比例不在这里管 —— 那是第二级（_split_block）的事。
        """
        groups = [{"xyxy": list(it["xyxy"]), "bh": it["bh"],
                   "row_bhs": [float(it["bh"])],
                   "member_ids": [it["id"]], "box": it.get("box"),
                   "probe": bool(it.get("probe"))} for it in items]
        merged = True
        while merged:
            merged = False
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    if not cls._same_cluster(groups[i], groups[j], x_tol, y_gap_ratio, bh_tol):
                        continue
                    a, b = groups[i], groups[j]
                    a["xyxy"] = [min(a["xyxy"][0], b["xyxy"][0]), min(a["xyxy"][1], b["xyxy"][1]),
                                 max(a["xyxy"][2], b["xyxy"][2]), max(a["xyxy"][3], b["xyxy"][3])]
                    a["bh"] = round(max(a["bh"], b["bh"]), 1)
                    a["row_bhs"] = list(a.get("row_bhs") or [a["bh"]]) + list(b.get("row_bhs") or [b["bh"]])
                    a["member_ids"] += b["member_ids"]
                    groups.pop(j)
                    merged = True
                    break
                if merged:
                    break
        return groups

    @staticmethod
    def _same_cluster(a, b, x_tol, y_gap_ratio, bh_tol):
        """两个框是否属于同一片"自然聚集"的文字。"""
        ax0, ay0, ax1, ay1 = a["xyxy"]
        bx0, by0, bx1, by1 = b["xyxy"]
        ah, bh = ay1 - ay0, by1 - by0
        if ah <= 0 or bh <= 0:
            return False
        # 字号差太多不并：基准取"两者中较大的那个"，不是较小的。
        # 取小值会让同一个 41px 的块自相矛盾 —— 跟 30 差 11 ≤ 0.5×30=15 能并，
        # 跟 27 差 14 > 0.5×27=13.5 就不能并，只差 1.5px 就越界；而且墨迹框高本身
        # 有 10~20% 的抖动。改成对"较大者"取比例，才是稳定的相对差距。
        if abs(a["bh"] - b["bh"]) > bh_tol * max(a["bh"], b["bh"]):
            return False
        cy_a, cy_b = (ay0 + ay1) / 2.0, (by0 + by1) / 2.0
        h_ref = max(1.0, max(a["bh"], b["bh"]))
        if abs(cy_a - cy_b) <= 0.35 * min(ah, bh):
            # 同一行 → 只看水平间隙
            gap = max(bx0 - ax1, ax0 - bx1)
            return gap <= x_tol * h_ref
        # 不同行 → 垂直间隙 + 水平重叠（或宽度上大半对齐）
        gap_y = max(by0 - ay1, ay0 - by1)
        if gap_y > y_gap_ratio * h_ref:
            return False
        ov = min(ax1, bx1) - max(ax0, bx0)
        return ov >= 0.3 * min(ax1 - ax0, bx1 - bx0)

    @staticmethod
    def _bbox(items):
        x0 = min(i["xyxy"][0] for i in items)
        y0 = min(i["xyxy"][1] for i in items)
        x1 = max(i["xyxy"][2] for i in items)
        y1 = max(i["xyxy"][3] for i in items)
        bh = round(max(i["bh"] for i in items), 1)
        return {"xyxy": [x0, y0, x1, y1], "bh": bh,
                "member_ids": [i["id"] for i in items], "box": items[0].get("box")}

    @classmethod
    def _cluster_lines(cls, items, y_tol_ratio=0.6):
        """按纵向中心把同行框聚成一条，返回行列表(每行内按左边界排序)。"""
        ann = []
        for it in items:
            x0, y0, x1, y1 = it["xyxy"]
            ann.append((it, (y0 + y1) / 2.0, max(1.0, y1 - y0)))
        ann.sort(key=lambda a: a[1])
        lines, cur, ref_cy, ref_h = [], [], None, None
        for it, cy, h in ann:
            if not cur:
                cur, ref_cy, ref_h = [it], cy, h
            elif abs(cy - ref_cy) <= y_tol_ratio * ref_h:
                cur.append(it)
            else:
                lines.append(cur)
                cur, ref_cy, ref_h = [it], cy, h
        if cur:
            lines.append(cur)
        for line in lines:
            line.sort(key=lambda i: i["xyxy"][0])
        return lines

    @staticmethod
    def _glyph_h(bgr, x0, y0, x1, y1, fallback=0.0):
        """量"字身高度"（汉字主体有多高），不是 det 框高。

        det 框是墨迹外接框：带引号的行会被引号上沿撑高（“耳聋”博导送外卖→33），
        带逗号的略矮（张杰，被音乐熨平→27），同一字号能差 20%。按框高做任何阈值
        判断都会把同一段正文劈开。这里取框内每一列墨迹的上下沿、再取中位数 ——
        引号/逗号只占少数列，被中位数自然排除，剩下的就是汉字主体高度。
        标点本身仍留在框里（不漏字），只是不参与算字号。
        """
        import cv2
        import numpy as np
        bx0, by0 = max(0, int(x0)), max(0, int(y0))
        bx1, by1 = int(x1), int(y1)
        h, w = by1 - by0, bx1 - bx0
        if h < 5 or w < 5:
            return float(fallback)
        g = cv2.cvtColor(bgr[by0:by1, bx0:bx1], cv2.COLOR_BGR2GRAY)
        k = 15
        if min(h, w) < k:
            k = max(3, (min(h, w) // 2) * 2 + 1)
        bgp = cv2.medianBlur(g, k)
        ink = cv2.absdiff(g, bgp) > 28
        tops, bots = [], []
        for cx in range(w):
            idx = np.nonzero(ink[:, cx])[0]
            if idx.size >= 2:
                tops.append(float(idx[0]))
                bots.append(float(idx[-1]))
        if len(tops) < max(5, int(w * 0.3)):
            return float(fallback)
        return float(np.median(bots) - np.median(tops) + 1.0)

    @classmethod
    def _row_groups(cls, items, y_tol_ratio=0.6):
        """按行聚合成行框：同一行所有框包成一个外接框。"""
        return [cls._bbox(line) for line in cls._cluster_lines(items, y_tol_ratio)]

    @classmethod
    def _merge_blocks(cls, rows, y_gap_ratio, bh_tol):
        """相邻行框：纵向相邻且字号相近，再并成整块。"""
        out = []
        for g in rows:
            if out:
                p = out[-1]
                py1 = p["xyxy"][3]
                gy0 = g["xyxy"][1]
                gbh = p["bh"]
                near = (gy0 - py1) <= y_gap_ratio * gbh
                same_size = abs(g["bh"] - p["bh"]) <= bh_tol * gbh
                if near and same_size:
                    p["xyxy"] = [min(p["xyxy"][0], g["xyxy"][0]), min(p["xyxy"][1], g["xyxy"][1]),
                                 max(p["xyxy"][2], g["xyxy"][2]), max(p["xyxy"][3], g["xyxy"][3])]
                    p["bh"] = round(max(p["bh"], g["bh"]), 1)
                    p["member_ids"] += g["member_ids"]
                    continue
            out.append(dict(g))
        return out

    # 注意：签名顺序必须与 INPUT_TYPES 的 required 顺序一致 —— 前端按 schema 顺序
    # 存 widgets_values，位置参数一旦错位，画布上的参数就会整体右移一位。
    def detect(self, image, min_bh, max_bh, pad_y_ratio, pad_x_ratio, pad_cap,
               x_tol, y_gap_ratio, bh_tol, draw_preview=True,
               group_mode="column", gap_probe=True, gap_scale=6, gap_pad=6):
        import cv2
        from PIL import ImageDraw

        arr = image.detach().to(device="cpu", dtype=torch.float32).numpy()
        if arr.ndim == 3:
            arr = arr[None, ...]
        rgb_u8 = (arr[0] * 255.0).clip(0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        h0, w0 = bgr.shape[:2]

        result, _ = self._engine()(bgr, use_det=True, use_cls=True, use_rec=False)
        singles = []
        if result:
            for entry in result:
                box = [[float(x), float(y)] for x, y in entry[0]]
                x0, y0, x1, y1 = self._extent(box)
                # 字高不看框高：det 的框是墨迹外接框，带引号的行会被引号撑高
                # （“耳聋”博导送外卖 量出 33，张杰，被音乐熨平 27，同一字号差 20%），
                # 任何按框高做的判据都会把中间那行劈出去。改成量框内"字身"。
                bh = self._glyph_h(bgr, x0, y0, x1, y1, fallback=y1 - y0)
                if bh < min_bh:
                    continue
                py = min(pad_cap, bh * pad_y_ratio)
                px = min(pad_cap, bh * pad_x_ratio)
                gx0 = max(0, int(round(x0 - px)))
                gy0 = max(0, int(round(y0 - py)))
                gx1 = min(w0, int(round(x1 + px)))
                gy1 = min(h0, int(round(y1 + py)))
                singles.append({"box": box, "bh": round(bh, 1),
                                "xyxy": [gx0, gy0, gx1, gy1]})

        if gap_probe:
            extra = self._gap_probe(bgr, singles, min_bh, max_bh, int(gap_scale), int(gap_pad),
                                    pad_y_ratio, pad_x_ratio, pad_cap, w0, h0)
            if extra:
                tag = ", ".join(f"({e['xyxy'][0]},{e['xyxy'][1]},{e['xyxy'][2]-e['xyxy'][0]}x{e['xyxy'][3]-e['xyxy'][1]})"
                                for e in extra)
                print(f"[GemTextDetectGroups] 漏检区补检 追加 {len(extra)} 框: {tag}")
            singles.extend(extra)

        for i, s in enumerate(singles):
            s["id"] = f"b{i:02d}"
        if group_mode == "row":
            groups = self._row_groups(singles)
        elif group_mode == "block":
            rows = self._row_groups(singles)
            groups = self._merge_blocks(rows, y_gap_ratio, bh_tol)
        else:
            singles = self._sort_lines(singles)
            # 不按字号预先分流。同一段正文里 30px 与 33px 本来就是同一个字号
            # （差几像素多半是引号、笔画挑高造成的），先按阈值分流等于把中间那行
            # 单独摘出去，随后它必然被当"大字"剔掉 —— 实测就是
            # "上下两行活着、中间一行没了"（环球人物三行正文 30/33/27）。
            # 所以整段一起分组，剔除时看这一段里"最小那行"：段内只要有一行没超线，
            # 整段都留（保正文优先）；整段每一行都超线，才算真的标题/刊头。
            groups = self._group(singles, x_tol, y_gap_ratio, bh_tol)
            if gap_probe:
                groups = self._merge_probe(groups)

        import os as _os
        dbg = bool(_os.environ.get("GAP_DEBUG"))
        max_bh = int(max_bh or 0)
        blocks = []
        big = 0
        for i, g in enumerate(groups):
            # 字高上限：这里只打标记，不再剔除。原因：同一段正文的三行会被 det 量成
            # 30 / 33 / 27（差几像素是引号、笔画挑高造成的），任何像素阈值都会把它从
            # 中间切开 —— "上下两行活着、中间一行没了"；而真刊头（27px 的英文刊头）与
            # 正文（33px 的中文）只差 6px，字号这个量本身就没有区分力。
            # 切片阶段的唯一职责是"一个不漏"，大字同样要进框；要不要修由重绘阶段按
            # big_text 标记决定。max_bh 保留，语义改为"标记线"，0 = 不标记。
            row_bhs = g.get("row_bhs") or [g["bh"]]
            g["big_text"] = bool(max_bh > 0 and min(row_bhs) > max_bh)
            if g["big_text"]:
                big += 1
                if dbg:
                    x0, y0, x1, y1 = g["xyxy"]
                    print(f"  [gap] 标记大字 {x0},{y0},{x1},{y1} {x1 - x0}x{y1 - y0} bh={g['bh']:.0f}（仍保留）")
            g["id"] = f"g{i:02d}"
            g["text"] = ""
            g["inject"] = ""
            g["status"] = "detected"
            # 记录原图宽高，供 PasteBack 按底图实际放大倍率换算贴回坐标，
            # 避免 ImageScaleBy 改倍率后手动 scale 不同步导致贴偏。
            g["src_w"] = int(w0)
            g["src_h"] = int(h0)
            blocks.append(g)
        if big:
            print(f"[GemTextDetectGroups] {big} 块标记为大字(字高>{max_bh}px，仍进框不剔)")

        if draw_preview:
            prev = Image.fromarray(rgb_u8).convert("RGB")
            d = ImageDraw.Draw(prev)
            for b in blocks:
                x0, y0, x1, y1 = b["xyxy"]
                d.rectangle([x0, y0, x1, y1], outline=(0, 200, 0), width=2)
            prev_arr = np.array(prev)
        else:
            prev_arr = rgb_u8
        prev_tensor = torch.from_numpy(prev_arr.astype(np.float32) / 255.0).unsqueeze(0)
        return (blocks, prev_tensor)


class GemTextBlocksVL:
    """
    Qwen3-VL 语义框选（ItsGemTools）。

    与 RapidOCR 版 DetectGroups 的分工：det 认不出的东西（环形 logo、条形码区、
    竖排窄条）放大再检也认不出，因为兜底和主检测用的是同一把尺子。这里换成人
    眼那套语义 —— 让 VL 直接"看图找字"，再用三步几何校正把它的框收拾干净：

      ① 逐块判 横/竖/无字。竖排用【框宽】当字身，其余（横/无字/未反馈）用【字高】。
         不这么做，10px 宽的竖排目录会被量成 181 高、当大字整条剔掉。
      ② 间距 ≤ y_gap_ratio×字身 的相邻块合并，且优先并【字号最接近】的一对 ——
         否则 20px 的大行会抢先把下面 12px 的小行拉走，与大部队分家。
      ③ padding 优先扩框：太扁的上下找空、太窄的左右找空，只有"字号差大"的框算墙。
         扩到 max_ratio 以下就不切；扩到墙/图边仍超线，才交给下游 RestoreBatch 切片。

    输出结构与 DetectGroups 完全一致（DETECT_GROUPS），可直接替换它，下游大脑/
    过滤/重绘/贴回一行不用改。
    """

    _CLIPS = {}
    DEFAULT_CLIP = "qwen3vl_8b_int8_convrot.safetensors"

    PROMPT_BOX = ("请找出画面中所有包含文字，数字，字母，标点符号的区域，模糊类似的也算："
                  "正文、标题、刊头、小字、以及 logo 或条码旁边附带印刷文字的地方都算。"
                  "对每个区域给出边界框，坐标按 0-1000 归一化，格式 [x1,y1,x2,y2]。"
                  "只输出一个 JSON 数组，例如 [[12,34,567,89],[...]]，不要任何解释、不要 markdown。")

    PROMPT_ORI = ("这是一张由多个文字裁片拼成的联系表，每格左上角有编号 L00、L01 …。"
                  "请逐格判断格内文字是横排还是竖排：横排指文字从左到右一行行排列，竖排指文字从上到下逐字堆叠。"
                  "如果格内没有文字（是图案、二维码、条形码、线条），答“无字”。"
                  "输出 JSON 数组，每项形如 {\"id\":0,\"dir\":\"横\"}，dir 只能是 横 / 竖 / 无字。"
                  "只输出 JSON，不要解释，不要 markdown。")

    @classmethod
    def INPUT_TYPES(cls):
        encoders = _gem_list_text_encoders()
        default_clip = cls.DEFAULT_CLIP if cls.DEFAULT_CLIP in encoders else (
            encoders[0] if encoders else cls.DEFAULT_CLIP)
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "源图（RGB）。大脑识字、重绘、贴回都用这同一张"}),
                "clip_name": (encoders, {
                    "default": default_clip,
                    "tooltip": "grounding 用的 Qwen3-VL text encoder（text_encoders 目录）；未连 CLIP 输入时生效"}),
                "vl_backend": (["clip", "hf"], {"default": "clip",
                    "tooltip": "推理后端：clip＝Comfy CLIPLoader 加载 text_encoders 单文件（int8/bf16 都行，但官方 8B 在密集小字上会退化成重复条）；hf＝transformers 直读 HF 目录（abliterated 等完整权重，fp16 上卡，框质量与 v3/v4 一致）。hf 仅在未连 CLIP 输入时生效"}),
                "hf_model": ("STRING", {"default": "models/LLM/huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated",
                    "multiline": False,
                    "tooltip": "hf 后端的模型目录（相对 ComfyUI 根或绝对路径）。换模型只改这一格；首次加载约 16GB 显存，同进程内复用"}),
                "prompt_ground": ("STRING", {
                    "multiline": True, "default": cls.PROMPT_BOX,
                    "tooltip": "找框提示词。必须点名“文字/数字/字母/标点”并声明“模糊类似的也算”，否则模型会把“区域”理解成“一段话”，页码、期号这类孤立数字整片漏掉"}),
                "prompt_orient": ("STRING", {
                    "multiline": True, "default": cls.PROMPT_ORI,
                    "tooltip": "横竖判定提示词。逐格判 横/竖/无字，结果决定该块字身取框宽还是取字高，同时“无字”是模型直接给的类别，不用靠条纹密度猜"}),
                "zoom": ("INT", {"default": 2, "min": 1, "max": 4, "step": 1,
                    "tooltip": "送模前放大倍数。2× 是实测拐点：1× 会编等距假框，3× 只让框变粗不变准（加分辨率对已标对的无用、对标不上的无用）"}),
                "max_bh": ("INT", {"default": 45, "min": 0, "max": 400, "step": 1,
                    "tooltip": "字身上限＝大字剔除线（0=不剔）。45 落在字身分布的稀疏空档：正文 23~30 与刊头 86~134 之间；26 压在密集带上会误杀"}),
                "drop_big": ("BOOLEAN", {"default": True,
                    "tooltip": "开＝超过 max_bh 的块不进 blocks（刊头/主标题保留原像素，不识别不重绘）；关＝只打 big_text 标记，仍交下游"}),
                "drop_edge": ("BOOLEAN", {"default": True,
                    "tooltip": "贴边残片剔除：框贴着图边、且边界线上有墨，判为被图边切掉的字形不完整，直接剔除（防凭空造字）。关＝保留。注意整条贴边竖排文字（窄而高、字完整）会被误判，步骤1 标注时建议关"}),
                "bh_tol": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "字号相近容差（×较大字身）。同一把尺子两用：合并判据 + 扩框的墙"}),
                "y_gap_ratio": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 4.0, "step": 0.05,
                    "tooltip": "纵向间距 ≤ 该倍数×字身 就合并。2.0 能把行距大于字身的同栏小字（期号/定价/ISSN）并成一块"}),
                "x_ovl": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "合并要求水平重叠 ≥ 窄者宽的这个比例，防止把左右两栏硬并成一条"}),
                "max_ratio": ("FLOAT", {"default": 3.7, "min": 1.0, "max": 16.0, "step": 0.1,
                    "tooltip": "舒适区比例线。扩框的目标就是压到它以下；扩到墙/图边仍超线，由下游按此值切片"}),
                "pad_expand": ("BOOLEAN", {"default": True,
                    "tooltip": "开＝padding 优先：太扁的上下找空、太窄的左右找空，先扩框再谈切片；关＝保留 VL 原始框"}),
                "glyph_dual": ("BOOLEAN", {"default": True, "label_on": "量单字", "label_off": "只量框",
                    "tooltip": "双轨测量：除了块的框宽/框高，再量“一个字”的宽高（框内墨迹闭运算合拢笔画后投影切字取中位）。单字尺寸是融合与标注的依据，关掉则 blocks 里 gw/gh1 退回字身近似"}),
                "merge_small": ("BOOLEAN", {"default": False, "label_on": "融合小字", "label_off": "不融合",
                    "tooltip": "小字融合：两块的单字高都小于 sm_glyph、相邻（间距 ≤ sm_gap_r×较小单字高）、并集宽高 ≤ sm_max_wh 且比例 ≤ max_ratio，才把两块并成一个。每轮取间距最小的一对，迭代到无候选。用于把出版小字、条码白框这类本该同行的碎块并回去"}),
                "sm_glyph": ("FLOAT", {"default": 15.0, "min": 2.0, "max": 60.0, "step": 0.5,
                    "tooltip": "融合门槛：单字高小于该值才算“小字”。15 卡在正文小字与常规副标题之间，调大容易把小标题并进正文块"}),
                "sm_gap_r": ("FLOAT", {"default": 5.0, "min": 0.5, "max": 12.0, "step": 0.5,
                    "tooltip": "相邻守卫：两块的间距 ≤ 该倍数×较小单字高 才允许融合，防止把版面另一头的碎块拉进来。5 倍只够跨一两行"}),
                "sm_max_wh": ("INT", {"default": 500, "min": 60, "max": 2000, "step": 10,
                    "tooltip": "融合后的并集上限：宽和高都不得超过该值（源图像素）。超了不融，避免小字越并越大糊成一片"}),
                "outer_px": ("INT", {"default": 0, "min": 0, "max": 64, "step": 1,
                    "tooltip": "最终外扩：所有规则跑完后，每个块四边各向外扩该像素数。贴图边自动 clamp，邻居扩后相撞就在两框原空隙的中线上交割、各守一半（只扩不裁，不会切进字里）。0=不扩"}),
                "draw_preview": ("BOOLEAN", {"default": True, "tooltip": "在预览图上画框与编号"}),
                "max_new_tokens": ("INT", {"default": 1400, "min": 64, "max": 4096, "step": 16,
                    "tooltip": "单次 grounding 的输出上限；25 框约需 600~900，框更多时调大"}),
            },
            "optional": {
                "clip": ("CLIP", {"tooltip": "可选：外部 CLIPLoader 输出；连线后忽略 clip_name"}),
            },
        }

    RETURN_TYPES = ("DETECT_GROUPS", "IMAGE", "STRING")
    RETURN_NAMES = ("blocks", "preview", "report")
    FUNCTION = "detect"
    CATEGORY = "ItsGemTools/text"

    # ---- 模型 ----
    @classmethod
    def _get_clip(cls, clip_name):
        key = str(clip_name)
        if key not in cls._CLIPS:
            mappings = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", None)
            if not isinstance(mappings, dict) or "CLIPLoader" not in mappings:
                raise RuntimeError("GemTextBlocksVL 缺少 Comfy 内置 CLIPLoader 节点")
            cls._CLIPS[key] = mappings["CLIPLoader"]().load_clip(
                clip_name, "qwen_image", "default")[0]
        return cls._CLIPS[key]

    _HF = {}

    @classmethod
    def _get_hf(cls, name):
        """transformers 直调 HF 目录：abliterated 等完整权重走这条路，输出结构与 v3 一致。"""
        key = str(name or "").strip()
        if not key:
            raise RuntimeError("GemTextBlocksVL: vl_backend=hf 但 hf_model 为空")
        if key in cls._HF:
            return cls._HF[key]
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        p = key
        if not os.path.isabs(p):
            base = ""
            try:
                import folder_paths
                base = getattr(folder_paths, "base_path", "") or ""
            except Exception:
                base = ""
            p = os.path.join(base or os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))), p)
        if not os.path.isdir(p):
            raise RuntimeError("GemTextBlocksVL: HF 模型目录不存在 %s" % p)
        print("[GemTextBlocksVL] 加载 HF 模型 %s" % p)
        proc = AutoProcessor.from_pretrained(p)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            p, dtype=torch.float16,
            device_map=("cuda:0" if torch.cuda.is_available() else "cpu"))
        model.eval()
        cls._HF[key] = (proc, model)
        return cls._HF[key]

    @staticmethod
    def _gen_hf(hf, prompt, pil_img, max_new_tokens):
        proc, model = hf
        messages = [{"role": "user", "content": [
            {"type": "image", "image": pil_img},
            {"type": "text", "text": prompt}]}]
        inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
        return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                 skip_special_tokens=True)[0]

    @staticmethod
    def _gen(clip, prompt, pil_img, max_new_tokens):
        t = torch.from_numpy(
            np.array(pil_img.convert("RGB")).astype(np.float32) / 255.0).unsqueeze(0)
        tokens = clip.tokenize(prompt, image=t, skip_template=False, system_prompt="")
        ids = clip.generate(tokens, do_sample=False, max_length=max_new_tokens,
                            temperature=0.3, top_k=64, top_p=0.95, min_p=0.05,
                            repetition_penalty=1.05, seed=None,
                            presence_penalty=0.0, mtp=True)
        return GemTextBrainRecognize._decode_generated(clip, ids)

    # ---- 几何 ----
    @staticmethod
    def _parse_boxes(raw, w0, h0):
        """解析 grounding 输出。

        快路径：完整闭合 JSON 直接解析。
        容错路径：int8 量化模型在长 JSON 末尾可能重复循环、输出被 max_length
        截断导致外层数组不闭合 —— 此时不依赖闭合，直接正则抽取所有四元组；
        坐标取整后去重，截断前的有效框全部救回。
        """
        import re as _re
        out, seen = [], set()

        def add(v):
            try:
                v = [float(x) for x in v]
            except Exception:
                return
            if max(v) > 1000.5:                      # 模型偶尔直接给像素
                x0, y0, x1, y1 = v
            else:
                x0, y0, x1, y1 = (v[0] / 1000.0 * w0, v[1] / 1000.0 * h0,
                                  v[2] / 1000.0 * w0, v[3] / 1000.0 * h0)
            x0, x1 = sorted((max(0.0, x0), min(float(w0), x1)))
            y0, y1 = sorted((max(0.0, y0), min(float(h0), y1)))
            if x1 - x0 < 3 or y1 - y0 < 3:
                return
            key = (round(x0), round(y0), round(x1), round(y1))
            if key in seen:                          # 模型重复输出的框只留一个
                return
            seen.add(key)
            out.append((x0, y0, x1, y1))

        m = _re.search(r"\[.*\]", str(raw), _re.S)
        if m:
            try:
                arr = json.loads(m.group(0))
                for b in arr:
                    if isinstance(b, (list, tuple)) and len(b) == 4:
                        add(b)
                if out:
                    return out
            except Exception:
                pass
        quad = _re.compile(
            r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,"
            r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")
        for q in quad.findall(str(raw)):
            add(q)
        return out

    @staticmethod
    def _edge_clipped(rgb, box, W, H, near=0.02, color_thr=30, line_frac=0.35):
        """贴边截断残片判定（扩框前的原始框）。

        某一侧距图像边界 ≤ near（短边比例，随分辨率等比，另设 8px 地板），且该
        边界线上、框的跨度内有超过 line_frac 的像素与局部背景色差 > color_thr，
        说明文字被图像边界切掉、字形不完整。这种块没有可修的完整字形，送修只会
        凭空造字，直接剔除。背景色取框四周向外环带的中位色，深浅字都适用。
        """
        x0, y0, x1, y1 = [int(v) for v in box]
        near_x, near_y = max(8.0, float(near) * W), max(8.0, float(near) * H)
        ring = []
        for rx0, ry0, rx1, ry1 in (
            (max(0, x0 - 8), max(0, y0 - 8), x0, min(H, y1 + 8)),
            (x1, max(0, y0 - 8), min(W, x1 + 8), min(H, y1 + 8)),
            (max(0, x0 - 8), max(0, y0 - 8), min(W, x1 + 8), y0),
            (max(0, x0 - 8), y1, min(W, x1 + 8), min(H, y1 + 8)),
        ):
            if rx1 > rx0 and ry1 > ry0:
                ring.append(rgb[ry0:ry1, rx0:rx1].reshape(-1, 3))
        if not ring:
            return (False, "")
        bgc = np.median(np.concatenate(ring), axis=0)
        ink = np.abs(rgb.astype(int) - bgc.astype(int)).max(axis=2) > color_thr
        checks = []
        if x0 <= near_x:
            checks.append(("L", x0, ink[max(0, y0):min(H, y1), 0].mean()))
        if W - x1 <= near_x:
            checks.append(("R", W - x1, ink[max(0, y0):min(H, y1), W - 1].mean()))
        if y0 <= near_y:
            checks.append(("T", y0, ink[0, max(0, x0):min(W, x1)].mean()))
        if H - y1 <= near_y:
            checks.append(("B", H - y1, ink[H - 1, max(0, x0):min(W, x1)].mean()))
        for name, dist, frac in checks:
            if frac >= line_frac:
                return (True, "%s边距%d 边界墨色%.2f" % (name, dist, frac))
        return (False, "")

    @staticmethod
    def _ink(bgr, box, thr=28):
        """框内墨迹掩膜：中值滤波当局部背景，差值超阈值算笔画。"""
        import cv2
        x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
        x1, y1 = int(box[2]), int(box[3])
        h, w = y1 - y0, x1 - x0
        if h < 5 or w < 5:
            return None
        g = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        k = 15
        if min(h, w) < k:
            k = max(3, (min(h, w) // 2) * 2 + 1)
        return cv2.absdiff(g, cv2.medianBlur(g, k)) > thr

    @staticmethod
    def _runs(proj, min_hit):
        runs, s, n = [], None, len(proj)
        for i, v in enumerate(proj):
            if v >= min_hit and s is None:
                s = i
            if s is not None and (i == n - 1 or proj[i + 1] < min_hit):
                runs.append(i - s + 1)
                s = None
        return runs

    @staticmethod
    def _glyph_w(bgr, box, fallback):
        """横排单字宽：闭运算合拢字内笔画后做列投影切字，取中位；越界退回字身。"""
        import cv2
        ink = GemTextBlocksVL._ink(bgr, box)
        fallback = float(fallback)
        if ink is None or fallback <= 0:
            return fallback
        h, w = ink.shape
        k = max(2, int(round(0.4 * fallback)))
        m = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, k), np.uint8))
        runs = GemTextBlocksVL._runs(m.sum(axis=0), max(2, h * 0.15))
        if not runs:
            return fallback
        med = float(np.median(runs))
        return med if 0.45 * fallback <= med <= 1.6 * fallback else fallback

    @staticmethod
    def _vglyph_h(bgr, box, fallback):
        """竖排单字高：闭运算合拢字内笔画后做行投影切字，取中位；越界退回字身。"""
        import cv2
        ink = GemTextBlocksVL._ink(bgr, box)
        fallback = float(fallback)
        if ink is None or fallback <= 0:
            return fallback
        h, w = ink.shape
        k = max(2, int(round(0.4 * fallback)))
        m = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, 1), np.uint8))
        runs = GemTextBlocksVL._runs(m.sum(axis=1), max(2, w * 0.15))
        if not runs:
            return fallback
        med = float(np.median(runs))
        return med if 0.45 * fallback <= med <= 1.6 * fallback else fallback

    @staticmethod
    def _ratio(box):
        w, h = box[2] - box[0], box[3] - box[1]
        return max(w, h) / max(1.0, min(w, h))

    @staticmethod
    def _area(box):
        return max(1.0, (box[2] - box[0]) * (box[3] - box[1]))

    @staticmethod
    def _xovl(a, b):
        ixx = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        return ixx / max(1.0, min(a[2] - a[0], b[2] - b[0])) if ixx > 0 else 0.0

    @staticmethod
    def _inter(b, p):
        return max(0.0, min(b[2], p[2]) - max(b[0], p[0])) * \
               max(0.0, min(b[3], p[3]) - max(b[1], p[1]))

    @staticmethod
    def _wall(a, b, bh_tol):
        return abs(a["gh"] - b["gh"]) > bh_tol * max(a["gh"], b["gh"])

    # ---- 联系表 + 横竖判定 ----
    def _orient(self, gen_fn, pil, boxes, prompt, max_new_tokens):
        from PIL import Image as _Img, ImageDraw as _Dr, ImageFont as _Ft
        CELL, COLS = 240, 5
        rows = (len(boxes) + COLS - 1) // COLS
        sheet = _Img.new("RGB", (COLS * CELL, rows * CELL), (250, 250, 250))
        ds = _Dr.Draw(sheet)
        try:
            fnt = _Ft.truetype("C:/Windows/Fonts/msyh.ttc", 20)
        except Exception:
            fnt = _Ft.load_default()
        for idx, b in enumerate(boxes):
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            crit = pil.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
            sc = min((CELL - 34) / crit.width, (CELL - 34) / crit.height)
            nw, nh = max(1, int(crit.width * sc)), max(1, int(crit.height * sc))
            r = crit.resize((nw, nh), _Img.LANCZOS)
            cx, cy = (idx % COLS) * CELL, (idx // COLS) * CELL
            sheet.paste(r, (cx + (CELL - nw) // 2, cy + 28 + (CELL - 28 - nh) // 2))
            ds.rectangle([cx, cy, cx + CELL - 1, cy + CELL - 1], outline=(200, 200, 200), width=2)
            ds.text((cx + 5, cy + 4), "L%02d" % idx, font=fnt, fill=(20, 20, 20))
        raw = gen_fn(prompt, sheet, max_new_tokens)
        import re as _re
        dirs = {}
        m = _re.search(r"\[.*\]", str(raw), _re.S)
        if m:
            try:
                for it in json.loads(m.group(0)):
                    dirs[int(it.get("id"))] = str(it.get("dir", "")).strip()
            except Exception:
                dirs = {}
        if not dirs:
            # 同样防截断：不依赖外层闭合，直接抽 {"id":..,"dir":".."} 对象
            obj = _re.compile(r'\{"id"\s*:\s*(\d+)\s*,\s*"dir"\s*:\s*"([^"]*)"\}')
            for i, d in obj.findall(str(raw)):
                dirs[int(i)] = d.strip()
        return dirs

    # ---- 扩框 ----
    def _room_y(self, a, allb, side, h0, bh_tol, gap):
        y0, y1 = a["xyxy"][1], a["xyxy"][3]
        lim = 0.0 if side == "up" else float(h0)
        for o in allb:
            if o["i"] in a["members"] or not self._wall(a, o, bh_tol):
                continue
            ox0, oy0, ox1, oy1 = o["xyxy"]
            if min(a["xyxy"][2], ox1) - max(a["xyxy"][0], ox0) <= 2:
                continue
            if side == "up" and oy1 <= y0 + 1:
                lim = max(lim, oy1 + gap)
            if side == "down" and oy0 >= y1 - 1:
                lim = min(lim, oy0 - gap)
        return max(0.0, (y0 - lim) if side == "up" else (lim - y1))

    def _room_x(self, a, allb, side, w0, bh_tol, gap):
        x0, x1 = a["xyxy"][0], a["xyxy"][2]
        lim = 0.0 if side == "left" else float(w0)
        for o in allb:
            if o["i"] in a["members"] or not self._wall(a, o, bh_tol):
                continue
            ox0, oy0, ox1, oy1 = o["xyxy"]
            if min(a["xyxy"][3], oy1) - max(a["xyxy"][1], oy0) <= 2:
                continue
            if side == "left" and ox1 <= x0 + 1:
                lim = max(lim, ox1 + gap)
            if side == "right" and ox0 >= x1 - 1:
                lim = min(lim, ox0 - gap)
        return max(0.0, (x0 - lim) if side == "left" else (lim - x1))

    @staticmethod
    def _absorb(blocks, bh_tol):
        again = True
        while again:
            again = False
            for i in range(len(blocks)):
                for j in range(i + 1, len(blocks)):
                    a, b = blocks[i], blocks[j]
                    ia = GemTextBlocksVL._inter(a["xyxy"], b["xyxy"])
                    if ia / GemTextBlocksVL._area(b["xyxy"]) < 0.70:
                        continue
                    if GemTextBlocksVL._wall(a, b, bh_tol):
                        continue
                    ax0, ay0, ax1, ay1 = a["xyxy"]; bx0, by0, bx1, by1 = b["xyxy"]
                    a["xyxy"] = [min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)]
                    a["gh"] = max(a["gh"], b["gh"])
                    a["members"] = sorted(set(a["members"]) | set(b["members"]))
                    a["dir"] = a["dir"] if a["dir"] == b["dir"] else "混"
                    if a.get("box0") and b.get("box0"):
                        a["box0"] = [min(a["box0"][0], b["box0"][0]), min(a["box0"][1], b["box0"][1]),
                                     max(a["box0"][2], b["box0"][2]), max(a["box0"][3], b["box0"][3])]
                    blocks.pop(j)
                    again = True
                    break
                if again:
                    break
        return blocks

    def _trim_contained(self, blocks, bh_tol):
        for _ in range(8):
            hit = False
            for a in blocks:
                for b in blocks:
                    if a is b or not self._wall(a, b, bh_tol):
                        continue
                    ax0, ay0, ax1, ay1 = a["xyxy"]; bx0, by0, bx1, by1 = b["xyxy"]
                    if min(ax1, bx1) - max(ax0, bx0) <= 2:
                        continue
                    floor_h = max(8.0, a["gh"] * 0.8)
                    if ay0 < by0 and ay1 > by1:                     # a 整个包住 b
                        if by0 - 1 - ay0 >= ay1 - (by1 + 1) and by0 - 1 - ay0 >= floor_h:
                            a["xyxy"] = [ax0, ay0, ax1, by0 - 1]; hit = True
                        elif ay1 - (by1 + 1) >= floor_h:
                            a["xyxy"] = [ax0, by1 + 1, ax1, ay1]; hit = True
                    elif ay0 <= by0 + 1 < ay1 <= by1 + 1:           # 从上方伸进
                        if by0 - 1 - ay0 >= floor_h:
                            a["xyxy"] = [ax0, ay0, ax1, by0 - 1]; hit = True
                    elif ay1 >= by1 - 1 >= ay0 > by0 - 1:           # 从下方伸进
                        if ay1 - (by1 + 1) >= floor_h:
                            a["xyxy"] = [ax0, by1 + 1, ax1, ay1]; hit = True
            if not hit:
                break
        return blocks

    @staticmethod
    def _fix_overlap(blocks):
        for _ in range(8):
            hit = False
            for i in range(len(blocks)):
                for j in range(i + 1, len(blocks)):
                    a, b = blocks[i], blocks[j]
                    ax0, ay0, ax1, ay1 = a["xyxy"]; bx0, by0, bx1, by1 = b["xyxy"]
                    ix = min(ax1, bx1) - max(ax0, bx0)
                    iy = min(ay1, by1) - max(ay0, by0)
                    if ix <= 0 or iy <= 0:
                        continue
                    if iy <= ix:
                        mid = (max(ay0, by0) + min(ay1, by1)) // 2
                        if ay0 < by0:
                            a["xyxy"] = [ax0, ay0, ax1, mid]; b["xyxy"] = [bx0, mid, bx1, by1]
                        else:
                            b["xyxy"] = [bx0, by0, bx1, mid]; a["xyxy"] = [ax0, mid, ax1, ay1]
                    else:
                        mid = (max(ax0, bx0) + min(ax1, bx1)) // 2
                        if ax0 < bx0:
                            a["xyxy"] = [ax0, ay0, mid, ay1]; b["xyxy"] = [mid, by0, bx1, by1]
                        else:
                            b["xyxy"] = [bx0, by0, mid, by1]; a["xyxy"] = [mid, ay0, ax1, ay1]
                    hit = True
            if not hit:
                break
        return blocks

    # 注意：签名顺序必须与 INPUT_TYPES 的 required 顺序一致
    def detect(self, image, clip_name, vl_backend, hf_model, prompt_ground, prompt_orient,
               zoom, max_bh,
               drop_big, drop_edge, bh_tol, y_gap_ratio, x_ovl, max_ratio, pad_expand,
               glyph_dual=True, merge_small=False, sm_glyph=15.0, sm_gap_r=5.0,
               sm_max_wh=500, outer_px=0,
               draw_preview=True, max_new_tokens=1400, clip=None):
        import cv2
        from PIL import Image as _Img, ImageDraw as _Dr, ImageFont as _Ft

        arr = image.detach().to(device="cpu", dtype=torch.float32).numpy()
        if arr.ndim == 3:
            arr = arr[None, ...]
        rgb = (arr[0] * 255.0).clip(0, 255).astype(np.uint8)
        h0, w0 = rgb.shape[:2]
        pil = _Img.fromarray(rgb)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        backend = "clip" if str(vl_backend).lower() != "hf" else "hf"
        if backend == "hf" and clip is not None:
            backend = "clip"          # 显式连了 CLIP 就尊重连线，不抢
        if backend == "hf":
            hf_pack = self._get_hf(hf_model)

            def gen_fn(prompt, image, mxt):
                return self._gen_hf(hf_pack, prompt, image, mxt)
        else:
            if clip is None:
                clip = self._get_clip(clip_name)

            def gen_fn(prompt, image, mxt):
                return self._gen(clip, prompt, image, mxt)
        print("[GemTextBlocksVL] backend=%s" % backend)

        # ① grounding
        zoom = max(1, int(zoom))
        src = pil.resize((w0 * zoom, h0 * zoom), _Img.LANCZOS) if zoom > 1 else pil
        raw1 = gen_fn(prompt_ground, src, int(max_new_tokens))
        px = self._parse_boxes(raw1, w0, h0)
        print(f"[GemTextBlocksVL] {w0}x{h0} zoom={zoom}x → {len(px)} 框")

        # 贴边截断残片：字形被图像边界切掉、不完整，剔除后不进后续流程
        edge_drops, kept = [], []
        for b in px:
            rb = [int(round(v)) for v in b]
            hit, why = self._edge_clipped(rgb, rb, w0, h0) if drop_edge else (False, "")
            if hit:
                edge_drops.append((rb, why))
            else:
                kept.append(b)
        for rb, why in edge_drops:
            print(f"  [VL] 贴边残片剔除 {rb} {why}")
        px = kept

        # ② 横竖判定 → 字身
        dirs = self._orient(gen_fn, pil, px, prompt_orient, min(int(max_new_tokens), 900)) if px else {}
        n_v = sum(1 for v in dirs.values() if v == "竖")
        n_n = sum(1 for v in dirs.values() if v == "无字")
        print(f"[GemTextBlocksVL] 方向判定 {len(dirs)}/{len(px)}：竖{n_v} 无字{n_n} 横{len(dirs) - n_v - n_n}")

        items = []
        for i, b in enumerate(px):
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            d = dirs.get(i, "")
            if d == "竖":
                gh, src_tag = float(x1 - x0), "字宽"
            else:
                gh = float(GemTextDetectGroups._glyph_h(bgr, x0, y0, x1, y1, fallback=y1 - y0))
                src_tag = "字高"
            drop = bool(drop_big and max_bh > 0 and gh > max_bh)
            items.append(dict(i=i, xyxy=[x0, y0, x1, y1], gh=round(gh, 1),
                              dir=d or "-", src=src_tag, drop=drop, members=[i]))
            if drop:
                print(f"  [VL] 剔 b{i:02d} {x0},{y0}→{x1},{y1} 字身{gh:.0f}({src_tag})")

        # ③ 去嵌套
        live = [dict(x) for x in items if not x["drop"]]
        dead = []
        for a in live:
            for p in live:
                if a is p or self._area(a["xyxy"]) > self._area(p["xyxy"]):
                    continue
                if self._inter(a["xyxy"], p["xyxy"]) / self._area(a["xyxy"]) >= 0.70:
                    dead.append(id(a))
                    break
        live = [a for a in live if id(a) not in dead]

        # ④ 合并：优先并字号最接近的一对
        while True:
            cands = []
            for i in range(len(live)):
                for j in range(i + 1, len(live)):
                    a, b = live[i], live[j]
                    if b["xyxy"][1] < a["xyxy"][1]:      # a 恒为上方块，gap 才是正数
                        a, b = b, a
                    gap = b["xyxy"][1] - a["xyxy"][3]
                    if gap > y_gap_ratio * max(a["gh"], b["gh"]):
                        continue
                    if self._wall(a, b, bh_tol) or self._xovl(a["xyxy"], b["xyxy"]) < x_ovl:
                        continue
                    cands.append((abs(a["gh"] - b["gh"]) / max(a["gh"], b["gh"]), gap, i, j))
            if not cands:
                break
            cands.sort()
            _, _, i, j = cands[0]
            a, b = live[i], live[j]
            if a["xyxy"][1] > b["xyxy"][1]:
                a, b = b, a
            a["xyxy"] = [min(a["xyxy"][0], b["xyxy"][0]), min(a["xyxy"][1], b["xyxy"][1]),
                         max(a["xyxy"][2], b["xyxy"][2]), max(a["xyxy"][3], b["xyxy"][3])]
            a["gh"] = max(a["gh"], b["gh"])
            a["members"] = sorted(set(a["members"]) | set(b["members"]))
            a["dir"] = a["dir"] if a["dir"] == b["dir"] else "混"
            live.pop(j)
        print(f"[GemTextBlocksVL] 合并后 {len(live)} 块")

        # ⑤ 裁让 → ⑥ 扩框（扩框前先留下原始并集框，报告与融合要用）
        for a in live:
            a["box0"] = list(a["xyxy"])
        if pad_expand:
            live = self._trim_contained(live, bh_tol)
            for _ in range(40):
                moved = False
                for a in sorted(live, key=lambda z: -self._ratio(z["xyxy"])):
                    if self._ratio(a["xyxy"]) <= max_ratio:
                        continue
                    x0, y0, x1, y1 = a["xyxy"]
                    w, h = x1 - x0, y1 - y0
                    if w >= h:
                        need = w / max_ratio - h
                        up = self._room_y(a, live + items, "up", h0, bh_tol, 3)
                        dn = self._room_y(a, live + items, "down", h0, bh_tol, 3)
                        if up + dn < 1:
                            continue
                        u = min(need * 0.5, up)
                        d = min(need - u, dn)
                        if u + d < need:
                            u = min(need - d, up)
                        if u + d <= 0:
                            continue
                        a["xyxy"] = [x0, max(0, int(y0 - u)), x1, min(h0, int(y1 + d) + 1)]
                    else:
                        need = h / max_ratio - w
                        lf = self._room_x(a, live + items, "left", w0, bh_tol, 3)
                        rt = self._room_x(a, live + items, "right", w0, bh_tol, 3)
                        if lf + rt < 1:
                            continue
                        l_ = min(need * 0.5, lf)
                        rr = min(need - l_, rt)
                        if l_ + rr < need:
                            l_ = min(need - rr, lf)
                        if l_ + rr <= 0:
                            continue
                        a["xyxy"] = [max(0, int(x0 - l_)), y0, min(w0, int(x1 + rr) + 1), y1]
                    moved = True
                live = self._absorb(live, bh_tol)
                if not moved:
                    break
            live = self._fix_overlap(live)

        # ⑦ 单字尺寸（双轨）：在成员的原始紧框上量“一个字”多大，再在成员间取中位。
        #    框宽/框高管版面，单字宽/单字高管字 —— 两者不能混，否则字号会被框尺寸带偏。
        raw_by_i = {x["i"]: x for x in items}

        def _measure(a):
            ms = [raw_by_i[m] for m in a.get("members", []) if m in raw_by_i]
            if not ms:
                return 0.0, float(a["gh"])
            if a["dir"] == "竖":
                ws = [float(m["xyxy"][2] - m["xyxy"][0]) for m in ms]
                hs = [self._vglyph_h(bgr, tuple(m["xyxy"]), m["gh"]) for m in ms]
            else:
                ws = [self._glyph_w(bgr, tuple(m["xyxy"]), m["gh"]) for m in ms]
                hs = [float(m["gh"]) for m in ms]
            return float(np.median(ws)), float(np.median(hs))

        if glyph_dual:
            for a in live:
                a["gw"], a["gh1"] = _measure(a)

        # ⑧ 小字融合：单字高都 < sm_glyph、相邻、并集宽高与比例都不越线 → 并集融合。
        #    动机：密集出版小字被 grounding 拆成一堆紧贴的碎框，各自都贴着字边，
        #    送修会被逐块重写；并成一块才是同一段版面文字。
        fuse_log = []
        if merge_small and glyph_dual and sm_glyph > 0:
            def _gap(a, b):
                aa, bb = a["xyxy"], b["xyxy"]
                gy = max(0, max(aa[1], bb[1]) - min(aa[3], bb[3]))
                gx = max(0, max(aa[0], bb[0]) - min(aa[2], bb[2]))
                return gx if a["dir"] == "竖" and b["dir"] == "竖" else gy

            while True:
                best = None
                for i in range(len(live)):
                    for j in range(i + 1, len(live)):
                        a, b = live[i], live[j]
                        if a["gh1"] >= sm_glyph or b["gh1"] >= sm_glyph:
                            continue
                        ux0, uy0 = min(a["xyxy"][0], b["xyxy"][0]), min(a["xyxy"][1], b["xyxy"][1])
                        ux1, uy1 = max(a["xyxy"][2], b["xyxy"][2]), max(a["xyxy"][3], b["xyxy"][3])
                        uw, uh = ux1 - ux0, uy1 - uy0
                        if uw > sm_max_wh or uh > sm_max_wh:
                            continue
                        if self._ratio([ux0, uy0, ux1, uy1]) > max_ratio:
                            continue
                        g = _gap(a, b)
                        if g > sm_gap_r * min(a["gh1"], b["gh1"]):
                            continue
                        if best is None or g < best[0]:
                            best = (g, i, j)
                if best is None:
                    break
                _, i, j = best
                a, b = live[i], live[j]
                fuse_log.append((tuple(a["members"]), tuple(b["members"])))
                a["xyxy"] = [min(a["xyxy"][0], b["xyxy"][0]), min(a["xyxy"][1], b["xyxy"][1]),
                             max(a["xyxy"][2], b["xyxy"][2]), max(a["xyxy"][3], b["xyxy"][3])]
                a["gh"] = max(a["gh"], b["gh"])
                a["members"] = sorted(set(a["members"]) | set(b["members"]))
                a["dir"] = a["dir"] if a["dir"] == b["dir"] else "混"
                if a.get("box0") and b.get("box0"):
                    a["box0"] = [min(a["box0"][0], b["box0"][0]), min(a["box0"][1], b["box0"][1]),
                                 max(a["box0"][2], b["box0"][2]), max(a["box0"][3], b["box0"][3])]
                live.pop(j)
                a["gw"], a["gh1"] = _measure(a)
            for ma, mb in fuse_log:
                print(f"  [VL] 小字融合 {ma} + {mb}")
            print(f"[GemTextBlocksVL] 小字融合 {len(fuse_log)} 次 → {len(live)} 块")

        # ⑨ 最终四周外扩：四边各 +outer_px；贴图边 clamp；邻居扩后相撞在原空隙中线交割。
        if outer_px > 0:
            px_n = int(outer_px)
            cand = {}
            for a in live:
                x0, y0, x1, y1 = a["xyxy"]
                cand[id(a)] = [max(0, x0 - px_n), max(0, y0 - px_n),
                               min(w0, x1 + px_n), min(h0, y1 + px_n)]
            for i in range(len(live)):
                for j in range(i + 1, len(live)):
                    a, b = live[i], live[j]
                    ca, cb = cand[id(a)], cand[id(b)]
                    ix = min(ca[2], cb[2]) - max(ca[0], cb[0])
                    iy = min(ca[3], cb[3]) - max(ca[1], cb[1])
                    if ix <= 0 or iy <= 0:
                        continue
                    if iy <= ix:
                        mid = (max(a["xyxy"][1], b["xyxy"][1]) + min(a["xyxy"][3], b["xyxy"][3])) // 2
                        if a["xyxy"][1] < b["xyxy"][1]:
                            ca[3], cb[1] = mid, mid
                        else:
                            cb[3], ca[1] = mid, mid
                    else:
                        mid = (max(a["xyxy"][0], b["xyxy"][0]) + min(a["xyxy"][2], b["xyxy"][2])) // 2
                        if a["xyxy"][0] < b["xyxy"][0]:
                            ca[2], cb[0] = mid, mid
                        else:
                            cb[2], ca[0] = mid, mid
            for a in live:
                a["xyxy"] = cand[id(a)]
                a["outer_px"] = px_n
            print(f"[GemTextBlocksVL] 最终四周外扩 {px_n}px")

        live.sort(key=lambda z: (z["xyxy"][1], z["xyxy"][0]))

        # ⑦ 输出
        blocks, rep = [], []
        for eb, why in edge_drops:
            rep.append("drop 贴边残片 %s %s" % (eb, why))
        for k, a in enumerate(live):
            x0, y0, x1, y1 = [int(v) for v in a["xyxy"]]
            w, h = x1 - x0, y1 - y0
            if w < 3 or h < 3:
                continue
            r_ = max(w, h) / max(1, min(w, h))
            blocks.append({
                "id": "g%02d" % len(blocks),
                "box": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                "bh": round(float(a["gh"]), 1),
                "xyxy": [x0, y0, x1, y1],
                "big_text": bool(max_bh > 0 and a["gh"] > max_bh),
                "text": "", "inject": "", "status": "detected",
                "src_w": int(w0), "src_h": int(h0),
                "member_ids": ["v%02d" % m for m in a["members"]],
                "dir": a["dir"],
                "glyph_src": a["src"],
                "gw": round(float(a.get("gw") or 0.0), 1),
                "gh1": round(float(a.get("gh1") or a["gh"]), 1),
                "box0": [int(v) for v in (a.get("box0") or a["xyxy"])],
                "outer_px": int(a.get("outer_px") or 0),
            })
            flag = "  超%.1f·交下游切" % max_ratio if r_ > max_ratio else ""
            rep.append("%s %dx%d r%.2f 字身%.0f(%s)[%s] 单字%dx%d%s"
                       % (blocks[-1]["id"], w, h, r_, a["gh"], a["src"], a["dir"],
                          int(blocks[-1]["gw"]), int(blocks[-1]["gh1"]), flag))
        if not blocks:
            rep = ["(VL 未产出任何块：检查提示词/zoom/clip_name)"]

        if draw_preview:
            prev = pil.copy()
            d = _Dr.Draw(prev)
            try:
                fnt = _Ft.truetype("C:/Windows/Fonts/msyh.ttc", 16)
            except Exception:
                fnt = _Ft.load_default()
            for b in blocks:
                x0, y0, x1, y1 = b["xyxy"]
                d.rectangle([x0, y0, x1, y1], outline=(0, 200, 0), width=2)
                d.text((x0 + 2, max(0, y0 - 16)), b["id"], font=fnt, fill=(0, 200, 0))
            prev_arr = np.array(prev)
        else:
            prev_arr = rgb
        print("[GemTextBlocksVL] 输出 %d 块" % len(blocks))
        return (blocks, torch.from_numpy(prev_arr.astype(np.float32) / 255.0).unsqueeze(0),
                "\n".join(rep))


class GemTextBlockFilter:
    """
    文字块拦截过滤（ItsGemTools）。

    把流水线里硬编码的 skip 规则参数化为节点 widget：
      - 空文本 / 长度不足
      - 命中存疑关键字（大小写不敏感）
      - 命中人工存疑块 id（整组任一成员命中即拦）
      - 问号占比超阈值
    输入块列表，输出通过 / 被拦两组，并附逐块判定报告。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "blocks": ("DETECT_GROUPS", {"tooltip": "上游检测/大脑阶段产出的块列表"}),
                "skip_keywords": ("STRING", {
                    "multiline": True,
                    "default": "同济导览,生就有,从大病,免费下载,商界,BUSINESS",
                    "tooltip": "存疑关键字，逗号或换行分隔；识别文本命中任一即拦截（大小写不敏感）。误拦正文时从这里删词，漏拦噪声词时加进去",
                }),
                "skip_ids": ("STRING", {
                    "default": "b13",
                    "tooltip": "人工存疑块 id（成员 id 或整组 id），逗号或换行分隔；成员命中即整组拦截。按上游报告里的 id 填写",
                }),
                "qmark_ratio": ("FLOAT", {
                    "default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "问号(看不清占位)占文本长度比例上限，超过即拦截。识别越模糊问号越多；调大放行更多存疑块，调小拦得更狠",
                }),
                "min_text_len": ("INT", {
                    "default": 1, "min": 0, "max": 64, "step": 1,
                    "tooltip": "文本最短长度，短于该值判为空文本拦截。标题/单字被误拦时调 0；标点碎片被放行时调大",
                }),
            }
        }

    RETURN_TYPES = ("DETECT_GROUPS", "DETECT_GROUPS", "STRING")
    RETURN_NAMES = ("ok_blocks", "skipped_blocks", "report")
    FUNCTION = "filter"
    CATEGORY = "ItsGemTools/text"

    @staticmethod
    def _split_tokens(s):
        return [t.strip() for t in str(s).replace("\n", ",").split(",") if t.strip()]

    def filter(self, blocks, skip_keywords, skip_ids, qmark_ratio, min_text_len):
        kws = self._split_tokens(skip_keywords)
        ids = set(self._split_tokens(skip_ids))
        qmark_ratio = float(qmark_ratio)
        min_text_len = int(min_text_len)

        seq = blocks if isinstance(blocks, (list, tuple)) else []
        ok, skipped, lines = [], [], []
        for raw in seq:
            blk = dict(raw) if isinstance(raw, dict) else {"text": str(raw)}
            text = (blk.get("text") or "").strip()
            reasons = []
            if len(text) < min_text_len:
                reasons.append("empty")
            low = text.lower()
            if any(k.lower() in low for k in kws):
                reasons.append("keyword")
            if any(m in ids for m in blk.get("member_ids", [])):
                reasons.append("id")
            if text and text.count("?") / len(text) > qmark_ratio:
                reasons.append("qmark")
            blk["status"] = "skip" if reasons else "brain_ok"
            blk["skip_reasons"] = reasons
            (skipped if reasons else ok).append(blk)
            lines.append(
                f"{blk.get('id', '?')}\t{blk['status']}\t"
                f"{','.join(reasons) or '-'}\t{text}"
            )

        report = "\n".join(lines) if lines else "(no blocks)"
        return (ok, skipped, report)


class GemTextBrainRecognize:
    """
    大脑：本地 Qwen3-VL 逐块识字（ItsGemTools）。

    复用 Comfy 基础 CLIP 链路：CLIPLoader 从 text_encoders 目录加载量化 text
    encoder（与手端 clip_name 同夹、可切换），逐块裁图送 CLIP 自回归转写；可挂
    GT 覆盖（识别文本含关键词则用核定文本注入手端）。回填块的 text / inject。
    """

    _CLIPS = {}
    DEFAULT_CLIP = "qwen3vl_8b_int8_convrot.safetensors"
    PROMPT = ("这是从印刷封面裁下的一组文字（可能含多行）。逐行逐字转写可见的中文、"
              "数字和字母，行与行之间用换行分隔；严格区分字母大小写，数字逐位转写；"
              "看不清就用 ? 占位，不要根据常识或常见词补全；只输出文字本身，不要解释。")

    @classmethod
    def INPUT_TYPES(cls):
        encoders = _gem_list_text_encoders()
        default_clip = cls.DEFAULT_CLIP if cls.DEFAULT_CLIP in encoders else (
            encoders[0] if encoders else cls.DEFAULT_CLIP)
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "源图（与 detect 同一张）"}),
                "blocks": ("DETECT_GROUPS", {"tooltip": "detect 产出的块列表"}),
                "clip_name": (encoders, {
                    "default": default_clip,
                    "tooltip": "识字 text encoder（text_encoders 目录，与手端 clip_name 同夹，可切换）；仅在未连线 CLIP 输入时生效"}),
                "prompt": ("STRING", {
                    "multiline": True, "default": cls.PROMPT,
                    "tooltip": "识字提示词；按块图逐字转写要求填写，可更换"}),
                "gt_map": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "GT 纠错表，每行 `关键词=>正确文本`；识别文本含关键词则用核定文本覆盖注入手端。留空不纠错"}),
                "max_new_tokens": ("INT", {
                    "default": 128, "min": 16, "max": 512,
                    "tooltip": "单块识字最大输出 token；多行目录块可调大，单行标题用默认即可"}),
                "recognize_scale": ("INT", {
                    "default": 4, "min": 1, "max": 8,
                    "tooltip": "裁块先放大倍数再送识字；小字放大后识别更准（1 为不放大）"}),
            },
            "optional": {
                "clip": ("CLIP", {"tooltip": "可选：外部 CLIPLoader 输出；连线后以此为准，忽略 clip_name"}),
            },
        }

    RETURN_TYPES = ("DETECT_GROUPS", "STRING")
    RETURN_NAMES = ("blocks", "report")
    FUNCTION = "recognize"
    CATEGORY = "ItsGemTools/text"

    @classmethod
    def _get_clip(cls, clip_name):
        key = str(clip_name)
        if key not in cls._CLIPS:
            mappings = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", None)
            if not isinstance(mappings, dict) or "CLIPLoader" not in mappings:
                raise RuntimeError("大脑识字缺少 Comfy 内置 CLIPLoader 节点")
            cls._CLIPS[key] = mappings["CLIPLoader"]().load_clip(
                clip_name, "qwen_image", "default")[0]
        return cls._CLIPS[key]

    @staticmethod
    def _parse_gt(s):
        out = []
        for line in str(s).splitlines():
            line = line.strip()
            if "=>" in line:
                kw, gt = line.split("=>", 1)
                if kw.strip():
                    out.append((kw.strip(), gt.strip()))
        return out

    @staticmethod
    def _decode_generated(clip, ids):
        text = clip.decode(ids)
        if "</think>" in text:  # 剥离 reasoning（与核心 TextGenerate 节点一致）
            text = text.split("</think>", 1)[1]
        return text.strip()

    def recognize(self, image, blocks, clip_name, prompt, gt_map, max_new_tokens,
                  recognize_scale=4, clip=None):
        if clip is None:
            clip = self._get_clip(clip_name)
        pil_full = Image.fromarray(
            (image[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8))
        gts = self._parse_gt(gt_map)

        out_blocks, lines = [], []
        for raw in blocks:
            blk = dict(raw)
            x0, y0, x1, y1 = blk["xyxy"]
            crop = pil_full.crop((x0, y0, x1, y1))
            if recognize_scale > 1:
                crop = crop.resize(
                    (crop.width * recognize_scale, crop.height * recognize_scale),
                    Image.LANCZOS)
            crop_t = torch.from_numpy(
                np.array(crop).astype(np.float32) / 255.0).unsqueeze(0)
            try:
                tokens = clip.tokenize(
                    prompt, image=crop_t, skip_template=False, system_prompt="")
                ids = clip.generate(
                    tokens, do_sample=False, max_length=max_new_tokens,
                    temperature=0.3, top_k=64, top_p=0.95, min_p=0.05,
                    repetition_penalty=1.05, seed=None,
                    presence_penalty=0.0, mtp=True)
                ans = self._decode_generated(clip, ids)
                ans = ans.strip().strip('"').strip("“”").strip()
                gt = next((g for kw, g in gts if kw in ans), None)
                blk["text"] = ans
                blk["inject"] = gt if gt else ans
                blk["status"] = "brain_ok"
                lines.append(f"{blk.get('id', '?')}\t{ans}\t=> {blk['inject']}")
            except Exception as e:
                blk["text"] = blk.get("text", "")
                blk["inject"] = blk.get("inject", "")
                blk["status"] = "brain_failed"
                blk["error"] = str(e)
                lines.append(f"{blk.get('id', '?')}\tbrain_failed\t{e}")
            out_blocks.append(blk)

        return (out_blocks, "\n".join(lines) or "(no blocks)")


class GemTextRestoreBatch:
    """
    手端：逐块 QwenImage2.1 重绘（ItsGemTools）。

    节点内循环切块放大，调用隔离管线 QwenRestorePipeline 在内存里流转现成 Comfy
    采样链；**不二次提交子工作流**，无后端调度死锁。修好块白底补零对齐成 batch。
    """

    _PIPELINE = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "源图（与 detect/brain 同一张）"}),
                "blocks": ("DETECT_GROUPS", {"tooltip": "brain 回填 inject 后的块列表"}),
                "scale": ("INT", {"default": 2, "min": 1, "max": 8,
                                  "tooltip": "切块先放大的倍数；字越小放大越多，过大易出伪影"}),
                "seed": ("INT", {"default": 42, "tooltip": "随机种子；固定种子便于复现同一张重绘结果"}),
                "steps": ("INT", {"default": 30, "min": 1, "max": 100,
                                  "tooltip": "采样步数；偏低字形不到位，偏高耗时且易过拟合，30 为文字修复稳妥值"}),
                "cfg": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 10.0,
                                  "tooltip": "提示词遵从度；越高越贴目标文字，过高笔画越硬越容易板结"}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0,
                                      "tooltip": "重绘强度；1.0 完全按目标文字重绘，调低会保留原图残笔（文字修复一般保持 1.0）"}),
                "sampler_name": (["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_sde",
                                  "ddim", "uni_pc"], {"default": "euler",
                                  "tooltip": "采样器；文字修复默认 euler，改其它采样器需自行对照字形"}),
                "scheduler": (["simple", "normal", "karras", "sgm_uniform", "beta",
                               "linear", "exponential", "cosine"], {"default": "simple",
                               "tooltip": "采样调度器；默认 simple，与锁定口径一致"}),
                "tile_megapixels": ("FLOAT", {"default": 3.6, "min": 0.5, "max": 8.0, "step": 0.1,
                                              "tooltip": "单切块像素上限（百万像素）；块越大切块越少、接缝越少，但显存占用越高"}),
                "overlap": ("INT", {"default": 256, "min": 0, "max": 512, "step": 16,
                                     "tooltip": "相邻切块重叠 px；重叠越大接缝越弱，显存/耗时略增"}),
                "keep_colors": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                          "tooltip": "缝合时保留原块色彩的强度；1.0 完全保留底色，调低更贴近重绘结果"}),
                "max_align_shift": ("INT", {"default": 64, "min": 0, "max": 256, "step": 1,
                                            "tooltip": "切块缝合配准允许的最大平移 px；对齐错位调大，正常保持 64"}),
                "clip_name": (_gem_list_text_encoders(), {
                    "default": CLIP_NAME,
                    "tooltip": "文本编码器(CLIP)下拉；仅在未连线 CLIP 输入时生效。画布上也可直接接 CLIPLoader 节点"}),
                "unet_name": (_gem_list_diffusion(), {
                    "default": UNET_NAME,
                    "tooltip": "底座扩散模型(UNET/MODEL)下拉；仅在未连线 MODEL 输入时生效"}),
                "vae_name": (_gem_list_vae(), {
                    "default": VAE_NAME,
                    "tooltip": "VAE 下拉；仅在未连线 VAE 输入时生效"}),
                "positive_prompt": ("STRING", {
                    "multiline": True, "default": CAPTION_STRONG,
                    "tooltip": "正向提示词（风格/恢复要求）；留空用内置默认。注入的目标文字由管线自动拼在末尾，无需手写具体文字"}),
                "instruction": ("STRING", {
                    "multiline": True, "default": ALIGN_INSTRUCTION,
                    "tooltip": "逐字对齐指令（追加在正向词末尾）；{inject} 占位替换为大脑识出的目标文字。留空则不追加该指令；擦除背景字时可改成纯擦除口径（如 Erase every character, leave only clean background.）且不带 {inject}"}),
                "negative_prompt": ("STRING", {
                    "multiline": True, "default": NEGATIVE,
                    "tooltip": "负向提示词；留空用内置默认。用于压制糊字/重影/错字/背景串色"}),
                # ---- 舒适区自适应（Qwen-Image-Edit）----
                # 默认全部关闭：保持旧流（固定 scale 倍率）行为不变，旧画布打开即等价。
                "comfort_fit": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "舒适区自适应：按块尺寸/行数/字高自动决定每块喂图像素（短边≥min_short、最长边≤max_long、字高≥min_glyph、面积≤tile_megapixels），不再用固定 scale 倍率。关闭=旧行为"}),
                "comfort_max_dim": ("INT", {"default": 1536, "min": 0, "max": 2048, "step": 32,
                    "tooltip": "最长边口径（px，0=关闭）：最长边不足该值才放大到该值、短边对齐 32（保证输出尺寸==输入尺寸、贴回零形变），已达标原样送。开启时优先于 min_short/min_glyph 那套判据；1536 为本轮文字修复实测值"}),
                "comfort_split": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "宽块拆段：单行块长宽比超过 max_ratio 时先沿长边拆成多段，每段只要求写自己那段字。必须开，否则超宽块会被内部切成多 tile 且每个 tile 仍被要求写整段字，导致字串行/整体偏移"}),
                "max_ratio": ("FLOAT", {"default": 3.7, "min": 1.05, "max": 8.0, "step": 0.05,
                    "tooltip": "单块长宽比上限（33:9 ≈ 3.7）。没超过就不切，超过才切，切到每段不超过它即止——不做二次精修；字数与字号都不参与这条规则"}),
                "split_overlap": ("INT", {"default": 0, "min": 0, "max": 128, "step": 2,
                    "tooltip": "相邻段的重叠 px。真实跑时刀口一定落在\"整列无墨\"的字缝上、不再重叠（重叠超过半个字距就会把前一个字切掉一截、inject 也会错位一个字符）；只有拿不到像素（离线单测）时才按字宽重叠兜底。默认 0"}),
                "min_short": ("INT", {"default": 512, "min": 128, "max": 2048, "step": 32,
                    "tooltip": "短边参考线 px；仅用于报告标注（低于它会标 short<512），不参与自动定尺。窄长条强行拉到 512 短边会把字放大到失真"}),
                "min_area": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 4.0, "step": 0.01,
                    "tooltip": "单块喂图面积下限（百万像素）；官方输出总像素下限 512²≈0.26MP，低于它笔画信息不够模型重画"}),
                "max_long": ("INT", {"default": 2048, "min": 512, "max": 4096, "step": 64,
                    "tooltip": "舒适区长边上限 px；超过 2K 档（2048）版式遵循度与字形稳定性下降"}),
                "min_glyph": ("INT", {"default": 64, "min": 8, "max": 512, "step": 8,
                    "tooltip": "单字高度目标 px；64 为及格线（VAE 16x 压缩后 4 个 latent 格），96 更稳"}),
                "max_upscale": ("FLOAT", {"default": 8.0, "min": 1.0, "max": 32.0, "step": 0.5,
                    "tooltip": "单块最大放大倍数；小字修复常用 4~8x，超过 8x 会把原图噪点/锯齿一起放大成伪影"}),
                "line_split": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "按行拆修（默认开）：块内有多行字时先按水平投影切成单行，每行单独重绘、各自按坐标贴回。块里字多字小时模型会把偏旁写成形近结构（实测“部”的右耳就写坏），拆成单行后同参数下字形明显更准。关=整块一次修（旧行为）"}),
                # ---- VL 现写完整提示词（qwen 二次识别修复流）----
                "use_vl_prompt": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "切片修复走 qwen 流（默认开）：每片先由 Qwen3-VL 看着放大切片现写完整修复提示词，再用该提示词重绘，替代旧的 inject 短文本。实测能修好“访”“部”等被旧字视觉先验带偏的字。关=沿用 positive/instruction 的 inject 口径"}),
                "vl_clip_name": (_gem_list_text_encoders(), {
                    "default": VL_CLIP_NAME,
                    "tooltip": "VL 识字模型（qwen 流 504，text_encoders 目录）；仅在未连线 vl_clip 时生效"}),
                "vl_max_length": ("INT", {"default": 300, "min": 64, "max": 1024,
                    "tooltip": "VL 现写提示词的最大 token 数（qwen 流 506 默认 300）"}),
            },
            "optional": {
                "clip": ("CLIP", {"tooltip": "可选：外部 CLIPLoader 输出；连线后以此为准，忽略 clip_name"}),
                "model": ("MODEL", {"tooltip": "可选：外部 UNETLoader 输出；连线后以此为准，忽略 unet_name"}),
                "vae": ("VAE", {"tooltip": "可选：外部 VAELoader 输出；连线后以此为准，忽略 vae_name"}),
                "vl_clip": ("CLIP", {"tooltip": "可选：外部 VL CLIPLoader 输出（qwen 流 504）；连线后以此为准，忽略 vl_clip_name"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "DETECT_GROUPS", "STRING", "IMAGE", "IMAGE")
    RETURN_NAMES = ("restored", "blocks", "report", "before_split", "after_split")
    FUNCTION = "restore_batch"
    CATEGORY = "ItsGemTools/text"

    @staticmethod
    def _pipeline():
        if GemTextRestoreBatch._PIPELINE is None:
            GemTextRestoreBatch._PIPELINE = QwenRestorePipeline()
        return GemTextRestoreBatch._PIPELINE

    @staticmethod
    def _ratio(xyxy):
        w = max(1, int(xyxy[2]) - int(xyxy[0]))
        h = max(1, int(xyxy[3]) - int(xyxy[1]))
        return max(w, h) / min(w, h)

    @staticmethod
    def _layout_key(blk, inject):
        """按块版式选布局提示键（合并块/竖排/混排）。

        - 混 / 无字：块里有条码、线条等非文字元素，只重画文字、其余不动
        - 竖：文字从上到下堆叠，保持竖排，不许转成横排
        - 多成员 / 多行（合并块）：保持行数与阅读顺序，不许并线、串行
        单行横排返回空串，沿用通用提示词。
        """
        d = str(blk.get("dir") or "")
        if d in ("混", "无字"):
            return "mix"
        if d == "竖":
            return "v"
        n_lines = str(inject).count("\n") + 1
        if n_lines > 1 or len(blk.get("member_ids") or []) > 1 or blk.get("merged_ids"):
            return "h_multi"
        return ""

    @staticmethod
    def _align_unit(box, bounds, unit=32, gray=None):
        """把切片段对齐到 unit 的整数倍（默认 32）：只向外扩，优先扩进无墨空白。

        为什么要在框层做：Qwen 这条链全程按 16 倍做 VAE 压缩、采样侧还要求 8/16/32
        的整数倍，片边长不是倍数时管线会在内部补零或重采样——构图被悄悄改了，回贴
        时也就对不上。这里把宽高各自向上取到 unit 倍数，多出来的像素按"该侧是否有
        墨"分发：先吃无墨的空白侧，避免为对齐而多包进邻行文字或图案。

        只扩不裁：保证新框完整覆盖原选区。图像本身容纳不下（已经贴边）时，多出的
        量挪到相反方向；两个方向都不够（图像尺寸本身小于 unit）才原样返回并标记
        clipped，由下游补零兜底。
        返回 (新框, info)；info 记录目标尺寸与四向扩出的像素。
        """
        x0, y0, x1, y1 = [int(round(float(v))) for v in box]
        W, H = int(bounds[0]), int(bounds[1])
        unit = max(2, int(unit))
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        aw = min(W, ((w + unit - 1) // unit) * unit)
        ah = min(H, ((h + unit - 1) // unit) * unit)

        def ink(ax0, ax1, ay0, ay1):
            if gray is None or ax1 <= ax0 or ay1 <= ay0:
                return 0.0
            ax0, ax1 = max(0, int(ax0)), min(W, int(ax1))
            ay0, ay1 = max(0, int(ay0)), min(H, int(ay1))
            if ax1 <= ax0 or ay1 <= ay0:
                return 0.0
            seg = gray[ay0:ay1, ax0:ax1].astype(np.float32)
            return float((np.abs(seg - float(np.median(seg))) > 18).mean())

        def alloc(need, room_lo, room_hi, lo_ink, hi_ink):
            """把 need 像素分到两侧：墨少的一侧优先，同墨时给空间大的一侧。"""
            if need <= 0:
                return 0, 0
            sides = []
            if room_lo > 0:
                sides.append((lo_ink, 0, room_lo))
            if room_hi > 0:
                sides.append((hi_ink, 1, room_hi))
            if not sides:
                return 0, 0
            sides.sort(key=lambda s: (s[0], -s[2]))
            a_lo = a_hi = 0
            left = need
            for _i, which, room in sides:
                if left <= 0:
                    break
                take = min(left, room)
                if which == 0:
                    a_lo += take
                else:
                    a_hi += take
                left -= take
            return a_lo, a_hi

        gx0 = gx1 = gy0 = gy1 = 0
        if aw > w:
            need = aw - w
            gx0, gx1 = alloc(need, x0, W - x1,
                             ink(x0 - min(need, x0), x0, y0, y1) if x0 > 0 else 1.0,
                             ink(x1, x1 + min(need, W - x1), y0, y1) if x1 < W else 1.0)
            x0, x1 = x0 - gx0, x1 + gx1
        if ah > h:
            need = ah - h
            gy0, gy1 = alloc(need, y0, H - y1,
                             ink(x0, x1, y0 - min(need, y0), y0) if y0 > 0 else 1.0,
                             ink(x0, x1, y1, y1 + min(need, H - y1)) if y1 < H else 1.0)
            y0, y1 = y0 - gy0, y1 + gy1

        info = {"unit": unit, "target": [aw, ah], "grow": [gx0 + gx1, gy0 + gy1],
                "grow4": [gx0, gy0, gx1, gy1],
                "clipped": bool(aw > w or ah > h) and (x1 - x0 < aw or y1 - y0 < ah)}
        return [x0, y0, x1, y1], info

    @staticmethod
    def _ink_ratio(gray, x0, x1, y0, y1, thr):
        """条带里"字色像素"的占比。灰度高于 thr 视为笔画（封面这类亮字压深底很稳）。"""
        if gray is None:
            return 0.0
        y0, y1 = max(0, int(y0)), min(int(gray.shape[0]), int(y1))
        x0, x1 = max(0, int(x0)), min(int(gray.shape[1]), int(x1))
        if y1 <= y0 or x1 <= x0:
            return 0.0
        band = gray[y0:y1, x0:x1]
        if band.size == 0:
            return 0.0
        return float((band >= thr).mean())

    @classmethod
    def _coalesce_for_ratio(cls, blocks, max_ratio):
        """单块扩不动、还超 3.7:1 时，允许跟同栏邻居**合并**来凑进舒适区。

        缘由（Gem 定）：一块一栏只有一两行字、天生很扁，四周又没有空白可扩，
        那就别硬切 —— 把它跟上下同一栏的邻居并成一块，比例自然就落回来了。

        约束（全部满足才合）：
          - 同一栏：水平重叠 ≥ 窄者 50%
          - 贴得近：垂直间隙 ≤ 1.5 × 字高（再远就是两个条目了）
          - 合并后真的 ≤ max_ratio，合了还不达标就不合（不能越合越糟）
          - 合并框里不能装着第三个块的中心（否则等于把中间那条吞了）
        一次只并一个邻居，并完再判，直到没有可并的为止。
        """
        out = [dict(b) for b in (blocks or [])]
        guard = 0
        while guard < 64:
            guard += 1
            merged_any = False
            for i, a in enumerate(out):
                if a.get("status") == "skip":
                    continue
                if cls._ratio(a["xyxy"]) <= max_ratio + 1e-6:
                    continue
                ax0, ay0, ax1, ay1 = [int(v) for v in a["xyxy"]]
                # 间隙参考量取"字高"和"块短边"的较大者：单行小字的块高只有十几像素，
                # 用它算 1.5 倍缝隙太紧（实测 26px 缝就判成两个条目），而这条缝里其实没别的东西。
                ref = max(float(a.get("bh") or 0.0), float(min(ax1 - ax0, ay1 - ay0)))
                best = None
                for j, b in enumerate(out):
                    if i == j or b.get("status") == "skip":
                        continue
                    bx0, by0, bx1, by1 = [int(v) for v in b["xyxy"]]
                    ov = min(ax1, bx1) - max(ax0, bx0)
                    if ov < 0.5 * min(ax1 - ax0, bx1 - bx0):
                        continue
                    gap_y = max(by0 - ay1, ay0 - by1)
                    if gap_y > 1.5 * ref:
                        continue
                    box = [min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)]
                    if cls._ratio(box) > max_ratio + 1e-6:
                        continue
                    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
                    ok = True
                    for k, c in enumerate(out):
                        if k in (i, j) or c.get("status") == "skip":
                            continue
                        ox0, oy0, ox1, oy1 = [int(v) for v in c["xyxy"]]
                        if box[0] <= (ox0 + ox1) / 2.0 <= box[2] and box[1] <= (oy0 + oy1) / 2.0 <= box[3]:
                            ok = False
                            break
                    if not ok:
                        continue
                    score = (gap_y, abs((by0 + by1) - (ay0 + ay1)))
                    if best is None or score < best[0]:
                        best = (score, j, box)
                if best is None:
                    continue
                _, j, box = best
                b = out[j]
                if int(b["xyxy"][1]) < ay0:      # b 在上方：文字按上→下拼
                    a["text"] = (b.get("text") or "") + (a.get("text") or "")
                    a["inject"] = (b.get("inject") or "") + (a.get("inject") or "")
                else:
                    a["text"] = (a.get("text") or "") + (b.get("text") or "")
                    a["inject"] = (a.get("inject") or "") + (b.get("inject") or "")
                a["xyxy"] = box
                a["bh"] = max(float(a.get("bh") or 0), float(b.get("bh") or 0))
                a["merged_ids"] = list(a.get("merged_ids") or []) + [b.get("id")]
                a["member_ids"] = list(a.get("member_ids") or []) + list(b.get("member_ids") or [])
                out.pop(j)
                merged_any = True
                break
            if not merged_any:
                break
        return out

    @classmethod
    def _expand_box(cls, blk, others, max_ratio, bounds, gray=None, cap=2.4, rgb=None):
        """为"进舒适区"扩大选区：比例超线时先往空白里扩，扩到不超线就不切。

        - 只沿短边方向扩（扁块上下扩、竖块左右扩），不往长边方向贪吃邻栏
        - 不踩别的文字：① 用其它块的 xyxy 当障碍并留 0.3×字高的缝；
          ② 用像素再确认一遍 —— 逐 4px 往外走，碰到"有字的条带"立刻停
          （大字块在检测阶段就被剔掉了、不在 others 里，这条像素判据才是关键保险）
        - 短边最多扩到原来的 cap(2.4) 倍。原先 1.6 倍太紧：21px 高的单行小字
          最多扩到 34px，够不到 3.7 线所需的 44px，明明上方是整片空白也被迫超线。
          真正防"吞整片版面"的是上面那条"碰到字就停"，cap 只是兜底上限。
        返回 (新 box, 实际扩了多少像素)。扩不满也没关系，剩下的交给切分。
        """
        x0, y0, x1, y1 = [int(round(float(v))) for v in blk["xyxy"]]
        w, h = x1 - x0, y1 - y0
        W, H = int(bounds[0]), int(bounds[1])
        if w <= 0 or h <= 0:
            return (x0, y0, x1, y1), 0
        long_, short_ = max(w, h), min(w, h)
        if long_ <= max_ratio * short_ + 1e-6:
            return (x0, y0, x1, y1), 0
        need = int(math.ceil(long_ / max_ratio))
        target = min(need, int(round(short_ * cap)))
        grow = target - short_
        if grow <= 0:
            return (x0, y0, x1, y1), 0

        gap = max(2, int(round(0.3 * float(blk.get("bh") or 16))))
        vertical = w >= h          # 扁块 → 上下扩；竖块 → 左右扩
        up_room = y0 if vertical else x0
        dn_room = (H - y1) if vertical else (W - x1)
        for o in (others or []):
            if o is blk or o.get("id") == blk.get("id"):
                continue
            try:
                ox0, oy0, ox1, oy1 = [int(round(float(v))) for v in o["xyxy"]]
            except Exception:
                continue
            if vertical:
                if ox1 <= x0 or ox0 >= x1:
                    continue
                if oy1 <= y0:
                    up_room = min(up_room, y0 - oy1 - gap)
                elif oy0 >= y1:
                    dn_room = min(dn_room, oy0 - y1 - gap)
            else:
                if oy1 <= y0 or oy0 >= y1:
                    continue
                if ox1 <= x0:
                    up_room = min(up_room, x0 - ox1 - gap)
                elif ox0 >= x1:
                    dn_room = min(dn_room, ox0 - x1 - gap)
        up_room, dn_room = max(0, int(up_room)), max(0, int(dn_room))

        # 判"这一条上有没有东西"：优先用**彩色差**，不能只看灰度。
        # 实测商界封面：红字 L≈90、蓝底 L≈86，灰度差只有 4，任何阈值都分不开，
        # 于是红刊头被当成空白扩了进来。彩色差在同一位置是 160，一眼可分。
        bg_rgb = bg_g = None
        if rgb is not None:
            ir = rgb[y0:y1, x0:x1]
            if ir.size:
                bg_rgb = np.median(ir.reshape(-1, ir.shape[-1]), axis=0)
        if gray is not None:
            inner = gray[y0:y1, x0:x1]
            if inner.size:
                bg_g = float(np.median(inner))

        def busy(a0, a1, horizontal):
            """这一条"不像背景"的像素占比。horizontal=True 表示取一横行。"""
            if horizontal:
                sl_rgb = rgb[a0:a1, x0:x1] if rgb is not None else None
                sl_g = gray[a0:a1, x0:x1] if gray is not None else None
            else:
                sl_rgb = rgb[y0:y1, a0:a1] if rgb is not None else None
                sl_g = gray[y0:y1, a0:a1] if gray is not None else None
            if sl_rgb is not None and bg_rgb is not None and sl_rgb.size:
                d = np.abs(sl_rgb - bg_rgb).max(axis=-1)
                return float((d > 45).mean())
            if sl_g is not None and bg_g is not None and sl_g.size:
                return float((np.abs(sl_g - bg_g) > 20).mean())
            return 0.0

        up_ok = dn_ok = 0
        for k in range(4, max(up_room, dn_room) + 1, 4):
            if k <= up_room and (gray is not None or rgb is not None):
                if vertical:
                    a0, a1 = y0 - k, y0 - k + 4
                    probe = busy(a0, a1, True)
                else:
                    a0, a1 = x0 - k, x0 - k + 4
                    probe = busy(a0, a1, False)
                if probe <= 0.15:
                    up_ok = k
                else:
                    up_room = up_ok          # 碰到字/图案就封顶，后面的不再试
            if k <= dn_room and (gray is not None or rgb is not None):
                if vertical:
                    b0_, b1_ = y1 + k - 4, y1 + k
                    probe = busy(b0_, b1_, True)
                else:
                    b0_, b1_ = x1 + k - 4, x1 + k
                    probe = busy(b0_, b1_, False)
                if probe <= 0.15:
                    dn_ok = k
                else:
                    dn_room = dn_ok
            if up_ok >= grow and dn_ok >= grow:
                break

        half = int(math.ceil(grow / 2.0))
        take_up = min(up_ok, half)
        take_dn = min(dn_ok, grow - take_up)
        if take_up + take_dn < grow:
            take_up = min(up_ok, grow - take_dn)
        total = min(grow, take_up + take_dn)
        if total <= 0:
            return (x0, y0, x1, y1), 0
        if vertical:
            ny0, ny1 = y0 - take_up, y1 + (total - take_up)
            return (x0, ny0, x1, ny1), total
        nx0, nx1 = x0 - take_up, x1 + (total - take_up)
        return (nx0, y0, nx1, y1), total

    @classmethod
    def _split_block(cls, blk, txt, max_ratio, overlap_px, gray=None,
                     others=None, bounds=None, rgb=None):
        """把长宽比超过 max_ratio 的块沿长边拆成若干子段。

        为什么必须拆：Qwen-Image-Edit 内部按 ~1.6 比例把超宽块切成多 tile，而每个
        tile 仍拿到同一段完整 inject，模型会在每个 tile 里把整段字重写一遍 —— 这是
        "字串行/整体偏移"的机制性来源。拆开后每个子段只写自己那段字。

        - 子段 xyxy 仍在原图坐标系，PasteBack 可直接按坐标贴回。
        - 相邻子段在原图上重叠约 0.35 个字宽，让切边处的字完整出现在两段里；
          两段都写完整该字，贴回时靠羽化掩膜自然混合，不会出现半字。
        - 段宽（含两侧重叠）被上界 max_ratio × 段框高 约束，保证送进模型后
          内部仍然是单 tile。
        - 现行规则（Gem 定）：**比例只要不超 33:9（≈3.7）就不切**，超了才切，
          切到每段都不超 33:9 即止，不追求切成 1:1，也不做二次精修。
          字数与字号都不参与这条规则 —— 按字数卡段数会把长条切成一堆 2~3 字的碎块，
          每块放大到上限（8×）仍凑不够 0.25MP，等于把糊图交给模型。
          实测同一张 768×1024 封面：按字数卡（旧）切出 125 段、114 段面积不足；
          按 33:9（新）只切出十来段，且每段都够面积。
        - 多行文本按"逐行同比例切片"处理，切完再按换行拼回，行结构不丢。
        - 切不出字的子段置 skip：不重绘、保留原像素，避免空 inject 把字抹掉。
        """
        x0, y0, x1, y1 = [int(round(float(v))) for v in blk["xyxy"]]
        grew = 0
        # 向舒适区调整有两条路：① 把选区往外扩到空白里（不增字、不重写内容）；
        # ② 实在扩不动才拆。这里先走 ①，扩到比例达标就整块原样送进去。
        if others is not None and bounds is not None:
            (x0, y0, x1, y1), grew = cls._expand_box(
                blk, others, max_ratio, bounds, gray, rgb=rgb)
        w, h = x1 - x0, y1 - y0
        txt = str(txt or "")
        if w <= 0 or h <= 0 or not txt:
            b0 = dict(blk)
            b0["xyxy"] = [x0, y0, x1, y1]
            return [(b0, (x0, y0, x1, y1), txt)]

        lines = txt.split("\n")
        ratio = max(w, h) / min(w, h)
        # 规则只有一条：比例没超过 max_ratio（默认 33:9 ≈ 3.7）就不动它，不做二次调整。
        # 字数与字号都不参与判断 —— 上一版按字数卡段数，把长条切成一堆两三个字的碎块，
        # 每块放大到上限仍凑不够面积，等于把糊图交给模型。
        if ratio <= max_ratio:
            b0 = dict(blk)
            b0["xyxy"] = [x0, y0, x1, y1]
            if grew:
                b0["expand_px"] = int(grew)   # 为了进舒适区往外扩了多少（明细里可查）
                b0["ratio_after_expand"] = round(ratio, 2)
            return [(b0, (x0, y0, x1, y1), txt)]

        horizontal = w >= h
        # 长边太短的块不切：财新钞票上那串"50000"是 132×35、比例 3.77 刚过线，
        # 切下去就成了"K00" + "00" 两片，一串数字被劈开、inject 也对不齐，两片都更糊。
        # 这种模糊的根子是源头像素不够，不是切分能解决的 —— 整块送，接受它贴着比例线。
        if max(w, h) < 320:
            b0 = dict(blk)
            b0["xyxy"] = [x0, y0, x1, y1]
            b0["no_split_small"] = True
            return [(b0, (x0, y0, x1, y1), txt)]

        span = float(w if horizontal else h)   # 切分方向长度
        frame = float(h if horizontal else w)  # 段框垂直方向尺寸
        # 字高只用来算切边重叠（0.35 个字），不用字数反推，也不影响段数
        glyph = (frame / max(1, len(lines))) if horizontal else frame
        glyph = max(1.0, glyph)
        # 刀口保证落在"整列无墨"的字间空隙上，这种位置本来就没有字可被切断，
        # 因此不需要重叠。重叠一旦大于半个字距，就会把前一个字的笔画切进后一段，
        # inject 也会因此错位一个字符（实测 "Caixin|n Weekly" 就是这么来的）。
        # 只有拿不到像素（灰度为空，离线单测）时才退回"按字宽重叠"。
        ov = 0.0 if gray is not None else max(float(overlap_px), float(round(glyph * 0.35)))
        denom = max_ratio * frame - 2.0 * ov
        # 段数只由"每段不超过 max_ratio"决定；24 只是防爆的硬顶，不是内容规则
        n = int(math.ceil(span / denom)) if denom > 1e-6 else 2
        n = max(2, min(n, 24))
        step = span / n

        # 刀口先吸附到"字与字之间的空隙"：均分切点常常落在某个字的笔画上，会把一个字
        # 腰斩成两半（两段都没法正确识别）。在均分点附近找一个字间距最大（墨迹最少）的列
        # 作为刀口，就能保证每个字完整地属于其中一段。
        # 第二级：把均分刀口吸附到"字间空隙"，然后检查每段比例；有段超线就把段数 +1
        # 重新均分再吸附（而不是在长段中间硬补一刀，那样会切出一大一小两种段）。
        bounds = [0.0, span]
        single_space = (len(lines) == 1 and " " in lines[0])
        for _ in range(8):
            step = span / n
            # 刀口能偏移多少还不至于让某段超线：段宽 = step + 2×重叠，余量就是差值。
            # 不设这条上限时，吸附本身把段拉宽，反而触发 n+1，切出更多碎段。
            allow = max_ratio * frame - (step + 2.0 * ov)
            win = max(0.0, min(allow, step * 0.35, max(1.0, glyph) * 1.1))
            snapped = cls._snap_cuts([i * step for i in range(1, n)], gray,
                                     (x0, y0, x1, y1), span, horizontal, win)
            cuts = [c for c, ok in snapped if ok]
            dropped = sum(1 for _, ok in snapped if not ok)
            if single_space and win > 0:
                # 英文/编号这类单行，切进单词中间会让 inject 断成半个词，模型重写会出错。
                # 有空格就把刀口吸附到最近的空格上（等宽近似，只用于找空格位置）。
                ln = lines[0]
                sp = [(i + 0.5) / len(ln) * span for i, c in enumerate(ln) if c == " "]
                if sp:
                    near = []
                    for t in cuts:
                        d = [abs(v - t) for v in sp]
                        near.append(sp[int(d.index(min(d)))] if min(d) <= win * 1.5 else t)
                    cuts = near
            # 再把刀口对齐到"字符边界"（等宽近似）：像素切口与 inject 的字符切点必须
            # 落在同一个位置，否则会出现"像素切在 W 前、inject 却从 n 开始"的错位。
            ref = max(lines, key=len) if lines else ""
            if ref and len(ref) >= 2:
                kn = len(ref)
                cuts = [min(span - 1.0, max(1.0, round(c / span * kn) * span / kn))
                        for c in cuts]
            bounds = [0.0] + list(cuts) + [span]
            over = False
            for k in range(len(bounds) - 1):
                a, b = max(0.0, bounds[k] - ov), min(span, bounds[k + 1] + ov)
                if b - a > max_ratio * frame + 1e-6:
                    over = True
                    break
            if not over or n >= 24:
                break
            if dropped:
                # 没有字间空隙就别硬切：再加段也是在字身上动刀。
                # 宁可让这一段超线（内部会退化成多 tile），也不切开任何一个字。
                break
            n += 1
        _super = (len(bounds) == 2
                  and max(w, h) / max(1.0, min(w, h)) > max_ratio + 1e-6)
        out = []
        for i in range(len(bounds) - 1):
            a = max(0.0, bounds[i] - ov)
            b = min(span, bounds[i + 1] + ov)
            lo, hi = int(round(a)), int(round(b))
            if hi - lo < 2:
                continue
            if horizontal:
                box = (x0 + lo, y0, x0 + hi, y1)
            else:
                box = (x0, y0 + lo, x1, y0 + hi)
            piece = cls._slice_lines(lines, a, b, span)
            sub = dict(blk)
            sub["id"] = f"{blk.get('id', 'x')}-{i + 1}"
            sub["parent_id"] = blk.get("id")
            sub["xyxy"] = list(box)
            sub["inject"] = piece
            if not piece:
                sub["status"] = "skip"  # 这段里压根没字，保留原像素
            if _super:
                # 块内找不到字间空隙，没切：超线但保字完整（明细里会单独报）
                sub["over_ratio_nocut"] = True
            out.append((sub, box, piece))
        return out

    @classmethod
    def _split_rows(cls, blk, txt, box, gray, pad=4, min_band=6,
                    gap=3, thr=18, frac=0.12):
        """多行块按水平投影切成单行（line_split 的实体）。

        为什么拆：整块送模型时块内字多、单字占的像素少，字形先验很弱，偏旁会被写成
        形近结构（实测"专访法国经济财政部长"的"部"，右耳被写成一段没有横折的弯钩）。
        拆成单行后每行只写自己那行字，同参数下字形回到标准，且行框仍在原图坐标，
        PasteBack 照旧按坐标贴回，对齐不变。

        - 只在检出 ≥2 行时拆；单行块原样返回，行为与旧流完全一致。
        - 行框上下留 pad、左右收到该行墨迹范围（±2），避免把邻近行或空白带进来。
        - 字数与行数对上就直接一行一段；对不上按纵向比例切 inject（老规则）。
        """
        x0, y0, x1, y1 = [int(round(float(v))) for v in box]
        if gray is None or x1 - x0 < 8 or y1 - y0 < 8:
            return [(blk, (x0, y0, x1, y1), txt)]
        # 只拆横排块：竖排/方形块（宽 ≤ 高）没有"行"可言，竖排字被切会直接写乱
        if (x1 - x0) <= (y1 - y0):
            return [(blk, (x0, y0, x1, y1), txt)]
        inner = gray[y0:y1, x0:x1]
        bg = float(np.median(inner))
        mask = inner > bg + float(thr)
        proj = mask.sum(axis=1)
        th = max(2, int(inner.shape[1] * float(frac)))
        on = proj > th
        bands, s = [], None
        for y, v in enumerate(on):
            if v and s is None:
                s = y
            elif not v and s is not None:
                bands.append([s, y])
                s = None
        if s is not None:
            bands.append([s, len(on)])
        merged = []
        for b in bands:
            if merged and b[0] - merged[-1][1] <= gap:
                merged[-1][1] = b[1]
            else:
                merged.append(list(b))
        bands = [b for b in merged if b[1] - b[0] >= min_band]
        # 相邻带若还重叠（阈值偏低把行间空隙也算进文字），用两带之间投影最低处硬分界，
        # 否则行框会互相伸进邻行。
        for i in range(len(bands) - 1):
            if bands[i][1] > bands[i + 1][0]:
                lo, hi = int(bands[i + 1][0]), int(bands[i][1])
                mid = lo + int(np.argmin(proj[lo:hi + 1]))
                bands[i][1] = mid
                bands[i + 1][0] = min(hi, mid + 1)
        if len(bands) < 2:
            return [(blk, (x0, y0, x1, y1), txt)]
        lines = str(txt or "").split("\n")
        # 行数与识出的文本行数必须一一对上，否则宁可整块修：
        # 按纵向比例硬切 inject 会切出半行字（实测刊号块被切成 "02/总第/发/SS/7"）。
        if len(lines) != len(bands):
            return [(blk, (x0, y0, x1, y1), txt)]
        # pad 不能吃掉行间距的一半以上，否则行框会伸进邻行，模型看到两行拼在一起
        # 又按两行重排，结果整行糊掉（实测 g01 第二行就是这样被修糊的）。
        if len(bands) >= 2:
            gaps = [bands[i + 1][0] - bands[i][1] for i in range(len(bands) - 1)]
            pad = max(1, min(int(pad), int(min(gaps) // 2) if gaps else int(pad)))
        h = float(y1 - y0)
        n = len(bands)
        out = []
        for i, (a, b) in enumerate(bands):
            ry0 = max(y0, y0 + a - pad)
            ry1 = min(y1, y0 + b + pad)
            cols = np.where(mask[a:b].any(axis=0))[0] if b > a else np.array([])
            if cols.size:
                rx0 = max(x0, x0 + int(cols[0]) - 2)
                rx1 = min(x1, x0 + int(cols[-1]) + 3)
            else:
                rx0, rx1 = x0, x1
            piece = lines[i] if len(lines) == n else cls._slice_lines(lines, float(a), float(b), h)
            sub = dict(blk)
            bid = blk.get("id", "x")
            sub["id"] = "%s-r%d" % (bid, i)
            sub["parent_id"] = bid
            sub["row_parent"] = bid
            sub["xyxy"] = [int(rx0), int(ry0), int(rx1), int(ry1)]
            sub["inject"] = piece
            sub["bh"] = int(b - a)
            if not piece:
                sub["status"] = "skip"
            out.append((sub, (int(rx0), int(ry0), int(rx1), int(ry1)), piece))
        return out

    @staticmethod
    def _snap_cuts(cuts, gray, box_xyxy, span, horizontal, win):
        """把 [0,span] 上的刀口吸附到邻近的"墨迹最少列"（字间空隙）。

        gray 为空时原样返回（离线单测/无图场景走这条）。窗口只取刀口附近 ±win，
        避免把刀口甩到很远的空白处导致段宽不均。
        """
        if gray is None or not cuts:
            return [(float(c), True) for c in cuts]
        x0, y0, x1, y1 = box_xyxy
        inner = gray[y0:y1, x0:x1]
        if inner.size < 4:
            return [(float(c), True) for c in cuts]
        out = []
        for t in cuts:
            lo = max(0, int(math.floor(t - win)))
            hi = min(int(span), int(math.ceil(t + win)))
            if hi - lo < 3:
                out.append((float(t), False))
                continue
            # 用 max 而不是 sum：块里各行的长度不一样（比如第 2 行比第 1 行短、左边留空），
            # 那个"只有一行有字"的列 sum 起来能量很低，会被错误当成字缝，导致刀口滑到
            # 块的左半空白里、切出一大一小两段。取 max 表示"这一列在任何一行上有没有字"。
            if horizontal:
                patch = gray[y0:y1, x0 + lo:x0 + hi]
                e = patch.max(axis=0) if patch.ndim == 2 else patch.max(axis=(0, 2))
            else:
                patch = gray[y0 + lo:y0 + hi, x0:x1]
                e = patch.max(axis=1) if patch.ndim == 2 else patch.max(axis=(1, 2))
            if e.size < 3:
                out.append((float(t), False))
                continue
            e = np.convolve(e.astype(np.float64), np.ones(3) / 3.0, mode="same")
            # "整列无墨"才算字间空隙：这一列的最亮像素都没到字色的 35% 处，
            # 说明这一列上没有任何笔画穿过。只有这样的列才允许下刀 —— 否则宁可
            # 这一块不切（超线认了），也不能把某个字切成两半，那会直接毁掉识别。
            bg = float(np.percentile(inner, 20))
            fg = float(np.percentile(inner, 95))
            thr_gap = bg + 0.35 * max(0.0, fg - bg)
            cand = np.where(e <= thr_gap)[0]
            if cand.size == 0:
                out.append((float(t), False))
                continue
            tgt = int(round(t - lo))
            best = int(cand[int(np.argmin(np.abs(cand - tgt)))])
            out.append((float(lo + best), True))
        return out

    @staticmethod
    def _slice_lines(lines, a, b, span):
        """按 [a,b] 在整段 span 上的相对位置，从每一行里取对应字符。"""
        parts = []
        for ln in lines:
            ln_len = len(ln)
            if ln_len == 0:
                continue
            i0 = max(0, int(math.floor(a / span * ln_len)))
            i1 = min(ln_len, max(i0 + 1, int(math.ceil(b / span * ln_len))))
            seg = ln[i0:i1]
            if seg:
                parts.append(seg)
        return "\n".join(parts)

    @staticmethod
    def _comfort_fit(size, inject, min_short, min_area, max_long, min_glyph,
                     max_upscale, tile_mp, glyph_px=None, max_dim=0):
        """算出这一块该喂多少像素，使落进 Qwen-Image-Edit 舒适区。

        约束：单字高 ≥ min_glyph、面积 ≥ min_area、长边 ≤ max_long、
        面积 ≤ tile_megapixels（保证内部不切 tile）、放大倍数 ≤ max_upscale。
        短边只做报告标注：窄长条硬拉 512 短边会把字放大到失真，字高才是关键判据。

        max_dim > 0 时切到“最长边口径”：最长边不足 max_dim 才放大到 max_dim，
        短边按 32 倍数对齐（保证输出尺寸==输入尺寸、贴回零形变）；已达标原样送。
        这条路径不看 min_glyph/min_area（小字块的放大由最长边直接兜住）。
        """
        w, h = int(size[0]), int(size[1])
        if w <= 0 or h <= 0:
            return {"k": 1.0, "w": max(1, w), "h": max(1, h),
                    "megapixels": 0.0, "warn": "empty"}
        if max_dim and int(max_dim) > 0:
            target = int(max_dim)
            long_ = max(w, h)
            warn = []
            if long_ >= target:
                tw, th = w, h
                warn.append("maxdim:nomove")
            else:
                k = target / float(long_)
                if w >= h:
                    tw = target
                    th = max(32, int(round(h * k / 32.0)) * 32)
                else:
                    th = target
                    tw = max(32, int(round(w * k / 32.0)) * 32)
                mp = tw * th / 1e6
                if tile_mp and float(tile_mp) > 0 and mp > float(tile_mp):
                    f = math.sqrt(float(tile_mp) / mp)  # 超单 tile 上限时等比压回
                    tw = max(32, int(round(tw * f / 32.0)) * 32)
                    th = max(32, int(round(th * f / 32.0)) * 32)
                    warn.append(f"area>{float(tile_mp):g}")
            return {"k": round(tw / float(w), 3), "w": tw, "h": th,
                    "megapixels": round(tw * th / 1e6, 4),
                    "warn": ",".join(warn) or "ok", "fit": "maxdim"}
        short, long_ = min(w, h), max(w, h)
        n_lines = max(1, str(inject or "").count("\n") + 1)
        # 字高优先用检测给的真实字高（blk["bh"]）。用"块高÷行数"会算不准：
        # 一旦为了进舒适区把选区往下扩了空白，块高变大、行数没变，就会误判成字变大，
        # 结果放大倍数给少了，字反而更糊。
        if glyph_px and float(glyph_px) > 0:
            glyph = float(glyph_px)
        else:
            glyph = h / n_lines
        k_need = max(min_glyph / max(glyph, 1e-6),
                     math.sqrt(max(float(min_area), 0.0) * 1e6 / (w * h)),
                     1.0)
        k_cap = max(1.0, min(max_long / long_, float(max_upscale)))

        warn = []
        if k_need > k_cap + 1e-6:
            k = k_cap
            if float(max_upscale) < k_need - 1e-6:
                warn.append(f"upscale<{float(max_upscale):g}")
            if max_long / long_ < k_need - 1e-6:
                warn.append(f"long>{max_long}")
        else:
            k = k_need
        k = max(1.0, min(k, float(max_upscale)))

        tw, th = max(1, int(round(w * k))), max(1, int(round(h * k)))
        mp = tw * th / 1e6
        if tile_mp and float(tile_mp) > 0 and mp > float(tile_mp):
            f = math.sqrt(float(tile_mp) / mp)  # 等比压回单 tile 上限
            k *= f
            tw, th = max(1, int(round(w * k))), max(1, int(round(h * k)))
            mp = tw * th / 1e6
            warn.append(f"area>{float(tile_mp):g}")
        if min(tw, th) < int(min_short):
            warn.append(f"short<{int(min_short)}")
        return {"k": round(k, 3), "w": tw, "h": th,
                "megapixels": round(mp, 4), "warn": ",".join(warn)}

    @staticmethod
    def _split_overlay(pil_full, blks):
        """切片前后的标注图：在底图上画当前块集合（红框+id+真实尺寸）。

        底图最长边超过 1600 时先等比缩小再画（标注图用途，坐标乘 sc 换算），
        标签里的尺寸仍写真实像素，方便和报告对照。
        """
        from PIL import ImageDraw, ImageFont
        base = pil_full.copy()
        W, H = base.size
        sc = min(1.0, 1600.0 / max(W, H))
        if sc < 1.0:
            base = base.resize((max(1, int(W * sc)), max(1, int(H * sc))), Image.LANCZOS)
        d = ImageDraw.Draw(base)
        try:
            fnt = ImageFont.load_default(size=11)
        except Exception:
            fnt = ImageFont.load_default()
        for b in (blks or []):
            xy = b.get("xyxy")
            if not xy:
                continue
            x0, y0, x1, y1 = [int(round(float(v) * sc)) for v in xy]
            d.rectangle([x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)],
                        outline=(255, 59, 48), width=2)
            rw, rh = int(round((x1 - x0) / sc)), int(round((y1 - y0) / sc))
            tag = f'{b.get("id", "?")} {rw}x{rh}'
            if b.get("status") == "skip":
                tag += " skip"
            ty = y0 - 13 if y0 >= 13 else min(base.height - 13, y1 + 2)
            tw = d.textlength(tag, font=fnt)
            d.rectangle([x0, ty - 1, x0 + tw + 4, ty + 12], fill=(0, 0, 0))
            d.text((x0 + 2, ty), tag, fill=(255, 235, 120), font=fnt)
        return torch.from_numpy(
            np.array(base).astype(np.float32) / 255.0).unsqueeze(0)

    @staticmethod
    def _contact_sheet(fed, cell_w=520, cell_h=420, cols=3, label_h=48):
        """实际送重绘切片的联系表：每格就是真正喂给模型的那张放大图。

        fed: [(blk, big_pil), ...]，big 已在主循环里备好；这里只做等比缩小
        排版，标签写真实喂图像素/版式/注入文字，保证所见即所喂。舒适区模式下
        最终喂图像素以 blk.fit_wh 为准（管线内部按 megapixels 等比重采样）。
        """
        from PIL import Image, ImageDraw, ImageFont
        rows = max(1, (len(fed) + cols - 1) // cols)
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (250, 250, 250))
        d = ImageDraw.Draw(sheet)
        try:
            fnt = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
            fnt_s = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 13)
        except Exception:
            fnt = fnt_s = ImageFont.load_default()
        for idx, (blk, big) in enumerate(fed):
            cx = (idx % cols) * cell_w
            cy = (idx // cols) * cell_h
            avail_w, avail_h = cell_w - 24, cell_h - label_h - 18
            sc = min(avail_w / max(1, big.width), avail_h / max(1, big.height), 1.0)
            nw, nh = max(1, int(big.width * sc)), max(1, int(big.height * sc))
            sheet.paste(big.resize((nw, nh), Image.LANCZOS),
                        (cx + (cell_w - nw) // 2, cy + 10 + (avail_h - nh) // 2))
            d.rectangle([cx + 4, cy + 6, cx + cell_w - 4, cy + cell_h - 6],
                        outline=(210, 210, 210), width=1)
            fw = blk.get("fit_wh")
            fw, fh = fw if fw else (big.width, big.height)
            lay = blk.get("_layout")
            head = "%s 喂图 %dx%d%s" % (blk.get("id", "?"), fw, fh,
                                        " [%s]" % lay if lay else "")
            inject = str(blk.get("inject") or "").replace("\n", " / ")
            if len(inject) > 30:
                inject = inject[:30] + "…"
            d.text((cx + 12, cy + cell_h - label_h + 2), head, font=fnt, fill=(20, 20, 20))
            d.text((cx + 12, cy + cell_h - 22), inject, font=fnt_s, fill=(90, 60, 160))
        return torch.from_numpy(
            np.array(sheet).astype(np.float32) / 255.0).unsqueeze(0)

    def restore_batch(self, image, blocks, scale, seed, steps, cfg, denoise,
                      sampler_name="euler", scheduler="simple",
                      tile_megapixels=3.6, overlap=256,
                      keep_colors=1.0, max_align_shift=64,
                      clip_name=CLIP_NAME, unet_name=UNET_NAME, vae_name=VAE_NAME,
                      positive_prompt=CAPTION_STRONG, instruction=ALIGN_INSTRUCTION,
                      negative_prompt=NEGATIVE,
                      comfort_fit=False, comfort_split=False, max_ratio=3.7,
                      split_overlap=12, min_short=512, min_area=0.25,
                      max_long=2048, min_glyph=64, max_upscale=8.0,
                      comfort_max_dim=1536, line_split=True,
                      use_vl_prompt=True, vl_clip_name=VL_CLIP_NAME,
                      vl_max_length=300,
                      clip=None, model=None, vae=None, vl_clip=None):
        pil_full = Image.fromarray(
            (image[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8))
        gray_full = np.array(pil_full.convert("L"), dtype=np.float32)
        rgb_full = np.array(pil_full, dtype=np.float32)
        pipe = self._pipeline()
        pipe.configure(clip=clip, model=model, vae=vae,
                       clip_name=clip_name, unet_name=unet_name, vae_name=vae_name,
                       vl_clip=vl_clip, vl_clip_name=vl_clip_name)
        restored, out_blocks, lines = [], [], []

        # 0) 与 BlocksPlan 同一套：先扩选区，仍超线的再合并凑比例，最后才拆。
        if comfort_split:
            expanded = []
            for raw in blocks:
                b = dict(raw)
                if b.get("status") == "skip":
                    expanded.append(b)
                    continue
                box, _grew = self._expand_box(
                    b, blocks, max_ratio, pil_full.size, gray_full, rgb=rgb_full)
                b["xyxy"] = [int(v) for v in box]
                expanded.append(b)
            blocks = self._coalesce_for_ratio(expanded, float(max_ratio))

        # 切片前：扩框 + 合框凑比例之后的块集合
        before_t = self._split_overlay(pil_full, blocks)

        # 1) 预处理：按需把过宽的块拆成 ≤max_ratio 的子段。
        #    Qwen-Image-Edit 内部会把超宽块按 ~1.6 比例切成多 tile，但每个 tile
        #    仍拿到同一段完整 inject，模型在每个 tile 里都想把整段字重写一遍，
        #    这是"字串行/整体偏移"的机制性来源。先在块层拆开、并按字符比例分发
        #    inject，每个子块只要求写自己那段字，tile 数回到 1。
        work = []
        for raw in blocks:
            blk = dict(raw)
            bid = blk.get("id", "x")
            if blk.get("status") == "skip":
                out_blocks.append(blk)
                lines.append(f"{bid}\tskip")
                continue
            x0, y0, x1, y1 = [int(v) for v in blk["xyxy"]]
            txt = blk.get("inject") or blk.get("text") or ""
            if comfort_fit and comfort_split:
                rows = (self._split_rows(blk, txt, (x0, y0, x1, y1), gray_full)
                        if line_split else None)
                if rows and len(rows) > 1:
                    # 先按行切，再让每行各自按 max_ratio 横向拆段；
                    # 行框上下都有别的行，横向拆时不做 outward 扩框。
                    pieces = []
                    for rb, rbox, rtxt in rows:
                        pieces.extend(self._split_block(
                            rb, rtxt, max_ratio, split_overlap, gray_full,
                            others=None, bounds=pil_full.size, rgb=rgb_full))
                    lines.append(f"{bid}\trows\t{len(rows)} 行 → {len(pieces)} 段"
                                 f"\t原比例 {self._ratio(blk['xyxy']):.1f}:1")
                else:
                    pieces = self._split_block(blk, txt, max_ratio, split_overlap, gray_full,
                                               others=blocks, bounds=pil_full.size,
                                               rgb=rgb_full)
            else:
                pieces = [(blk, (x0, y0, x1, y1), txt)]
            if len(pieces) > 1:
                lines.append(f"{bid}\tsplit\t{len(pieces)} 段"
                             f"\t原比例 {self._ratio(blk['xyxy']):.1f}:1")
            work.extend(pieces)

        # 实际喂图切片在重绘循环里收集，末尾出联系表
        fed_crops = []

        # 2) 逐（子）块定尺寸 → 重绘。
        for blk, box, inject in work:
            bid = blk.get("id", "x")
            if blk.get("status") == "skip" and not str(inject or "").strip():
                # 拆段时这一段切不出字：不重绘，保留原像素，避免空 inject 抹字。
                out_blocks.append(blk)
                lines.append(f"{bid}\tskip\t空段")
                continue
            x0, y0, x1, y1 = [int(v) for v in box]
            layout = self._layout_key(blk, inject)
            crop = pil_full.crop((x0, y0, x1, y1))
            mp_target = None
            if comfort_fit:
                fit = self._comfort_fit(crop.size, inject, min_short, min_area,
                                        max_long, min_glyph, max_upscale,
                                        tile_megapixels, glyph_px=blk.get("bh"),
                                        max_dim=comfort_max_dim)
                k = fit["k"]
                mp_target = fit["megapixels"]
                blk["fit_scale"] = k
                blk["fit_wh"] = [fit["w"], fit["h"]]
                blk["fit_mode"] = fit.get("fit", "glyph")
                if fit["warn"]:
                    blk["comfort_warn"] = fit["warn"]
                # 目标像素已由 megapixels 表达，直接交原裁切给 split 重采样，
                # 少一次大图中间态（split 内部按 mp 等比规划）。
                big = crop
            else:
                big = crop.resize((crop.width * scale, crop.height * scale),
                                  Image.LANCZOS)
            blk["_layout"] = layout
            fed_crops.append((blk, big))
            block_t = torch.from_numpy(
                np.array(big).astype(np.float32) / 255.0).unsqueeze(0)
            try:
                out_t = pipe.restore_block(
                    block_t, inject, seed, steps, cfg, denoise,
                    sampler_name=sampler_name, scheduler=scheduler,
                    tile_megapixels=tile_megapixels, overlap=overlap,
                    keep_colors=keep_colors, max_align_shift=max_align_shift,
                    negative=negative_prompt, positive=positive_prompt,
                    instruction=instruction, megapixels=mp_target,
                    layout=layout, use_vl_prompt=use_vl_prompt,
                    vl_clip_name=vl_clip_name, vl_max_length=vl_max_length)
                out_r = out_t[0].detach().cpu()
                restored.append(out_r)
                # 记录修好块真实内容尺寸；batch 补零对齐后内容位于左上，
                # 下游 PasteBack 据此裁掉白底 pad，避免把 pad 一起压进目标框。
                blk["restored_h"] = int(out_r.shape[0])
                blk["restored_w"] = int(out_r.shape[1])
                blk["status"] = "restored"
                blk["inject"] = inject
                print(f"[RestoreBatch] OK {bid} box={box} fit={blk.get('fit_wh')} "
                      f"out={blk['restored_w']}x{blk['restored_h']} inject={inject[:30]!r}")
                tag_l = f" [{layout}]" if layout else ""
                if blk.get("fit_wh"):
                    lines.append(f"{bid}\trestored{tag_l}\t{blk['fit_wh'][0]}x{blk['fit_wh'][1]}"
                                 f" mp{mp_target:.2f}\t{inject}")
                else:
                    lines.append(f"{bid}\trestored{tag_l}\t{inject}")
                if blk.get("comfort_warn"):
                    lines.append(f"{bid}\twarn\t{blk['comfort_warn']}")
            except Exception as e:
                blk["status"] = "restore_failed"
                blk["error"] = str(e)
                lines.append(f"{bid}\tfail\t{e}")
                print(f"[RestoreBatch] FAIL {bid} box={box} inject={inject[:40]!r} :: {e}")
            out_blocks.append(blk)

        if restored:
            mh = max(r.shape[0] for r in restored)
            mw = max(r.shape[1] for r in restored)
            batch = []
            for r in restored:
                canvas = np.ones((mh, mw, 3), dtype=np.float32)
                h, w = r.shape[:2]
                canvas[:h, :w] = r
                batch.append(canvas)
            restored_t = torch.from_numpy(np.stack(batch, axis=0))
        else:
            restored_t = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        after_t = self._contact_sheet(fed_crops)
        return (restored_t, out_blocks,
                "\n".join(lines) or "(no blocks)", before_t, after_t)


class GemTextRestorePlan(GemTextRestoreBatch):
    """步骤2-④a（V8）：只做几何规划——扩框/拆段/按行/舒适区放大，
    输出补零对齐的切片 batch 与 GEM_RESTORE_PLAN。VL 识字写词交给画布显式节点，
    本节点不再加载任何语言模型。"""

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        keep = ["image", "blocks", "scale", "comfort_fit", "comfort_max_dim",
                "comfort_split", "max_ratio", "split_overlap", "min_short",
                "min_area", "max_long", "min_glyph", "max_upscale", "line_split"]
        req = {k: v for k, v in base["required"].items() if k in keep}
        return {"required": req}

    RETURN_TYPES = ("IMAGE", "GEM_RESTORE_PLAN", "IMAGE")
    RETURN_NAMES = ("crops", "plan", "before_split")
    FUNCTION = "make_plan"
    CATEGORY = "ItsGemTools/text"

    def make_plan(self, image, blocks, scale, comfort_fit, comfort_max_dim,
                  comfort_split, max_ratio, split_overlap, min_short, min_area,
                  max_long, min_glyph, max_upscale, line_split):
        pil_full = Image.fromarray(
            (image[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8))
        gray_full = np.array(pil_full.convert("L"), dtype=np.float32)
        rgb_full = np.array(pil_full, dtype=np.float32)

        if comfort_split:
            expanded = []
            for raw in blocks:
                b = dict(raw)
                if b.get("status") == "skip":
                    expanded.append(b); continue
                box, _grew = self._expand_box(
                    b, blocks, max_ratio, pil_full.size, gray_full, rgb=rgb_full)
                b["xyxy"] = [int(v) for v in box]
                expanded.append(b)
            blocks = self._coalesce_for_ratio(expanded, float(max_ratio))

        before_t = self._split_overlay(pil_full, blocks)

        work = []
        for raw in blocks:
            blk = dict(raw)
            bid = blk.get("id", "x")
            if blk.get("status") == "skip":
                work.append((blk, blk["xyxy"], blk.get("inject") or blk.get("text") or ""))
                continue
            x0, y0, x1, y1 = [int(v) for v in blk["xyxy"]]
            txt = blk.get("inject") or blk.get("text") or ""
            if comfort_fit and comfort_split:
                rows = (self._split_rows(blk, txt, (x0, y0, x1, y1), gray_full)
                        if line_split else None)
                if rows and len(rows) > 1:
                    pieces = []
                    for rb, rbox, rtxt in rows:
                        pieces.extend(self._split_block(
                            rb, rtxt, max_ratio, split_overlap, gray_full,
                            others=None, bounds=pil_full.size, rgb=rgb_full))
                else:
                    pieces = self._split_block(blk, txt, max_ratio, split_overlap,
                                              gray_full, others=blocks,
                                              bounds=pil_full.size, rgb=rgb_full)
            else:
                pieces = [(blk, (x0, y0, x1, y1), txt)]
            work.extend(pieces)

        items, fed = [], []
        for blk, box, inject in work:
            bid = blk.get("id", "x")
            x0, y0, x1, y1 = [int(v) for v in box]
            layout = self._layout_key(blk, inject)
            crop = pil_full.crop((x0, y0, x1, y1))
            mp_target = None
            if comfort_fit:
                fit = self._comfort_fit(crop.size, inject, min_short, min_area,
                                        max_long, min_glyph, max_upscale,
                                        3.6, glyph_px=blk.get("bh"),
                                        max_dim=comfort_max_dim)
                mp_target = fit["megapixels"]
                blk["fit_scale"] = fit["k"]
                blk["fit_wh"] = [fit["w"], fit["h"]]
                blk["fit_mode"] = fit.get("fit", "glyph")
                if fit["warn"]:
                    blk["comfort_warn"] = fit["warn"]
                big = crop
            else:
                big = crop.resize((crop.width * scale, crop.height * scale),
                                  Image.LANCZOS)
            blk["_layout"] = layout
            big_t = torch.from_numpy(
                np.array(big).astype(np.float32) / 255.0).unsqueeze(0)[0]
            # fed 存 0-1 张量 big_t（非 PIL big），供下方补零 batch 直接 .cpu().numpy()
            fed.append((blk, big_t))
            items.append({"blk": blk, "box": [x0, y0, x1, y1], "inject": inject,
                          "layout": layout, "mp_target": mp_target,
                          "big_wh": [big.width, big.height],
                          "crop_wh": [crop.width, crop.height]})

        mh = max(it["big_wh"][1] for it in items)
        mw = max(it["big_wh"][0] for it in items)
        crops = np.ones((len(items), mh, mw, 3), dtype=np.float32)  # 补零区=白底
        for i, it in enumerate(items):
            h, w = it["big_wh"][1], it["big_wh"][0]
            crops[i, :h, :w] = fed[i][1].cpu().numpy()  # fed[i][1] 为 h,w,3 张量
        crops_t = torch.from_numpy(crops)
        plan = {"items": items, "before_t": before_t}
        return crops_t, plan, before_t


class GemTextRestoreApply(GemTextRestoreBatch):
    """步骤2-④b（V8）：接收画布显式 VL 节点生成的提示词（vl_text），
    按 GEM_RESTORE_PLAN 逐片重绘组装。提示词与切片一一对应，节点内部不再调 VL。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "crops": ("IMAGE", {"tooltip": "Plan 节点输出的补零切片 batch"}),
                "plan": ("GEM_RESTORE_PLAN", {"tooltip": "Plan 节点的几何规划"}),
                "vl_text": ("STRING", {"forceInput": True,
                    "tooltip": "画布 TextGenerate 对 crops 逐片生成的提示词（片间空行分隔）"}),
                # 命名为 rng_seed 而非 seed：避免前端对名为 seed 的 INT 自动追加
                # control_after_generate 复合控件，保证脚本生成的 widgets_values 与后端输入一一对齐。
                "rng_seed": ("INT", {"default": 42, "tooltip": "重绘随机种子（固定值便于复现）"}),
                "steps": ("INT", {"default": 30, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 10.0}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0}),
                "sampler_name": (["euler", "euler_ancestors", "dpmpp_2m",
                                  "dpmpp_sde", "ddim", "uni_pc"], {"default": "euler"}),
                "scheduler": (["simple", "normal", "karras", "sgm_uniform",
                               "beta", "linear", "exponential", "cosine"],
                              {"default": "simple"}),
                "tile_megapixels": ("FLOAT", {"default": 3.6, "min": 0.5, "max": 8.0, "step": 0.1}),
                "overlap": ("INT", {"default": 256, "min": 0, "max": 512, "step": 16}),
                "keep_colors": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "max_align_shift": ("INT", {"default": 64, "min": 0, "max": 256}),
                "negative_prompt": ("STRING", {"multiline": True, "default": NEGATIVE}),
            },
            "optional": {
                "clip": ("CLIP", {"tooltip": "重绘文本编码器；连线优先于节点内部加载"}),
                "model": ("MODEL", {}),
                "vae": ("VAE", {}),
            },
        }

    RETURN_TYPES = ("IMAGE", "DETECT_GROUPS", "STRING", "IMAGE", "IMAGE")
    RETURN_NAMES = ("restored", "blocks", "report", "before_split", "after_split")
    FUNCTION = "apply_plan"
    CATEGORY = "ItsGemTools/text"

    @staticmethod
    def _split_vl_text(text, n):
        parts = [p.strip() for p in re.split(r"\n\s*\n", str(text).strip()) if p.strip()]
        if len(parts) == n:
            return parts
        if len(parts) > n:
            # 个别片内部含空行：按顺序合并多余段，保证总数=n
            merged, extra = parts[:n - 1], parts[n - 1:]
            return merged + ["\n\n".join(extra)]
        raise RuntimeError(
            f"VL 提示词段数({len(parts)})与切片数({n})不一致，无法逐片对应；"
            "请检查 TextGenerate 的 image 是否接 Plan 的 crops")

    def apply_plan(self, crops, plan, vl_text, rng_seed, steps, cfg, denoise,
                   sampler_name, scheduler, tile_megapixels, overlap, keep_colors,
                   max_align_shift, negative_prompt, clip=None, model=None, vae=None):
        items = plan["items"]
        before_t = plan["before_t"]
        prompts = self._split_vl_text(vl_text, len(items))

        pipe = self._pipeline()
        pipe.configure(clip=clip, model=model, vae=vae,
                       clip_name=CLIP_NAME, unet_name=UNET_NAME, vae_name=VAE_NAME)

        restored, out_blocks, lines, fed = [], [], [], []
        for i, (it, prompt) in enumerate(zip(items, prompts)):
            blk = it["blk"]
            bid = blk.get("id", "x")
            h, w = it["big_wh"][1], it["big_wh"][0]
            block_t = crops[i:i + 1, :h, :w, :].contiguous()
            fed.append((blk, block_t))
            try:
                out_t = pipe.restore_block(
                    block_t, it["inject"], rng_seed, steps, cfg, denoise,
                    sampler_name=sampler_name, scheduler=scheduler,
                    tile_megapixels=tile_megapixels, overlap=overlap,
                    keep_colors=keep_colors, max_align_shift=max_align_shift,
                    negative=negative_prompt, layout=it["layout"],
                    external_prompt=prompt)
                out_r = out_t[0].detach().cpu()
                restored.append(out_r)
                blk["restored_h"] = int(out_r.shape[0])
                blk["restored_w"] = int(out_r.shape[1])
                blk["status"] = "restored"
                blk["inject"] = it["inject"]
                print(f"[RestoreApply] OK {bid} out={blk['restored_w']}x{blk['restored_h']}")
                lines.append(f"{bid}\trestored\t{it['inject']}")
                if blk.get("comfort_warn"):
                    lines.append(f"{bid}\twarn\t{blk['comfort_warn']}")
            except Exception as e:
                blk["status"] = "restore_failed"
                blk["error"] = str(e)
                lines.append(f"{bid}\tfail\t{e}")
                print(f"[RestoreApply] FAIL {bid} :: {e}")
            out_blocks.append(blk)

        if restored:
            mh = max(r.shape[0] for r in restored)
            mw = max(r.shape[1] for r in restored)
            batch = []
            for r in restored:
                canvas = np.ones((mh, mw, 3), dtype=np.float32)
                canvas[:r.shape[0], :r.shape[1]] = r.numpy()
                batch.append(canvas)
            restored_t = torch.from_numpy(np.stack(batch, axis=0))
        else:
            restored_t = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        after_t = self._contact_sheet(
            [(blk, Image.fromarray((t[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)))
             for blk, t in fed])
        return (restored_t, out_blocks,
                "\n".join(lines) or "(no blocks)", before_t, after_t)


class GemTextVlBatch:
    """步骤2-④a2（V8 显式方案）：对 Plan 输出的 crops batch **逐片**调用 CLIP
    （Qwen3-VL）识字并按专家模板写修复提示词，片间用空行拼接成单个 STRING。

    与内置（已弃用）TextGenerate 的区别：后者把整个 batch 当一次多图请求，只回
    一段；本节点每片独立 tokenize/generate/decode，保证输出段数==切片数，可直接
    喂 GemTextRestoreApply。专家模板与生成结果均在画布上可见、可查、可改。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "VL 文本编码器（接 CLIPLoader，Qwen3-VL）"}),
                "crops": ("IMAGE", {"tooltip": "GemTextRestorePlan 输出的补零切片 batch"}),
                "expert_prompt": ("STRING", {"multiline": True,
                    "tooltip": "专家模板：要求模型先识字再按模板写文字修复提示词"}),
                "max_length": ("INT", {"default": 300, "min": 16, "max": 4096,
                    "tooltip": "单片最大生成 token 数"}),
                "temperature": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0,
                    "step": 0.01, "tooltip": "采样温度；低温度更稳定贴近图中文字"}),
                "top_k": ("INT", {"default": 64, "min": 0, "max": 1000}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "repetition_penalty": ("FLOAT", {"default": 1.05, "min": 1.0, "max": 5.0,
                    "step": 0.01}),
                # 用 rng_seed 而非 seed：避免前端对名为 seed 的 INT 自动追加 control_after_generate
                "rng_seed": ("INT", {"default": 20260925,
                    "tooltip": "采样随机种子；固定值便于复现"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("generated_text",)
    FUNCTION = "generate_batch"
    CATEGORY = "ItsGemTools/text"

    def generate_batch(self, clip, crops, expert_prompt, max_length, temperature,
                       top_k, top_p, min_p, repetition_penalty, rng_seed):
        parts = []
        for i in range(crops.shape[0]):
            one = crops[i:i + 1]
            # 每次只带一张图，独立请求 → 一段提示词
            tokens = clip.tokenize(
                expert_prompt, image=one, skip_template=False,
                min_length=1, system_prompt="")
            gen_ids = clip.generate(
                tokens, do_sample=True, max_length=max_length,
                temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                repetition_penalty=repetition_penalty, seed=rng_seed)
            text = clip.decode(gen_ids)
            # 若模型输出了思考分区，只保留最终答复
            _reasoning, sep, text = text.partition("</think>")
            if not sep:
                text = _reasoning
            text = text.strip()
            # 规范化段内空白行，避免出现额外空行破坏下游按 \n\n 的段数切分
            text = re.sub(r"\n\s*\n+", "\n", text)
            parts.append(text)
        return ("\n\n".join(parts),)


class GemTextPasteBack:
    """
    把修好的块按坐标掩膜贴回放大底图（ItsGemTools）。

    双向自适应笔画掩膜：深底白字取亮类、白底黑字取暗类，背景留底图；
    矩形边缘羽化。restored batch 顺序对齐 blocks 中待贴回（非 skip）的块。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_image": ("IMAGE", {"tooltip": "放大底图（单张）"}),
                "restored": ("IMAGE", {"tooltip": "重绘块 batch，顺序对齐待贴回块"}),
                "blocks": ("DETECT_GROUPS", {"tooltip": "detect/filter 产出的块列表"}),
                "scale": ("INT", {"default": 2, "min": 1, "max": 8, "tooltip": "兜底放大倍数；接入原图(original_image)或块自带原图尺寸时，按底图实际倍率自动换算，此值仅在两者都缺省时使用"}),
                "feather": ("INT", {"default": 1, "min": 0, "max": 32, "tooltip": "矩形边缘羽化 px（放大坐标系）。贴回边缘有硬边/叠影时调大，笔画发虚时调小；0 为硬边。锐利回贴默认 1"}),
                "use_text_mask": ("BOOLEAN", {"default": True, "tooltip": "【回贴遮罩开关】开=只贴笔画、背景留底图（彩色/复杂背景必开，保护条码/人脸/钞票不被重绘）；关=把整块矩形羽化贴回（纯底小字可关对照）。下方 mask_mode 仅在开启时生效"}),
                "mask_mode": (["stroke_v2", "otsu"], {"default": "stroke_v2",
                    "tooltip": "笔画掩膜算法。stroke_v2=局部背景估计+原片墨迹并集+膨胀1px（消灭灰环/蓝晕杂色，背景逐像素不动，实测改动仅5%）；otsu=旧版全局二值（白字场景字周易出灰边）"}),
                "blend_mode": (["max", "alpha"], {"default": "max",
                    "tooltip": "合成方式。max=遮罩内以取亮为底再按 paste_strength 强化（默认，旧字残影压不掉暗边、也无补丁块）；alpha=直接覆盖，深浅背景交界易出杂斑"}),
                "paste_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "【文字重绘力度】仅 max 模式生效。0=旧口径纯取亮（新字偏暗笔画会被旧字压掉、残影压不净）；调大=修复片在遮罩内覆盖更彻底，1.0=笔画处完全用新字（最锐利干净，默认）。遮罩外背景仍逐像素不动"}),
            },
            "optional": {
                "original_image": ("IMAGE", {"tooltip": "可选：检测/识别用的原图。接入后按底图与原图的实际宽高比自动换算贴回坐标，ImageScaleBy 改 3/4 倍也不用手动同步 scale"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("composite",)
    FUNCTION = "paste_back"
    CATEGORY = "ItsGemTools/text"

    @staticmethod
    def _feather_mask(w, h, feather):
        if feather <= 0:
            return np.ones((h, w), dtype=np.float32)
        fx = min(feather, w // 2 - 1) if w > 2 else 0
        fy = min(feather, h // 2 - 1) if h > 2 else 0
        mask = np.ones((h, w), dtype=np.float32)
        if fx > 0:
            ramp = np.linspace(0, 1, fx)
            mask[:, :fx] *= ramp[None, :]
            mask[:, w - fx:] *= ramp[::-1][None, :]
        if fy > 0:
            ramp = np.linspace(0, 1, fy)
            mask[:fy, :] *= ramp[:, None]
            mask[h - fy:, :] *= ramp[::-1][:, None]
        return mask

    @staticmethod
    def _text_mask(blk_arr):
        import cv2
        gray = (0.299 * blk_arr[..., 0] + 0.587 * blk_arr[..., 1]
                + 0.114 * blk_arr[..., 2])
        g8 = np.clip(gray, 0, 255).astype(np.uint8)
        _, binm = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright_ratio = float((binm > 0).mean())
        if bright_ratio > 0.5:
            text = (binm == 0).astype(np.float32)
        else:
            text = (binm > 0).astype(np.float32)
        text = cv2.morphologyEx(text, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        text = cv2.GaussianBlur(text, (3, 3), 0)
        return text

    @staticmethod
    def _stroke_mask_v2(fix_arr, orig_arr):
        """笔画掩膜 v2：修复片笔画 ∪ 原片宽松墨迹 → 膨胀 1px，软边 1px。

        与骨架脚本 _paste_stroke2_all.py 同口径：局部背景（σ22）判别、开2闭5、
        不腐蚀（腐蚀会把原字灰影留在圈外形成灰环）、膨胀覆盖旧字整片。
        """
        import cv2

        def _ink(arr, th_abs, th_rel):
            g = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
            bg = cv2.GaussianBlur(g, (0, 0), 22)
            m = ((g > bg + th_abs) & (g > bg * th_rel)).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            return m

        u = cv2.dilate((_ink(fix_arr, 38, 1.55) | _ink(orig_arr, 8, 1.0)).astype(np.uint8),
                       np.ones((3, 3), np.uint8), iterations=1)
        return cv2.GaussianBlur(u.astype(np.float32), (0, 0), 1.0)

    def paste_back(self, base_image, restored, blocks, scale=2, feather=3,
                   use_text_mask=True, original_image=None,
                   mask_mode="stroke_v2", blend_mode="max", paste_strength=0.5):
        # Comfy 张量为 0~1；节点内统一到 0~255 浮点混合（与脚本口径一致）
        base_arr = base_image[0].detach().cpu().numpy().astype(np.float32) * 255.0
        base_h, base_w = base_arr.shape[:2]

        # 自适应底图倍率：优先原图连线，其次块自带的原图尺寸，最后才用手动 scale 兜底。
        # ImageScaleBy 改 3/4 倍时，坐标按底图与原图的实际宽高比换算，无需手动同步 scale。
        orig_w = orig_h = None
        if original_image is not None:
            oh, ow = original_image[0].detach().cpu().shape[:2]
            orig_w, orig_h = int(ow), int(oh)
        else:
            for _b in blocks:
                if _b.get("src_w") and _b.get("src_h"):
                    orig_w, orig_h = int(_b["src_w"]), int(_b["src_h"])
                    break
        if orig_w and orig_h and orig_w > 0 and orig_h > 0:
            sx = base_w / float(orig_w)
            sy = base_h / float(orig_h)
            eff_scale = (sx + sy) / 2.0
            ratio_src = f"原图 {orig_w}x{orig_h} → 底图 {base_w}x{base_h} (sx={sx:.3f}, sy={sy:.3f})"
        else:
            sx = sy = eff_scale = float(scale)
            ratio_src = f"手动 scale={scale}（未接入原图/块无原图尺寸）"

        # 底图坐标系校验：贴回坐标 = 原图框 ×实际倍率。若底图被压成固定尺寸/倍率
        # 与倍率不一致，框会越界被截断，表现为块贴偏/半透明错位；这里提前告警。
        _max_x = _max_y = 0
        for _b in blocks:
            if _b.get("status") != "restored":
                continue
            _x0, _y0, _x1, _y1 = _b["xyxy"]
            _max_x = max(_max_x, int(round(_x1 * sx)))
            _max_y = max(_max_y, int(round(_y1 * sy)))
        if _max_x > base_w or _max_y > base_h:
            print(f"[GemTextPasteBack] 底图 {base_w}x{base_h} 小于贴回坐标范围 "
                  f"{_max_x}x{_max_y}（{ratio_src}）：底图倍率/尺寸与原图不一致，"
                  f"块会被截断贴偏。请确认底图由原图等比放大而来。")

        def _to_uint8_list(restored):
            if isinstance(restored, (list, tuple)):
                arr = [np.asarray(r.detach().cpu() if hasattr(r, "detach") else r) for r in restored]
            else:
                t = restored.detach().cpu().numpy()
                arr = [t[i] for i in range(t.shape[0])] if t.ndim == 4 else [t]
            out = []
            for a in arr:
                if a.ndim == 4:
                    a = a[0]
                if a.dtype != np.uint8:
                    a = (a * 255.0).clip(0, 255)
                out.append(a.astype(np.uint8))
            return out

        R = _to_uint8_list(restored)

        r_idx = 0
        for blk in blocks:
            # 只贴回成功重绘(restored)的块；skip / restore_failed / 被字号上限
            # 跳过的块不进重绘 batch，不能消耗 R 索引，否则后续块整体错位贴偏。
            if blk.get("status") != "restored":
                continue
            if r_idx >= len(R):
                break
            x0, y0, x1, y1 = blk["xyxy"]
            base_h, base_w = base_arr.shape[:2]
            # 坐标 clamp 到底图边界：底图倍率按自适应 sx/sy 换算；若底图尺寸/倍率
            # 不一致导致框越界，按可见区裁剪，避免 region 被 numpy 截断而
            # 块/mask 仍按原宽高计算，触发形状广播错误。
            tx0 = max(0, min(int(round(x0 * sx)), base_w - 1))
            ty0 = max(0, min(int(round(y0 * sy)), base_h - 1))
            tx1 = max(tx0 + 1, min(int(round(x1 * sx)), base_w))
            ty1 = max(ty0 + 1, min(int(round(y1 * sy)), base_h))
            tw, th = tx1 - tx0, ty1 - ty0
            tile = R[r_idx]
            # 裁掉 RestoreBatch 补零对齐的白底 pad：只取记录的真实内容区，
            # 避免把白底一起 resize 进目标框导致内容压缩错位。
            rh, rw = blk.get("restored_h"), blk.get("restored_w")
            if rh and rw:
                tile = tile[:int(rh), :int(rw)]
            blk_pil = Image.fromarray(tile)
            r_idx += 1
            # 尺寸一致时零插值直贴（保留原始锐利像素），仅在取整/倍率导致尺寸不符时才 LANCZOS
            if blk_pil.size != (tw, th):
                blk_pil = blk_pil.resize((tw, th), Image.LANCZOS)
            blk_arr = np.asarray(blk_pil).astype(np.float32)

            region = base_arr[ty0:ty1, tx0:tx1]

            mask = self._feather_mask(tw, th, feather)
            if use_text_mask:
                if mask_mode == "stroke_v2":
                    mask = mask * self._stroke_mask_v2(blk_arr, region)
                else:
                    mask = mask * self._text_mask(blk_arr)
            # 硬化笔画核心：遮罩 >0.6 的中心直接置 1（完全不透明，新字锐利、不与底图平均），
            # 仅最外缘保留软过渡用于抗锯齿，避免硬边锯齿。
            mask = np.where(mask > 0.6, 1.0, mask)
            mask = mask[..., None]

            if blend_mode == "max":
                # 取亮为底（旧字灰影压不出暗边、修复片亮背景不成补丁），再用
                # paste_strength 在“取亮”与“修复片直贴”之间插值：s 越大新字
                # 覆盖越彻底（偏暗的新笔画也能压过旧字），s=0 即旧 max 口径。
                take_bright = np.maximum(region, blk_arr)
                strong = take_bright * (1.0 - paste_strength) + blk_arr * paste_strength
                region = region * (1 - mask) + strong * mask
            else:
                region = blk_arr * mask + region * (1 - mask)
            base_arr[ty0:ty1, tx0:tx1] = region

        out = np.clip(base_arr, 0, 255).astype(np.uint8)
        composite = torch.from_numpy(out.astype(np.float32) / 255.0).unsqueeze(0)
        return (composite,)


class GemBlocksPreview:
    """
    文字块预览（ItsGemTools）：把 DETECT_GROUPS 画成图，看每一环到底喂了什么。

    两种模式：
      - sheet  ：把每块从原图裁出来拼成联系表，每格标注 id / 原尺寸 / 长宽比 / 字数
                 —— 专治"这块是不是太扁、字是不是太多"，正是 Qwen 舒适区的两个正因子
      - overlay：在源图上画框、编号与尺寸，看漏检、串块、框偏移
      - both   ：上下拼成一张
    纯 PIL 绘制，不加载模型、不写盘；下游接 Preview Image / Preview Any 就能看。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "源图（detect 用的同一张原图）"}),
                "blocks": ("DETECT_GROUPS", {"tooltip": "任意阶段的块列表：detect / brain / filter / restore 输出都行"}),
                "mode": (["sheet", "overlay", "both"], {"default": "sheet",
                    "tooltip": "sheet=每块裁出来拼联系表（看比例与字数最直观）；overlay=源图上画框编号（看位置与漏检）；both=上下各一张"}),
                "max_blocks": ("INT", {"default": 24, "min": 1, "max": 128, "step": 1,
                    "tooltip": "最多画多少块（按从上到下、从左到右排序）；块多时先看前 N 块"}),
                "cols": ("INT", {"default": 0, "min": 0, "max": 12, "step": 1,
                    "tooltip": "联系表列数；0 = 自动（块少 2 列，中等 3 列，多则 4 列）"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("preview",)
    FUNCTION = "render"
    CATEGORY = "ItsGemTools/text"

    @staticmethod
    def _font(size=13):
        from PIL import ImageFont
        try:
            return ImageFont.load_default(size=size)
        except Exception:
            return ImageFont.load_default()

    @staticmethod
    def _safe(s, n=10):
        s = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(s))
        return s[:n] or "?"

    def render(self, image, blocks, mode="sheet", max_blocks=24, cols=0):
        from PIL import ImageDraw

        src = Image.fromarray(
            (image[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)).convert("RGB")
        W, H = src.size
        items = []
        for b in (blocks or []):
            try:
                b = dict(b)
                x0, y0, x1, y1 = [int(round(float(v))) for v in b["xyxy"]]
            except Exception:
                continue
            x0, x1 = max(0, min(x0, W - 1)), max(1, min(x1, W))
            y0, y1 = max(0, min(y0, H - 1)), max(1, min(y1, H))
            if x1 <= x0 or y1 <= y0:
                continue
            bw, bh = x1 - x0, y1 - y0
            chars = len(str(b.get("inject") or b.get("text") or "").replace("\n", ""))
            b.update({"xyxy": [x0, y0, x1, y1], "_w": bw, "_h": bh,
                      "_r": max(bw, bh) / max(1, min(bw, bh)), "_c": chars})
            items.append(b)
        items.sort(key=lambda b: (b["xyxy"][1], b["xyxy"][0]))
        items = items[: int(max_blocks)]
        if not items:
            t = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
            return (t,)

        font = self._font(13)
        small = self._font(11)

        def label(b):
            tag = f'{self._safe(b.get("id"))} {b["_w"]}x{b["_h"]} r{b["_r"]:.2f} c{b["_c"]}'
            fw = b.get("fit_wh")  # 上游 GemBlocksPlan 算出的目标喂图尺寸
            if fw:
                k = b.get("fit_scale", 1.0) or 1.0
                tag += f" k{k:.2f}->{int(fw[0])}x{int(fw[1])}"
            if b.get("comfort_warn"):
                tag += " !" + str(b["comfort_warn"])
            if b.get("status") == "skip":
                tag += " skip"
            return tag

        def overlay_img():
            sc = min(1.0, 1600.0 / max(W, H))
            base = src.resize((max(1, int(W * sc)), max(1, int(H * sc))), Image.LANCZOS) \
                if sc < 1.0 else src.copy()
            d = ImageDraw.Draw(base)
            for b in items:
                x0, y0, x1, y1 = [int(round(v * sc)) for v in b["xyxy"]]
                d.rectangle([x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)],
                            outline=(255, 59, 48), width=2)
                tag = label(b)
                tw = d.textlength(tag, font=small)
                ty = y0 - 14 if y0 >= 14 else min(base.height - 14, y1 + 2)
                d.rectangle([x0, ty - 1, x0 + tw + 4, ty + 13], fill=(0, 0, 0))
                d.text((x0 + 2, ty), tag, fill=(255, 235, 120), font=small)
            return base

        def sheet_img():
            n = len(items)
            c = int(cols) if int(cols) > 0 else (2 if n <= 3 else (3 if n <= 8 else 4))
            # 格子高度不能只到 104：8px 高的小字（条码下那串 EAN 数字）在 104 的格子里等于 1:1 显示，
            # 拼进整张表后根本认不出来，看着就像"这块没框到字"。给到 200 让字高翻到 16px 以上。
            cell_h, pad, bar = 200, 6, 18
            tw_max = 520
            tiles = []
            for b in items:
                crop = src.crop(tuple(b["xyxy"]))
                cw, ch = crop.size
                k = cell_h / max(1, ch)
                tw, th = int(cw * k), cell_h
                if tw > tw_max:
                    tw, th = tw_max, max(1, int(ch * (tw_max / cw)))
                tiles.append((crop.resize((max(1, tw), max(1, th)), Image.LANCZOS), b))
            # 列宽要同时容得下"图"和"标注"：标签带目标喂图尺寸后会变长，
            # 只按图宽算列宽会让长标签压到相邻格。
            _tmpd = ImageDraw.Draw(Image.new("RGB", (8, 8)))
            lab_w = max(int(_tmpd.textlength(label(t[1]), font=small)) for t in tiles)
            col_w = max(max(t[0].width for t in tiles), lab_w) + pad * 2
            row_h = cell_h + bar + pad * 2
            rows = int(math.ceil(n / c))
            out = Image.new("RGB", (col_w * c, row_h * rows), (250, 250, 252))
            d = ImageDraw.Draw(out)
            for i, (im, b) in enumerate(tiles):
                r_, c_ = divmod(i, c)
                cx, cy = c_ * col_w, r_ * row_h
                d.rectangle([cx + 1, cy + 1, cx + col_w - 2, cy + row_h - 2],
                            outline=(190, 180, 210))
                out.paste(im, (cx + (col_w - im.width) // 2, cy + pad))
                d.text((cx + pad, cy + pad + cell_h + 2), label(b),
                       fill=(60, 40, 90), font=small)
            return out

        imgs = []
        if mode in ("overlay", "both"):
            imgs.append(overlay_img())
        if mode in ("sheet", "both"):
            imgs.append(sheet_img())
        if not imgs:
            imgs = [sheet_img()]
        wmax = max(im.width for im in imgs)
        htot = sum(im.height for im in imgs) + (6 if len(imgs) > 1 else 0)
        canvas = Image.new("RGB", (wmax, htot), (255, 255, 255))
        y = 0
        for im in imgs:
            canvas.paste(im, (0, y))
            y += im.height + (6 if len(imgs) > 1 else 0)
        arr = np.array(canvas).astype(np.float32) / 255.0
        return (torch.from_numpy(arr).unsqueeze(0),)


class GemDrawBoxes:
    """
    把 VL 找字吐出的坐标画成红框叠在原图上（ItsGemTools）。

    只做"看得见"：解析模型输出的 JSON（含被截断、半截闭合的情况）里的四元组，
    按 0-1000 归一化还原到原图，画红色矩形、可选标序号。不建块、不外扩、
    不交给下游任何结构 —— 用它核对"模型到底框在哪、有没有漏、有没有重复"。

    两种格式都吃得下：
      · [[x1,y1,x2,y2], ...]                 —— 纯坐标数组
      · [[h,x1,y1,x2,y2,"文本"], ...]        —— 带横竖标记与转写文本（首字母 h/v/n 不参与坐标）
    坐标一律先当 0-1000 归一化；若出现 >1000.5 的数，改按像素原样画（模型偶尔直接给像素）。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "原图：框按这张图的宽高还原，归一键比例一致，所以画在缩放图上和原图上位置相同"}),
                "text": ("STRING", {"multiline": True, "default": "",
                    "tooltip": "VL 节点的原始输出（整段贴进来即可，截断/多余解释都不影响解析）"}),
                "line_width": ("INT", {"default": 4, "min": 1, "max": 24, "step": 1,
                    "tooltip": "红框线宽（px，按原图像素计）"}),
                "draw_index": ("BOOLEAN", {"default": True, "label_on": "标序号", "label_off": "只画框",
                    "tooltip": "开＝每个框左上角标 b00、b01…；关＝只留红框，画面更干净"}),
                "color": ("STRING", {"default": "#FF0000",
                    "tooltip": "框颜色，十六进制 #RRGGBB"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("marked", "report")
    FUNCTION = "draw"
    CATEGORY = "ItsGemTools/text"

    @staticmethod
    def _parse(text, w, h):
        """从任意脏文本里捞出四元组，返回 (boxes, dropped, mode)。"""
        import re as _re
        boxes, seen, dropped = [], set(), 0
        px_mode = False
        raw = str(text or "")
        # 按 [ 与 { 切块：每块开头的几个数字就是这一框的坐标（带 h/v/n 前缀也不影响）
        for chunk in _re.split(r"[\[\{]", raw):
            nums = _re.findall(r"-?\d+(?:\.\d+)?", chunk)
            if len(nums) < 4:
                continue
            v = [float(x) for x in nums[:4]]
            if max(v) > 1000.5:                      # 模型直接给像素
                px_mode = True
                x0, y0, x1, y1 = v
            else:
                x0, y0, x1, y1 = (v[0] / 1000.0 * w, v[1] / 1000.0 * h,
                                  v[2] / 1000.0 * w, v[3] / 1000.0 * h)
            x0, x1 = sorted((max(0.0, x0), min(float(w - 1), x1)))
            y0, y1 = sorted((max(0.0, y0), min(float(h - 1), y1)))
            if x1 - x0 < 3 or y1 - y0 < 3:           # 越界或退化的框直接丢
                dropped += 1
                continue
            key = (round(x0), round(y0), round(x1), round(y1))
            if key in seen:                          # 模型重复输出同一个框只留一个
                dropped += 1
                continue
            seen.add(key)
            boxes.append(key)
        mode = "像素" if px_mode else "归一化"
        return boxes, dropped, mode

    def draw(self, image, text, line_width=4, draw_index=True, color="#FF0000"):
        import re as _re
        from PIL import ImageDraw, ImageFont

        arr = image.detach().to(device="cpu", dtype=torch.float32).numpy()
        if arr.ndim == 3:
            arr = arr[None, ...]
        rgb = (arr[0] * 255.0).clip(0, 255).astype(np.uint8)
        pil = Image.fromarray(rgb).convert("RGB")
        w, h = pil.size
        boxes, dropped, mode = self._parse(text, w, h)

        col = (255, 0, 0)
        m = _re.match(r"^#?([0-9a-fA-F]{6})$", str(color).strip())
        if m:
            s = m.group(1)
            col = (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))

        d = ImageDraw.Draw(pil)
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            d.rectangle([x0, y0, x1, y1], outline=col, width=int(line_width))
            if draw_index:
                try:
                    f = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 22)
                except Exception:
                    f = ImageFont.load_default()
                ty = max(0, y0 - 26)
                d.text((x0 + 3, ty), f"b{i:02d}", fill=(255, 255, 0), font=f)

        report = (f"解析到 {len(boxes)} 个框（坐标模式={mode}，丢弃/重复 {dropped} 个）；"
                  f"画在 {w}x{h} 上，线宽 {int(line_width)}")
        print("[GemDrawBoxes] " + report)
        out = torch.from_numpy(np.array(pil).astype(np.float32) / 255.0).unsqueeze(0)
        return (out, report)


class GemImageFromPath:
    """
    按绝对路径直接读一张图（ItsGemTools）。

    LoadImage 只能从 input 目录里挑选文件；批量跑一个 case 目录、尤其是网络共享
    （\\\\192.168.0.205\\projects\\...）时，来回拷进 input 很折腾。这个节点直接按
    路径读，UNC 共享路径也支持。

    - 允许多余的引号/首尾空格，正反斜杠混写都行
    - 读不到时直接抛出带完整路径的错误，不会静默返回空图
    - 输出 path_used 方便核对到底读了哪张
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "图片绝对路径；也支持 UNC 共享路径，如 \\\\192.168.0.205\\projects\\course\\ep10\\case\\a.png",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "path_used")
    FUNCTION = "load"
    CATEGORY = "ItsGemTools/text"

    def load(self, path):
        from PIL import ImageOps
        p = str(path or "").strip().strip('"').strip("'").strip()
        if not p:
            raise ValueError("Image From Path: path 为空，请填图片绝对路径")
        p = os.path.expandvars(os.path.expanduser(p))
        if not os.path.isfile(p):
            raise ValueError(f"Image From Path: 找不到文件 -> {p}")
        im = Image.open(p)
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:
            pass
        im = im.convert("RGB")
        arr = np.array(im).astype(np.float32) / 255.0
        return (torch.from_numpy(arr).unsqueeze(0), p)


class GemBlocksPlan:
    """
    切片规划（ItsGemTools）：只把识别后的块切成"方 + 字少"的片，不重绘。

    为什么单独拆这一步：切块是"字串行 / 整体偏移"的机制性防线（Qwen 内部按 ~1.6
    比例切 tile，每个 tile 都拿同一段完整 inject，于是整段字在每个 tile 重写一遍），
    但它原本藏在 GemTextRestoreBatch 内部，跑一次要加载模型、要等重绘，切片对不对
    根本来不及看。这个节点把切块与尺寸估算从重绘里剥出来，纯计算、秒级返回，
    可以先把"片切得对不对"看明白，再决定要不要往下修。

    输出：
      - blocks  ：切好的子段（仍用原图坐标系，PasteBack 可直接贴回；可直接接
                  RestoreBatch 重绘，因为复用的是同一套 _split_block / _comfort_fit，
                  这里看到的段就是重绘时真正会送去的那几段）
      - preview ：切片联系表（每段从原图裁出、等高校正，标注原尺寸/比例/字数/
                  放大倍数/目标喂图尺寸）
      - plan    ：文字明细，一段一行，带 inject 原文 —— 查"字有没有切串"最直接

    只切不修：不加载任何模型、不写盘、不占显存。切不出字的空段照样画出来并标 skip。
    """

    # 目标喂图尺寸的估算口径，与 GemTextRestoreBatch 默认档保持一致
    FIT_MIN_SHORT = 512
    FIT_MIN_AREA = 0.25
    FIT_MAX_LONG = 2048
    FIT_MIN_GLYPH = 64
    FIT_MAX_UPSCALE = 8.0
    FIT_TILE_MP = 3.6
    PREVIEW_MAX = 40

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "源图：必须和 detect / brain 用的是同一张原图，切块按它的像素坐标裁"}),
                "blocks": ("DETECT_GROUPS", {"tooltip": "识别后的块：接 Brain 的 blocks（看全量）或 Filter 的 ok_blocks（看真正要修的）"}),
                "split": ("BOOLEAN", {"default": True, "label_on": "拆段", "label_off": "不拆",
                    "tooltip": "开=把长宽比超过 max_ratio 的块沿长边拆成子段；关=原样通过，只做尺寸估算"}),
                "max_ratio": ("FLOAT", {"default": 3.7, "min": 1.05, "max": 8.0, "step": 0.05,
                    "tooltip": "不切的容忍线，33:9≈3.7。块的比例没超过就不动它；超过了才切，切到每段都不超过这条线即止（不求切成 1:1）。字数和字号都不参与判断"}),
                "split_overlap": ("INT", {"default": 0, "min": 0, "max": 256, "step": 2,
                    "tooltip": "相邻子段的重叠量。刀口落在\"整列无墨\"的字缝上时不需要重叠（重叠会把前一个字切掉一截、inject 错位一个字符）；块内找不到字缝就不切。仅离线无像素时按字宽重叠兜底"}),
                "fit": ("BOOLEAN", {"default": True, "label_on": "算尺寸", "label_off": "只报表",
                    "tooltip": "开=估算每段送进 Qwen 该用多少像素（k 放大倍数 + 目标宽高写进标注与明细），口径同 RestoreBatch 默认档，不额外加参数"}),
                "align": ("INT", {"default": 1, "min": 1, "max": 128, "step": 1,
                    "tooltip": "边长的对齐单位 px（1=不对齐，默认）。回贴是按原框 resize 回去的、尺寸不一致也不会偏移，所以对齐不是必需；想避开 VAE 内部补零到 16/32 的取整抖动时可设 32——只往外扩、优先扩进无墨空白"}),
                "pad_r": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "留白（默认关 0）：切完后每片以自身中心为准、四边各再外扩 pad_r×字身。只向外扩、不裁原选区；与邻居撞了就在两框原选区的空隙中线上交割，不会切进字里。0.5=半个字身（实测会把上一行字的下摆和版面边框线吃进切片，已回退）"}),
                "split_empty": ("BOOLEAN", {"default": False, "label_on": "空块也切", "label_off": "空块不切",
                    "tooltip": "空块（还没识字、没有 inject）是否也切：关＝原样通过，等识字后再按字缝切；开＝按长边纯几何等分切，分段数 n=ceil(比例/max_ratio)，与有字块口径一致。步骤1「只切不修」必须打开，否则超线竖条看不到片"}),
            },
        }

    RETURN_TYPES = ("DETECT_GROUPS", "IMAGE", "STRING")
    RETURN_NAMES = ("blocks", "preview", "plan")
    FUNCTION = "plan"
    CATEGORY = "ItsGemTools/text"

    @staticmethod
    def _txt(blk):
        return str(blk.get("inject") or blk.get("text") or "")

    def plan(self, image, blocks, split=True, max_ratio=3.7, split_overlap=12, fit=True,
             align=1, pad_r=0.0, split_empty=False):
        pil_full = Image.fromarray(
            (image[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)).convert("RGB")
        gray_full = np.array(pil_full.convert("L"), dtype=np.float32)
        rgb_full = np.array(pil_full, dtype=np.float32)
        W, H = pil_full.size

        # 0) 先统一扩选区（只看像素，不看文字）；仍超线的再跟同栏邻居合并凑比例。
        #    这两步都排在"切"前面：能扩就扩、扩不动就合并，最后才轮到切。
        blocks = list(blocks or [])
        # 大字块（刊名/主标题，字高超过 max_bh 的那类）只参与标框，不进切片：
        # 财新封面整块刊头被 det 框成 1223x412、字身 299，比例 2.97 又没超线，
        # 于是被整块切出来、连钞票图案一起当"文字片"送去修 —— 那种巨标本就清晰，
        # 送修只会被整 tile 重写洗坏，还白占一张算力。这里直接把它从切片里摘出去，
        # 明细里单独列出来，标框预览里仍能看见它（证明没漏）。
        big_blocks = [dict(b) for b in blocks if b.get("big_text")]
        blocks = [b for b in blocks if not b.get("big_text")]
        if split:
            expanded = []
            for raw in blocks:
                b = dict(raw)
                if b.get("status") == "skip":
                    expanded.append(b)
                    continue
                box, _grew = GemTextRestoreBatch._expand_box(
                    b, blocks, float(max_ratio), (W, H), gray_full, rgb=rgb_full)
                b["xyxy"] = [int(v) for v in box]
                expanded.append(b)
            blocks = GemTextRestoreBatch._coalesce_for_ratio(expanded, float(max_ratio))

        # 1) 切块：与 RestoreBatch 走同一套算法，保证"这里看到的段 = 重绘时真正的段"
        segs, n_split_parent = [], 0
        for raw in (blocks or []):
            blk = dict(raw)
            try:
                x0, y0, x1, y1 = [int(round(float(v))) for v in blk["xyxy"]]
            except Exception:
                continue
            txt = self._txt(blk)
            if not split or blk.get("status") == "skip":
                segs.append((blk, (x0, y0, x1, y1), txt))
                continue
            if not txt and not split_empty:
                # 还没识字（第 1 段 detect 直连 plan）：切分要按文字比例分配 inject，
                # 没有字就先不切；但扩选区只依赖像素、跟文本无关，照做 ——
                # 否则联系表上的框跟真跑起来（识字后）的框不一致，看的人会被误导。
                box2, _grew = GemTextRestoreBatch._expand_box(
                    blk, blocks, float(max_ratio), (W, H), gray_full, rgb=rgb_full)
                segs.append((blk, box2, txt))
                continue
            if not txt:
                # 空块也切：没有字就没有字缝，只能按长边几何等分；
                # 段数沿用同一条 max_ratio，保证与有字块的分段口径一致。
                bw, bh = x1 - x0, y1 - y0
                br = max(bw, bh) / max(1, min(bw, bh))
                n = int(math.ceil(br / float(max_ratio))) if br > float(max_ratio) else 1
                if n >= 2:
                    step = (bw if bw >= bh else bh) / float(n)
                    for q in range(n):
                        if bw >= bh:
                            pbox = (int(round(x0 + q * step)), y0,
                                    int(round(x0 + (q + 1) * step)), y1)
                        else:
                            pbox = (x0, int(round(y0 + q * step)), x1,
                                    int(round(y0 + (q + 1) * step)))
                        seg = dict(blk)
                        seg["parent_id"] = blk.get("id", "")
                        seg["part"] = [q, n]
                        segs.append((seg, pbox, ""))
                    n_split_parent += 1
                else:
                    segs.append((blk, (x0, y0, x1, y1), ""))
                continue
            pieces = GemTextRestoreBatch._split_block(
                blk, txt, float(max_ratio), int(split_overlap), gray_full,
                others=blocks, bounds=(W, H), rgb=rgb_full)
            if len(pieces) > 1:
                n_split_parent += 1
            segs.extend(pieces)

        # 1.5) 统一留白：每片以自身中心为准、四边各外扩 pad_r×字身。
        #      为什么要这一步：v5 那套"按比例扩框"一旦比例达标就收手，紧贴着字边，
        #      财新 12 片实测 g03 左边「零」、g07 右边「迁」、g11 底部条码都被切掉笔画。
        #      比例与字身是两个诉求，一个管"长宽比合不合规"，一个管"字别贴边"，
        #      必须分开做，否则调比例就会把字切掉。
        pads = None
        if float(pad_r) > 0 and segs:
            pend = []
            for blk, box, inject in segs:
                b0 = tuple(int(v) for v in box)
                e = float(pad_r) * float(blk.get("bh") or 0)
                if e <= 0:
                    pend.append({"box": list(b0), "box0": b0, "want": 0})
                    continue
                pend.append({"box": [max(0, int(round(b0[0] - e))), max(0, int(round(b0[1] - e))),
                                     min(W, int(round(b0[2] + e))), min(H, int(round(b0[3] + e)))],
                             "box0": b0, "want": int(round(e))})
            # 邻居撞了就交割，但刀必须落在两框"原选区"之间的空隙里 ——
            # 只吃留白、绝不裁进原选区（否则等于把刚加上的留白从另一头砍掉）。
            # 若两个原选区本身就重叠（没有安全刀），相撞的两边一律不扩、各守 box0 边，
            # 把重叠留给上游处理，本步骤保证"只扩不裁"。
            for _ in range(12):
                hit = False
                for i in range(len(pend)):
                    for j in range(i + 1, len(pend)):
                        a, b = pend[i], pend[j]
                        ax0, ay0, ax1, ay1 = a["box"]
                        bx0, by0, bx1, by1 = b["box"]
                        ix = min(ax1, bx1) - max(ax0, bx0)
                        iy = min(ay1, by1) - max(ay0, by0)
                        if ix <= 0 or iy <= 0:
                            continue
                        if iy <= ix:
                            up, dn = (a, b) if ay0 <= by0 else (b, a)
                            lo, hi = up["box0"][3], dn["box0"][1]
                            if lo <= hi:
                                mid = (lo + hi) // 2
                                up["box"][3] = mid; dn["box"][1] = mid
                            else:
                                up["box"][3] = lo; dn["box"][1] = hi
                        else:
                            lf, rt = (a, b) if ax0 <= bx0 else (b, a)
                            lo, hi = lf["box0"][2], rt["box0"][0]
                            if lo <= hi:
                                mid = (lo + hi) // 2
                                lf["box"][2] = mid; rt["box"][0] = mid
                            else:
                                lf["box"][2] = lo; rt["box"][0] = hi
                        hit = True
                if not hit:
                    break
            segs = [(blk, tuple(p["box"]), inject) for (blk, _b, inject), p in zip(segs, pend)]
            pads = pend

        # 2) 尺寸估算 + 汇总
        out_blocks = []
        for si, (blk, box, inject) in enumerate(segs):
            b = dict(blk)
            box = [int(v) for v in box]
            # 32 倍数对齐（只往外扩、优先扩进空白）。放在估算尺寸之前，
            # 保证联系表上看到的片 = 真正送进重绘的那块像素。
            if int(align) > 1:
                nb, ainfo = GemTextRestoreBatch._align_unit(
                    box, (W, H), int(align), gray_full)
                if ainfo.get("grow", [0, 0]) != [0, 0]:
                    b["align"] = ainfo
                box = [int(v) for v in nb]
            b["xyxy"] = [int(v) for v in box]
            b["inject"] = inject
            if pads:
                p0 = pads[si]
                b0 = p0["box0"]
                b["pad"] = {"want": int(p0["want"]),
                            "act": [int(b0[1] - box[1]), int(box[3] - b0[3]),
                                    int(b0[0] - box[0]), int(box[2] - b0[2])]}
            if b.get("parent_id") and not inject.strip():
                b["status"] = "skip"  # 切出来这段没字：不重绘、保留原像素
            if fit and inject.strip():
                crop = pil_full.crop(box)
                f = GemTextRestoreBatch._comfort_fit(
                    crop.size, inject, self.FIT_MIN_SHORT, self.FIT_MIN_AREA,
                    self.FIT_MAX_LONG, self.FIT_MIN_GLYPH, self.FIT_MAX_UPSCALE,
                    self.FIT_TILE_MP, glyph_px=b.get("bh"))
                b["fit_scale"] = f["k"]
                b["fit_wh"] = [f["w"], f["h"]]
                b["megapixels"] = f["megapixels"]
                if f["warn"]:
                    b["comfort_warn"] = f["warn"]
            out_blocks.append(b)

        # 3) 联系表：复用已交付的 GemBlocksPreview（sheet 模式），标签自动带上喂图尺寸
        preview = GemBlocksPreview().render(
            image, out_blocks, "sheet", self.PREVIEW_MAX, 0)[0]

        # 4) 文字明细
        n_skip = sum(1 for b in out_blocks if b.get("status") == "skip")
        total_chars = sum(len(self._txt(b).replace("\n", "")) for b in out_blocks)
        lines = [
            "=== 切片明细（只切不修）===",
            f"源图 {W}x{H}   输入块 {len(blocks or []) + len(big_blocks)} 个 → 切出 {len(out_blocks)} 段"
            f"（其中 {n_split_parent} 个块被拆开，{n_skip} 段空字跳过，"
            f"大字块 {len(big_blocks)} 个不切）",
            f"口径 max_ratio={float(max_ratio):.2f}  split_overlap={int(split_overlap)}  "
            f"fit={'on' if fit else 'off'}  align={int(align)}",
            "",
            "id        xyxy                    原w x h   比例  字数  放大   目标喂图    提示",
            "-" * 92,
        ]
        for b in sorted(out_blocks, key=lambda q: (q["xyxy"][1], q["xyxy"][0])):
            x0, y0, x1, y1 = b["xyxy"]
            w, h = max(1, x1 - x0), max(1, y1 - y0)
            r = max(w, h) / max(1, min(w, h))
            c = len(self._txt(b).replace("\n", ""))
            k = b.get("fit_scale")
            fw, fh = b.get("fit_wh", [0, 0])
            note = ("!" + str(b["comfort_warn"])) if b.get("comfort_warn") else ""
            if b.get("no_split_small"):
                note = (note + " 小块不切").strip()
            if b.get("status") == "skip":
                note = (note + " skip").strip()
            row = (f"{str(b.get('id', '?')):<9} {x0},{y0},{x1},{y1:<12}"
                   f"{w:>5}x{h:<5} {r:>5.2f} {c:>4}  ")
            row += (f"{k:.2f}" if k else " -  ")
            row += (f"  {fw}x{fh:<6}" if fw else "  -         ")
            row += f"  {note}"
            lines.append(row)
            if c:
                lines.append(f"          “{self._txt(b).replace(chr(10), ' / ')}”")
        lines.append("")
        # 段是否真的落在容差线以内：超了说明算法没按 max_ratio 切开，要报出来
        r_over = 0
        for b in out_blocks:
            w0, h0 = b["xyxy"][2] - b["xyxy"][0], b["xyxy"][3] - b["xyxy"][1]
            if max(w0, h0) / max(1, min(w0, h0)) > float(max_ratio) + 0.05:
                r_over += 1
        lines.append(f"合计 {len(out_blocks)} 段 / {total_chars} 字；"
                     f"超过 {float(max_ratio):.2f}:1 的段 {r_over} 个")
        if big_blocks:
            lines.append(f"大字块 {len(big_blocks)} 个（字高 > max_bh，保留原像素不修，"
                         f"标框预览里能看到）：")
            for bb in big_blocks:
                bx0, by0, bx1, by1 = [int(v) for v in bb["xyxy"]]
                lines.append(f"  {bb.get('id', '?')} {bx0},{by0},{bx1},{by1}   "
                             f"{bx1 - bx0}x{by1 - by0}   bh={float(bb.get('bh') or 0):.0f}")
        if int(align) > 1:
            n_align = sum(1 for b in out_blocks if b.get("align"))
            if n_align:
                lines.append(f"为凑 {int(align)} 倍数而扩边的段 {n_align} 个"
                             f"（只向外扩、先吃无墨空白，不裁掉原选区）")
            bad = []
            for b in out_blocks:
                bw, bh = b["xyxy"][2] - b["xyxy"][0], b["xyxy"][3] - b["xyxy"][1]
                if bw % int(align) or bh % int(align):
                    bad.append(f'{b.get("id", "?")}:{bw}x{bh}')
            if bad:
                lines.append(f"贴图像边、凑不到 {int(align)} 倍数的段 {len(bad)} 个（下游补零）："
                             + ", ".join(bad[:8]))

        if pads:
            short = [b for b in out_blocks
                     if b.get("pad") and min(b["pad"]["act"]) < b["pad"]["want"] - 1]
            lines.append(f"统一留白 pad_r={float(pad_r):.2f}×字身：{len(out_blocks)} 片，"
                         f"四边留满 {len(out_blocks) - len(short)} 片")
            if short:
                lines.append(f"  留白被邻居/图边挤掉的 {len(short)} 片（只吃留白，原选区未裁）："
                             + ", ".join(f'{b.get("id", "?")}留{min(b["pad"]["act"])}/{b["pad"]["want"]}'
                                         for b in short[:8]))

        # 面积不足要分成两种：整块本身就太小（字太小，先预放大）与切开后才不够的（切碎了）
        small_parent = set()
        for raw in (blocks or []):
            bl = dict(raw)
            t = self._txt(bl)
            if not t.strip():
                continue
            try:
                bx = [int(round(float(v))) for v in bl["xyxy"]]
            except Exception:
                continue
            f = GemTextRestoreBatch._comfort_fit(
                (max(1, bx[2] - bx[0]), max(1, bx[3] - bx[1]),), t,
                self.FIT_MIN_SHORT, self.FIT_MIN_AREA, self.FIT_MAX_LONG,
                self.FIT_MIN_GLYPH, self.FIT_MAX_UPSCALE, self.FIT_TILE_MP)
            if "upscale<" in f["warn"] or "area>" in f["warn"]:
                small_parent.add(bl.get("id"))
        split_short = sum(1 for b in out_blocks
                          if ("upscale<" in str(b.get("comfort_warn", ""))
                              or "area>" in str(b.get("comfort_warn", "")))
                          and b.get("parent_id") not in small_parent)
        src_short = len(small_parent)
        if split_short:
            lines.append(f"因切碎而面积不足的段 {split_short} 个：整块本来够，切开后凑不到 "
                         f"{self.FIT_MIN_AREA:g}MP —— 把 max_ratio 再往上提（或直接关 split）")
        if src_short:
            lines.append(f"整块本身就够不到 {self.FIT_MIN_AREA:g}MP 的块 {src_short} 个："
                         f"字太小（最矮的块只有 "
                         f"{min([b['xyxy'][3] - b['xyxy'][1] for b in out_blocks if b['xyxy'][3] - b['xyxy'][1] > 0] or [0])}px 高），"
                         f"放大 {self.FIT_MAX_UPSCALE:g}× 也不够 —— 这是切分救不了的，先预放大原图再检测")
        short_n = sum(1 for b in out_blocks if "short<" in str(b.get("comfort_warn", "")))
        if short_n:
            lines.append(f"短边<512 的段 {short_n} 个：短边只做报告，不阻断重绘（窄条硬拉会把字放大到失真）")
        # 碎段提醒：每段字数太少时模型没有上下文，容易把这段写成别的字。
        # 这是"比例上限"和"字宽≈字高"两个物理事实撞在一起的结果，不是 bug：
        # 段宽 = max_ratio × 段高，而字宽往往小于字高，所以矮条上 1.4 只够放 2~3 个字。
        if split and out_blocks:
            avg = total_chars / max(1, len(out_blocks))
            if avg < 3.0:
                lines.append(f"注意：平均每段只有 {avg:.1f} 字，偏碎。当前容差线是 {float(max_ratio):.2f}:1，"
                             f"往上提段更少、每段字更多（33:9 就是 3.7）")
            if len(out_blocks) > self.PREVIEW_MAX:
                lines.append(f"注意：段数 {len(out_blocks)} 超过联系表上限 {self.PREVIEW_MAX}，"
                             f"连续表只画前 {self.PREVIEW_MAX} 段，剩余见上面的明细")
        return (out_blocks, preview, "\n".join(lines))


class GemShowText:
    """文本显示节点（ItsGemTools）。

    接收上游 STRING（报告/识别文本等），在节点本体上展示；文本原样向下游透传。
    不依赖 pysssss / AusBoss 等第三方显示节点。后端把文本放进 ui 负载，
    前端扩展 itsgemtools_show_text.js 负责渲染到节点上。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {
                    "forceInput": True,
                    "tooltip": "要显示的文本，接上游 STRING 输出；也可手填。文本原样透传到下游",
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "show"
    OUTPUT_NODE = True
    CATEGORY = "ItsGemTools/text"

    def show(self, text):
        shown = text if isinstance(text, str) else str(text)
        return {"ui": {"text": [shown]}, "result": (shown,)}


NODE_CLASS_MAPPINGS = {
    "maskfeather": MaskFeather,
    "SetImageAlpha": SetImageAlpha,
    "SetMaskedAlpha": SetMaskedAlpha,
    "AdjustColor": AdjustColor,
    "AdjustEffect": AdjustEffect,
    "Adjust": Adjust,
    "SkinBeauty": SkinBeauty,
    "LayerComposite": LayerComposite,
    "BeforeAfterPreview": BeforeAfterPreview,
    # 键用 ItsGemImageCompare：避免覆盖 ComfyUI 内置同名 ImageCompare(Compare Images) 节点
    "ItsGemImageCompare": ImageCompare,
    "SetImageVar": SetImageVar,
    "GetImageVar": GetImageVar,
    # Tile Upscale 复刻 + 几何配准（QwenImage 2.1 + 自训 LoRA 适配）
    "GemTiledUpscale": GemTiledUpscale,
    "GemTiledUpscaleStitch": GemTiledUpscaleStitch,
    # 方形固定边长切块（tile 恒为 tile_size × tile_size，对齐 2048 训练切片）
    "GemTiledSquareUpscale": GemTiledSquareUpscale,
    # Color Calibrator：复刻自 BlueBox ColorCalibratorBlueBox（独立命名，互不覆盖）
    "GemColorCalibrator": GemColorCalibrator,
    # Image Crop By Mask：复刻自 KJNodes ImageCropByMask（独立命名，kjnodes 原版零改动）
    "GemImageCropByMask": GemImageCropByMask,
    # 文字区检测 + 自然成组
    "GemTextDetectGroups": GemTextDetectGroups,
    # VL 语义框选：grounding + 横竖判定 + 2×字身合框 + padding 扩框（可直接替换 DetectGroups）
    "GemTextBlocksVL": GemTextBlocksVL,
    # 大脑：8B VL 逐块识字 + GT 覆盖
    "GemTextBrainRecognize": GemTextBrainRecognize,
    # 手端：逐块 QwenImage2.1 重绘批处理（V7 及更早，单节点封装）
    "GemTextRestoreBatch": GemTextRestoreBatch,
    # V8：几何规划（切片/放大）与 VL 显式写词解耦
    "GemTextRestorePlan": GemTextRestorePlan,
    "GemTextRestoreApply": GemTextRestoreApply,
    # V8 显式 VL：逐片识字写词（替代内置 TextGenerate 不逐片的问题）
    "GemTextVlBatch": GemTextVlBatch,
    # 文字块拦截过滤：skip 阈值参数化为 widget
    "GemTextBlockFilter": GemTextBlockFilter,
    # 修好块按坐标掩膜贴回放大底图
    "GemTextPasteBack": GemTextPasteBack,
    # 文字块预览：把任意阶段的 DETECT_GROUPS 画成联系表 / 框叠加图（逐环节看问题）
    "GemBlocksPreview": GemBlocksPreview,
    # 切片规划：只切块不重绘，先看清"片切得方不方、字多不多"再决定修
    "GemBlocksPlan": GemBlocksPlan,
    # 按绝对路径/UNC 读图：绕开 LoadImage 只认 input 目录的限制
    "GemImageFromPath": GemImageFromPath,
    # 自有文本显示节点（替代 ShowText|pysssss）
    "GemShowText": GemShowText,
    # 把 VL 输出的坐标画成红框叠原图：只做可视化核对，不建块不给下游结构
    "GemDrawBoxes": GemDrawBoxes,
    # 批量出图 / Image Folder：复刻自 AusBoss AUSBOSS_NODES_ImageFolder（独立命名，AusBoss 原版零改动）
    "GemImageFolder": GemImageFolder,
    # 多图加载预览：文件夹网格预览，选中一张或整批出线到下游 IMAGE 入参
    "GemImageGallery": GemImageGallery,
    # 保存节点：复刻自 ComfyUI 内置 SaveImageAdvanced，追加 JPG（默认 JPG、视觉无损下体积最小）
    "GemSaveImageAdvanced": GemSaveImageAdvanced,
    # 前端纯标注节点：后端空实现，保证后端认识该类型（不报 missing node）
    "Label (ItsGemTools)": GemLabel,
    # 前端纯虚拟节点：按组快速旁路（同 Label 的处理，后端只需认识类型）
    "Fast Groups Bypasser (ItsGemTools)": GemFastGroupsBypasser,
    # 旧名称保留映射（菜单中隐藏），保证历史保存的工作流仍能加载。
    "SAM3DistanceFeather": MaskFeather,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "maskfeather": "maskfeather",
    "SetImageAlpha": "Set Image Alpha",
    "SetMaskedAlpha": "Set Masked Alpha",
    "AdjustColor": "Adjust Color",
    "AdjustEffect": "Adjust Effect",
    "Adjust": "Adjust Color & Effect",
    "SkinBeauty": "Skin Beauty",
    "LayerComposite": "Layer Composite",
    "BeforeAfterPreview": "Before/After Preview",
    "ItsGemImageCompare": "Image Compare A/B",
    "SetImageVar": "Set Image Variable",
    "GetImageVar": "Get Image Variable",
    "GemTiledUpscale": "Tiled Upscale (ItsGemTools)",
    "GemTiledUpscaleStitch": "Tiled Upscale Stitch (ItsGemTools)",
    "GemTiledSquareUpscale": "Tiled Square Upscale (ItsGemTools)",
    "GemColorCalibrator": "Color Calibrator (ItsGemTools)",
    "GemImageCropByMask": "Image Crop By Mask (ItsGemTools)",
    "GemTextDetectGroups": "Text Detect Groups (ItsGemTools)",
    "GemTextBlocksVL": "Text Blocks VL / 语义框选 (ItsGemTools)",
    "GemTextBrainRecognize": "Text Brain Recognize (ItsGemTools)",
    "GemTextRestoreBatch": "Text Restore Batch (ItsGemTools)",
    "GemTextRestorePlan": "Text Restore Plan (ItsGemTools)",
    "GemTextRestoreApply": "Text Restore Apply (ItsGemTools)",
    "GemTextVlBatch": "Text VL Batch (ItsGemTools)",
    "GemTextBlockFilter": "Text Block Filter (ItsGemTools)",
    "GemTextPasteBack": "Text Paste Back (ItsGemTools)",
    "GemBlocksPreview": "Blocks Preview (ItsGemTools)",
    "GemBlocksPlan": "Blocks Plan 切片规划 (ItsGemTools)",
    "GemImageFromPath": "Image From Path (ItsGemTools)",
    "GemShowText": "Show Text (ItsGemTools)",
    "GemDrawBoxes": "Draw Boxes 红框标注 (ItsGemTools)",
    "GemImageFolder": "Image Folder (ItsGemTools)",
    "GemImageGallery": "Image Gallery (ItsGemTools)",
    "GemSaveImageAdvanced": "Save Image (Advanced+JPG) (ItsGemTools)",
    "Label (ItsGemTools)": "Label (ItsGemTools)",
    "Fast Groups Bypasser (ItsGemTools)": "Fast Groups Bypasser (ItsGemTools)",
    # 空字符串让旧节点名在右键菜单中隐藏，仅作为工作流兼容别名。
    "SAM3DistanceFeather": "",
}

