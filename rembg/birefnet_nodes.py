# -*- coding: utf-8 -*-
"""BiRefNet 系列节点（ItsGemTools 复刻版）

上游对应：
  LoadRembgByBiRefNetModel <- ComfyUI_BiRefNet_ll/birefnetNode.py: LoadRembgByBiRefNetModel
  RembgByBiRefNet          <- ComfyUI_BiRefNet_ll/birefnetNode.py: RembgByBiRefNet

差异：
  * 模型库（birefnet/）已内置为 rembg/birefnet_lib，kornia / huggingface_hub 全部可选；
  * 前处理、mask 还原、前景细化（Photoroom fast-foreground-estimation 近似）逻辑与上游一致；
  * 输入签名保留 model + images，可选参数与 Advanced 版默认值一致。

_version: v1
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .gem_utils import (log, tensor2pil, pil2tensor, resolve_model_path, scan_models)
from .birefnet_lib.models.birefnet import BiRefNet
from .birefnet_lib.utils import check_state_dict

try:
    import safetensors.torch as st
except Exception:
    st = None

MODEL_EXTS = (".safetensors", ".pth")
UPSCALE_MODES = ["bilinear", "nearest", "nearest-exact", "bicubic"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LITE_MODELS = {"General-Lite.safetensors", "General-Lite-2K.safetensors",
               "Matting-Lite.safetensors"}
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


# ---------------------------------------------------------------- 前处理
def _interpolate_mode(name):
    return {"bilinear": "bilinear", "nearest": "nearest", "nearest-exact": "nearest-exact",
            "bicubic": "bicubic"}.get(name, "bilinear")


def preprocess(image_bchw, height, width, upscale_method):
    """等价于上游 ImagePreprocessor.proc：Resize -> ImageNet Normalize（不除以 255，上游即如此）"""
    x = F.interpolate(image_bchw.float(), size=(height, width),
                      mode=_interpolate_mode(upscale_method), align_corners=False if
                      _interpolate_mode(upscale_method) != "nearest" else None)
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def common_upscale(x, w, h, method):
    try:
        from comfy.utils import common_upscale as cu
        return cu(x, w, h, method, "disabled")
    except Exception:
        return F.interpolate(x, size=(h, w), mode=_interpolate_mode(method), align_corners=False)


def filter_mask(mask, threshold=4e-3):
    """阈值以下直接清零（上游 filter_mask）"""
    if threshold <= 0:
        return mask
    binary = mask > threshold
    return mask * binary


# ---------------------------------------------------------------- 前景细化
def _fb_blur_fusion(image, Fimg, Bimg, alpha, r=90):
    """Photoroom fast-foreground-estimation（cv2.blur 版，上游 util.py 同款）"""
    import cv2
    blurred_alpha = cv2.blur(alpha, (r, r))[:, :, None]
    blurred_fa = cv2.blur(Fimg * alpha, (r, r))
    blurred_f = blurred_fa / (blurred_alpha + 1e-5)
    blurred_b1a = cv2.blur(Bimg * (1 - alpha), (r, r))
    blurred_b = blurred_b1a / ((1 - blurred_alpha) + 1e-5)
    out = blurred_f + alpha * (image - alpha * blurred_f - (1 - alpha) * blurred_b)
    return np.clip(out, 0, 1), blurred_b


def refine_foreground_pil(image, mask, r1=91, r2=7):
    if mask.size != image.size:
        mask = mask.resize(image.size)
    img = np.array(image.convert("RGB")) / 255.0
    alpha = (np.array(mask.convert("L")) / 255.0)[:, :, None]
    f1, b1 = _fb_blur_fusion(img, img, img, alpha, r=r1)
    f2, _b2 = _fb_blur_fusion(img, f1, b1, alpha, r=r2)
    return Image.fromarray((f2 * 255.0).astype(np.uint8))


def add_mask_as_alpha(image_tensor, mask_tensor):
    """(b,h,w,3) + (b,h,w) -> (b,h,w,4)，mask 直接作为 alpha（不做点乘，避免边缘轮廓）"""
    mask = mask_tensor[..., None]
    return torch.cat([image_tensor, mask], dim=-1)


# ---------------------------------------------------------------- 节点
class GemBiRefNetLoadModel:
    """BiRefNet 模型加载"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (sorted(scan_models("birefnet", MODEL_EXTS).keys())
                          or ["⚠ models/BiRefNet 下无权重"],),
                "device": (["AUTO", "CPU"], {"default": "AUTO"}),
            },
            "optional": {
                "use_weight": ("BOOLEAN", {"default": False,
                                           "tooltip": "用 backbone 预训练权重初始化（仅缺权重兜底用）"}),
                "dtype": (["float32", "float16"], {"default": "float32"}),
            },
        }

    RETURN_TYPES = ("BIREFNET",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "ItsGemTools/抠图/BiRefNet"
    DESCRIPTION = "从 models/BiRefNet 加载 BiRefNet 权重（自带模型库，无需 BiRefNet_ll）"

    def load_model(self, model, device="AUTO", use_weight=False, dtype="float32"):
        model_path = resolve_model_path("birefnet", model)
        if not model_path:
            raise FileNotFoundError(f"找不到 BiRefNet 权重：{model}（应位于 models/BiRefNet）")

        bb_index = 3 if (model in LITE_MODELS or "Lite" in model) else 6
        net = BiRefNet(bb_pretrained=use_weight, bb_index=bb_index)

        if model.lower().endswith(".safetensors"):
            if st is None:
                raise RuntimeError("safetensors 不可用，无法加载该权重")
            dev = "cpu" if device == "CPU" else "cuda" if torch.cuda.is_available() else "cpu"
            state_dict = st.load_file(model_path, device=dev)
        else:
            state_dict = torch.load(model_path, map_location="cpu")
            state_dict = check_state_dict(state_dict)

        net.load_state_dict(state_dict)
        net.to("cpu" if device == "CPU" else "cuda" if torch.cuda.is_available() else "cpu",
               dtype=DTYPES.get(dtype, torch.float32))
        net.eval()
        log(f"BiRefNet 权重已加载：{model} (bb_index={bb_index}, dtype={dtype})")
        return [(net, "v1")]


def _rem_bg_impl(model, images, width=1024, height=1024, upscale_method="bilinear",
                 mask_threshold=0.0, blur_size=90, blur_size_two=6, fill_color=False, color=0):
    """核心逻辑：simple 版与 advanced 版共用"""
    # 兼容框架传参与脚本直调两种形态：[(net, "v1")] / (net, "v1")
    if isinstance(model, (list, tuple)) and len(model) == 1 and isinstance(model[0], (list, tuple)):
        model = model[0]
    net, _version = model
    one = next(net.parameters())
    dev, mdt = one.device.type, one.dtype
    b, h, w, _c = images.shape
    image_bchw = images.permute(0, 3, 1, 2)

    im_tensor = preprocess(image_bchw, height, width, upscale_method)

    masks = []
    for each in im_tensor:
        with torch.no_grad():
            each_mask = net(each.unsqueeze(0).to(dev, dtype=mdt))[-1].sigmoid().cpu().float()
        masks.append(each_mask)
    mask_bchw = torch.cat(masks, dim=0)
    mask = common_upscale(mask_bchw, w, h, upscale_method)
    mask = filter_mask(mask, mask_threshold).squeeze(1)

    # 前景细化（等价上游 rem_bg 默认参数 r1=91 / r2=7）
    r1 = blur_size + 1 if blur_size % 2 == 0 else blur_size
    r2 = blur_size_two + 1 if blur_size_two % 2 == 0 else blur_size_two
    refined = []
    for idx, img in enumerate(images.unbind(dim=0)):
        out = refine_foreground_pil(tensor2pil(img), tensor2pil(mask[idx]), r1=r1, r2=r2)
        refined.append(pil2tensor(out))
    refined_tensor = torch.cat(refined, dim=0)

    if fill_color:
        bg_r = torch.full_like(refined_tensor[..., 0:1], ((color >> 16) & 0xFF) / 0xFF)
        bg_g = torch.full_like(refined_tensor[..., 0:1], ((color >> 8) & 0xFF) / 0xFF)
        bg_b = torch.full_like(refined_tensor[..., 0:1], (color & 0xFF) / 0xFF)
        background = torch.cat((bg_r, bg_g, bg_b), dim=-1)
        alpha = mask[..., None]
        out_images = refined_tensor * alpha + background * (1 - alpha)
    else:
        out_images = add_mask_as_alpha(refined_tensor.cpu(), mask.cpu())

    log(f"BiRefNet 抠图完成 {b} 张")
    return (out_images, mask)


class GemBiRefNetRembg:
    """BiRefNet 抠图（精简版：只用默认参数，界面只有 model / images）"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("BIREFNET",),
                "images": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "rem_bg"
    CATEGORY = "ItsGemTools/抠图/BiRefNet"
    DESCRIPTION = "BiRefNet 抠图，默认参数出图（含 Photoroom 近似前景细化）"

    def rem_bg(self, model, images):
        return _rem_bg_impl(model, images)


class GemBiRefNetRembgAdvanced:
    """BiRefNet 抠图（进阶版：暴露前处理尺寸 / 阈值 / 前景细化 / 底色）"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("BIREFNET",),
                "images": ("IMAGE",),
            },
            "optional": {
                "width": ("INT", {"default": 1024, "min": 0, "max": 16384,
                                  "tooltip": "前处理宽度，不影响输出尺寸"}),
                "height": ("INT", {"default": 1024, "min": 0, "max": 16384,
                                   "tooltip": "前处理高度，不影响输出尺寸"}),
                "upscale_method": (UPSCALE_MODES, {"default": "bilinear"}),
                "mask_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.004,
                                             "tooltip": "低于该值的 mask 直接清零，0 表示不处理"}),
                "blur_size": ("INT", {"default": 90, "min": 1, "max": 255, "step": 1,
                                      "tooltip": "前景细化主半径"}),
                "blur_size_two": ("INT", {"default": 6, "min": 1, "max": 255, "step": 1,
                                          "tooltip": "前景细化第二半径"}),
                "fill_color": ("BOOLEAN", {"default": False, "tooltip": "输出纯色背景而非透明"}),
                "color": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFF, "step": 1,
                                  "display": "color"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "rem_bg"
    CATEGORY = "ItsGemTools/抠图/BiRefNet"
    DESCRIPTION = "BiRefNet 抠图进阶版，可调前处理尺寸 / mask 阈值 / 前景细化 / 底色"

    def rem_bg(self, model, images, width=1024, height=1024, upscale_method="bilinear",
               mask_threshold=0.0, blur_size=90, blur_size_two=6, fill_color=False, color=0):
        return _rem_bg_impl(model, images, width, height, upscale_method,
                            mask_threshold, blur_size, blur_size_two, fill_color, color)


NODE_CLASS_MAPPINGS = {
    "GemBiRefNetLoadModel": GemBiRefNetLoadModel,
    "GemBiRefNetRembg": GemBiRefNetRembg,
    "GemBiRefNetRembgAdvanced": GemBiRefNetRembgAdvanced,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GemBiRefNetLoadModel": "BiRefNet 加载模型 (ItsGemTools)",
    "GemBiRefNetRembg": "BiRefNet 抠图 (ItsGemTools)",
    "GemBiRefNetRembgAdvanced": "BiRefNet 抠图·进阶 (ItsGemTools)",
}
