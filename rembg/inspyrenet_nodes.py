# -*- coding: utf-8 -*-
"""Inspyrenet 抠图节点（ItsGemTools 复刻版）

上游对应：ComfyUI-Inspyrenet-Rembg / Inspyrenet_Rembg.py: InspyrenetRembg
（底层 transparent_background.Remover，InSPyReNet SwinB base 权重）

差异：
  * InSPyReNet 主体已内置为 rembg/inspyrenet_lib，不再依赖 transparent-background 包与 albumentations；
  * preprocess / postprocess 按 Remover 的实际流程逐项对齐（static_resize 1024 + ImageNet normalize + pymatting 前景估计）；
  * 权重只在本地找，找不到给明确报错，不静默联网下载。

_version: v1
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .gem_utils import log, tensor2pil, resolve_device, models_root, progress_bar
from .inspyrenet_lib.inspyrenet import InSPyReNet_SwinB

BASE_SIZE = [1024, 1024]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

_model_cache = {}


def _ckpt_candidates():
    """权重候选路径：models/InSPyReNet/ 优先，其次 transparent-background 官方缓存目录"""
    root = models_root()
    home = os.path.expanduser("~")
    cands = []
    if root:
        cands += [os.path.join(root, "InSPyReNet", "ckpt_base.pth"),
                  os.path.join(root, "inspyrenet", "ckpt_base.pth")]
    cands += [os.path.join(home, ".transparent-background", "ckpt_base.pth")]
    return cands


def _resolve_ckpt():
    for p in _ckpt_candidates():
        if os.path.isfile(p) and os.path.getsize(p) > 1024 * 1024:
            return p
    raise FileNotFoundError(
        "未找到 InSPyReNet base 权重，请把 ckpt_base.pth 放到 "
        f"{os.path.join(models_root(), 'InSPyReNet')} 或 ~/.transparent-background/ "
        "（官方下载：https://github.com/plemeri/transparent-background/releases/download/1.2.12/ckpt_base.pth）"
    )


def load_model(jit=False):
    key = bool(jit)
    if key in _model_cache:
        return _model_cache[key]

    ckpt = _resolve_ckpt()
    device = resolve_device("AUTO")
    net = InSPyReNet_SwinB(depth=64, pretrained=False, base_size=BASE_SIZE, threshold=None)
    net.eval()
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    net = net.to(device)
    if jit:
        try:
            net = torch.jit.trace(net, torch.rand(1, 3, *BASE_SIZE).to(device), strict=True)
        except Exception as e:
            log(f"InSPyReNet TorchScript 追踪失败，回退普通模式：{e}")
    _model_cache[key] = (net, device, ckpt)
    log(f"InSPyReNet 权重已加载：{ckpt} @ {device}")
    return _model_cache[key]


def preprocess(img):
    """static_resize(1024,1024) -> numpy/255 -> ImageNet normalize -> CHW tensor"""
    x = img.convert("RGB").resize(tuple(BASE_SIZE), Image.BILINEAR)
    arr = np.array(x).astype(np.float32) / 255.0
    arr = (arr - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return torch.from_numpy(np.transpose(arr, (2, 0, 1)).astype(np.float32))


class GemInspyrenetRembg:
    """Inspyrenet 抠图"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "torchscript_jit": (["default", "on"],
                                    {"default": "default",
                                     "tooltip": "on 会尝试 TorchScript 加速（首次较慢，质量略降）"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "remove_background"
    CATEGORY = "ItsGemTools/抠图/Inspyrenet"
    DESCRIPTION = "InSPyReNet(SwinB base) 抠图，自带模型代码，无需 transparent-background 包"

    def remove_background(self, image, torchscript_jit="default"):
        net, device, _ckpt = load_model(jit=(torchscript_jit == "on"))
        bar = progress_bar(len(image))

        try:
            from pymatting import estimate_foreground_ml as _estimate_fg
        except Exception:
            _estimate_fg = None
            log("pymatting 不可用，前景色跳过 matting 精修（alpha 仍正常）")

        outs = []
        for img in image:
            pil = tensor2pil(img)
            shape = pil.size[::-1]          # (h, w)
            x = preprocess(pil).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = net(x)
            pred = F.interpolate(pred, shape, mode="bilinear", align_corners=True)
            pred = pred.data.cpu().numpy().squeeze()

            src = np.array(pil.convert("RGB"))
            if _estimate_fg is not None:
                fg = _estimate_fg(src / 255.0, pred)
                fg = (255 * np.clip(fg, 0.0, 1.0) + 0.5).astype(np.uint8)
            else:
                fg = src
            alpha = (pred * 255).astype(np.uint8)
            rgba = np.dstack([fg[:, :, 0], fg[:, :, 1], fg[:, :, 2], alpha])
            outs.append(torch.from_numpy(rgba.astype(np.float32) / 255.0).unsqueeze(0))
            bar.update(1)

        img_stack = torch.cat(outs, dim=0)
        mask = img_stack[:, :, :, 3]
        log(f"Inspyrenet 抠图完成 {len(outs)} 张")
        return (img_stack, mask)


NODE_CLASS_MAPPINGS = {
    "GemInspyrenetRembg": GemInspyrenetRembg,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GemInspyrenetRembg": "Inspyrenet 抠图 (ItsGemTools)",
}
