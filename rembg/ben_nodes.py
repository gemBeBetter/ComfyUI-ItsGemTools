# -*- coding: utf-8 -*-
"""BEN 系列节点（ItsGemTools 复刻版）

上游对应：
  LayerMask: Load Ben Model(Advance)  <- LayerStyle_Advance py/ben_ultra.py: LS_LoadBenModel
  LayerMask: Ben Ultra(Advance)       <- LayerStyle_Advance py/ben_ultra.py: LS_BenUltra

差异：
  * 模型架构与推理代码已内置（rembg/ben_model.py），不再依赖 LayerStyle 整包；
  * 输入/输出签名、widget 顺序、默认值与上游完全一致，工作流可直接重映射；
  * 不再从零构建 imagefunc 的重依赖链，工具函数走 rembg/gem_utils.py 轻量实现。

_version: v1
"""
import torch

from .gem_utils import (log, tensor2pil, image2mask, pil2tensor, rgb2rgba,
                        guided_filter_alpha, mask_edge_detail, generate_VITMatte,
                        generate_VITMatte_trimap, histogram_remap, progress_bar,
                        scan_models, resolve_model_path)
from .ben_model import BEN_Base

DETAIL_METHODS = ["VITMatte", "VITMatte(local)", "vitmatte-base-composition-1k",
                  "PyMatting", "GuidedFilter"]


class GemBenLoadModel:
    """BEN 模型加载"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (sorted(scan_models("BEN", (".pth",)).keys()) or ["⚠ models/BEN 下无 .pth"],
                          {"tooltip": "models/BEN 目录下的 .pth 权重"}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
            },
        }

    RETURN_TYPES = ("BEN_MODEL",)
    RETURN_NAMES = ("ben_model",)
    FUNCTION = "load_ben_model"
    CATEGORY = "ItsGemTools/抠图/BEN"
    DESCRIPTION = "加载 BEN / BEN2 权重（自带架构，无需 LayerStyle）"

    def load_ben_model(self, model, device):
        model_path = resolve_model_path("BEN", model)
        if not model_path:
            raise FileNotFoundError(f"找不到 BEN 权重：{model}（应位于 models/BEN）")
        b_model = BEN_Base().to(device).eval()
        b_model.loadcheckpoints(model_path)
        log(f"BEN 权重已加载：{model} @ {device}")
        return ({"model": b_model, "device": device, "name": model},)


class GemBenUltra:
    """BEN Ultra 抠图（含边缘细化）"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ben_model": ("BEN_MODEL",),
                "image": ("IMAGE",),
                "detail_method": (DETAIL_METHODS, {"default": "GuidedFilter"}),
                "detail_erode": ("INT", {"default": 4, "min": 1, "max": 255, "step": 1}),
                "detail_dilate": ("INT", {"default": 2, "min": 1, "max": 255, "step": 1}),
                "black_point": ("FLOAT", {"default": 0.01, "min": 0.01, "max": 0.98, "step": 0.01,
                                          "display": "slider"}),
                "white_point": ("FLOAT", {"default": 0.99, "min": 0.02, "max": 0.99, "step": 0.01,
                                          "display": "slider"}),
                "max_megapixels": ("FLOAT", {"default": 2.0, "min": 1, "max": 999, "step": 0.1}),
                "process_detail": ("BOOLEAN", {"default": False,
                                               "tooltip": "开启后按 detail_method 做边缘细化（更慢）"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "ben_ultra"
    CATEGORY = "ItsGemTools/抠图/BEN"
    DESCRIPTION = "BEN2 高质量抠图，输出 RGBA 图与 mask"

    def ben_ultra(self, ben_model, image, detail_method, detail_erode, detail_dilate,
                  black_point, white_point, max_megapixels, process_detail):
        ret_images, ret_masks = [], []
        # 兼容框架传参与脚本直调两种形态：{"model":...} / ({"model":...},)
        if isinstance(ben_model, (list, tuple)):
            ben_model = ben_model[0]
        b_model = ben_model["model"]
        device = ben_model["device"]
        local_files_only = detail_method == "VITMatte(local)"

        bar = progress_bar(len(image))
        for i in image:
            i = torch.unsqueeze(i, 0)
            orig_image = tensor2pil(i).convert("RGB")
            mask, _foreground = b_model.inference(orig_image)
            _mask = image2mask(mask)

            detail_range = detail_erode + detail_dilate
            if process_detail:
                _mask = _mask + 0.01
                if detail_method == "GuidedFilter":
                    _mask = guided_filter_alpha(i, _mask, detail_range // 6 + 1)
                    _mask = tensor2pil(histogram_remap(_mask, black_point, white_point))
                elif detail_method == "PyMatting":
                    _mask = tensor2pil(mask_edge_detail(i, _mask, detail_range // 8 + 1,
                                                        black_point, white_point))
                else:
                    _trimap = generate_VITMatte_trimap(_mask, detail_erode, detail_dilate)
                    _mask = generate_VITMatte(orig_image, _trimap,
                                              local_files_only=local_files_only,
                                              device=device,
                                              max_megapixels=max_megapixels,
                                              method=detail_method)
                    _mask = tensor2pil(histogram_remap(pil2tensor(_mask), black_point, white_point))
            else:
                _mask = tensor2pil(_mask)

            ret_images.append(pil2tensor(rgb2rgba(orig_image, _mask.convert("L"))))
            ret_masks.append(image2mask(_mask))
            bar.update(1)

        log(f"BenUltra 处理完成 {len(ret_masks)} 张")
        return (torch.cat(ret_images, dim=0), torch.cat(ret_masks, dim=0))


NODE_CLASS_MAPPINGS = {
    "GemBenLoadModel": GemBenLoadModel,
    "GemBenUltra": GemBenUltra,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GemBenLoadModel": "BEN 加载模型 (ItsGemTools)",
    "GemBenUltra": "BEN Ultra 抠图 (ItsGemTools)",
}
