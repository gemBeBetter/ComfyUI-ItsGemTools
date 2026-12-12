# -*- coding: utf-8 -*-
"""Mask Compare A/B —— 两张遮罩在同一面板上对比。

和 nodes.py 里的 Image Compare A/B 是同一套交互（滑动分割线逐段揭示 B / A、B 按钮整面切换），
只是输入换成 MASK，并且因为遮罩没有颜色，这里额外做了两件事：

1. 着色渲染：遮罩值当作 alpha，A 染淡紫（本包主题色）、B 染青绿。
   面板底色是深色，于是"有遮罩的地方"发亮、"没有的地方"透明，
   羽化软边在面板上仍然是可读的过渡而不是硬台阶；A/B 各是什么颜色一眼分得清。
2. 数据对照：底部标题栏给出 A/B 各自的尺寸、覆盖率，以及两张遮罩的 IoU。
   改完 grow/blur 之后"到底差多少"不用再靠眼睛估。

mask_a 原样透传，节点可以串在遮罩流程中间（例如 Grow → 本节点 → Set Latent Noise Mask）。
"""

import random
import string
from pathlib import Path

import torch
from PIL import Image

try:
    import folder_paths
except Exception:  # 与 nodes.py 一致：缺少 folder_paths 时只影响预览，不影响节点注册
    folder_paths = None

# A / B 的着色（与前端面板徽标颜色一致；改这里记得同步 itsgemtools_mask_compare.js 的 TINT_A/TINT_B）
TINT_A = (196, 166, 255)  # #c4a6ff 淡紫
TINT_B = (86, 224, 200)  # #56e0c8 青绿


def _mask_temp_prefix() -> str:
    """每个节点实例独立的临时文件前缀。

    同一工作流里放两个对比节点时，如果共用前缀，后写的会盖掉先写的，
    两个面板就会显示同一张图。
    """
    return "itsgem_maskcmp_" + "".join(random.choices(string.ascii_lowercase, k=5))


def _mask_frame(mask, source: str = "Mask Compare") -> torch.Tensor:
    """取 MASK 批次的首帧，返回 [H, W] 的 0~1 float 张量。"""
    if not isinstance(mask, torch.Tensor):
        raise ValueError(f"{source} expected a MASK tensor.")
    if mask.ndim == 4:
        # 个别节点会给出 BHW1/BHWC 形式，取第一个通道即可（遮罩本身是单通道）
        mask = mask[..., 0]
    if mask.ndim != 3:
        raise ValueError(f"{source} expected BHW MASK, got shape {tuple(mask.shape)}.")
    if int(mask.shape[0]) < 1:
        raise ValueError(f"{source} received an empty MASK batch.")
    return mask[0].detach().cpu().float().clamp(0.0, 1.0)


def _mask_to_rgba(frame: torch.Tensor, tint) -> Image.Image:
    """遮罩 → RGBA 预览：RGB 恒定染色（tint 已是 0~255），alpha 就是遮罩值。"""
    height, width = int(frame.shape[0]), int(frame.shape[1])
    color = torch.tensor(tint, dtype=torch.float32).view(1, 1, 3).repeat(height, width, 1)
    alpha = frame.mul(255.0).round().clamp(0.0, 255.0).unsqueeze(-1)
    rgba = torch.cat([color, alpha], dim=-1).round().clamp(0.0, 255.0).to(torch.uint8)
    return Image.fromarray(rgba.numpy(), mode="RGBA")


def _save_mask_preview(image: Image.Image, prefix: str, source: str = "Mask Compare") -> dict:
    """把一张预览 PNG 写进 ComfyUI 的 temp 目录，返回 ui 用的 image 条目。"""
    if folder_paths is None:
        raise RuntimeError(f"{source} requires ComfyUI's folder_paths at runtime.")
    full_output_folder, filename, counter, subfolder, _prefix = folder_paths.get_save_image_path(
        prefix,
        folder_paths.get_temp_directory(),
        image.width,
        image.height,
    )
    file = f"{filename}_{counter:05}_.png"
    image.save(Path(full_output_folder) / file, compress_level=4)
    return {
        "filename": file,
        "subfolder": subfolder,
        "type": "temp",
        "width": image.width,
        "height": image.height,
    }


def _mask_stats(frame_a: torch.Tensor, frame_b: torch.Tensor) -> dict:
    """A/B 的尺寸、覆盖率，以及（同尺寸时）并集上的 IoU。"""
    stats = {
        "a": {
            "width": int(frame_a.shape[1]),
            "height": int(frame_a.shape[0]),
            "coverage": round(float(frame_a.mean()), 6),
        },
        "b": {
            "width": int(frame_b.shape[1]),
            "height": int(frame_b.shape[0]),
            "coverage": round(float(frame_b.mean()), 6),
        },
        # 尺寸不同就没有可比空间，宁可不给数，也不做隐式缩放（缩放会让 IoU 变成噪声）
        "iou": None,
    }
    if stats["a"]["width"] == stats["b"]["width"] and stats["a"]["height"] == stats["b"]["height"]:
        union = torch.maximum(frame_a, frame_b).sum()
        if float(union) > 0:
            stats["iou"] = round(float(torch.minimum(frame_a, frame_b).sum() / union), 6)
        else:
            # 两张全空：视为完全一致
            stats["iou"] = 1.0
    return stats


class MaskCompare:
    """
    Mask Compare A/B：同一个面板上对比两张遮罩。

    拖动面板上的分割线可把 B 遮罩逐步揭示到指针位置；点 A / B 按钮整面切换。
    mask_a 原样透传，节点可串在遮罩流程中间。
    """

    CATEGORY = "ItsGemTools/Mask"

    # 搜索别名：遮罩对比是 Image Compare A/B 的次级节点（使用频次更低），排在其后面。
    # 与前端 1.61.17 评分口径保持一致：别名拼成单个空格分隔字符串（数组会被高级评分
    # 过滤丢弃），以 "mask" 开头、不以 compare 开头，命中 compare 时归整词档位，
    # 自然排在前缀档位（tier1）的 Image Compare A/B 之后。
    SEARCH_ALIASES = "mask compare mask comparison mask A/B 遮罩对比"

    def __init__(self):
        self._prefix = _mask_temp_prefix()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask_a": (
                    "MASK",
                    {
                        "tooltip": (
                            "基准遮罩（第一批次）。其首帧作为预览 A，整个批次原样从 mask_a 输出透传。"
                        ),
                    },
                ),
                "mask_b": (
                    "MASK",
                    {
                        "tooltip": (
                            "对比遮罩（第二批次）。其首帧作为预览 B，通过滑动面板或 A/B 切换揭示。"
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask_a",)
    OUTPUT_TOOLTIPS = ("mask_a 原样透传，下游节点可继续处理，同时面板持续对比。",)
    OUTPUT_NODE = True
    FUNCTION = "compare"
    DESCRIPTION = (
        "遮罩对比 A/B：同一面板上对比两张 MASK。滑动分割线逐段揭示 B，A/B 按钮整面切换；"
        "A 染淡紫、B 染青绿便于区分，底部给出各自尺寸/覆盖率与两张遮罩的 IoU。mask_a 原样透传。"
    )

    def compare(self, mask_a, mask_b):
        frame_a = _mask_frame(mask_a, "Mask Compare A")
        frame_b = _mask_frame(mask_b, "Mask Compare B")
        return {
            "ui": {
                "a_masks": [_save_mask_preview(_mask_to_rgba(frame_a, TINT_A), self._prefix)],
                "b_masks": [_save_mask_preview(_mask_to_rgba(frame_b, TINT_B), self._prefix)],
                "mask_stats": [_mask_stats(frame_a, frame_b)],
            },
            "result": (mask_a,),
        }


NODE_CLASS_MAPPINGS = {
    # 键用 ItsGemMaskCompare：与内置 MaskPreview 等不冲突，也和 ItsGemImageCompare 成对
    "ItsGemMaskCompare": MaskCompare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ItsGemMaskCompare": "Mask Compare A/B",
}