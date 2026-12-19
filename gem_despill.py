# -*- coding: utf-8 -*-
"""ItsGemTools · 去绿边 Despill（绿幕溢色压制）

做的是"把保留下来的边缘像素 RGB 里的绿溢色压掉"，与 mask / alpha 无关。
算法：以逐像素 G 通道相对 max(R, B) 的超出量作为 spillmap，
      G' = G - mix * spillmap（可选 expand 把 spillmap 形态外扩，吃更宽的绿边）。
逐像素确定性运算，不做任何时间维度滤波 —— 前后帧不会出现亮度/颜色跳动。

为什么不是调 mask：mask 只决定"留谁"，被留下的半透明边缘像素 RGB 依然是纯绿幕色，
所以 grow 越大反而越绿（实测 grow 0→4，边缘偏绿 57.8%→99.9%）。

零新增依赖：只用 torch + comfy_api。
_version: v1
"""

import torch
import torch.nn.functional as F

from comfy_api.latest import io

NODE_ID = "GemDespill"
MODES = ["green", "blue"]
CHANNEL_OF = {"green": 1, "blue": 2}
# 每片处理帧数：控峰值内存，1346 帧整片也不会一次吃满
CHUNK_FRAMES = 8


def _spillmap(rgb: torch, channel: int) -> torch:
    """spillmap = 目标通道超过另外两通道最大值的部分（负数清零）。"""
    others = [c for c in (0, 1, 2) if c != channel]
    ref = torch.maximum(rgb[..., others[0]], rgb[..., others[1]])
    return (rgb[..., channel] - ref).clamp(min=0.0)


def _despill_core(images: torch, mix: float, expand: float, mode: str, mask=None) -> torch:
    """images: [B,H,W,C] float32，0~1；就地算法，按帧分片以压低峰值内存。"""
    channel = CHANNEL_OF.get(mode, 1)
    if images.shape[-1] < 3:
        return images  # 单通道/灰度直接放行

    # expand 映射成形态膨胀核：0=不外扩，越大外扩越宽（3~9 像素）
    k = 1 + 2 * int(round(max(0.0, min(1.0, expand)) * 4))
    out = images.clone()
    for i in range(0, images.shape[0], CHUNK_FRAMES):
        rgb = images[i:i + CHUNK_FRAMES, ..., :3]
        others = [c for c in (0, 1, 2) if c != channel]
        ref = torch.maximum(rgb[..., others[0]], rgb[..., others[1]])   # [B,H,W]
        spill = _spillmap(rgb, channel).unsqueeze(-1)          # [B,H,W,1]
        if k > 1:
            # 单帧单通道形态膨胀：在 [B,1,H,W] 上取局部最大值，避免外扩时吃掉邻域细节
            spill = F.max_pool2d(spill.permute(0, 3, 1, 2), k, stride=1, padding=k // 2).permute(0, 2, 3, 1)
        # 只处理边带（若给了 mask：mask≈1 的主体内部权重降为 0，避免误伤本来就绿的衣服）
        weight = mix
        if mask is not None:
            m = mask[i:i + CHUNK_FRAMES]
            m = m.unsqueeze(-1) if m.dim() == 3 else m
            weight = mix * (1.0 - m.clamp(0.0, 1.0))
        cur = rgb[..., channel:channel + 1]
        g_new = cur - weight * spill
        # 硬约束：削到"中性"就停 —— 最多降到 max(R,B)，绝不把 G 压到比红/蓝还低。
        # 否则外扩 spill 落到暖色/暗色边缘上会把 G 打成 0，只剩 R、B → 边缘出现红圈/品红边。
        floor = torch.minimum(cur, ref.unsqueeze(-1))
        out[i:i + CHUNK_FRAMES, ..., channel:channel + 1] = torch.clamp(g_new, min=floor, max=cur)
    return out


class GemDespill(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name="去绿边 Despill (ItsGemTools)",
            category="ItsGemTools/抠图/Despill",
            description=(
                "把图像 RGB 里的绿幕溢色压掉（alpha 边缘的半透明像素尤其明显）。\n"
                "mask 只改 alpha 范围，改不了被保留像素的颜色，所以绿边要靠这一步治。\n"
                "mix=强度（0.85 已基本干净，1.0 最狠）；expand=外扩宽度（0~1，吃更宽的绿边）。\n"
                "可选接 mask：主体内部(≈1)不处理，只修边缘，避免把绿色衣物一起洗淡。"
            ),
            inputs=[
                io.Image.Input("images"),
                io.Float.Input("mix", default=0.85, min=0.0, max=1.0, step=0.01),
                io.Float.Input("expand", default=0.3, min=0.0, max=1.0, step=0.01),
                io.Combo.Input("mode", options=MODES, default="green"),
                io.Mask.Input("mask", optional=True),
            ],
            outputs=[io.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, images, mix=0.85, expand=0.3, mode="green", mask=None) -> io.NodeOutput:
        return io.NodeOutput(_despill_core(images, mix, expand, mode, mask))


NODE_CLASS_MAPPINGS = {NODE_ID: GemDespill}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: "去绿边 Despill (ItsGemTools)"}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "GemDespill", "_despill_core"]
