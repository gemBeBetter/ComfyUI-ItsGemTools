# -*- coding: utf-8 -*-
"""ItsGemTools · 多图拼接（Image Concatenate Multi 的独立复刻实现）

对标第三方节点 comfyui-kjnodes 的 ImageConcatMulti（该类上游包为 GPL-3.0，
故本文件不搬运其源码，只按相同的外部行为独立实现，算法见 _concat_pair）。

零新增依赖：只用 torch + ComfyUI 自带的 comfy_api / comfy.model_management。
_version: v1
"""

import torch
import torch.nn.functional as F

from comfy_api.latest import io
import comfy.model_management as model_management

NODE_ID = "GemImageConcatMulti"
DIRECTIONS = ["right", "down", "left", "up"]
INPUT_PREFIX = "image_"


def _paste(dst, src, y, x, src_channels):
    """把 src 贴到 dst 的 (y, x)；通道不足时右侧补 1.0（白），与主图通道数对齐。"""
    region = dst[:, y:y + src.shape[1], x:x + src.shape[2], :]
    if region.shape[-1] == src_channels:
        region.copy_(src)
    else:
        region[..., :src_channels].copy_(src)
        region[..., src_channels:].fill_(1.0)


def _repeat_last(tensor, batch):
    """把 batch 数补齐到 batch，缺的帧重复最后一帧（不复制显存中的整 tensor）。"""
    if tensor.shape[0] == batch:
        return tensor
    tail = tensor[-1:].expand(batch - tensor.shape[0], -1, -1, -1)
    return torch.cat([tensor, tail], dim=0)


def _resize_frames(src, height, width):
    """逐帧 bicubic + antialias 缩放到 (height, width)，逐帧释放，避免整批驻留显存。"""
    device = model_management.get_torch_device()
    out_device = model_management.intermediate_device()
    frames = []
    for i in range(src.shape[0]):
        frame = src[i:i + 1].to(device, non_blocking=True).permute(0, 3, 1, 2)
        resized = F.interpolate(frame, size=(height, width), mode="bicubic", antialias=True)
        frames.append(resized.permute(0, 2, 3, 1).to(out_device))
        del frame, resized
    return torch.cat(frames, dim=0)


def _concat_pair(first, second, direction, match_image_size, target_shape):
    """把 second 拼到 first 的指定方向，输出类型跟随 first（IMAGE 或 MASK）。"""
    first_is_mask = first.dim() == 3

    # 类型对齐：MASK 侧若拿到 IMAGE，取前 3 通道均值；IMAGE 侧拿到 MASK，按通道复制
    if first_is_mask and second.dim() == 4:
        second = second[..., :min(3, second.shape[-1])].mean(dim=-1)
    elif not first_is_mask and second.dim() == 3:
        second = second.unsqueeze(-1).expand(-1, -1, -1, first.shape[-1])
    if first_is_mask:
        first = first.unsqueeze(-1)
        second = second.unsqueeze(-1)

    batch = max(first.shape[0], second.shape[0])
    h1, w1 = first.shape[1], first.shape[2]
    c1, c2 = first.shape[-1], second.shape[-1]
    channels = max(c1, c2)

    # 尺寸对齐：match_image_size 时按第二张图的原始长宽比缩放，长了取主图基准
    if match_image_size:
        base_h, base_w = target_shape[1], target_shape[2]
        aspect = second.shape[2] / second.shape[1]
        if direction in ("left", "right"):
            h2, w2 = base_h, int(base_h * aspect)
        else:
            w2, h2 = base_w, int(base_w / aspect)
    else:
        h2, w2 = second.shape[1], second.shape[2]
    h2, w2 = max(1, h2), max(1, w2)

    if direction in ("left", "right"):
        out_h, out_w = max(h1, h2), w1 + w2
    else:
        out_h, out_w = h1 + h2, max(w1, w2)

    # 非拼接口的另一轴方向居中，尺寸不足的一侧零填充
    if direction == "right":
        y1, x1, y2, x2 = (out_h - h1) // 2, 0, (out_h - h2) // 2, w1
    elif direction == "left":
        y1, x1, y2, x2 = (out_h - h1) // 2, w2, (out_h - h2) // 2, 0
    elif direction == "down":
        y1, x1, y2, x2 = 0, (out_w - w1) // 2, h1, (out_w - w2) // 2
    else:  # up
        y1, x1, y2, x2 = h2, (out_w - w1) // 2, 0, (out_w - w2) // 2

    out = torch.zeros(
        (batch, out_h, out_w, channels),
        dtype=model_management.intermediate_dtype(),
        device=model_management.intermediate_device(),
    )
    _paste(out, _repeat_last(first, batch), y1, x1, c1)
    if match_image_size:
        second = _resize_frames(_repeat_last(second, batch), h2, w2)
    else:
        second = _repeat_last(second, batch)
    _paste(out, second, y2, x2, c2)

    return out.squeeze(-1) if first_is_mask else out


class GemImageConcatMulti(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        # image_1 决定输出类型；image_2 及前端 JS 追加的 image_3.. 各自可为 IMAGE 或 MASK
        template = io.MatchType.Template("gem_multi_image_or_mask", allowed_types=[io.Image, io.Mask])
        return io.Schema(
            node_id=NODE_ID,
            display_name="多图拼接 (ItsGemTools)",
            category="ItsGemTools/Image",
            description=(
                "把多张图/蒙版按 direction 依次拼接。\n"
                "改 inputcount 后点 “Update inputs” 增删输入槽（image_1..image_N）。\n"
                "输出类型跟随 image_1，其余输入自动转成同类型；缺的槽位按零填充占位。"
            ),
            accept_all_inputs=True,  # 允许 JS 动态追加的 image_3..image_N
            inputs=[
                io.Int.Input("inputcount", default=2, min=2, max=100, step=1),
                io.MatchType.Input("image_1", template=template),
                io.Combo.Input("direction", options=DIRECTIONS, default="right"),
                io.Boolean.Input("match_image_size", default=False),
                io.MultiType.Input("image_2", types=[io.Image, io.Mask], optional=True),
            ],
            outputs=[
                io.MatchType.Output(template=template, display_name="output"),
            ],
        )

    @classmethod
    def execute(cls, inputcount, image_1, direction, match_image_size, image_2=None, **kwargs) -> io.NodeOutput:
        pool = dict(kwargs)
        pool["image_1"] = image_1
        if image_2 is not None:
            pool["image_2"] = image_2

        target_shape = image_1.shape
        merged = image_1
        for idx in range(1, inputcount):
            nxt = pool.get(f"{INPUT_PREFIX}{idx + 1}")
            if nxt is None:
                nxt = torch.zeros(
                    target_shape,
                    dtype=model_management.intermediate_dtype(),
                    device=model_management.intermediate_device(),
                )
            merged = _concat_pair(merged, nxt, direction, match_image_size, target_shape)
        return io.NodeOutput(merged)


NODE_CLASS_MAPPINGS = {
    NODE_ID: GemImageConcatMulti,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    NODE_ID: "多图拼接 (ItsGemTools)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "GemImageConcatMulti"]
