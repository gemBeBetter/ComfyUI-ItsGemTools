# -*- coding: utf-8 -*-
"""ItsGemTools · 遮罩生长 / 收缩 / 羽化（comfyui-kjnodes 的 GrowMaskWithBlur 独立复刻）

对标 comfyui-kjnodes 的 GrowMaskWithBlur（KJNodes/masking，上游 GPL-3.0）。
本文件不搬运其源码，按相同外部行为独立实现，参数名、默认值、双输出口与上游一致，
粉丝把原节点换成这个不用重接线。

与上游的差别（性能，语义不变）：
  上游把 expand 当成"逐像素步进"——expand=100 就是 100 次 3x3 全图形态学卷积，
  1080p 上 expand 一大就几十秒。这里做了两件事：
  1) tapered_corners 关（方块核）时改用"可分离一次卷积"：
     方块核 grow n 像素 == 横向 (2n+1) 取最大 + 纵向 (2n+1) 取最大，两次就出结果，
     与逐像素步进的结果完全等价（方块核 ⊕ 方块核 = 更大的方块核），与 n 无关。
  2) tapered_corners 开（十字核/菱形）时仍按逐像素步进（菱形不能这样拆开），
     但先把运算裁到"遮罩包围盒 + 一个 expand 的余量"内再算，再贴回全图：
     主体只占画面一小块时（绝大多数抠图场景）耗时按包围盒面积缩，不按整图算。

零新增依赖：torch + numpy + scipy（本包 requirements 已有）+ Pillow。
_version: v1
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image, ImageFilter

from comfy_api.latest import io

NODE_ID = "GemMaskGrowBlur"
# 分片帧数：控峰值内存，长视频批次不会一次性铺满显存
CHUNK_FRAMES = 8
# 逐像素步进模式下的单帧最大步数上限（防呆：手滑填 5000 会跑到天亮）
MAX_STEPS = 512


def _max_step_cross(x: torch.Tensor) -> torch.Tensor:
    """十字核（3x3 去四角）单步膨胀：横向取最大 ∪ 纵向取最大。"""
    h = F.max_pool2d(x, kernel_size=(1, 3), stride=1, padding=(0, 1))
    v = F.max_pool2d(x, kernel_size=(3, 1), stride=1, padding=(1, 0))
    return torch.maximum(h, v)


def _grow_square(x: torch.Tensor, n: float) -> torch.Tensor:
    """方块核一次成型：grow n 像素 == 可分离的 (2n+1) 窗口取最大，与步进结果等价。

    x: [N,1,H,W]；n 可为负（收缩）。窗外按背景处理（膨胀不会越过画面边缘，
    收缩把画面外当"前景"，与上游 kornia 的 border_value 一致）。
    """
    r = int(round(abs(n)))
    if r <= 0:
        return x
    if n > 0:
        x = F.max_pool2d(x, kernel_size=(1, 2 * r + 1), stride=1, padding=(0, r))
        return F.max_pool2d(x, kernel_size=(2 * r + 1, 1), stride=1, padding=(r, 0))
    x = -F.max_pool2d(-x, kernel_size=(1, 2 * r + 1), stride=1, padding=(0, r))
    return -F.max_pool2d(-x, kernel_size=(2 * r + 1, 1), stride=1, padding=(r, 0))


def _grow_tapered(x: torch.Tensor, n: float) -> torch.Tensor:
    """十字核逐像素步进（菱形），与上游循环完全同形，只是换成更轻的 pool 算子。"""
    steps = int(round(abs(n)))
    if steps <= 0:
        return x
    steps = min(steps, MAX_STEPS)
    for _ in range(steps):
        x = _max_step_cross(x) if n > 0 else -_max_step_cross(-x)
    return x


def _bbox_of(mask: torch.Tensor, pad: int):
    """遮罩非零区域的包围盒（带余量）；全空返回 None。"""
    rows = torch.any(mask > 0, dim=-1)[0]      # [H]
    cols = torch.any(mask > 0, dim=-2)[0]      # [W]
    ys = torch.nonzero(rows).flatten()
    xs = torch.nonzero(cols).flatten()
    if ys.numel() == 0 or xs.numel() == 0:
        return None
    h, w = mask.shape[-2], mask.shape[-1]
    y0 = max(0, int(ys[0]) - pad)
    y1 = min(h, int(ys[-1]) + 1 + pad)
    x0 = max(0, int(xs[0]) - pad)
    x1 = min(w, int(xs[-1]) + 1 + pad)
    return y0, y1, x0, x1


def _fill_holes(t: torch.Tensor) -> torch.Tensor:
    """填内部空洞（上游用 scipy.ndimage.binary_fill_holes，这里同源同算法）。"""
    from scipy import ndimage
    arr = (t.detach().cpu().numpy() > 0).astype(np.uint8)
    filled = ndimage.binary_fill_holes(arr).astype(np.float32)
    return torch.from_numpy(filled).to(t.device)


def _process_frame(m: torch.Tensor, expand: float, tapered: bool, fill: bool) -> torch.Tensor:
    """单帧生长：裁包围盒 → 生长 → 贴回全图（[H,W] 进，[H,W] 出）。"""
    h, w = m.shape
    pad = min(int(round(abs(expand))) + 2, max(h, w))
    box = _bbox_of(m.unsqueeze(0), pad)
    if box is None:
        return torch.zeros_like(m)

    y0, y1, x0, x1 = box
    crop = m[y0:y1, x0:x1].unsqueeze(0).unsqueeze(0)
    if tapered:
        crop = _grow_tapered(crop, expand)
    else:
        crop = _grow_square(crop, expand)

    out = torch.zeros_like(m)
    out[y0:y1, x0:x1] = torch.clamp(crop[0, 0], 0.0, 1.0)
    # 收缩时包围盒外本来就是背景，保持 0 即可；膨胀时也不可能越过包围盒 + expand
    if fill:
        out = _fill_holes(out)
    return out


def _grow_blur_core(mask: torch.Tensor, expand: float, incremental_expandrate: float,
                    tapered_corners: bool, flip_input: bool, blur_radius: float,
                    lerp_alpha: float, decay_factor: float, fill_holes: bool) -> torch.Tensor:
    """整批处理：逐帧生长 + 帧间 lerp/decay + 统一高斯羽化。"""
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    device = mask.device

    batch = mask.shape[0]
    out = []
    previous = None
    current_expand = float(expand)

    for start in range(0, batch, CHUNK_FRAMES):
        chunk = mask[start:start + CHUNK_FRAMES].to(torch.float32)
        if flip_input:
            chunk = 1.0 - chunk
        for i in range(chunk.shape[0]):
            frame = _process_frame(chunk[i].to(device), current_expand, tapered_corners, fill_holes)
            current_expand = (current_expand - abs(incremental_expandrate)
                              if current_expand < 0
                              else current_expand + abs(incremental_expandrate))
            if previous is not None and lerp_alpha < 1.0:
                frame = lerp_alpha * frame + (1.0 - lerp_alpha) * previous
            if previous is not None and decay_factor < 1.0:
                frame = frame + decay_factor * previous
                peak = frame.max()
                if peak > 0:
                    frame = frame / peak
            previous = frame
            out.append(frame.detach().cpu())

    result = torch.stack(out, dim=0)

    if blur_radius and blur_radius > 0:
        radius = float(blur_radius)
        blurred = []
        for t in result:
            arr = (np.clip(t.numpy(), 0.0, 1.0) * 255.0).astype(np.uint8)
            pil = Image.fromarray(arr, mode="L").filter(ImageFilter.GaussianBlur(radius))
            blurred.append(torch.from_numpy(np.array(pil).astype(np.float32) / 255.0))
        result = torch.stack(blurred, dim=0)

    return result.to(device)


class GemMaskGrowBlur(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name="遮罩生长羽化 (ItsGemTools)",
            category="ItsGemTools/抠图/遮罩",
            description=(
                "遮罩 grow / shrink / 羽化，参数与 comfyui-kjnodes 的 GrowMaskWithBlur 一一对应。\n"
                "expand：正=外扩，负=收缩（单位像素）；incremental_expandrate：每帧再递增多少（做视频生长动画）。\n"
                "tapered_corners：开=十字核(菱形边)，关=方块核(直角边)。关掉走快路径，expand 再大也是一次算完。\n"
                "blur_radius：羽化半径；lerp_alpha / decay_factor：帧间平滑（不做视频就保持 1.0）；fill_holes：填内部空洞。\n"
                "输出 mask 与 mask_inverted 双口，与上游一致。"
            ),
            inputs=[
                io.Mask.Input("mask"),
                io.Int.Input("expand", default=0, min=-8192, max=8192, step=1),
                io.Float.Input("incremental_expandrate", default=0.0, min=0.0, max=100.0, step=0.1),
                io.Boolean.Input("tapered_corners", default=True),
                io.Boolean.Input("flip_input", default=False),
                io.Float.Input("blur_radius", default=0.0, min=0.0, max=100.0, step=0.1),
                io.Float.Input("lerp_alpha", default=1.0, min=0.0, max=1.0, step=0.01),
                io.Float.Input("decay_factor", default=1.0, min=0.0, max=1.0, step=0.01),
                io.Boolean.Input("fill_holes", default=False, optional=True),
            ],
            outputs=[
                io.Mask.Output(display_name="mask"),
                io.Mask.Output(display_name="mask_inverted"),
            ],
        )

    @classmethod
    def execute(cls, mask, expand=0, incremental_expandrate=0.0, tapered_corners=True,
                flip_input=False, blur_radius=0.0, lerp_alpha=1.0, decay_factor=1.0,
                fill_holes=False) -> io.NodeOutput:
        grown = _grow_blur_core(mask, expand, incremental_expandrate, tapered_corners,
                                flip_input, blur_radius, lerp_alpha, decay_factor, fill_holes)
        inverted = (1.0 - grown).clamp(0.0, 1.0)
        return io.NodeOutput(grown, inverted)


NODE_CLASS_MAPPINGS = {NODE_ID: GemMaskGrowBlur}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: "遮罩生长羽化 (ItsGemTools)"}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "GemMaskGrowBlur", "_grow_blur_core"]
