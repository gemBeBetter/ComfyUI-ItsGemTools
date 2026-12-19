# -*- coding: utf-8 -*-
"""ItsGemTools · 边长倍数裁剪（边长整数倍检查 → 切掉余数）

用途场景：VAE / 分块放大 / 缩放重绘 这类节点普遍要求宽高是某个数（8、16、32、64…）的
整数倍，差几个像素就报错，或者被内部强行缩放把画面糊掉。本节点在它们前面把"多出来的
余数"直接切掉：不缩放、不补边、不改颜色，只做减法。

规则（对宽、高各自独立判断）：
  1) 余数 = 边长 mod 倍数 a；余数为 0 的那条边完全不动。
  2) 有余数的边切掉"余数"像素，保留 (边长 - 余数) 像素，保留部分一定是 a 的整数倍。
  3) 切哪一侧由 position 决定（同一侧的两条边都按这个基准对齐，不会一边切左一边切右）：
       左上     → 保留左上角：切右、切下
       右上     → 保留右上角：切左、切下
       左下     → 保留左下角：切右、切上
       右下     → 保留右下角：切左、切上
       四周居中 → 上下各切一半、左右各切一半（余数为奇数时多出的 1px 给右/下）
  4) 另出一个 info 文字口：原始尺寸 → 结果尺寸、每条边切了多少，方便在图上核对。

安全边界（宁可不动，也不制造空图 / 不偷偷改画质）：
  - a <= 1：任何整数都是 1 的整数倍，原样输出，不算裁剪。
  - 某条边比 a 还短（能保留的倍数只剩 0）：这条边保持原样并在 info 里点名，
    绝不把图裁成 0 像素；另一条边照常裁。
  - 已经满足倍数：直接返回输入张量本身（不复制、不占额外显存）。
  - 支持单帧 [H,W,C] 与批次 / 视频帧 [B,H,W,C]，同批次共用一套裁剪窗。

_version: v1
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from comfy_api.latest import io

NODE_ID = "GemSizeMultipleCrop"

# 保留基准（顺序即下拉框顺序）：左上 / 右上 / 左下 / 右下 / 四周居中
POSITIONS = ["左上", "右上", "左下", "右下", "四周居中"]
POSITION_HINTS = {
    "左上": "保留左上角，切右侧与下侧",
    "右上": "保留右上角，切左侧与下侧",
    "左下": "保留左下角，切右侧与上侧",
    "右下": "保留右下角，切左侧与上侧",
    "四周居中": "上下各切一半、左右各切一半（奇数余数多出的 1px 给右/下）",
}
# 横向 / 纵向对齐基准：start=靠左或靠上，end=靠右或靠下，center=居中
_ANCHORS = {
    "左上": ("start", "start"),
    "右上": ("end", "start"),
    "左下": ("start", "end"),
    "右下": ("end", "end"),
    "四周居中": ("center", "center"),
}


@dataclass(frozen=True)
class AxisPlan:
    """单条边的裁剪方案。"""

    size: int          # 原边长
    keep: int          # 保留长度（0 表示这条边放弃裁剪，保持原样）
    start: int         # 保留区起点
    blocked: bool      # True = 边长比倍数还短，无法裁到非零倍数

    @property
    def cut_before(self) -> int:
        return self.start

    @property
    def cut_after(self) -> int:
        return self.size - self.start - self.keep

    @property
    def changed(self) -> bool:
        return not self.blocked and self.keep != self.size


@dataclass(frozen=True)
class CropPlan:
    """整张图（宽 + 高）的裁剪方案。"""

    width: AxisPlan
    height: AxisPlan

    @property
    def x0(self) -> int:
        return self.width.start

    @property
    def y0(self) -> int:
        return self.height.start

    @property
    def keep_w(self) -> int:
        return self.width.size if self.width.blocked else self.width.keep

    @property
    def keep_h(self) -> int:
        return self.height.size if self.height.blocked else self.height.keep

    @property
    def changed(self) -> bool:
        return self.keep_w != self.width.size or self.keep_h != self.height.size


def plan_axis(size: int, multiple: int, anchor: str) -> AxisPlan:
    """单条边：算出保留长度与起点。anchor ∈ {start, end, center}。"""
    size = int(size)
    step = max(1, int(multiple))
    if size <= 0:
        return AxisPlan(size=size, keep=size, start=0, blocked=True)

    keep = (size // step) * step
    if keep >= size:
        # 已经是整数倍，不动
        return AxisPlan(size=size, keep=size, start=0, blocked=False)
    if keep <= 0:
        # 边长比倍数还短，裁不出非零倍数 → 这条边保持原样
        return AxisPlan(size=size, keep=0, start=0, blocked=True)

    cut = size - keep
    if anchor == "start":
        start = 0
    elif anchor == "end":
        start = cut
    else:  # center：前半份给上/左，多出的 1px 落在下/右
        start = cut // 2
    return AxisPlan(size=size, keep=keep, start=start, blocked=False)


def plan_crop(width: int, height: int, multiple: int, position: str) -> CropPlan:
    """整图方案：宽高各自按同一基准对齐。position 未知时回落到左上。"""
    x_anchor, y_anchor = _ANCHORS.get(str(position), _ANCHORS["左上"])
    return CropPlan(
        width=plan_axis(width, multiple, x_anchor),
        height=plan_axis(height, multiple, y_anchor),
    )


def _side_text(before: int, after: int, first: str, second: str) -> str:
    """把单条边左右/上下切掉的像素写成 "左3" / "左2 右1" 这种短文本。"""
    parts = []
    if before > 0:
        parts.append(f"{first}{before}")
    if after > 0:
        parts.append(f"{second}{after}")
    return " ".join(parts)


def describe_plan(plan: CropPlan, multiple: int, position: str) -> str:
    """生成 info 文字：一行说明结果，必要时补一句提示。"""
    step = max(1, int(multiple))
    src = f"{plan.width.size}×{plan.height.size}"

    if step <= 1:
        return f"{src} ｜ 倍数 {step}：任何整数都满足，未处理"

    if not plan.changed:
        if plan.width.blocked or plan.height.blocked:
            short = []
            if plan.width.blocked:
                short.append(f"宽 {plan.width.size}")
            if plan.height.blocked:
                short.append(f"高 {plan.height.size}")
            return (f"{src} ｜ 倍数 {step}：{'、'.join(short)} 小于倍数，"
                    f"无法裁到非零倍数，已保持原样")
        return f"{src} ｜ 倍数 {step}：宽高都已是整数倍，未处理"

    cuts = []
    width_cut = _side_text(plan.width.cut_before, plan.width.cut_after, "左", "右")
    height_cut = _side_text(plan.height.cut_before, plan.height.cut_after, "上", "下")
    if width_cut:
        cuts.append(f"宽{width_cut}")
    if height_cut:
        cuts.append(f"高{height_cut}")

    text = (f"{src} → {plan.keep_w}×{plan.keep_h} ｜ 倍数 {step} ｜ "
            f"{position}：{'，'.join(cuts)}")

    short = []
    if plan.width.blocked:
        short.append(f"宽 {plan.width.size}")
    if plan.height.blocked:
        short.append(f"高 {plan.height.size}")
    if short:
        text += f"（{'、'.join(short)} 小于倍数，该边保持原样）"
    return text


def crop_to_plan(image: torch.Tensor, plan: CropPlan) -> torch.Tensor:
    """按方案切片。已满足倍数时原张量直出（零拷贝）。支持 [H,W,C] 与 [B,H,W,C]。"""
    if not plan.changed:
        return image
    cropped = image[..., plan.y0:plan.y0 + plan.keep_h, plan.x0:plan.x0 + plan.keep_w, :]
    return cropped.contiguous()


class GemSizeMultipleCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name="边长倍数裁剪 (ItsGemTools)",
            category="ItsGemTools/图像处理/尺寸",
            description=(
                "检查图片宽高是否为倍数 a 的整数倍，不是就把余数切掉：\n"
                "· 满足 → 原样输出（不缩放、不补边、不动像素）。\n"
                "· 不满足 → 有余数的那条边裁到 a 的整数倍，切哪一侧由 position 选：\n"
                "  左上（切右/下）、右上（切左/下）、左下（切右/上）、右下（切左/上）、\n"
                "  四周居中（上下左右各切一半）。\n"
                "· info 口给出 原尺寸→新尺寸 与每条边切了多少像素，便于核对。\n"
                "· 边长比 a 还短时不裁该边（避免出 0 像素），并在 info 里点名。"
            ),
            inputs=[
                io.Image.Input("image"),
                io.Int.Input("multiple", default=8, min=1, max=8192, step=1,
                             tooltip="倍数 a：宽高都要对齐到这个数的整数倍（常用 8 / 16 / 32 / 64）。"),
                io.Combo.Input("position", options=POSITIONS, default="左上",
                               tooltip="切哪一侧（保留基准）：\n"
                                       "左上=切右/下，右上=切左/下，左下=切右/上，右下=切左/上，\n"
                                       "四周居中=四边各切一半。"),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, image, multiple=8, position="左上") -> io.NodeOutput:
        plan = plan_crop(image.shape[-2], image.shape[-3], multiple, position)
        return io.NodeOutput(
            crop_to_plan(image, plan),
            describe_plan(plan, multiple, position),
        )


NODE_CLASS_MAPPINGS = {NODE_ID: GemSizeMultipleCrop}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: "边长倍数裁剪 (ItsGemTools)"}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "GemSizeMultipleCrop",
    "AxisPlan",
    "CropPlan",
    "plan_axis",
    "plan_crop",
    "describe_plan",
    "crop_to_plan",
    "POSITIONS",
]