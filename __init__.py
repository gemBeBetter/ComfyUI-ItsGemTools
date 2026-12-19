# -*- coding: utf-8 -*-
"""ItsGemTools 主入口

节点分两部分注册：
1. nodes.py（历史节点，集中注册）
2. rembg/（抠图子包：BiRefNet / BEN / Inspyrenet，自包含复刻）
任一子包 import 失败只跳过自身，不影响其它节点。

_version: v1
"""
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

# 1) 主节点集
from .nodes import NODE_CLASS_MAPPINGS as _MAIN_CLASS, NODE_DISPLAY_NAME_MAPPINGS as _MAIN_NAME
NODE_CLASS_MAPPINGS.update(_MAIN_CLASS)
NODE_DISPLAY_NAME_MAPPINGS.update(_MAIN_NAME)

# 2) 抠图子包（复刻 BiRefNet / BEN / Inspyrenet）
try:
    from .rembg import NODE_CLASS_MAPPINGS as _REMBG_CLASS
    from .rembg import NODE_DISPLAY_NAME_MAPPINGS as _REMBG_NAME
    NODE_CLASS_MAPPINGS.update(_REMBG_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_REMBG_NAME)
except Exception as _e:
    print(f"[ItsGemTools] rembg 子包加载失败：{type(_e).__name__}: {_e}")

# 3) 图像处理（多图拼接，复刻 KJNodes ImageConcatMulti 的独立实现）
try:
    from .gem_image_concat import NODE_CLASS_MAPPINGS as _CONCAT_CLASS
    from .gem_image_concat import NODE_DISPLAY_NAME_MAPPINGS as _CONCAT_NAME
    NODE_CLASS_MAPPINGS.update(_CONCAT_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_CONCAT_NAME)
except Exception as _e:
    print(f"[ItsGemTools] gem_image_concat 加载失败：{type(_e).__name__}: {_e}")

# 4) 图像处理（去绿边 despill，绿幕溢色压制）
try:
    from .gem_despill import NODE_CLASS_MAPPINGS as _DESPILL_CLASS
    from .gem_despill import NODE_DISPLAY_NAME_MAPPINGS as _DESPILL_NAME
    NODE_CLASS_MAPPINGS.update(_DESPILL_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_DESPILL_NAME)
except Exception as _e:
    print(f"[ItsGemTools] gem_despill 加载失败：{type(_e).__name__}: {_e}")

# 5) 图像处理（Inpaint Stitch 复刻，清晰度参数全暴露）
try:
    from .gem_inpaint_stitch import NODE_CLASS_MAPPINGS as _STITCH_CLASS
    from .gem_inpaint_stitch import NODE_DISPLAY_NAME_MAPPINGS as _STITCH_NAME
    NODE_CLASS_MAPPINGS.update(_STITCH_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_STITCH_NAME)
except Exception as _e:
    print(f"[ItsGemTools] gem_inpaint_stitch 加载失败：{type(_e).__name__}: {_e}")

# 6) Inpaint Crop / Stitch 原版复刻（GPL-3.0，见 third_party/LICENSE-InpaintCropAndStitch-GPL3.txt）
#    自有 ID：GemInpaintCrop / GemInpaintStitchClassic；
#    若环境未装原包，额外注册原版 ID 作为兼容别名，旧工作流无需改 type。
try:
    from .gem_inpaint_cropandstitch import NODE_CLASS_MAPPINGS as _INP_CLASS
    from .gem_inpaint_cropandstitch import NODE_DISPLAY_NAME_MAPPINGS as _INP_NAME
    NODE_CLASS_MAPPINGS.update(_INP_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_INP_NAME)

    try:
        import nodes as _comfy_nodes
        _already = "InpaintCropImproved" in getattr(_comfy_nodes, "NODE_CLASS_MAPPINGS", {})
    except Exception:
        _already = False

    if not _already:
        NODE_CLASS_MAPPINGS.update({
            "InpaintCropImproved": _INP_CLASS["GemInpaintCrop"],
            "InpaintStitchImproved": _INP_CLASS["GemInpaintStitchClassic"],
        })
        NODE_DISPLAY_NAME_MAPPINGS.update({
            "InpaintCropImproved": "✂️ Inpaint Crop",
            "InpaintStitchImproved": "✂️ Inpaint Stitch",
        })
        print("[ItsGemTools] 未检测到原版 Inpaint-CropAndStitch，已注册兼容别名 ID")
except Exception as _e:
    print(f"[ItsGemTools] gem_inpaint_cropandstitch 加载失败：{type(_e).__name__}: {_e}")

# 7) 裁切 / 旋转 / 留白（复刻 AusBoss 的 Image Crop + Rotate + Pad，独立实现）
try:
    from .gem_crop_rotate_pad import NODE_CLASS_MAPPINGS as _CRP_CLASS
    from .gem_crop_rotate_pad import NODE_DISPLAY_NAME_MAPPINGS as _CRP_NAME
    NODE_CLASS_MAPPINGS.update(_CRP_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_CRP_NAME)

    # 面板“输出”列表要一份 output 目录清单（前端 /extensions/itsgem_transform）
    from .itsgem_transform_routes import register_transform_routes as _register_transform_routes
    _register_transform_routes()
except Exception as _e:
    print(f"[ItsGemTools] gem_crop_rotate_pad 加载失败：{type(_e).__name__}: {_e}")

# 8) 遮罩工具（复刻 comfyui-kjnodes 的 GrowMaskWithBlur，粉丝不用再装 KJNodes）
try:
    from .gem_mask_grow_blur import NODE_CLASS_MAPPINGS as _MGB_CLASS
    from .gem_mask_grow_blur import NODE_DISPLAY_NAME_MAPPINGS as _MGB_NAME
    NODE_CLASS_MAPPINGS.update(_MGB_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_MGB_NAME)
except Exception as _e:
    print(f"[ItsGemTools] gem_mask_grow_blur 加载失败：{type(_e).__name__}: {_e}")

# 9) 精细抠像（复刻 ComfyUI-RMBG 的 AILab_SDMatte，模型代码 vendor 在 third_party/sdmatte）
try:
    from .gem_sdmatte import NODE_CLASS_MAPPINGS as _SDM_CLASS
    from .gem_sdmatte import NODE_DISPLAY_NAME_MAPPINGS as _SDM_NAME
    NODE_CLASS_MAPPINGS.update(_SDM_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_SDM_NAME)
except Exception as _e:
    print(f"[ItsGemTools] gem_sdmatte 加载失败：{type(_e).__name__}: {_e}")

# 10) 尺寸工具（边长倍数裁剪：把不满足倍数的余数切掉，不缩放不补边）
try:
    from .gem_size_multiple_crop import NODE_CLASS_MAPPINGS as _SMC_CLASS
    from .gem_size_multiple_crop import NODE_DISPLAY_NAME_MAPPINGS as _SMC_NAME
    NODE_CLASS_MAPPINGS.update(_SMC_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_SMC_NAME)
except Exception as _e:
    print(f"[ItsGemTools] gem_size_multiple_crop 加载失败：{type(_e).__name__}: {_e}")

# 11) 工具（选项开关：无输入、按单选输出多组值，类型按位置共享）
try:
    from .gem_option_switch import NODE_CLASS_MAPPINGS as _OPT_CLASS
    from .gem_option_switch import NODE_DISPLAY_NAME_MAPPINGS as _OPT_NAME
    NODE_CLASS_MAPPINGS.update(_OPT_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_OPT_NAME)
except Exception as _e:
    print(f"[ItsGemTools] gem_option_switch 加载失败：{type(_e).__name__}: {_e}")

# 12) 遮罩对比（与 Image Compare A/B 同一套滑动/切换交互，输入换成 MASK）
try:
    from .gem_mask_compare import NODE_CLASS_MAPPINGS as _MCMP_CLASS
    from .gem_mask_compare import NODE_DISPLAY_NAME_MAPPINGS as _MCMP_NAME
    NODE_CLASS_MAPPINGS.update(_MCMP_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_MCMP_NAME)
except Exception as _e:
    print(f"[ItsGemTools] gem_mask_compare 加载失败：{type(_e).__name__}: {_e}")

# 13) 模型加载（多 LoRA 堆栈：动态行 + 单行开关 + 总开关 + 单行外部强度口）
try:
    from .gem_lora_stack import NODE_CLASS_MAPPINGS as _LORA_CLASS
    from .gem_lora_stack import NODE_DISPLAY_NAME_MAPPINGS as _LORA_NAME
    NODE_CLASS_MAPPINGS.update(_LORA_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_LORA_NAME)
except Exception as _e:
    print(f"[ItsGemTools] gem_lora_stack 加载失败：{type(_e).__name__}: {_e}")

# 前端扩展目录（自动刷新 + 色条滑块），ComfyUI 会注册到 /extensions 并自动加载
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
