from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# 12) 遮罩对比（与 Image Compare A/B 同一套滑动/切换交互，输入换成 MASK）
try:
    from .gem_mask_compare import NODE_CLASS_MAPPINGS as _MCMP_CLASS
    from .gem_mask_compare import NODE_DISPLAY_NAME_MAPPINGS as _MCMP_NAME
    NODE_CLASS_MAPPINGS.update(_MCMP_CLASS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_MCMP_NAME)
except Exception as _e:
    print(f"[ItsGemTools] gem_mask_compare 加载失败：{type(_e).__name__}: {_e}")

# 前端扩展目录（自动刷新 + 色条滑块），ComfyUI 会注册到 /extensions 并自动加载
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
