# -*- coding: utf-8 -*-
"""ItsGemTools · 抠图子包（自包含 vendoring）

包含 5 个节点：
  GemBiRefNetLoadModel / GemBiRefNetRembg
  GemBenLoadModel / GemBenUltra
  GemInspyrenetRembg

对应工作流里原先依赖 ComfyUI_BiRefNet_ll、LayerStyle_Advance、ComfyUI-Inspyrenet-Rembg
的三个插件节点；模型代码已内置，pip 侧零新增依赖。

_version: v1
"""
import importlib

_MODULES = ("ben_nodes", "birefnet_nodes", "inspyrenet_nodes")

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for _name in _MODULES:
    try:
        _mod = importlib.import_module(f".{_name}", __name__)
        NODE_CLASS_MAPPINGS.update(getattr(_mod, "NODE_CLASS_MAPPINGS", {}))
        NODE_DISPLAY_NAME_MAPPINGS.update(getattr(_mod, "NODE_DISPLAY_NAME_MAPPINGS", {}))
    except Exception as _e:  # 单个节点模块失败不影响其它节点与主包加载
        print(f"[ItsGemTools.rembg] Skip module {_name}: {type(_e).__name__}: {_e}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
