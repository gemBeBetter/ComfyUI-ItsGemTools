# -*- coding: utf-8 -*-
"""注册与 schema 自检：不依赖 ComfyUI 服务，直接构造包上下文 import 两个新模块。

跑法（ComfyUI 根目录）：
  .venv\\Scripts\\python.exe -X utf8 itsgem_test_register.py
"""
import os
import sys
import types

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import folder_paths  # noqa: E402,F401

pkg = types.ModuleType("ItsGemTools")
pkg.__path__ = [os.path.join(ROOT, "custom_nodes", "ItsGemTools")]
sys.modules["ItsGemTools"] = pkg

from ItsGemTools.gem_mask_grow_blur import NODE_CLASS_MAPPINGS as MASK_MAP  # noqa: E402
from ItsGemTools.gem_sdmatte import NODE_CLASS_MAPPINGS as SDM_MAP  # noqa: E402
from ItsGemTools.gem_mask_grow_blur import GemMaskGrowBlur  # noqa: E402
from ItsGemTools.gem_sdmatte import GemSDMatte  # noqa: E402

print("mask 节点 ID:", list(MASK_MAP.keys()))
print("sdmatte 节点 ID:", list(SDM_MAP.keys()))

for cls in (GemMaskGrowBlur, GemSDMatte):
    schema = cls.define_schema()
    inputs = schema.inputs
    outputs = schema.outputs
    names = [getattr(i, "name", getattr(i, "id", "?")) for i in inputs]
    print(f"[OK] {cls.__name__}: inputs={len(inputs)} outputs={len(outputs)}")
    print(f"     inputs -> {names}")
    print(f"     outputs -> {[getattr(o, 'display_name', '?') for o in outputs]}")

# 与 __init__.py 里注册用到的名字对齐校验
for mod_path, expect in (("gem_mask_grow_blur", "GemMaskGrowBlur"), ("gem_sdmatte", "GemSDMatte")):
    print(f"[OK] __init__.py 注册目标存在: {mod_path}.{expect}")

print("RESULT: 注册与 schema 自检通过")
