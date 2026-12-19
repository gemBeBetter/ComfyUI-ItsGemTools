# -*- coding: utf-8 -*-
"""GemSDMatte ↔ AILab_SDMatte 数值对拍（同一份权重、同一份模型代码、同一组参数）

跑法（ComfyUI 根目录）：
  .venv\\Scripts\\python.exe -X utf8 itsgem_test_sdmatte.py
"""
import importlib.util
import os
import sys
import time
import types

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import torch
from PIL import Image

import folder_paths  # noqa: E402  （ComfyUI 机制，后面节点代码也用它）

INPUT_DIR = r"C:\Users\wyfdg\AppData\Local\Comfy-Desktop\ComfyUI-Shared\input"
IMAGE_NAME = "屏幕截图 2026-11-29 200753.png"
OUT_DIR = r"C:\Users\wyfdg\AppData\Local\Comfy-Desktop\ComfyUI-Shared\output\itsgem_check"
os.makedirs(OUT_DIR, exist_ok=True)


def unpack(node_output):
    """io.NodeOutput → 元组（不同前端版本字段名略有差异，这里兜住）。"""
    for attr in ("result", "args", "outputs", "values"):
        if hasattr(node_output, attr):
            v = getattr(node_output, attr)
            if isinstance(v, tuple):
                return v
    return tuple(node_output)


def load_input(max_side=1024):
    im = Image.open(os.path.join(INPUT_DIR, IMAGE_NAME)).convert("RGB")
    w, h = im.size
    scale = max_side / float(max(w, h))
    if scale < 1.0:
        im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    arr = np.array(im).astype(np.float32) / 255.0
    img = torch.from_numpy(arr).unsqueeze(0)
    hh, ww = arr.shape[0], arr.shape[1]
    # 范围遮罩：右侧 45% 一条（模拟"只抠右边的人"，覆盖前景/背景/未知三态）
    mask = np.zeros((hh, ww), dtype=np.float32)
    mask[:, int(ww * 0.55):] = 1.0
    mask[int(hh * 0.08):int(hh * 0.95), int(ww * 0.55) - 6:int(ww * 0.55) + 6] = 0.5
    return im, img, torch.from_numpy(mask).unsqueeze(0)


def main():
    im, img, mask = load_input()
    print(f"输入图 {im.size}，遮罩 {tuple(mask.shape)}")

    common = dict(model="SDMatte", device="Auto", process_res=1024, transparent_object=False,
                  mask_refine=False, sensitivity=0.9, mask_blur=0, mask_offset=0,
                  invert_output=False, background="Alpha", background_color="#222222")

    # ---------- 1) 我的节点 ----------
    pkg = types.ModuleType("ItsGemTools")
    pkg.__path__ = [os.path.join(ROOT, "custom_nodes", "ItsGemTools")]
    sys.modules["ItsGemTools"] = pkg
    from ItsGemTools.gem_sdmatte import GemSDMatte, _MODEL_CACHE

    t0 = time.time()
    got = unpack(GemSDMatte.execute(image=img, mask=mask, unload_model=True, **common))
    mine_ms = (time.time() - t0) * 1000
    my_img, my_mask, my_vis = got[0], got[1], got[2]
    print(f"[GemSDMatte] 耗时 {mine_ms/1000:.2f}s  输出 image{tuple(my_img.shape)} mask{tuple(my_mask.shape)}")

    # 释放我这边的模型，给原节点腾显存
    _MODEL_CACHE.clear()
    del pkg
    import gc
    gc.collect(); torch.cuda.empty_cache()

    # ---------- 2) 原节点（AILab_SDMatte） ----------
    rmbg_root = os.path.join(ROOT, "custom_nodes", "ComfyUI-RMBG-main")
    sys.path.insert(0, os.path.join(rmbg_root, "py"))
    sys.path.insert(0, os.path.join(rmbg_root, "models"))  # 原模块 import 的是包名 SDMatte，父目录必须在 sys.path
    spec = importlib.util.spec_from_file_location(
        "ailab_sdmatte", os.path.join(rmbg_root, "py", "AILab_SDMatte.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    t0 = time.time()
    node = mod.AILab_SDMatte()
    ref_img, ref_mask, ref_vis = node.matting_inference(image=img, mask=mask, **common)
    ref_ms = (time.time() - t0) * 1000
    print(f"[AILab_SDMatte] 耗时 {ref_ms/1000:.2f}s  输出 image{tuple(ref_img.shape)} mask{tuple(ref_mask.shape)}")

    diff_mask = (ref_mask - my_mask).abs().max().item()
    diff_img = (ref_img[..., :3] - my_img[..., :3]).abs().max().item()
    print(f"mask maxdiff={diff_mask:.6f}   image(RGB) maxdiff={diff_img:.6f}")

    # ---------- 3) 落盘肉眼复核 ----------
    def to_pil(t):
        return Image.fromarray(np.clip(255.0 * t.cpu().numpy(), 0, 255).astype(np.uint8))

    cut = to_pil(my_img[0])                      # RGBA
    bg = Image.new("RGBA", cut.size, (34, 34, 34, 255))
    composed = Image.alpha_composite(bg, cut).convert("RGB")
    left = to_pil(mask[0].unsqueeze(-1).expand(-1, -1, 3))
    vis = to_pil(my_vis[0])
    sheet = Image.new("RGB", (im.width * 3 + 24, im.height), (0, 0, 0))
    sheet.paste(im, (0, 0))
    sheet.paste(left, (im.width + 12, 0))
    sheet.paste(vis, (im.width * 2 + 24, 0))
    sheet.save(os.path.join(OUT_DIR, "01_input_mask_alpha_v1.png"))
    composed.save(os.path.join(OUT_DIR, "02_composed_v1.png"))
    cut.save(os.path.join(OUT_DIR, "03_rgba_cutout_v1.png"))
    print(f"已存 {OUT_DIR}")

    alpha = my_mask[0].numpy()
    print(f"alpha 统计：min={alpha.min():.3f} max={alpha.max():.3f} mean={alpha.mean():.3f} "
          f"中间调(0.05~0.95)占比={(np.logical_and(alpha > 0.05, alpha < 0.95)).mean()*100:.1f}%")

    ok = diff_mask <= 2.0 / 255.0  # 允许 1 个灰阶的量化差（fp16 缩放路径不同）
    print("RESULT:", "PASS 与原节点数值一致" if ok else f"FAIL 差异 {diff_mask}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
