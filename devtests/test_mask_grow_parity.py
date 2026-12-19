# -*- coding: utf-8 -*-
"""GemMaskGrowBlur 与上游 GrowMaskWithBlur（kornia 逐像素步进）数值对拍。

跑法（ComfyUI 根目录）：
  .venv\\Scripts\\python.exe itsgem_test_mask_grow.py
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
import kornia.morphology as morph
from PIL import Image, ImageFilter
from scipy import ndimage

NODE_FILE = os.path.join(ROOT, "custom_nodes", "ItsGemTools", "gem_mask_grow_blur.py")
spec = importlib.util.spec_from_file_location("gem_mask_grow_blur", NODE_FILE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


# ---------- 上游原实现的等值复刻（kornia 版本，作参照） ----------
def ref_grow(mask, expand, tapered_corners, flip_input, blur_radius,
             incremental_expandrate, lerp_alpha, decay_factor, fill_holes=False):
    device = torch.device("cpu")
    alpha, decay = lerp_alpha, decay_factor
    if flip_input:
        mask = 1.0 - mask
    growmask = mask.reshape((-1, mask.shape[-2], mask.shape[-1]))
    out, previous_output = [], None
    current_expand = expand
    for m in growmask:
        output = m.unsqueeze(0).unsqueeze(0).to(device)
        if abs(round(current_expand)) > 0 and output.max() > 0:
            if tapered_corners:
                kernel = torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=torch.float32)
            else:
                kernel = torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=torch.float32)
            for _ in range(abs(round(current_expand))):
                output = morph.erosion(output, kernel) if current_expand < 0 else morph.dilation(output, kernel)
        output = output.squeeze(0).squeeze(0)
        current_expand = (current_expand - abs(incremental_expandrate)
                          if current_expand < 0 else current_expand + abs(incremental_expandrate))
        if fill_holes:
            output = torch.from_numpy(ndimage.binary_fill_holes(output.numpy() > 0).astype("float32"))
        if alpha < 1.0 and previous_output is not None:
            output = alpha * output + (1 - alpha) * previous_output
        if decay < 1.0 and previous_output is not None:
            output = output + decay * previous_output
            output = output / output.max()
        previous_output = output
        out.append(output)

    if blur_radius != 0:
        blurred = []
        for t in out:
            arr = (torch.clamp(t, 0, 1) * 255).byte().numpy()
            pil = Image.fromarray(arr, mode="L").filter(ImageFilter.GaussianBlur(blur_radius))
            blurred.append(torch.from_numpy(__import__("numpy").array(pil).astype("float32") / 255.0))
        stacked = torch.stack(blurred, dim=0).unsqueeze(0) if blurred[0].dim() == 2 else torch.stack(blurred, dim=0)
        return stacked, 1.0 - stacked
    stacked = torch.stack(out, dim=0)
    return stacked, 1.0 - stacked


def make_masks():
    torch.manual_seed(0)
    # 案例 1：画面中间一个椭圆主体（真实抠图场景：留大量背景）
    m1 = torch.zeros(1, 240, 320)
    yy, xx = torch.meshgrid(torch.arange(240), torch.arange(320), indexing="ij")
    m1[0] = (((yy - 120) / 70) ** 2 + ((xx - 160) / 100) ** 2 <= 1).float()
    # 案例 2：两个主体 + 一个空洞（检 fill_holes 与多块包围盒）
    m2 = torch.zeros(1, 240, 320)
    m2[0, 40:90, 30:90] = 1
    m2[0, 150:210, 240:300] = 1
    m2[0, 60:70, 45:75] = 0
    # 案例 3：软边（模拟 SDMatte alpha，0~1 连续值）
    m3 = (m1[0:1].clone() * 0.9).clamp(0, 1)
    return torch.cat([m1, m2, m3], dim=0)


def compare(tag, diff, tol=1e-4):
    s = "PASS" if diff <= tol else "FAIL"
    print(f"[{s}] {tag:52s} maxdiff={diff:.6f} (tol={tol})")
    return diff <= tol


def main():
    mask = make_masks()
    all_ok = True
    cases = [
        dict(expand=0, tapered_corners=True),
        dict(expand=6, tapered_corners=True),
        dict(expand=6, tapered_corners=False),
        dict(expand=40, tapered_corners=False),   # 快路径：一次算完，等价性关键用例
        dict(expand=-5, tapered_corners=True),
        dict(expand=-5, tapered_corners=False),
        dict(expand=12, tapered_corners=True, blur_radius=7.5),
        dict(expand=12, tapered_corners=False, blur_radius=7.5),
        dict(expand=8, tapered_corners=True, fill_holes=True),
        dict(expand=4, tapered_corners=True, incremental_expandrate=1.0),
        dict(expand=4, tapered_corners=False, incremental_expandrate=1.5, lerp_alpha=0.7),
        dict(expand=6, tapered_corners=True, decay_factor=0.5, lerp_alpha=0.8),
        dict(expand=10, tapered_corners=False, flip_input=True),
    ]
    for c in cases:
        kw = dict(expand=c["expand"], tapered_corners=c["tapered_corners"], flip_input=c.get("flip_input", False),
                  blur_radius=c.get("blur_radius", 0.0), incremental_expandrate=c.get("incremental_expandrate", 0.0),
                  lerp_alpha=c.get("lerp_alpha", 1.0), decay_factor=c.get("decay_factor", 1.0),
                  fill_holes=c.get("fill_holes", False))
        ref, ref_inv = ref_grow(mask.clone(), **kw)
        got = mod._grow_blur_core(mask.clone(), **kw)
        diff = (ref - got).abs().max().item()
        all_ok &= compare(str(c), diff)
        diff_inv = (ref_inv - (1.0 - got).clamp(0.0, 1.0)).abs().max().item()
        all_ok &= compare("  mask_inverted", diff_inv)

    print("RESULT:", "ALL PASS" if all_ok else "HAS FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
