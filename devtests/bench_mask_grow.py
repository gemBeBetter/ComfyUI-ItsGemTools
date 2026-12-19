# -*- coding: utf-8 -*-
"""GemMaskGrowBlur 快路径提速实测（1080p 遮罩，方块核；GPU 同步计时 + 预热）"""
import importlib.util
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import torch
import kornia.morphology as morph

spec = importlib.util.spec_from_file_location(
    "gem_mask_grow_blur", os.path.join(ROOT, "custom_nodes", "ItsGemTools", "gem_mask_grow_blur.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

dev = torch.device("cuda")
H, W = 1080, 1920
mask = torch.zeros(1, H, W, device=dev)
mask[0, 300:800, 700:1500] = 1.0
print(f"设备 {dev}  遮罩 {tuple(mask.shape)}")


def sync():
    torch.cuda.synchronize()


# 预热（kornia 首次调用含算子初始化）
_ = morph.dilation(mask.reshape(-1, H, W)[:1].unsqueeze(1),
                   torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=torch.float32, device=dev))
sync()

kernel = torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=torch.float32, device=dev)

for expand in (10, 100, 300):
    # A) 上游路径：逐像素 kornia 3x3 卷积
    sync(); t0 = time.time()
    m = mask.reshape(-1, H, W)[0].unsqueeze(0).unsqueeze(0)
    for _ in range(expand):
        m = morph.dilation(m, kernel)
    sync(); up_ms = (time.time() - t0) * 1000

    # B) 本包：节点实际走的那条（GPU 上裁包围盒 + 可分离一次卷积 + 羽化）
    mod._grow_blur_core(mask.clone(), expand, 0.0, False, False, 0.0, 1.0, 1.0, False)  # 预热
    sync(); t0 = time.time()
    got = mod._grow_blur_core(mask.clone(), expand, 0.0, False, False, 0.0, 1.0, 1.0, False)
    sync(); my_ms = (time.time() - t0) * 1000

    diff = (m.squeeze(0).squeeze(0) - got[0]).abs().max().item()
    print(f"expand={expand:3d}  上游逐像素 {up_ms:8.1f} ms   本包 {my_ms:7.1f} ms   "
          f"提速 {up_ms/my_ms:5.1f}x   maxdiff={diff:.6f}")
