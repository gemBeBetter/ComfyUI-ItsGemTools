# -*- coding: utf-8 -*-
"""SDMatte 模型代码（vendor 副本，供 ItsGemTools 的 GemSDMatte 节点使用）

元模型：SD1.5 UNet + VAE + CLIP text encoder，外挂 trimap/透明度条件输入，
        输出"软 alpha 图"。权重 SDMatte.safetensors（约 4.85GB）。
上游：https://github.com/vivoCameraResearch/SDMatte
整合参考：https://github.com/AILab-AI/ComfyUI-RMBG（GPL-3.0）

本副本相对上游的改动只有两处：
  1) 目录结构调整（原 models/SDMatte/{modeling,utils} → 本包内扁平模块）；
  2) 去掉硬编码 .cuda()，改为跟随模型所在设备（CPU/MPS 也能跑）。
算法与权重键名未改动。

_version: v1
"""

__all__ = ["meta_arch", "replace", "unet_ops"]
