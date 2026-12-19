# -*- coding: utf-8 -*-
"""ItsGemTools · SDMatte 精细抠像（ComfyUI-RMBG 的 AILab_SDMatte 精简复刻）

对标 ComfyUI-RMBG 的 AILab_SDMatte（🧪AILab/🧽RMBG，上游 GPL-3.0），
参数名、默认值、三口输出（IMAGE / MASK / MASK_IMAGE）都保持一致，
粉丝把原节点换成这个不用重接线；不再需要额外装 RMBG 那一整包。

分工定位：SDMatte 专门出"软边 alpha"（玻璃、纱、发丝、水花），
但不知道"要抠哪一个"——所以上游工作流一律是 SAM3/BiRefNet 给范围、SDMatte 出边界。
本节点同理：mask 口接范围（黑=背景，白=前景），不接就退化成全图前景（基本没法用）。

与原节点的差别（都是减法，不动算法）：
  1) 模型代码随包 vendor 在 third_party/sdmatte（约 36KB），不再依赖 ComfyUI-RMBG；
     权重仍用同一份 models/RMBG/SDMatte/SDMatte.safetensors（约 4.85GB，已下过的直接复用）。
  2) 去掉 Florence/SAM/BiRefNet 等无关分支与训练代码，只留 matting 一条链。
  3) 缺文件时用 Hugging Face 一键补齐（snapshot_download），并支持 HF_ENDPOINT 镜像。
  4) 显存策略保留上游那套：fp16 autocast + SlicedAttnProcessor（长边 1536 也不炸）。

依赖：diffusers / transformers（ComfyUI 环境通常已有；本包 requirements 已声明）。
_version: v1
"""

import gc
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

import folder_paths

from comfy_api.latest import io

NODE_ID = "GemSDMatte"
HF_REPO = "1038lab/SDMatte"
HF_MIRROR_HINT = "国内下载慢可先设环境变量 HF_ENDPOINT=https://hf-mirror.com 再重启 ComfyUI"

MODEL_FILES = {
    "SDMatte": "SDMatte.safetensors",
    "SDMatte_plus": "SDMatte_plus.safetensors",
}
# 权重之外还需要的最小文件集（缺一个就起不来）
REQUIRED_FILES = [
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "unet/config.json",
    "vae/config.json",
]

_MODEL_CACHE = {}
_SDMATTE_CORE = None


# ---------------- 路径与下载 ----------------

def _assets_dir() -> str:
    return os.path.join(folder_paths.models_dir, "RMBG", "SDMatte")


def _missing_files(model_name: str) -> list:
    root = _assets_dir()
    need = [MODEL_FILES[model_name]] + REQUIRED_FILES
    return [rel for rel in need if not os.path.exists(os.path.join(root, rel))]


def _ensure_assets(model_name: str) -> str:
    """权重 + 组件配置齐了就直接用，缺了就按需从 HF 拉（只拉这一个模型变体）。"""
    root = _assets_dir()
    missing = _missing_files(model_name)
    if not missing:
        return root

    os.makedirs(root, exist_ok=True)
    filename = MODEL_FILES[model_name]
    print(f"[ItsGemTools/GemSDMatte] 缺少 {len(missing)} 个文件，开始从 {HF_REPO} 下载（首个权重约 4.85GB，耐心等）："
          f"\n  {', '.join(missing)}\n  {HF_MIRROR_HINT}")

    try:
        from huggingface_hub import snapshot_download
    except Exception as e:
        raise RuntimeError(f"缺少 huggingface_hub（ComfyUI 一般自带）：{e}") from e

    patterns = [filename, "scheduler/*", "text_encoder/*", "tokenizer/*", "unet/*", "vae/*"]
    try:
        snapshot_download(repo_id=HF_REPO, local_dir=root, allow_patterns=patterns)
    except Exception as e:
        raise RuntimeError(
            f"SDMatte 权重下载失败：{e}\n"
            f"可手动把 {filename} 及 scheduler/text_encoder/tokenizer/unet/vae 配置放进：{root}\n"
            f"{HF_MIRROR_HINT}"
        ) from e

    still = _missing_files(model_name)
    if still:
        raise RuntimeError(f"SDMatte 下载后仍缺文件：{still}（目录 {root}）")
    return root


# ---------------- 模型加载 ----------------

def _pick_device(pref: str) -> torch.device:
    if pref == "CPU":
        return torch.device("cpu")
    if pref == "GPU":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model(model_name: str, pref: str) -> torch.nn.Module:
    """按 (模型变体, 设备) 缓存；换变体时清掉旧的，避免两份 4.85GB 同时驻留。"""
    key = f"{model_name}|{pref}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    if _MODEL_CACHE:
        _MODEL_CACHE.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    try:
        import diffusers  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            f"缺 diffusers / transformers，SDMatte 起不来：{e}\n"
            "装法：在 ComfyUI 的 python 环境里执行 pip install diffusers transformers"
        ) from e

    global _SDMATTE_CORE
    if _SDMATTE_CORE is None:
        from .third_party.sdmatte.meta_arch import SDMatte as SDMatteCore
        _SDMATTE_CORE = SDMatteCore

    root = _ensure_assets(model_name)
    weight_path = os.path.join(root, MODEL_FILES[model_name])

    model = _SDMATTE_CORE(
        pretrained_model_name_or_path=root,
        load_weight=False,          # 全部权重都从 SDMatte.safetensors 一次性灌进来
        use_aux_input=True,
        aux_input="trimap",         # 用 trimap 做辅助条件（mask 外扩后的三态图）
        use_encoder_hidden_states=True,
        use_attention_mask=True,
        add_noise=False,
    )

    from safetensors.torch import load_file
    state = load_file(weight_path)
    model.load_state_dict(state, strict=False)
    del state

    device = _pick_device(pref)
    model.eval().to(device)

    if device.type == "cuda":
        # 上游同款：切 SlicedAttnProcessor，长边 1536 的注意力显存压到可接受
        try:
            from diffusers.models.attention_processor import SlicedAttnProcessor
            unet = getattr(model, "unet", None)
            if unet is not None and hasattr(unet, "set_attn_processor"):
                unet.set_attn_processor(SlicedAttnProcessor(slice_size=1))
        except Exception:
            pass

    _MODEL_CACHE[key] = model
    print(f"[ItsGemTools/GemSDMatte] 已加载 {model_name}（{device.type}）")
    return model


# ---------------- 小工具 ----------------

def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = np.clip(255.0 * t.detach().cpu().numpy().squeeze(), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _pil_to_tensor(im: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(im).astype(np.float32) / 255.0).unsqueeze(0)


def _norm_image(x: torch.Tensor, size: int) -> torch.Tensor:
    """归一到 [-1,1] 并按长边等比的方形重采样（与上游一致：直接拉成 size × size）。"""
    if x.shape[1] == 4:
        x = x[:, :3]
    from torchvision.transforms import InterpolationMode, Resize, Normalize
    resize = Resize((size, size), interpolation=InterpolationMode.BILINEAR, antialias=True)
    norm = Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    return norm(resize(x))


def _norm_mask(m: torch.Tensor, size: int) -> torch.Tensor:
    from torchvision.transforms import InterpolationMode, Resize
    return Resize((size, size), interpolation=InterpolationMode.BILINEAR, antialias=True)(m)


def _post_mask(mask: Image.Image, invert: bool, blur: int, offset: int) -> Image.Image:
    """invert / 羽化 / 外扩-收缩（与上游 process_mask 逐行同义）。"""
    if invert:
        mask = Image.fromarray(255 - np.array(mask))
    if blur and blur > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=blur))
    if offset:
        filt = ImageFilter.MaxFilter if offset > 0 else ImageFilter.MinFilter
        size = abs(offset) * 2 + 1
        for _ in range(abs(offset)):
            mask = mask.filter(filt(size))
    return mask


def _refine(alpha: torch.Tensor, trimap: torch.Tensor, sensitivity: float) -> torch.Tensor:
    """上游 mask_refine：已知前景抬亮、已知背景清零、未知区低置信处清零。"""
    fg = trimap > sensitivity
    bg = trimap < (1.0 - sensitivity)
    unknown = ~(fg | bg)
    out = alpha.clone()
    out[bg] = 0.0
    out[fg] = torch.clamp(out[fg] * 1.2, 0.0, 1.0)
    out[(out < 0.3) & unknown] = 0.0
    return out


def _hex_to_rgb(text: str):
    text = (text or "#222222").lstrip("#")
    return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16), 255)


def _compose(img_pil: Image.Image, mask_pil: Image.Image, background: str, background_color: str):
    rgba = img_pil.convert("RGBA")
    rgba.putalpha(mask_pil.convert("L"))
    if background == "Color":
        bg = Image.new("RGBA", img_pil.size, _hex_to_rgb(background_color))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return rgba


# ---------------- 节点 ----------------

class GemSDMatte(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name="SDMatte 精细抠像 (ItsGemTools)",
            category="ItsGemTools/抠图/SDMatte",
            description=(
                "软边 alpha 抠像（玻璃/纱/发丝/水花），需要 mask 指定「抠哪一个」。\n"
                "mask：白=前景、黑=背景（接 SAM3 / BiRefNet 的范围即可）；不接就退化成全图前景。\n"
                "transparent_object：透明物体勾上（玻璃杯、纱、水花），毛发实物关掉。\n"
                "mask_refine：关=保留模型原生软 alpha（默认）；开=按 mask 收紧边缘，会更硬。\n"
                "process_res：1024 快 / 1536 细（默认 1024，长边 1536 也能跑）。\n"
                "background：Alpha 出透明底 RGBA，Color 出指定底色；首次运行会下载约 4.85GB 权重到 models/RMBG/SDMatte。"
            ),
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("model", options=list(MODEL_FILES.keys()), default="SDMatte"),
                io.Combo.Input("device", options=["Auto", "CPU", "GPU"], default="Auto"),
                io.Int.Input("process_res", default=1024, min=256, max=2048, step=8),
                io.Mask.Input("mask", optional=True),
                io.Boolean.Input("transparent_object", default=True),
                io.Boolean.Input("mask_refine", default=True),
                io.Float.Input("sensitivity", default=0.9, min=0.1, max=1.0, step=0.1),
                io.Int.Input("mask_blur", default=0, min=0, max=64, step=1),
                io.Int.Input("mask_offset", default=0, min=-64, max=64, step=1),
                io.Boolean.Input("invert_output", default=False),
                io.Boolean.Input("unload_model", default=False),
                io.Combo.Input("background", options=["Alpha", "Color"], default="Alpha"),
                io.String.Input("background_color", default="#222222"),
            ],
            outputs=[
                io.Image.Output(display_name="IMAGE"),
                io.Mask.Output(display_name="MASK"),
                io.Image.Output(display_name="MASK_IMAGE"),
            ],
        )

    @classmethod
    def execute(cls, image, model="SDMatte", device="Auto", process_res=1024, mask=None,
                transparent_object=True, mask_refine=True, sensitivity=0.9, mask_blur=0,
                mask_offset=0, invert_output=False, unload_model=False,
                background="Alpha", background_color="#222222") -> io.NodeOutput:
        dev = _pick_device(device)
        net = _load_model(model, device)

        out_images, out_masks, out_vis = [], [], []
        try:
            for b in range(image.shape[0]):
                img_pil = _tensor_to_pil(image[b])
                orig_w, orig_h = img_pil.size

                img_in = _norm_image(image[b:b + 1].permute(0, 3, 1, 2).contiguous().float().to(dev),
                                     int(process_res))

                if mask is not None:
                    m = mask if mask.dim() == 3 else mask.unsqueeze(0)
                    idx = min(b, m.shape[0] - 1)
                    m1 = m[idx:idx + 1].unsqueeze(1).float().to(dev)
                    trimap_src = m[idx:idx + 1].float().cpu()
                elif image.shape[-1] == 4:
                    m1 = image[b, :, :, 3].unsqueeze(0).unsqueeze(0).to(dev)
                    trimap_src = m1.squeeze(1).cpu()
                else:
                    print("[ItsGemTools/GemSDMatte] 没有 mask：退化成全图前景，边缘会很脏，建议接 SAM3/BiRefNet 的范围")
                    m1 = torch.ones((1, 1, orig_h, orig_w), dtype=torch.float32, device=dev)
                    trimap_src = m1.squeeze(1).cpu()

                tri = _norm_mask(m1, int(process_res)) * 2.0 - 1.0
                data = {
                    "image": img_in,
                    "is_trans": torch.tensor([1 if transparent_object else 0], device=dev),
                    "caption": [""],
                    "trimap": tri,
                    "trimap_coords": torch.tensor([[0, 0, 1, 1]], dtype=tri.dtype, device=dev),
                }

                with torch.inference_mode():
                    if dev.type == "cuda":
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            pred = net(data)
                    else:
                        pred = net(data)

                from torchvision.transforms import InterpolationMode, Resize
                alpha_map = Resize((orig_h, orig_w), interpolation=InterpolationMode.BILINEAR,
                                   antialias=True)(pred.float())
                alpha_map = alpha_map.squeeze(1).clamp(0, 1).detach().cpu()

                if mask_refine:
                    alpha_map = _refine(alpha_map, trimap_src, sensitivity)

                mask_pil = Image.fromarray((alpha_map[0].numpy() * 255).astype(np.uint8), mode="L")
                mask_pil = _post_mask(mask_pil, invert_output, mask_blur, mask_offset)

                rgba = _compose(img_pil, mask_pil, background, background_color)
                mask_t = torch.from_numpy(np.array(mask_pil).astype(np.float32) / 255.0).unsqueeze(0)
                vis = mask_t.reshape((-1, 1, mask_pil.height, mask_pil.width)).movedim(1, -1).expand(-1, -1, -1, 3)

                out_images.append(_pil_to_tensor(rgba))
                out_masks.append(mask_t)
                out_vis.append(vis)
        finally:
            if unload_model:
                _MODEL_CACHE.clear()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return io.NodeOutput(torch.cat(out_images, dim=0),
                             torch.cat(out_masks, dim=0),
                             torch.cat(out_vis, dim=0))


NODE_CLASS_MAPPINGS = {NODE_ID: GemSDMatte}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: "SDMatte 精细抠像 (ItsGemTools)"}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "GemSDMatte"]
