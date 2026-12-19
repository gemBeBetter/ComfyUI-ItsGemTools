# -*- coding: utf-8 -*-
"""ItsGemTools 抠图工具集 · 公共工具层

设计原则：
1. 自包含 —— 不 import LayerStyle / transparent_background / BiRefNet_ll 任何节点包；
2. 轻依赖 —— 只用 torch / numpy / PIL / cv2（ComfyUI 自带），可选依赖全部 try/except 降级；
3. 工具函数从三家上游实现提炼，行为与原节点对齐（便于工作流重映射后出图一致）。

_version: v1
"""
import os
import copy
import numpy as np
import torch
from PIL import Image

try:
    import folder_paths
except Exception:  # 允许脱离 ComfyUI 单独导入做自测
    folder_paths = None


# ---------------------------------------------------------------- 日志 / 进度
def log(msg, level="info"):
    print(f"[ItsGemTools.rembg] {msg}", flush=True)


class _NullBar:
    def update(self, n=1):
        pass


def progress_bar(total):
    try:
        from comfy.utils import ProgressBar
        return ProgressBar(total)
    except Exception:
        return _NullBar()


# ---------------------------------------------------------------- 张量 <-> PIL
def tensor2pil(t_image):
    """(H,W,C) 0~1 张量 -> PIL"""
    if t_image.dtype != torch.float32:
        t_image = t_image.float()
    arr = np.clip(255.0 * t_image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def pil2tensor(image):
    """PIL -> (1,H,W,C) 0~1 张量"""
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)


def image2mask(image):
    """PIL -> (1,H,W) mask 张量"""
    if image.mode != "L":
        image = image.convert("RGB").split()[0]
    return torch.tensor([pil2tensor(image)[0, :, :].tolist()])


def rgb2rgba(image, mask):
    """RGB 图 + L mask -> RGBA"""
    r, g, b = image.convert("RGB").split()
    return Image.merge("RGBA", (r, g, b, mask.convert("L")))


# ---------------------------------------------------------------- 设备
def resolve_device(pref="AUTO"):
    """AUTO 走 ComfyUI 当前 torch 设备；否则按字面（cuda / cpu / cuda:1）"""
    if pref in (None, "", "AUTO", "auto"):
        try:
            import comfy.model_management as mm
            return mm.get_torch_device()
        except Exception:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def empty_cache():
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- 模型文件枚举
def _scan_dir(dir_path, exts):
    found = {}
    if not dir_path or not os.path.isdir(dir_path):
        return found
    for root, _dirs, files in os.walk(dir_path):
        for f in files:
            if os.path.splitext(f)[1].lower() in exts:
                rel = os.path.relpath(os.path.join(root, f), dir_path).replace("\\", "/")
                found[rel] = os.path.join(root, f)
    return found


def model_dirs(folder_key):
    """取 ComfyUI 注册的全部模型目录（兼容 extra_model_paths.yaml）

    有些目录（如 BEN）没在 folder_paths 注册，退化为 models/<key> 与 models/<Key> 直接探测。
    """
    dirs = []
    if folder_paths is not None:
        try:
            dirs = [d for d in folder_paths.get_folder_paths(folder_key) if os.path.isdir(d)]
        except Exception:
            dirs = []
    if not dirs:
        root = models_root()
        if root:
            for name in (folder_key, folder_key.capitalize(), folder_key.upper()):
                cand = os.path.join(root, name)
                if os.path.isdir(cand) and cand not in dirs:
                    dirs.append(cand)
    # 再补一层默认目录，避免 yaml 注册的空目录把真实目录挡掉
    root = models_root()
    if root:
        for name in (folder_key, folder_key.capitalize(), folder_key.upper()):
            cand = os.path.join(root, name)
            if os.path.isdir(cand) and cand not in dirs:
                dirs.append(cand)
    return dirs


def scan_models(folder_key, exts=(".pth", ".safetensors", ".bin", ".ckpt")):
    """返回 {相对名: 绝对路径}"""
    merged = {}
    for d in model_dirs(folder_key):
        merged.update(_scan_dir(d, exts))
    return merged


def combo_values(folder_key, exts=(".pth", ".safetensors"), placeholder="⚠ 请先把模型放进 models 目录"):
    names = sorted(scan_models(folder_key, exts).keys())
    return names if names else [placeholder]


def models_root():
    if folder_paths is not None:
        try:
            return folder_paths.models_dir
        except Exception:
            pass
    return ""


def resolve_model_path(folder_key, name):
    """优先 folder_paths.get_full_path，失败再扫目录兜底"""
    if folder_paths is not None:
        try:
            p = folder_paths.get_full_path(folder_key, name)
            if p and os.path.isfile(p):
                return p
        except Exception:
            pass
    p = scan_models(folder_key).get(name)
    if p and os.path.isfile(p):
        return p
    # 名字本身就是绝对路径的情况
    if os.path.isabs(name) and os.path.isfile(name):
        return name
    return None


# ---------------------------------------------------------------- 掩膜后处理
def histogram_remap(image, blackpoint, whitepoint):
    """黑白点拉伸（LayerStyle histogram_remap 同款）"""
    bp = min(blackpoint, whitepoint - 0.001)
    scale = 1 / (whitepoint - bp)
    i_dup = copy.deepcopy(image.cpu().numpy())
    return torch.from_numpy(np.clip((i_dup - bp) * scale, 0.0, 1.0))


def _cv2():
    import cv2
    return cv2


def guided_filter(guide, src, radius, eps):
    """经典 He et al. 导向滤波（纯 cv2 均值滤波实现，不依赖 cv2.ximgproc）"""
    cv2 = _cv2()
    r = max(int(radius), 1)
    ksize = (2 * r + 1, 2 * r + 1)
    guide = guide.astype(np.float32)
    src = src.astype(np.float32)
    mean_i = cv2.blur(guide, ksize)
    mean_p = cv2.blur(src, ksize)
    corr_ip = cv2.blur(guide * src, ksize)
    cov_ip = corr_ip - mean_i * mean_p
    corr_ii = cv2.blur(guide * guide, ksize)
    var_i = corr_ii - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.blur(a, ksize)
    mean_b = cv2.blur(b, ksize)
    return mean_a * guide + mean_b


def guided_filter_alpha(image, mask, filter_radius):
    """LayerStyle guided_filter_alpha：用 RGB 图引导 alpha 细化"""
    sigma = 0.15
    d = filter_radius + 1
    if not bool(d % 2):
        d += 1
    s = sigma / 10
    mask_rgb = pil2tensor(tensor2pil(mask).convert("RGB"))
    i_dup = copy.deepcopy(image.cpu().numpy())
    a_dup = copy.deepcopy(mask_rgb.cpu().numpy())
    for index in range(len(i_dup)):
        i_dup[index] = guided_filter(i_dup[index], a_dup[index], d, s)
    return torch.from_numpy(i_dup)


def mask_edge_detail(image, mask, detail_range=8, black_point=0.01, white_point=0.99):
    """PyMatting 版边缘细化（pymatting 缺失时降级为 guided filter）"""
    cv2 = _cv2()
    d = detail_range * 5 + 1
    if not bool(d % 2):
        d += 1
    try:
        from pymatting import fix_trimap, estimate_alpha_cf
    except Exception:
        log("pymatting 不可用，PyMatting 边缘细化降级为 GuidedFilter")
        _mask = guided_filter_alpha(image, mask, detail_range // 6 + 1)
        return histogram_remap(_mask, black_point, white_point)

    mask_rgb = pil2tensor(tensor2pil(mask).convert("RGB"))
    i_dup = copy.deepcopy(image.cpu().numpy().astype(np.float64))
    a_dup = copy.deepcopy(mask_rgb.cpu().numpy().astype(np.float64))
    for index, img in enumerate(i_dup):
        trimap = a_dup[index][:, :, 0]
        if detail_range > 0:
            trimap = cv2.GaussianBlur(trimap, (d, d), 0)
        trimap = fix_trimap(trimap, black_point, white_point)
        alpha = estimate_alpha_cf(img, trimap, laplacian_kwargs={"epsilon": 1e-6},
                                  cg_kwargs={"maxiter": 500})
        a_dup[index] = np.stack([alpha, alpha, alpha], axis=-1)
    return torch.from_numpy(a_dup.astype(np.float32))


def generate_VITMatte_trimap(mask, erode_kernel_size, dilate_kernel_size):
    """由粗 mask 生成 VITMatte 需要的 trimap（PIL L）"""
    cv2 = _cv2()

    def g_trimap(m, ek, dk):
        erode_kernel = np.ones((ek, ek), np.uint8)
        dilate_kernel = np.ones((dk, dk), np.uint8)
        eroded = cv2.erode(m, erode_kernel, iterations=5)
        dilated = cv2.dilate(m, dilate_kernel, iterations=5)
        tri = np.zeros_like(m)
        tri[dilated == 255] = 128
        tri[eroded == 255] = 255
        return tri

    m = mask.squeeze(0).cpu().detach().numpy().astype(np.uint8) * 255
    trimap = g_trimap(m, erode_kernel_size, dilate_kernel_size).astype(np.float32)
    trimap[trimap == 128] = 0.5
    trimap[trimap == 255] = 1
    trimap = torch.from_numpy(trimap).unsqueeze(0)
    return tensor2pil(trimap).convert("L")


def generate_VITMatte(image, trimap, local_files_only=False, device="cpu",
                      max_megapixels=2.0, method="VITMatte"):
    """VITMatte 细化。

    模型解析顺序：models/VITMatte/<name> -> HuggingFace 缓存/在线（local_files_only=True 时只认本地）。
    任一环节不可用都抛出明确错误，由调用方降级处理。
    """
    try:
        from transformers import VitMatteForImageMatting, VitMatteImageProcessor
    except Exception as e:
        raise RuntimeError(f"transformers 未安装，无法使用 {method}：{e}")

    if image.mode != "RGB":
        image = image.convert("RGB")
    if trimap.mode != "L":
        trimap = trimap.convert("L")

    max_pixels = int(max_megapixels * 1048576)
    w, h = image.size
    ratio = w / h
    if w * h > max_pixels:
        nh = int((max_pixels / ratio) ** 0.5)
        nw = int(nh * ratio)
        image = image.resize((nw, nh), Image.LANCZOS)
        trimap = trimap.resize((nw, nh), Image.LANCZOS)

    if "base" in method:
        name, repo = "vitmatte-base-composition-1k", "hustvl/vitmatte-base-composition-1k"
    else:
        name, repo = "vitmatte-small-composition-1k", "hustvl/vitmatte-small-composition-1k"

    local_candidates = [os.path.join(models_root(), "VITMatte", name),
                        os.path.join(models_root(), "vitmatte", name)]
    local_path = next((p for p in local_candidates if os.path.isdir(p)), None)

    if local_path:
        mdl = VitMatteForImageMatting.from_pretrained(local_path, local_files_only=True)
        proc = VitMatteImageProcessor.from_pretrained(local_path, local_files_only=True)
    elif local_files_only:
        raise RuntimeError(f"未找到本地 VITMatte 模型（{local_candidates[0]}），"
                           f"local 模式不会联网下载")
    else:
        mdl = VitMatteForImageMatting.from_pretrained(repo)
        proc = VitMatteImageProcessor.from_pretrained(repo)

    mdl = mdl.to(device).eval()
    inputs = proc(images=image, trimap=trimap, return_tensors="pt").to(device)
    with torch.no_grad():
        alpha = mdl(**inputs).alphas
    alpha = torch.nn.functional.interpolate(alpha, size=(h, w), mode="bilinear",
                                            align_corners=False)[0, 0]
    alpha = alpha.cpu().clamp(0, 1).numpy()
    return Image.fromarray((alpha * 255).astype(np.uint8), mode="L")
