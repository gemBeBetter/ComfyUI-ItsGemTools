"""Image Gallery (ItsGemTools) — 多图加载预览节点。

功能：添加一个或多个文件夹路径，把里面的图片全部读取并在节点面板里网格预览
（缩略图 + 文件名）。每张图片对应一个独立的 IMAGE 输出槽（`img_1` … `img_N`，
上限 `MAX_SLOTS`），可分别拉线连到不同下游节点（如 Image Compare A/B），同一个
槽原生支持一槽多连；超出槽位上限的图片统一从 `batch` 批次槽输出。

架构切割（与包内其它节点互不覆盖）：
  * 独立模块 `gem_image_gallery.py`，后端类 `GemImageGallery`；
  * 服务路由前缀 `/itsgemtools/image_gallery/*`，与 Image Folder 的
    `/itsgemtools/image_folder/*` 互不干扰；
  * 前端回执 key `itsgemtools_image_gallery`，缩略图缓存独立；
  * AusBoss、ComfyUI 基础公共组件只读、零改动；本模块只依赖标准库 / PIL / torch。

安全边界（与包内 Image Folder 一致）：只扫描 ComfyUI 的 input / output 目录，
目录之外的路径在文本层拒绝，不做磁盘解析。
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import re
import threading
from collections import OrderedDict
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

try:
    import folder_paths
except ImportError:  # 离线测试 / CI
    folder_paths = None

# --- 常量 -----------------------------------------------------------------------
SOURCES = ("input", "output")
SORTS = ("name", "newest first", "oldest first")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
# 一个文件夹最多列出这么多张，面板上会提示已满
MAX_PICTURES = 5000
# 每张图一个独立输出槽的上限；超出部分统一走 batch 批次槽
MAX_SLOTS = 24
# 核心 Load Image 对无透明通道的图给 64×64 全 0 mask，下游 mask 节点认得这个占位
NO_MASK_SIZE = (64, 64)

LABEL = "Image Gallery (ItsGemTools)"
OUTSIDE = (
    "Image Gallery reads only folders inside ComfyUI's input or output folder. "
    "Drop your folder on the node, or add it through the panel."
)
NO_FOLDER = LABEL + ': there is no folder "{folder}" in ComfyUI\'s {source} folder.'
NO_PICTURES = LABEL + ": no pictures in the added folders. Add some, or choose another folder."
BAD_FOLDERS = LABEL + ": the folder list cannot be read. Add folders again on the node."

# 前端读取的运行回执 key 与路由前缀（命名隔离）
UI_KEY = "itsgemtools_image_gallery"
ROUTE_PREFIX = "/itsgemtools/image_gallery"


# --- 路径与列表工具 -------------------------------------------------------------
def natural_key(name: str):
    """photo_2 排在 photo_10 前，大小写不敏感。"""
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", str(name))]


def clean_folder(folder) -> str:
    """去掉首尾分隔符、统一斜杠；指向根目录之外时抛错。"""
    text = str(folder or "").strip().replace("\\", "/")
    if text.startswith("/") or text.startswith("~") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(OUTSIDE)
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ValueError(OUTSIDE)
    return "/".join(parts)


def looks_full(folder) -> bool:
    text = str(folder or "").strip().strip('"').replace("\\", "/")
    return text.startswith("/") or text.startswith("~") or bool(re.match(r"^[A-Za-z]:", text))


def place_inside(folder, roots: dict):
    """整条粘贴路径落在某个 ComfyUI 目录内时，返回 (source, 相对路径)；否则 None。"""
    text = str(folder or "").strip().strip('"').replace("\\", "/")
    if not looks_full(text) or text.startswith("//"):
        return None
    full = os.path.normpath(os.path.expanduser(text))
    for source, root in roots.items():
        for base in {os.path.normpath(str(root)), os.path.realpath(str(root))}:
            if full == base:
                return source, ""
            if full.startswith(base.rstrip(os.sep) + os.sep):
                return source, full[len(base):].strip(os.sep).replace(os.sep, "/")
    return None


def _root(source: str) -> Path:
    if source not in SOURCES:
        raise ValueError(f"Image Gallery: source must be one of {SOURCES}, not '{source}'.")
    if folder_paths is None:
        raise RuntimeError("Image Gallery needs ComfyUI's folders.")
    getter = folder_paths.get_output_directory if source == "output" else folder_paths.get_input_directory
    return Path(getter()).resolve()


def _settle(source: str, folder: str):
    """整条路径落在 input/output 内时解析成它命名的文件夹；其余按相对路径处理。"""
    source, folder = str(source), str(folder or "")
    if looks_full(folder):
        inside = place_inside(folder, {name: _root(name) for name in SOURCES})
        if inside:
            return inside
    return source, folder


def _resolve(root: Path, folder: str, source: str) -> Path:
    relative = clean_folder(folder)
    top = root.resolve()
    target = top.joinpath(*relative.split("/")).resolve() if relative else top
    if target != top and top not in target.parents:
        raise ValueError(OUTSIDE)
    if not target.is_dir():
        raise ValueError(NO_FOLDER.format(folder=relative, source=source))
    return target


def parse_folders(text) -> list[str]:
    """widget 里的文件夹名单：JSON 字符串数组；空文本表示根目录本身。"""
    raw = str(text or "").strip()
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except ValueError as error:
        raise ValueError(BAD_FOLDERS) from error
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(BAD_FOLDERS)
    # 注意：空串 "" 是合法条目，表示根目录本身，不能当空值过滤掉
    parts = [item.replace("\\", "/").strip() for item in value]
    return list(dict.fromkeys(parts))


def collect_pictures(source: str, folders, subfolders: bool, sort: str,
                     limit: int = MAX_PICTURES) -> list[dict]:
    """合并所有已添加文件夹里的图片：
    {"key", "folder", "name", "path", "mtime", "size"}，按所选顺序排列。
    隐藏文件、穿出根目录的链接、非图片一律跳过。
    """
    folder_list = parse_folders(folders) or [""]
    roots = {name: _root(name) for name in SOURCES}
    found: list[dict] = []
    for folder in folder_list:
        entry_source, relative = _settle(source, folder)
        base = _resolve(roots[str(entry_source)], relative, str(entry_source))
        top = roots[str(entry_source)]
        walker = os.walk(base, followlinks=False) if subfolders else [(str(base), [], sorted(os.listdir(base)))]
        for directory, dirs, files in walker:
            dirs[:] = sorted(name for name in dirs if not name.startswith("."))
            for name in files:
                if name.startswith(".") or not name.lower().endswith(IMAGE_EXTENSIONS):
                    continue
                path = Path(directory) / name
                try:
                    real = path.resolve()
                    if top not in real.parents or not real.is_file():
                        continue
                    stat = real.stat()
                except OSError:
                    continue
                rel = path.relative_to(base).as_posix()
                found.append({
                    "folder": relative,
                    "name": rel,
                    "key": f"{relative}/{rel}" if relative else rel,
                    "path": real,
                    "mtime": float(stat.st_mtime),
                    "size": int(stat.st_size),
                })
                if len(found) >= limit:
                    break
            if len(found) >= limit:
                break
        if len(found) >= limit:
            break
    if sort == "newest first":
        found.sort(key=lambda item: (-item["mtime"], natural_key(item["name"])))
    elif sort == "oldest first":
        found.sort(key=lambda item: (item["mtime"], natural_key(item["name"])))
    else:
        found.sort(key=lambda item: natural_key(item["key"]))
    return found


def list_subfolders(root: Path, folder: str, source: str) -> list[str]:
    base = _resolve(root, folder, source)
    names = [entry.name for entry in base.iterdir()
             if not entry.name.startswith(".") and not entry.is_symlink() and entry.is_dir()]
    return sorted(names, key=natural_key)


def output_name(folder: str, name: str) -> str:
    """落盘用文件名：去扩展名；跨文件夹同名时带文件夹前缀避免互相覆盖。"""
    stem = name.rsplit("/", 1)[-1]
    stem = stem.rsplit(".", 1)[0] if "." in stem else stem
    return f"{folder}_{stem}" if folder else stem


def _has_see_through(frame: Image.Image) -> bool:
    return frame.mode in ("RGBA", "LA", "PA") or (frame.mode == "P" and "transparency" in frame.info)


def load_picture(path):
    """(1×H×W×3 image, mask)。有透明通道时 mask 为透明处白；无则给 64×64 全 0 占位。"""
    with Image.open(path) as source:
        frame = ImageOps.exif_transpose(source)
        if frame.mode == "I":
            frame = frame.point(lambda value: value * (1 / 255))
        see_through = _has_see_through(frame)
        rgba = np.asarray(frame.convert("RGBA"), dtype=np.float32) / 255.0
    image = torch.from_numpy(rgba[..., :3].copy()).unsqueeze(0)
    if see_through:
        mask = (1.0 - torch.from_numpy(rgba[..., 3].copy())).unsqueeze(0)
    else:
        mask = torch.zeros((1, *NO_MASK_SIZE), dtype=torch.float32)
    return image, mask


def fingerprint(pictures: list[dict]) -> str:
    digest = hashlib.sha1()
    for item in pictures:
        digest.update(f"{item['key']}|{item['mtime']}|{item['size']}\n".encode("utf-8"))
    return digest.hexdigest()


# --- 缩略图缓存（独立于 Image Folder 的缓存） -----------------------------------
_THUMBS: "OrderedDict[tuple, bytes]" = OrderedDict()
_THUMBS_LOCK = threading.Lock()
_THUMBS_BYTES = 24 * 1024 * 1024
_thumbs_size = 0
THUMB_BACK = (27, 35, 38)


def thumbnail(path, edge: int = 160) -> bytes:
    """小尺寸 JPEG；透明区域压在深色瓦片上。按文件状态 + 边长做小缓存。"""
    global _thumbs_size
    edge = max(48, min(512, int(edge)))
    real = Path(path)
    stat = real.stat()
    key = (str(real), int(stat.st_mtime_ns), int(stat.st_size), edge)
    with _THUMBS_LOCK:
        hit = _THUMBS.get(key)
        if hit is not None:
            _THUMBS.move_to_end(key)
            return hit
    with Image.open(real) as source:
        source.draft("RGB", (edge * 2, edge * 2))
        frame = ImageOps.exif_transpose(source)
        if frame.mode == "I":
            frame = frame.point(lambda value: value * (1 / 255))
        if _has_see_through(frame):
            rgba = frame.convert("RGBA")
            rgba.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            small = Image.new("RGB", rgba.size, THUMB_BACK)
            small.paste(rgba, (0, 0), rgba)
        else:
            small = frame.convert("RGB")
            small.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    out = BytesIO()
    small.save(out, format="JPEG", quality=82)
    data = out.getvalue()
    with _THUMBS_LOCK:
        if key not in _THUMBS:
            _THUMBS[key] = data
            _thumbs_size += len(data)
            while _thumbs_size > _THUMBS_BYTES and len(_THUMBS) > 1:
                _, old = _THUMBS.popitem(last=False)
                _thumbs_size -= len(old)
    return data


# --- 批次拼接工具 ---------------------------------------------------------------
def _resize_hwc(frame: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """HWC 单帧双线性缩放到指定尺寸（interpolate 要 BCHW，往返转换）。"""
    moved = frame.permute(2, 0, 1).unsqueeze(0)
    resized = F.interpolate(moved, size=(height, width), mode="bilinear", align_corners=False)
    return resized.squeeze(0).permute(1, 2, 0).contiguous()


def _mask_to_hw(mask: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """mask (1,H,W) 最近邻对齐到图像尺寸；无透明通道的占位 mask 换成同尺寸全 0。"""
    if tuple(mask.shape[-2:]) == (height, width):
        return mask
    if tuple(mask.shape[-2:]) == NO_MASK_SIZE:
        return torch.zeros((1, height, width), dtype=torch.float32)
    moved = mask.unsqueeze(0)
    resized = F.interpolate(moved, size=(height, width), mode="nearest")
    return resized.squeeze(0).contiguous()


# --- 服务路由 -------------------------------------------------------------------
def _register_routes() -> None:
    """目录树、图片列表、缩略图三条查询路径。路径均来自前端，逐条解析回根目录内。"""
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    # 无服务器（离线测试 / CI）时不注册，避免 import 阶段 AttributeError 带崩整包
    if getattr(PromptServer, "instance", None) is None:
        return
    if getattr(PromptServer.instance, "_itsgem_image_gallery_routes", False):
        return
    PromptServer.instance._itsgem_image_gallery_routes = True
    routes = PromptServer.instance.routes

    def query(request, name: str) -> str:
        return str(request.rel_url.query.get(name, "")).strip()

    def refused(error: Exception):
        return web.json_response({"error": str(error)}, status=400)

    @routes.get(f"{ROUTE_PREFIX}/folders")
    async def folders(request):
        source = query(request, "source") or "input"
        try:
            source, relative = _settle(source, query(request, "folder"))
            names = list_subfolders(_root(str(source)), relative, str(source))
        except (ValueError, RuntimeError) as error:
            return refused(error)
        return web.json_response({"source": source, "folder": relative, "folders": names})

    @routes.get(f"{ROUTE_PREFIX}/list")
    async def pictures(request):
        source = query(request, "source") or "input"
        try:
            listed = collect_pictures(
                source, query(request, "folders"), query(request, "subfolders") == "1",
                query(request, "sort") or "name",
            )
        except (ValueError, RuntimeError) as error:
            return refused(error)
        return web.json_response({
            "full": len(listed) >= MAX_PICTURES,
            "pictures": [
                {"key": item["key"], "folder": item["folder"], "name": item["name"], "v": int(item["mtime"])}
                for item in listed
            ],
        })

    @routes.get(f"{ROUTE_PREFIX}/thumb")
    async def thumb(request):
        source = query(request, "source") or "input"
        folder = query(request, "folder")
        name = query(request, "name").replace("\\", "/")
        try:
            source, folder = _settle(source, folder)
            root = _root(str(source))
            relative = clean_folder(f"{folder}/{name}" if folder else name)
            path = root.joinpath(*relative.split("/")).resolve()
            if root not in path.parents or not path.is_file() or not path.name.lower().endswith(IMAGE_EXTENSIONS):
                return web.json_response({"error": "no such picture"}, status=404)
            try:
                edge = int(query(request, "size") or 160)
            except ValueError:
                edge = 160
            data = thumbnail(path, edge)
        except (ValueError, RuntimeError) as error:
            return refused(error)
        except Exception:
            return web.json_response({"error": "this picture cannot be shown"}, status=415)
        return web.Response(body=data, content_type="image/jpeg",
                            headers={"Cache-Control": "private, max-age=86400"})


_register_routes()


def ignore_extra_inputs(validate):
    """让 VALIDATE_INPUTS 忽略它没声明的输入（与包内其它节点同款守卫）。"""
    signature = inspect.signature(validate)
    names = set(signature.parameters)

    @functools.wraps(validate)
    def wrapper(*args, **kwargs):
        return validate(*args, **{name: value for name, value in kwargs.items() if name in names})

    wrapper.__signature__ = signature
    return wrapper


# --- 节点 -----------------------------------------------------------------------
class GemImageGallery:
    """多图加载预览：文件夹网格预览，每张图一个独立 IMAGE 槽，另出整批批次槽。"""

    CATEGORY = "ItsGemTools/image"
    DESCRIPTION = (
        "多图加载预览：添加一个或多个文件夹，面板网格预览里面的全部图片。"
        "每张图片对应一个独立 IMAGE 输出槽（img_1 …），可分别连到不同下游节点"
        "（如 Image Compare A/B），同一个槽原生支持一槽多连；超出槽位上限的图片"
        "统一从 batch 批次槽输出。\n"
        "Add one or more folders and preview every picture in a grid. Each picture gets "
        "its own IMAGE output slot (img_1 …) so different pictures can wire to different "
        "downstream nodes (e.g. Image Compare A/B); one slot fans out natively to several "
        "nodes. Pictures beyond the slot limit go out through the batch slot."
    )
    SEARCH_ALIASES = [
        "gallery", "image gallery", "folder preview", "load folder images",
        "multi image", "batch preview", "预览", "多图", "图片预览", "文件夹预览",
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": (
                    list(SOURCES),
                    {
                        "default": SOURCES[0],
                        "tooltip": "Which ComfyUI folder to look in: input (pictures you put there) or output (pictures you made).",
                    },
                ),
                "folders": (
                    "STRING",
                    {
                        "default": "[]",
                        "multiline": False,
                        "tooltip": "Folder list kept by the panel (JSON array of relative paths). Empty means the input/output root itself.",
                    },
                ),
                "subfolders": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Also take pictures in the folders inside each added folder."},
                ),
                "sort": (
                    list(SORTS),
                    {"default": SORTS[0], "tooltip": "Order of the pictures: by name, or by when the file was last changed."},
                ),
            },
        }

    # 前 MAX_SLOTS 个槽逐图出线（空位填 None）；末尾四个是整批批次 / mask / 文件名 / 数量
    RETURN_TYPES = ("IMAGE",) * MAX_SLOTS + ("IMAGE", "MASK", "STRING", "INT")
    RETURN_NAMES = tuple(f"img_{i + 1}" for i in range(MAX_SLOTS)) + (
        "batch", "mask", "filename", "count",
    )
    OUTPUT_TOOLTIPS = (
        *("One picture per slot, native resolution. Wires to any image input; one slot can fan out to several nodes."
          for _ in range(MAX_SLOTS)),
        "Every picture stacked into one BHWC IMAGE batch, aligned to the first picture's size.",
        "Batch mask: white where the picture is see-through. A picture with no see-through part gives the same empty mask core Load Image does.",
        "File names without endings, joined with commas.",
        "How many pictures were read.",
    )
    FUNCTION = "load"

    @classmethod
    def IS_CHANGED(cls, source, folders, subfolders, sort):
        try:
            listed = collect_pictures(source, folders, subfolders, sort)
        except Exception as error:  # 报错本身也算变化
            return f"error: {error}"
        return fingerprint(listed)

    @classmethod
    @ignore_extra_inputs
    def VALIDATE_INPUTS(cls, source, folders):
        if source is None or folders is None:  # 连线带入：运行时才知道值
            return True
        try:
            if not collect_pictures(source, folders, True, "name", limit=1):
                return NO_PICTURES
        except (ValueError, RuntimeError) as error:
            return str(error)
        return True

    def load(self, source, folders, subfolders, sort):
        listed = collect_pictures(source, folders, bool(subfolders), str(sort))
        if not listed:
            raise ValueError(NO_PICTURES)
        count = len(listed)

        # 逐张读出：单帧保留原生分辨率进各自槽；批次统一到第一张尺寸后堆叠
        frames: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        names: list[str] = []
        singles: list[torch.Tensor] = []
        for item in listed:
            image, mask = load_picture(item["path"])
            singles.append(image)
            frames.append(image.squeeze(0))
            masks.append(mask)
            names.append(output_name(item["folder"], item["name"]))

        slots: list[object] = [None] * MAX_SLOTS
        for place, image in enumerate(singles[:MAX_SLOTS]):
            slots[place] = image

        target_h, target_w = int(frames[0].shape[0]), int(frames[0].shape[1])
        aligned = [frame if tuple(frame.shape[-3:-1]) == (target_h, target_w)
                   else _resize_hwc(frame, target_h, target_w) for frame in frames]
        aligned_masks = [_mask_to_hw(mask, target_h, target_w) for mask in masks]
        batch = torch.stack(aligned, dim=0)
        mask_batch = torch.stack(aligned_masks, dim=0).squeeze(1)

        note = [{"count": count, "names": names[:64]}]
        result = tuple(slots) + (batch, mask_batch, ", ".join(names), count)
        return {"ui": {UI_KEY: note}, "result": result}


NODE_CLASS_MAPPINGS = {"GemImageGallery": GemImageGallery}
NODE_DISPLAY_NAME_MAPPINGS = {"GemImageGallery": "Image Gallery (ItsGemTools)"}
