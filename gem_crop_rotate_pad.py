# -*- coding: utf-8 -*-
"""裁切 / 旋转 / 留白（Image Crop + Rotate + Pad 复刻，ItsGemTools 自有实现）

复刻对象：AusBoss 的 AUSBOSS_NODES_ImageCropRotatePad。
本文件是独立实现，不 import 也不依赖 AusBoss 包内的任何模块；
算式语义与其 _transform_engine / _pad_helpers / _inpaint_crop_helpers 对齐，
便于工作流从原节点平移到本节点而不改画面结果。

差异（按本包既定约定，不改名、不覆盖别人）：
1. 节点 ID 为 GemCropRotatePad，显示名带 (ItsGemTools)。
2. stitcher 输出类型用包内纯字符串 "STITCHER"，可直接连 GemInpaintStitch；
   结构字段用 canvas_image / cropped_to_canvas_* / canvas_to_orig_* /
   cropped_mask_for_blend，与本包 Stitch 的读法一致。
3. 输入输出接口与复刻对象逐项一致（8 个输出，含 filename），
   只有节点 ID、显示名与主题色是本包的。
4. 前端面板 web/shared + web/image_crop_rotate_pad 由复刻对象的前端闭包（MIT）落地改造，
   主题色换成本包淡紫；交互、控件、布局与复刻对象保持一致。

版本：_version v1
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Iterable

import numpy as np
from PIL import Image, ImageColor, ImageFilter, ImageOps, ImageSequence
import torch

try:  # ComfyUI 运行环境内一定存在；单独跑单测时允许缺席
    import folder_paths
except Exception:  # pragma: no cover
    folder_paths = None

MAX_DIMENSION = 65536
MAX_PADDING = 32768
SEE_THROUGH_KEEP_PERCENT = 90
SEE_THROUGH_BACKDROP = (255, 255, 255)

ASPECT_RATIOS = ["free", "source", "1:1", "9:16", "16:9", "2:3", "3:2", "3:4", "4:3", "9:21", "21:9"]
RESIZE_METHODS = ["lanczos", "area", "bicubic", "bilinear", "nearest-exact"]

_RATIO_PATTERN = re.compile(r"^[1-9]\d*:[1-9]\d*$")
_HEX_PATTERN = re.compile(r"^#?([0-9a-f]{3}|[0-9a-f]{6})$")
_NUMBER_PATTERN = re.compile(r"^-?\d+(\.\d+)?$")
FALLBACK_RGB = (128, 128, 128)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")


# ----------------------------------------------------------------- 颜色
def _channels_from_numbers(numbers: list[float]) -> tuple[int, int, int]:
    if all(number <= 1.0 for number in numbers):
        numbers = [number * 255.0 for number in numbers]
    if len(numbers) == 1:
        numbers = numbers * 3
    # floor(x + 0.5) 与前端 Math.round 一致，保证预览与后端同色
    return tuple(max(0, min(255, math.floor(number + 0.5))) for number in numbers)


def parse_fill_color(value: object) -> tuple[int, int, int]:
    """宽松解析填充色，失败回落中灰。

    优先级：#RGB / #RRGGBB（以及无歧义的裸 hex）→ “R, G, B” 或单个灰度 →
    CSS 颜色名 → 中灰。永不抛异常。
    """
    text = str("" if value is None else value).strip()
    lowered = text.lower()

    match = _HEX_PATTERN.match(lowered)
    if match:
        digits = match.group(1)
        unambiguous = lowered.startswith("#") or len(digits) == 6 or any(
            character in "abcdef" for character in digits
        )
        if unambiguous:
            if len(digits) == 3:
                digits = "".join(character * 2 for character in digits)
            return tuple(int(digits[index:index + 2], 16) for index in (0, 2, 4))  # type: ignore

    parts = [part for part in lowered.replace(",", " ").split() if part]
    if len(parts) in (1, 3) and all(_NUMBER_PATTERN.match(part) for part in parts):
        return _channels_from_numbers([float(part) for part in parts])

    if text:
        try:
            rgb = ImageColor.getrgb(text)
            return tuple(int(channel) for channel in rgb[:3])  # type: ignore
        except ValueError:
            pass
    return FALLBACK_RGB


def normalize_fill_color(value: str) -> str:
    return "#" + "".join(f"{channel:02x}" for channel in parse_fill_color(value))


# ----------------------------------------------------------------- 规格
@dataclass(frozen=True)
class TransformSpec:
    rotation_degrees: float = 0.0
    crop_aspect_ratio: str = "free"
    crop_x: int = 0
    crop_y: int = 0
    crop_width: int = 0
    crop_height: int = 0
    pad_left: int = 0
    pad_top: int = 0
    pad_right: int = 0
    pad_bottom: int = 0
    feather: int = 0
    canvas_multiple: int = 1
    fill_color: str = "#808080"

    def normalized(self) -> "TransformSpec":
        angle = ((float(self.rotation_degrees) + 180.0) % 360.0) - 180.0
        if abs(angle) < 0.00005:
            angle = 0.0
        return TransformSpec(
            rotation_degrees=round(angle, 4),
            crop_aspect_ratio=normalize_aspect_ratio(self.crop_aspect_ratio),
            crop_x=max(0, int(self.crop_x)),
            crop_y=max(0, int(self.crop_y)),
            crop_width=max(0, int(self.crop_width)),
            crop_height=max(0, int(self.crop_height)),
            pad_left=_bounded_padding(self.pad_left, "pad_left"),
            pad_top=_bounded_padding(self.pad_top, "pad_top"),
            pad_right=_bounded_padding(self.pad_right, "pad_right"),
            pad_bottom=_bounded_padding(self.pad_bottom, "pad_bottom"),
            feather=max(0, min(int(self.feather), 4096)),
            canvas_multiple=max(1, min(int(self.canvas_multiple), 4096)),
            fill_color=normalize_fill_color(self.fill_color),
        )


@dataclass(frozen=True)
class TransformGeometry:
    rotated_width: int
    rotated_height: int
    crop_x: int
    crop_y: int
    crop_width: int
    crop_height: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    output_width: int
    output_height: int


def _bounded_padding(value: int, name: str) -> int:
    value = int(value)
    if value < 0 or value > MAX_PADDING:
        raise ValueError(
            f"裁切旋转留白：输入 '{name}' 需要 0..{MAX_PADDING}，收到 {value}。"
        )
    return value


def normalize_aspect_ratio(value: str) -> str:
    text = str(value or "free").strip().lower()
    if text in {"free", "source"}:
        return text
    try:
        width, height = (int(part) for part in text.split(":", 1))
    except (TypeError, ValueError) as exc:
        raise ValueError("裁切旋转留白：crop_aspect_ratio 需要 free、source 或 W:H。") from exc
    if width < 1 or height < 1:
        raise ValueError("裁切旋转留白：宽高比的两个值都必须为正整数。")
    common = math.gcd(width, height)
    return f"{width // common}:{height // common}"


class AspectRatioChoices(list):
    """比例下拉项：内置比例，允许任意整数 W:H 通过 Core 的 in 检查。"""

    def __contains__(self, value) -> bool:
        if list.__contains__(self, value):
            return True
        return isinstance(value, str) and _RATIO_PATTERN.match(value.strip()) is not None


# ----------------------------------------------------------------- 源图
_list_cache: dict[str, tuple[float, list[str]]] = {}


def list_input_images() -> list[str]:
    """input 目录下的图片名（带 3 秒缓存，INPUT_TYPES 每次刷新不必扫全目录）。"""
    if folder_paths is None:
        return [""]
    try:
        root = Path(folder_paths.get_input_directory())
    except Exception:
        return [""]
    key = str(root)
    try:
        stamp = root.stat().st_mtime
        cached = _list_cache.get(key)
        if cached and cached[0] == stamp:
            return list(cached[1])
    except OSError:
        stamp = 0.0
    names: list[str] = []
    try:
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            try:
                if folder_paths is not None and not folder_paths.filter_files_content_types([path.name], ["image"]):
                    continue
            except Exception:
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
            names.append(path.relative_to(root).as_posix())
    except OSError:
        names = []
    names.sort(key=str.casefold)
    result = names or [""]
    _list_cache[key] = (stamp, result)
    return list(result)


def resolve_input_path(selection: str) -> Path:
    """把 "a.png" / "sub/a.png [output]" 这类名字落成真实路径。

    只用 ComfyUI 自己那三个文件夹（input / output / temp），整条路径、~、.. 一律拒绝。
    """
    text = str(selection or "").strip().strip('"').replace("\\", "/")
    if not text:
        raise ValueError("请先选择或上传一张源图。")
    if text.startswith("//"):
        raise ValueError("不接受网络路径。")
    if folder_paths is None:
        raise ValueError("源图只能从 ComfyUI 的 input / output / temp 目录读取。")

    folder, inside = "input", text
    for tag in ("input", "output", "temp"):
        if text.lower().endswith(f" [{tag}]"):
            folder, inside = tag, text[: -len(f" [{tag}]")]
            break
    if inside.startswith(("/", "~", ".")) or ".." in inside.split("/") or re.match(r"^[a-zA-Z]:", inside):
        raise ValueError(f"这里只认 ComfyUI {folder} 目录里的文件名，不读整条路径：{inside}")

    getter = {"input": "get_input_directory", "output": "get_output_directory", "temp": "get_temp_directory"}[folder]
    try:
        root = Path(getattr(folder_paths, getter)()).resolve()
    except Exception as exc:
        raise ValueError(f"读不到 ComfyUI 的 {folder} 目录：{exc}") from exc
    path = (root / inside).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"这个链接指到了 {folder} 目录之外：{inside}") from exc
    if not path.is_file():
        raise ValueError(f"这张图已经不在 ComfyUI 的 {folder} 目录里了：{inside}，请重新选择或上传。")
    return path


def load_image_frames(path: Path) -> list[Image.Image]:
    frames: list[Image.Image] = []
    with Image.open(path) as source:
        expected_size: tuple[int, int] | None = None
        for frame in ImageSequence.Iterator(source):
            converted = ImageOps.exif_transpose(frame).convert("RGBA")
            if expected_size is None:
                expected_size = converted.size
            if converted.size != expected_size:
                raise ValueError("源图里存在尺寸不一致的帧。")
            frames.append(converted.copy())
            if source.format == "MPO":
                break
    if not frames:
        raise ValueError("选中的图片没有可解码的帧。")
    return frames


# ----------------------------------------------------------------- 几何
def round_up_to_multiple(value: int, multiple: int) -> int:
    step = max(1, int(multiple))
    return ((max(0, int(value)) + step - 1) // step) * step


def _axis_layout(size: int, before: int, after: int, multiple: int) -> tuple[int, int, int, int, int]:
    """一条轴的画布布局：(before, after, trim_before, trim_after, length)。

    画布向上取整到 multiple，多出来的像素补给用户已经留白的那一侧（两侧都有时补远的）；
    两侧都没留白就两边均匀裁到 multiple 以下，不长出没人要的填色边；比一个 multiple
    还短的源没有可裁的，只能补在远端。
    """
    requested = size + before + after
    length = round_up_to_multiple(requested, multiple)
    leftover = length - requested
    if leftover == 0 or after > 0:
        return before, after + leftover, 0, 0, length
    if before > 0:
        return before + leftover, after, 0, 0, length
    step = max(1, int(multiple))
    kept = (size // step) * step
    if kept <= 0:
        return before, after + leftover, 0, 0, length
    trim = size - kept
    return 0, 0, trim // 2, trim - trim // 2, kept


def _ratio_box(width: int, height: int, ratio_width: int, ratio_height: int) -> tuple[int, int]:
    """width x height 里最大的 ratio_width:ratio_height 内接框（全整数运算）。

    一边已经差不到 1 像素就原样保留，所以写回去的裁切再算一次还是自己。
    """
    fit_height = width * ratio_height // ratio_width
    fit_width = height * ratio_width // ratio_height
    if height == fit_height or width == fit_width:
        return width, height
    if width * ratio_height > height * ratio_width:
        return max(1, fit_width), height
    return width, max(1, fit_height)


def _geometry(rotated: Image.Image, spec: TransformSpec) -> TransformGeometry:
    rotated_width, rotated_height = rotated.size
    crop_x = min(spec.crop_x, rotated_width - 1)
    crop_y = min(spec.crop_y, rotated_height - 1)
    available_width = rotated_width - crop_x
    available_height = rotated_height - crop_y
    crop_width = available_width if spec.crop_width <= 0 else min(spec.crop_width, available_width)
    crop_height = available_height if spec.crop_height <= 0 else min(spec.crop_height, available_height)
    crop_width = max(1, crop_width)
    crop_height = max(1, crop_height)
    if spec.crop_aspect_ratio != "free":
        if spec.crop_aspect_ratio == "source":
            ratio_width, ratio_height = rotated_width, rotated_height
        else:
            ratio_width, ratio_height = (int(part) for part in spec.crop_aspect_ratio.split(":"))
        crop_width, crop_height = _ratio_box(crop_width, crop_height, ratio_width, ratio_height)

    pad_left, pad_right, trim_left, _, output_width = _axis_layout(
        crop_width, spec.pad_left, spec.pad_right, spec.canvas_multiple
    )
    pad_top, pad_bottom, trim_top, _, output_height = _axis_layout(
        crop_height, spec.pad_top, spec.pad_bottom, spec.canvas_multiple
    )
    if output_width > MAX_DIMENSION or output_height > MAX_DIMENSION:
        raise ValueError("裁切旋转留白：裁切加留白超过 65536 像素的输出上限。")

    return TransformGeometry(
        rotated_width=rotated_width,
        rotated_height=rotated_height,
        crop_x=crop_x + trim_left,
        crop_y=crop_y + trim_top,
        crop_width=output_width - pad_left - pad_right,
        crop_height=output_height - pad_top - pad_bottom,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        output_width=output_width,
        output_height=output_height,
    )


def transform_picture_box(geometry: TransformGeometry, width: int, height: int) -> tuple[int, int, int, int]:
    """缩放后的画布上，图画本身落在哪：(x0, y0, x1, y1)，不会为空。"""
    width, height = int(width), int(height)
    scale_x = width / float(geometry.output_width)
    scale_y = height / float(geometry.output_height)
    x0 = min(int(round(geometry.pad_left * scale_x)), width - 1)
    y0 = min(int(round(geometry.pad_top * scale_y)), height - 1)
    x1 = min(width, max(x0 + 1, int(round((geometry.pad_left + geometry.crop_width) * scale_x))))
    y1 = min(height, max(y0 + 1, int(round((geometry.pad_top + geometry.crop_height) * scale_y))))
    return x0, y0, x1, y1


# ----------------------------------------------------------------- 变形
def _validate_source(image: Image.Image) -> None:
    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError("裁切旋转留白：源图至少要有一个像素。")
    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise ValueError(f"裁切旋转留白：源图每边不能超过 {MAX_DIMENSION} 像素。")


def see_through_kept(image: Image.Image) -> np.ndarray | None:
    """[H, W] 布尔表：哪些像素算图画。None = 整张都够实，走不透明老路。

    一个像素的 alpha 达到“最实像素”的 90% 就算图画；半透明区会被当成要重绘的区域。
    """
    if "A" not in image.getbands():
        return None
    alpha = np.asarray(image.getchannel("A"))
    if int(alpha.min()) * 100 >= 255 * SEE_THROUGH_KEEP_PERCENT:
        return None
    top = int(alpha.max())
    return alpha.astype(np.int32) * 100 >= top * SEE_THROUGH_KEEP_PERCENT if top else np.zeros(alpha.shape, bool)


def _empty_see_through(rgba: Image.Image, kept: np.ndarray) -> Image.Image:
    """半透明像素直接清空（alpha 0），留下的像素统一 solid。

    半透明像素存的颜色常常是黑或旧背景，混在填充色上会留一圈暗边，被模型当成内容重绘。
    """
    array = np.array(rgba, dtype=np.uint8)
    array[..., 3] = np.where(kept, 255, 0).astype(np.uint8)
    return Image.fromarray(array, "RGBA")


def _solid(image: Image.Image) -> Image.Image:
    return image.convert("RGB").convert("RGBA")


def _rotate_rgba(image: Image.Image, spec: TransformSpec) -> Image.Image:
    rgba = image.convert("RGBA")
    if spec.rotation_degrees == 0.0:
        return rgba.copy()
    color = parse_fill_color(spec.fill_color)
    # 顺时针为正：PIL 的 rotate 逆时针为正，所以取负角
    return rgba.rotate(
        -spec.rotation_degrees,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor=(*color, 0),
    )


def _transform_frame(
    image: Image.Image, spec: TransformSpec, view: bool, keep_see_through: bool = False
) -> tuple[Image.Image, Image.Image, TransformGeometry, Image.Image | None]:
    _validate_source(image)
    spec = spec.normalized()
    rgba = image if image.mode == "RGBA" else image.convert("RGBA")
    kept = see_through_kept(rgba)
    if kept is not None:
        rgba = _empty_see_through(rgba, kept)
    rotated = _rotate_rgba(rgba, spec)
    geometry = _geometry(rotated, spec)
    crop_box = (
        geometry.crop_x,
        geometry.crop_y,
        geometry.crop_x + geometry.crop_width,
        geometry.crop_y + geometry.crop_height,
    )
    cropped = rotated.crop(crop_box)

    # 遮罩的来源：留下的图画；半透明区是空的
    alpha = cropped.getchannel("A")
    if kept is not None and keep_see_through:
        # keep picture：图画整体照原样转、照原样裁，alpha 只反映转动留下的空角
        cropped = _rotate_rgba(_solid(image), spec).crop(crop_box)
    fill = parse_fill_color(spec.fill_color)
    filled_crop = Image.new("RGB", cropped.size, fill)
    filled_crop.paste(cropped.convert("RGB"), mask=cropped.getchannel("A"))

    output = Image.new("RGB", (geometry.output_width, geometry.output_height), fill)
    output.paste(filled_crop, (geometry.pad_left, geometry.pad_top))

    generated_crop = Image.fromarray(255 - np.asarray(alpha, dtype=np.uint8))
    mask = Image.new("L", output.size, 255)
    mask.paste(generated_crop, (geometry.pad_left, geometry.pad_top))
    if spec.feather > 0:
        original = np.asarray(mask, dtype=np.uint8)
        blurred = np.asarray(mask.filter(ImageFilter.GaussianBlur(spec.feather)), dtype=np.uint16)
        # 直接拿模糊值会出现 255->127 的硬台阶：乘 2 截顶，生成侧钉在 255，
        # 斜坡正好从接缝起算；max 保住极细的生成碎片不被抹掉。
        feathered = np.maximum(original, np.minimum(blurred * 2, 255).astype(np.uint8))
        mask = Image.fromarray(feathered)
        # 只羽化遮罩，画面在填充边上仍是硬边（outpaint 模型认硬边填色）

    prompt_view = None
    if view and kept is not None and not keep_see_through:
        prompt_view = _see_through_view(output, alpha, rgba.size, crop_box, spec, geometry)
    return output, mask, geometry, prompt_view


def _see_through_view(
    output: Image.Image,
    picture_alpha: Image.Image,
    source_size: tuple[int, int],
    crop_box: tuple[int, int, int, int],
    spec: TransformSpec,
    geometry: TransformGeometry,
) -> Image.Image:
    """把半透明区铺白后的画布：给写提示词的那一端一张有真实背景的图。"""
    area = Image.new("L", source_size, 255)
    if spec.rotation_degrees != 0.0:
        area = area.rotate(
            -spec.rotation_degrees, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=0
        )
    area = np.asarray(area.crop(crop_box), dtype=np.int16)
    share = np.clip(area - np.asarray(picture_alpha, dtype=np.int16), 0, 255)
    canvas = np.array(output, dtype=np.uint8)
    rows = np.flatnonzero(share.any(axis=1))
    cols = np.flatnonzero(share.any(axis=0))
    if rows.size == 0:
        return Image.fromarray(canvas, "RGB")
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    lift = np.asarray(SEE_THROUGH_BACKDROP, dtype=np.int32) - np.asarray(parse_fill_color(spec.fill_color), dtype=np.int32)
    top, left = geometry.pad_top + y0, geometry.pad_left + x0
    window = canvas[top:top + (y1 - y0), left:left + (x1 - x0)]
    rise = (2 * share[y0:y1, x0:x1, None].astype(np.int32) * lift + 255) // 510
    window[...] = np.clip(window.astype(np.int32) + rise, 0, 255).astype(np.uint8)
    return Image.fromarray(canvas, "RGB")


def transform_pil_batch(
    images: Iterable[Image.Image], spec: TransformSpec, *, view: bool = False, keep_see_through: bool = False
) -> tuple:
    """逐帧变形，返回 (BHWC 图, BHW 遮罩, geometry[, prompt 视图批 or None])。"""
    frames: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    views: list[Image.Image] = []
    first_geometry: TransformGeometry | None = None
    for index, image in enumerate(images):
        output, mask, geometry, prompt_view = _transform_frame(image, spec, view, keep_see_through)
        if first_geometry is None:
            first_geometry = geometry
        elif output.size != (first_geometry.output_width, first_geometry.output_height):
            raise ValueError(f"裁切旋转留白：第 {index} 帧的输出尺寸与第 0 帧不一致。")
        image_array = np.asarray(output, dtype=np.float32) / 255.0
        mask_array = np.asarray(mask, dtype=np.float32) / 255.0
        frames.append(torch.from_numpy(image_array.copy()))
        masks.append(torch.from_numpy(mask_array.copy()))
        views.append(prompt_view)

    if not frames or first_geometry is None:
        raise ValueError("裁切旋转留白：源图没有可解码的帧。")
    result = (torch.stack(frames, dim=0), torch.stack(masks, dim=0), first_geometry)
    if not view:
        return result
    if all(item is None for item in views):
        return (*result, None)
    shown = [
        frames[index] if item is None else torch.from_numpy(np.asarray(item, dtype=np.float32) / 255.0)
        for index, item in enumerate(views)
    ]
    return (*result, torch.stack(shown, dim=0))


def original_image_batch(images: Iterable[Image.Image], keep_see_through: bool = False) -> torch.Tensor:
    """未变形的 RGB 原图（半透明区铺白；keep 时保留原色）。"""
    frames = []
    for image in images:
        array = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
        kept = None if keep_see_through else see_through_kept(image if image.mode == "RGBA" else image.convert("RGBA"))
        if kept is not None:
            array[~kept] = SEE_THROUGH_BACKDROP
        frames.append(torch.from_numpy(array / 255.0))
    return torch.stack(frames)


def scale_to_megapixels(width: int, height: int, megapixels: float, steps: int = 1) -> tuple[int, int]:
    """约为 megapixels 的尺寸，保比例：预算按 megapixels * 1024 * 1024 算。"""
    source_width = max(1, int(width))
    source_height = max(1, int(height))
    total = max(1.0, float(megapixels) * 1024 * 1024)
    scale = (total / (source_width * source_height)) ** 0.5
    step = max(1, int(steps))
    scaled_width = max(step, round(source_width * scale / step) * step)
    scaled_height = max(step, round(source_height * scale / step) * step)
    return int(scaled_width), int(scaled_height)


def resize_then_pad(output, mask, geometry, fill_color, megapixels, method, steps, view=None):
    """只缩放图画本身，四周补回填色：整张连填色一起缩会把填色揉进画面接缝。"""
    import comfy.utils

    height, width = int(output.shape[1]), int(output.shape[2])
    target_width, target_height = scale_to_megapixels(width, height, megapixels, steps)
    if (target_width, target_height) == (width, height):
        return output, mask, view
    x0, y0, x1, y1 = transform_picture_box(geometry, target_width, target_height)
    rows = slice(geometry.pad_top, geometry.pad_top + geometry.crop_height)
    cols = slice(geometry.pad_left, geometry.pad_left + geometry.crop_width)
    fill = torch.tensor([channel / 255.0 for channel in parse_fill_color(fill_color)])

    def place(canvas):
        picture = comfy.utils.common_upscale(
            canvas[:, rows, cols].movedim(-1, 1), x1 - x0, y1 - y0, str(method), "disabled"
        )
        placed = fill.to(canvas).expand(canvas.shape[0], target_height, target_width, -1).clone()
        placed[:, y0:y1, x0:x1] = picture.movedim(1, -1).clamp(0.0, 1.0)
        return placed

    resized = mask.new_ones((mask.shape[0], target_height, target_width))
    inside = mask[:, rows, cols]
    if bool(inside.any()):
        inside = comfy.utils.common_upscale(inside.unsqueeze(1), x1 - x0, y1 - y0, "bilinear", "disabled")
        resized[:, y0:y1, x0:x1] = inside.squeeze(1).clamp(0.0, 1.0)
    else:
        resized[:, y0:y1, x0:x1] = 0.0
    return place(output), resized, None if view is None else place(view)


# ----------------------------------------------------------------- stitcher
def _blur_mask(mask: torch.Tensor, sigma: float) -> torch.Tensor:
    """可分离高斯（对 mask 的最后一维 H/W 做），形状原样返回。"""
    if sigma <= 0:
        return mask
    shape = tuple(mask.shape)
    data = mask.reshape(-1, 1, shape[-2], shape[-1]).to(torch.float32)
    radius = max(1, int(math.ceil(2.5 * sigma)))
    axis = torch.arange(-radius, radius + 1, dtype=data.dtype, device=data.device)
    kernel = torch.exp(-(axis * axis) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    data = torch.nn.functional.pad(data, (radius, radius, 0, 0), mode="replicate")
    data = torch.nn.functional.conv2d(data, kernel.view(1, 1, 1, -1))
    data = torch.nn.functional.pad(data, (0, 0, radius, radius), mode="replicate")
    data = torch.nn.functional.conv2d(data, kernel.view(1, 1, -1, 1))
    return data.reshape(shape)


def stitch_blend_mask(mask: torch.Tensor, blend_pixels: int, grow_pixels: int = 0) -> torch.Tensor:
    """把生成区遮罩做成 Stitch 用的贴回权重：先长/缩边界，再按 blend 做斜坡。"""
    data = mask.clamp(0.0, 1.0)
    shape = tuple(data.shape)
    flat = data.reshape(-1, 1, shape[-2], shape[-1])
    grow = int(grow_pixels)
    if grow > 0:
        flat = torch.nn.functional.max_pool2d(flat, 2 * grow + 1, stride=1, padding=grow)
    elif grow < 0:
        flat = -torch.nn.functional.max_pool2d(-flat, 2 * (-grow) + 1, stride=1, padding=(-grow))
    data = flat.reshape(shape)
    blend = int(blend_pixels)
    if blend > 0:
        blurred = _blur_mask(data, max(1.0, blend / 2.0))
        data = torch.maximum(data, (blurred * 2.0).clamp(max=1.0))
    return data.clamp(0.0, 1.0)


def build_stitcher(frames, mask, geometry, blend_pixels: int, grow_pixels: int = 0, source: str = "裁切旋转留白") -> dict:
    """整画布 stitcher：采样回来的是整张画布，所以裁切矩形即恒等矩形。

    字段名与本包 GemInpaintStitch 的读法一致（canvas_image / cropped_to_canvas_* /
    canvas_to_orig_* / cropped_mask_for_blend），可直接连过去贴回。
    """
    height, width = int(frames.shape[1]), int(frames.shape[2])
    blend = stitch_blend_mask(mask.float(), int(blend_pixels), int(grow_pixels))
    return {
        "canvas_image": frames,
        "cropped_to_canvas_x": 0,
        "cropped_to_canvas_y": 0,
        "cropped_to_canvas_w": width,
        "cropped_to_canvas_h": height,
        "canvas_to_orig_x": 0,
        "canvas_to_orig_y": 0,
        "canvas_to_orig_w": width,
        "canvas_to_orig_h": height,
        "cropped_mask_for_blend": blend,
        "generated": mask,
        "geometry": geometry,
        "kind": "itsgemtools_crop_rotate_pad_stitcher",
        "source": source,
    }


def remember_original(stitcher: dict, original: torch.Tensor, geometry: TransformGeometry, rotation_degrees: float) -> dict:
    """记下变形前的原图，供后续按原图贴回时使用。"""
    stitcher["original"] = {"frames": original, "geometry": geometry, "rotation": float(rotation_degrees)}
    return stitcher


def stable_file_fingerprint(path: str | os.PathLike[str], inputs: dict) -> str:
    try:
        stat = os.stat(path)
        file_state = {"path": str(Path(path).resolve()).casefold(), "mtime_ns": stat.st_mtime_ns, "size": stat.st_size}
    except OSError:
        file_state = {"path": str(Path(path).resolve()).casefold() if str(path) else "", "missing": True}
    payload = {"file": file_state, "inputs": inputs}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------- 节点
class GemCropRotatePad:
    """一次到位的旋转 → 裁切 → 留白，并给出遮罩、原图与 stitcher。"""

    CATEGORY = "ItsGemTools/image"
    DESCRIPTION = (
        "载入一张图（或接一路 IMAGE），做一次旋转 + 裁切 + 留白。遮罩标出需要重绘的地方："
        "新留白、转动留下的空角、以及半透明区。可选按百万像素预算缩放（保比例，"
        "尺寸按 resolution_steps 取整）。"
    )
    SEARCH_ALIASES = ["crop rotate pad", "裁切 旋转 留白", "outpaint canvas", "itsgemtools"]

    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "image": (
                list_input_images(),
                {"image_upload": True, "tooltip": "从 ComfyUI 的 input 目录选图或上传。"},
            ),
            "rotation_degrees": (
                "FLOAT",
                {"default": 0.0, "min": -180.0, "max": 180.0, "step": 0.1,
                 "tooltip": "顺时针旋转角度，在裁切与留白之前生效。"},
            ),
            "crop_aspect_ratio": (
                AspectRatioChoices(ASPECT_RATIOS),
                {"default": "free", "tooltip": "锁定裁切框比例；free = 任意矩形，source = 跟随旋转后的原比例。"},
            ),
            "crop_x": ("INT", {"default": 0, "min": 0, "max": 65536, "step": 1,
                               "tooltip": "裁切左边界，像素，按旋转后的图量。"}),
            "crop_y": ("INT", {"default": 0, "min": 0, "max": 65536, "step": 1,
                               "tooltip": "裁切上边界，像素，按旋转后的图量。"}),
            "crop_width": ("INT", {"default": 0, "min": 0, "max": 65536, "step": 1,
                                   "tooltip": "0 = 取满可用宽度。"}),
            "crop_height": ("INT", {"default": 0, "min": 0, "max": 65536, "step": 1,
                                    "tooltip": "0 = 取满可用高度。"}),
            "pad_left": ("INT", {"default": 0, "min": 0, "max": 32768, "step": 1,
                                 "tooltip": "左侧补的填色像素；留白会进输出遮罩。"}),
            "pad_top": ("INT", {"default": 0, "min": 0, "max": 32768, "step": 1,
                                "tooltip": "顶部补的填色像素。"}),
            "pad_right": ("INT", {"default": 0, "min": 0, "max": 32768, "step": 1,
                                  "tooltip": "右侧补的填色像素。"}),
            "pad_bottom": ("INT", {"default": 0, "min": 0, "max": 32768, "step": 1,
                                   "tooltip": "底部补的填色像素。"}),
            "feather": ("INT", {"default": 24, "min": 0, "max": 4096, "step": 1,
                                "tooltip": "遮罩向画面内羽化；画面本身仍是硬边。"}),
            "canvas_multiple": ("INT", {
                "default": 1, "min": 1, "max": 4096, "step": 1,
                "tooltip": "宽高都整除这个数：留白侧会多补几像素，没留白的一侧会均匀裁掉几像素。1 = 关。",
            }),
            "fill_color": ("STRING", {
                "default": "#808080",
                "tooltip": "转动的空角与留白的颜色：支持 #RGB/#RRGGBB、R, G, B、单个灰度、CSS 颜色名。",
            }),
        }
        optional = {
            "resize_to_megapixels": ("BOOLEAN", {"default": False,
                                                 "tooltip": "按下面的百万像素预算缩放输出，保比例。"}),
            "megapixels": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 16.0, "step": 0.01,
                                     "tooltip": "像素预算（× 1024×1024），与核心 Scale Image to Total Pixels 同口径。"}),
            "resize_method": (RESIZE_METHODS, {"default": "lanczos", "tooltip": "缩放采样方式。"}),
            "resolution_steps": ("INT", {"default": 1, "min": 1, "max": 256,
                                         "tooltip": "缩放后每条边取整到这个倍数：8 或 64 对 VAE 更友好。"}),
            "stitch_blend": ("INT", {"default": 32, "min": 0, "max": 512, "step": 1,
                                     "tooltip": "贴回斜坡的像素宽度（与 feather 分开：feather 修遮罩，这里修拼接过渡）。"}),
            "stitch_grow": ("INT", {"default": 0, "min": -256, "max": 256, "step": 1,
                                    "tooltip": "贴回边界外扩/内缩：正数让生成吃掉接缝旁一条原图，负数留更多原图。"}),
            "painted_area": (["fill", "keep picture"], {
                "default": "fill",
                "tooltip": "半透明区怎么给下游：fill = 铺填色（模型看不到原来有什么）；keep picture = 保留原画面，只用遮罩标出来。",
            }),
        }
        return {"required": required, "optional": optional}

    RETURN_TYPES = ("IMAGE", "MASK", "STITCHER", "IMAGE", "INT", "INT", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "mask", "stitcher", "original", "width", "height", "prompt_image", "filename")
    OUTPUT_TOOLTIPS = (
        "变形后的图，BHWC。",
        "白色 = 需要重绘：留白、转动空角、半透明区。",
        "整画布 stitcher：接 GemInpaintStitch 可把保留的原图贴回来。",
        "旋转、裁切、留白、缩放之前的原图。半透明区按 painted_area 决定显示为白还是原画面。",
        "输出宽度。",
        "输出高度。",
        "半透明区铺白后的图（写提示词用）；没有半透明区时与 image 相同。",
        "图片文件名，不含目录与扩展名：接到 Save Image 的 filename，出图沿用原名。",
    )
    FUNCTION = "load_transform"

    def load_transform(
        self,
        image="",
        rotation_degrees=0.0,
        crop_aspect_ratio="free",
        crop_x=0,
        crop_y=0,
        crop_width=0,
        crop_height=0,
        pad_left=0,
        pad_top=0,
        pad_right=0,
        pad_bottom=0,
        feather=24,
        canvas_multiple=1,
        fill_color="#808080",
        resize_to_megapixels=False,
        megapixels=1.0,
        resize_method="lanczos",
        resolution_steps=1,
        stitch_blend=32,
        stitch_grow=0,
        painted_area="fill",
    ):
        path = resolve_input_path(image)
        frames = load_image_frames(path)

        keep_picture = str(painted_area) == "keep picture"
        spec = TransformSpec(
            rotation_degrees=rotation_degrees,
            crop_aspect_ratio=crop_aspect_ratio,
            crop_x=crop_x,
            crop_y=crop_y,
            crop_width=crop_width,
            crop_height=crop_height,
            pad_left=pad_left,
            pad_top=pad_top,
            pad_right=pad_right,
            pad_bottom=pad_bottom,
            feather=feather,
            canvas_multiple=canvas_multiple,
            fill_color=fill_color,
        ).normalized()

        output, mask, geometry, prompt_image = transform_pil_batch(
            frames, spec, view=True, keep_see_through=keep_picture
        )
        if resize_to_megapixels:
            output, mask, prompt_image = resize_then_pad(
                output, mask, geometry, spec.fill_color, float(megapixels), str(resize_method),
                int(resolution_steps), view=prompt_image,
            )
        stitcher = build_stitcher(output, mask, geometry, int(stitch_blend), int(stitch_grow))
        # 存的这份原图给 MaskEditor 用：笔刷底下保留的是真实画面
        stored = original_image_batch(frames, True)
        remember_original(stitcher, stored, geometry, spec.rotation_degrees)
        # 没有半透明区时两份原图一样：复制已经做好的那份，不必再转一次
        if keep_picture or not any(see_through_kept(frame) is not None for frame in frames):
            original = stored.clone()
        else:
            original = original_image_batch(frames, False)
        if prompt_image is None:
            prompt_image = output.clone()
        return (
            output,
            mask,
            stitcher,
            original,
            int(output.shape[2]),
            int(output.shape[1]),
            prompt_image,
            path.stem,
        )

    @classmethod
    def VALIDATE_INPUTS(cls, image="", **kwargs):
        # 只校验图片来源：其余（含前端补的额外 key）一律放过，
        # 让 ComfyUI 不要对 list 型控件重复做自己的检查。
        try:
            resolve_input_path(image)
        except Exception as exc:
            return f"裁切旋转留白：{exc}"
        return True

    @classmethod
    def IS_CHANGED(cls, image="", **values):
        try:
            path = resolve_input_path(image)
        except Exception:
            path = image or ""
        spec = TransformSpec(
            rotation_degrees=values.get("rotation_degrees", 0.0),
            crop_aspect_ratio=values.get("crop_aspect_ratio", "free"),
            crop_x=values.get("crop_x", 0),
            crop_y=values.get("crop_y", 0),
            crop_width=values.get("crop_width", 0),
            crop_height=values.get("crop_height", 0),
            pad_left=values.get("pad_left", 0),
            pad_top=values.get("pad_top", 0),
            pad_right=values.get("pad_right", 0),
            pad_bottom=values.get("pad_bottom", 0),
            feather=values.get("feather", 24),
            canvas_multiple=values.get("canvas_multiple", 1),
            fill_color=values.get("fill_color", "#808080"),
        ).normalized()
        resize = {name: values.get(name) for name in
                  ("resize_to_megapixels", "megapixels", "resize_method", "resolution_steps")}
        return stable_file_fingerprint(path, {"image": image, **spec.__dict__, **resize})


NODE_CLASS_MAPPINGS = {"GemCropRotatePad": GemCropRotatePad}
NODE_DISPLAY_NAME_MAPPINGS = {"GemCropRotatePad": "裁切 旋转 留白 (ItsGemTools)"}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
