# -*- coding: utf-8 -*-
"""裁切旋转留白面板的补充路由。

前端 /extensions/itsgem_transform 的文件选择器有一档“输出”模式：
列出 ComfyUI output 目录里的图片，供直接把上一轮渲染结果拿来再加工。
清单格式与 AusBoss 同构：{"images": ["sub/a.png [output]", ...]}，
名字带 [output] 后缀，正是本包 resolve_input_path 认识的形式。

只做列举，不读文件内容，也不接受任何路径参数。
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

try:
    from aiohttp import web
    from server import PromptServer
except Exception:  # pragma: no cover - 只在真正跑在 ComfyUI 里时才需要
    web = None
    PromptServer = None

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif"}
OUTPUT_LIST_CAP = 400


def _output_root() -> Path | None:
    try:
        import folder_paths
        return Path(folder_paths.get_output_directory())
    except Exception:
        return None


def list_output_images() -> list[str]:
    """output 目录里的图片，新的在前；隐藏文件/目录、软链接一律跳过。"""
    root = _output_root()
    if root is None:
        return []
    found: list[tuple[float, str]] = []
    for folder, folders, files in os.walk(root):  # 不跟随软链接目录
        folders[:] = [name for name in folders if not name.startswith(".")]
        for name in files:
            if name.startswith(".") or Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            path = Path(folder, name)
            try:
                if path.is_symlink():
                    continue
                found.append((path.stat().st_mtime, path.relative_to(root).as_posix()))
            except OSError:
                continue
    found.sort(key=lambda item: (-item[0], item[1].casefold()))
    return [f"{name} [output]" for _mtime, name in found[:OUTPUT_LIST_CAP]]


def register_transform_routes() -> None:
    if web is None or PromptServer is None:
        return
    server = getattr(PromptServer, "instance", None)
    if server is None or getattr(server, "_itsgem_transform_routes", False):
        return
    server._itsgem_transform_routes = True

    @server.routes.get("/itsgemtools/transform/image/outputs")
    async def itsgem_image_outputs(request):
        # 走线程池：扫目录是阻塞 IO，不该占住 aiohttp 的事件循环。
        images = await asyncio.get_running_loop().run_in_executor(None, list_output_images)
        return web.json_response({"images": images})


__all__ = ["register_transform_routes", "list_output_images"]