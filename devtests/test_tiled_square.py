# -*- coding: utf-8 -*-
"""Tiled Square Upscale 回归：切块全为正方形、贴满画面、可被现有 Stitch 拼回。

跑法（在 ItsGemTools 目录下）：
    python devtests/test_tiled_square.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nodes as G  # noqa: E402


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def coverage_ok(plan):
    w, h = plan["redraw"]
    mask = torch.zeros((h, w), dtype=torch.int32)
    for left, top, right, bottom in plan["boxes"]:
        check(right - left == bottom - top, f"non-square tile {(left, top, right, bottom)}")
        check(right <= w and bottom <= h, f"tile outside canvas {(left, top, right, bottom)}")
        mask[top:bottom, left:right] += 1
    check(int(mask.min()) >= 1, f"hole in coverage: min={int(mask.min())}")


def test_plan_matrix():
    sizes = [(1088, 1920), (576, 1024), (1920, 1080), (3000, 2000), (800, 600),
             (4096, 4096), (700, 5200), (5200, 700), (2048, 2048), (2047, 2051)]
    mps = [0, 1, 2, 4, 8, 16, 32]
    tiles = [512, 1024, 1536, 2048, 4096]
    overlaps = [0, 64, 128, 256]
    count = 0
    refused = 0
    for (sw, sh) in sizes:
        for mp in mps:
            for ts in tiles:
                for ov in overlaps:
                    try:
                        plan = G._gem_plan_tiles_square(sw, sh, mp, ts, ov, 32, 64.0)
                    except ValueError as err:
                        check("above the" in str(err) and "144" in str(err), f"bad refusal: {err}")
                        refused += 1
                        continue
                    side = plan["tile"][0]
                    check(plan["tile"][0] == plan["tile"][1], "tile not square")
                    check(side % 32 == 0 or side == min(plan["redraw"]), f"side {side} not aligned")
                    check(side <= ts, f"side {side} > asked {ts}")
                    check(side <= 2048, f"qwen cap broken: {side}")
                    check(plan["starts_x"][0] == 0 and plan["starts_y"][0] == 0, "not anchored at 0")
                    rw, rh = plan["redraw"]
                    if len(plan["starts_x"]) > 1:
                        check(plan["starts_x"][-1] == rw - side, "right edge not flush")
                    if len(plan["starts_y"]) > 1:
                        check(plan["starts_y"][-1] == rh - side, "bottom edge not flush")
                    for axis in (plan["starts_x"], plan["starts_y"]):
                        steps = {b - a for a, b in zip(axis, axis[1:])}
                        # 整数均分允许相邻间距差 1px（重叠量随之差 1px）
                        check(len(steps) <= 1 or max(steps) - min(steps) <= 1,
                              f"uneven stride {steps}")
                    coverage_ok(plan)
                    count += 1
    print(f"plan matrix ok: {count} combinations ({refused} over-limit refused)")


def test_overlap_clamp():
    """overlap 超过半个 tile 时被夹到 side/2，块数不会炸成几百块。"""
    p = G._gem_plan_tiles_square(4096, 2048, 0, 1024, 1024, 32, 8.0)
    check(p["overlap"][0] <= 512 and p["overlap"][1] <= 512, f"overlap not clamped: {p['overlap']}")
    check(len(p["boxes"]) == p["columns"] * p["rows"], "box count mismatch")
    check(len(p["boxes"]) == 21, f"unexpected grid {p['columns']}x{p['rows']}")
    coverage_ok(p)
    # 上限保护：32MP 图硬切 512 方会超过 144 块，必须报错而不是硬跑
    try:
        G._gem_plan_tiles_square(8000, 4000, 32, 512, 128, 32, 64.0)
    except ValueError as err:
        check("above the" in str(err), f"unexpected message: {err}")
    else:
        raise AssertionError("expected tile-count refusal")
    print("overlap clamp / tile-count cap ok")


def test_size_limits():
    """tile_size 被夹在 512~2048：太小丢失上下文，太大超 Qwen 硬上限。"""
    check(G._GEM_SQUARE_MIN_SIDE == 512 and G._GEM_SQUARE_QWEN_MAX_SIDE == 2048, "side limits changed")
    p = G._gem_plan_tiles_square(6000, 5000, 30, 4096, 128, 32, 64.0)
    check(p["tile"][0] == 2048, f"over-max side {p['tile'][0]}")
    p = G._gem_plan_tiles_square(1088, 1920, 16, 128, 128, 32, 64.0)
    check(p["tile"][0] == 512, f"under-min side {p['tile'][0]}")
    coverage_ok(p)
    # 小图：边长退到工作层短边，仍然方形
    p = G._gem_plan_tiles_square(300, 200, 0, 2048, 128, 32, 8.0)
    check(p["tile"][0] == min(p["redraw"]), f"small image side {p['tile'][0]} redraw {p['redraw']}")
    coverage_ok(p)
    # 非 32 倍数边长会被就近取整
    p = G._gem_plan_tiles_square(4000, 4000, 16, 1500, 128, 32, 64.0)
    check(p["tile"][0] % 32 == 0, f"side {p['tile'][0]} not multiple of 32")
    print("size limits ok (512~2048, 小图退短边, 32 对齐)")


def test_split_and_stitch():
    splitter = G.GemTiledSquareUpscale()
    stitcher_node = G.GemTiledUpscaleStitch()
    for (sw, sh, mp, ts, ov) in [(1088, 1920, 16, 2048, 128), (1024, 1024, 8, 1024, 128),
                                 (3000, 1200, 12, 1536, 256), (512, 768, 0, 2048, 64)]:
        image = torch.rand(1, sh, sw, 3)
        tiles, stitcher, before, w, h, report = splitter.split(image, mp, None, ts, ov, 32, 64.0)
        check(stitcher["kind"] == G._GEM_STITCHER_KIND, "stitcher kind mismatch")
        check(len({tuple(t.shape) for t in tiles}) == 1, "tiles are not one uniform shape")
        check(tiles[0].shape[1] == tiles[0].shape[2], "tile not square")
        check(before.shape[1] == h and before.shape[2] == w, "before size mismatch")
        # 原样送回 Stitch：内容一致 → 应几乎逐像素还原（只差 redraw→result 的二次重采样）
        picture, diag = stitcher_node.stitch(list(tiles), stitcher, 1.0, "translation", 64, 0)
        pic = picture[0]
        check(tuple(pic.shape) == (1, h, w, 3), f"stitched shape {tuple(pic.shape)}")
        diff = (pic - before).abs().mean().item()
        check(diff < 0.01, f"round trip diff too large {diff:.4f} @ {(sw, sh, mp, ts)}")
        print(f"  round-trip {(sw, sh)} mp={mp} tile={ts}: {w}x{h}, "
              f"{len(tiles)} tiles of {tiles[0].shape[2]}x{tiles[0].shape[1]}, diff={diff:.5f}")
        print(f"  report: {report}")
    print("split/stitch ok")


def test_no_holes_with_constant_tiles():
    """全 1 的 tile 拼回必须整幅为 1：任何空洞/黑缝都会掉到 0（全带渐变路径）。"""
    splitter = G.GemTiledSquareUpscale()
    stitcher_node = G.GemTiledUpscaleStitch()
    image = torch.full((1, 1600, 2400, 3), 0.5)
    tiles, stitcher, before, w, h, report = splitter.split(image, 12, None, 1024, 128, 32, 64.0)
    ones = [torch.ones_like(t) for t in tiles]
    picture, _ = stitcher_node.stitch(ones, stitcher, 0.0, "off", 64, 0)
    check(float(picture[0].min()) > 0.999, f"hole/seam found: min={float(picture[0].min()):.4f}")
    print("no-hole check ok (blend_band=0)")

    # 窄带独占路径：用随机内容查"本该有内容却全黑"的像素（tone match 在纯色图上会退化，不能用 1.0 片）
    image = torch.rand(1, 1600, 2400, 3)
    tiles, stitcher, before, w, h, report = splitter.split(image, 12, None, 1024, 128, 32, 64.0)
    picture, _ = stitcher_node.stitch(list(tiles), stitcher, 1.0, "translation", 64, 64)
    pic, ref = picture[0], before
    dark = (pic.max(dim=-1).values < 1e-4) & (ref.max(dim=-1).values > 0.1)
    check(int(dark.sum()) == 0, f"narrow-band hole: {int(dark.sum())} px")
    print("no-hole check ok (blend_band=64)")


def test_existing_nodes_untouched():
    """现有 Tiled Upscale 的网格口径必须与改动前一致（1088x1920 / 16MP / tile 2MP）。

    快照值 1568x1440 正是"切不出方 tile"的现场：宽高比 1.089。
    """
    plan, eff, clamped, orig, new = G._gem_plan_tiles_qwen_clamped(1088, 1920, 16, 2, 128, 32, 64)
    check(plan["tile"] == (1568, 1440), f"existing grid changed: {plan['tile']}")
    check(len(plan["boxes"]) == 8, f"existing tile count changed: {len(plan['boxes'])}")
    print("existing Tiled Upscale grid unchanged:", plan["tile"], len(plan["boxes"]), "tiles")
    square = G._gem_plan_tiles_square(1088, 1920, 16, 2048, 128, 32, 64)
    print("  same picture as square tiles:", square["tile"], len(square["boxes"]), "tiles")


if __name__ == "__main__":
    test_plan_matrix()
    test_overlap_clamp()
    test_size_limits()
    test_split_and_stitch()
    test_no_holes_with_constant_tiles()
    test_existing_nodes_untouched()
    print("ALL OK")