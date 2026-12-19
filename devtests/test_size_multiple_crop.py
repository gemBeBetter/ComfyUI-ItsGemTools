# -*- coding: utf-8 -*-
"""边长倍数裁剪（GemSizeMultipleCrop）逻辑自检：不依赖 ComfyUI 服务。

跑法（ComfyUI 根目录）：
  standalone-env\\python.exe -X utf8 custom_nodes\\ItsGemTools\\devtests\\test_size_multiple_crop.py

覆盖：
  1) 单边方案 plan_axis：满足 / 有余数（左、右、居中）/ 倍数=1 / 边长不足
  2) 五种 position 的取窗位置与内容逐像素比对
  3) 已满足倍数时零拷贝直出（同一对象）
  4) 单帧 [H,W,C] 与批次 [B,H,W,C]、dtype 保持
  5) info 文字内容
  6) 随机尺寸 × 五方向：结果的宽高必须都是倍数，且尺寸只减不增、不为 0
"""
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import torch  # noqa: E402

from custom_nodes.ItsGemTools.gem_size_multiple_crop import (  # noqa: E402
    POSITIONS,
    GemSizeMultipleCrop,
    crop_to_plan,
    describe_plan,
    plan_axis,
    plan_crop,
)

fails = []


def check(name, cond, extra=""):
    if cond:
        print(f"[OK] {name}")
    else:
        print(f"[FAIL] {name} {extra}")
        fails.append(name)


# ---------------- 1) 单边方案 ----------------
p = plan_axis(1023, 8, "start")
check("1023/a8 起点对齐", (p.keep, p.start, p.cut_before, p.cut_after) == (1016, 0, 0, 7), str(p))

p = plan_axis(1023, 8, "end")
check("1023/a8 末端对齐", (p.keep, p.start, p.cut_before, p.cut_after) == (1016, 7, 7, 0), str(p))

p = plan_axis(1023, 8, "center")
check("1023/a8 居中（多出的1px给右下）", (p.keep, p.start, p.cut_before, p.cut_after) == (1016, 3, 3, 4), str(p))

p = plan_axis(1024, 8, "center")
check("1024/a8 已满足不动", (p.keep, p.start, p.changed) == (1024, 0, False), str(p))

p = plan_axis(1023, 1, "start")
check("a=1 不动", (p.keep, p.changed) == (1023, False), str(p))

p = plan_axis(6, 8, "start")
check("边长 6 < 倍数 8 → 该边不裁", (p.keep, p.blocked, p.changed) == (0, True, False), str(p))

# ---------------- 2) 五种方向的取窗位置 ----------------
H, W, A = 13, 21, 8
rows = torch.arange(H, dtype=torch.float32).view(H, 1, 1).expand(H, W, 1)
cols = torch.arange(W, dtype=torch.float32).view(1, W, 1).expand(H, W, 1)
img = torch.cat([rows, cols, torch.zeros(H, W, 1)], dim=-1)  # [H,W,C]，通道=行号/列号

expect = {
    "左上": (0, 0),
    "右上": (0, 5),
    "左下": (5, 0),
    "右下": (5, 5),
    "四周居中": (2, 2),
}
for name in POSITIONS:
    plan = plan_crop(W, H, A, name)
    out = crop_to_plan(img, plan)
    y0, x0 = expect[name]
    same = torch.equal(out, img[y0:y0 + 8, x0:x0 + 16])
    check(f"{name} 取窗=({x0},{y0}) 内容一致", same and tuple(out.shape) == (8, 16, 3),
          f"shape={tuple(out.shape)}")

# ---------------- 3) 已满足 → 零拷贝 ----------------
aligned = torch.zeros(16, 24, 3)
plan = plan_crop(24, 16, 8, "右下")
check("已满足零拷贝", crop_to_plan(aligned, plan) is aligned, str(plan))

# ---------------- 4) 批次 / 单帧 / dtype ----------------
batch = torch.rand(3, 13, 21, 3, dtype=torch.float32)
plan = plan_crop(21, 13, 8, "右下")
out = crop_to_plan(batch, plan)
check("批次 [B,H,W,C] 形状", tuple(out.shape) == (3, 8, 16, 3), str(tuple(out.shape)))
check("批次内帧各自切到位", torch.equal(out[1], batch[1, 5:13, 5:21, :]))
check("dtype 保持 float32", out.dtype == torch.float32)
check("单帧 [H,W,C] 形状", tuple(crop_to_plan(img, plan).shape) == (8, 16, 3))
half = crop_to_plan(img.half(), plan)
check("dtype 保持 float16", half.dtype == torch.float16)

# 非连续输入（切片来的张量）也要能出连续结果：29→24、19→16，居中切左2/上1
sliced = torch.rand(2, 40, 60, 3)[:, 7:26, 9:38, :]  # [2,19,29,3] 非连续
plan = plan_crop(29, 19, 8, "四周居中")
out = crop_to_plan(sliced, plan)
check("非连续输入", out.is_contiguous() and tuple(out.shape) == (2, 16, 24, 3), str(tuple(out.shape)))
check("非连续输入内容一致", torch.equal(out, sliced[..., 1:17, 2:26, :]))

# ---------------- 5) info 文字 ----------------
text = describe_plan(plan_crop(1023, 769, 8, "左上"), 8, "左上")
check("info 含原始→结果与切口", "1023×769 → 1016×768" in text and "右7" in text and "下1" in text, text)

text = describe_plan(plan_crop(1024, 768, 8, "左上"), 8, "左上")
check("info 已满足", "未处理" in text, text)

text = describe_plan(plan_crop(6, 768, 8, "右下"), 8, "右下")
check("info 点名过短边", "宽 6" in text and "保持原样" in text, text)

# 居中时奇数余数的分配写清楚
text = describe_plan(plan_crop(21, 13, 8, "四周居中"), 8, "四周居中")
check("info 居中四边都写", "左2" in text and "右3" in text and "上2" in text and "下3" in text, text)

# ---------------- 6) 随机遍历 ----------------
random.seed(0)
bad = []
for _ in range(300):
    w = random.randint(1, 2000)
    h = random.randint(1, 2000)
    a = random.choice([2, 4, 8, 16, 32, 64])
    for name in POSITIONS:
        plan = plan_crop(w, h, a, name)
        out = crop_to_plan(torch.zeros(h, w, 3), plan)
        oh, ow = out.shape[0], out.shape[1]
        if ow <= 0 or oh <= 0:
            bad.append(("空图", w, h, a, name))
        if w >= a and ow % a:
            bad.append(("宽非倍数", w, h, a, name, ow))
        if h >= a and oh % a:
            bad.append(("高非倍数", w, h, a, name, oh))
        if oh > h or ow > w:
            bad.append(("变大", w, h, a, name, ow, oh))
        if w < a and ow != w:
            bad.append(("过短边被裁", w, h, a, name, ow))
check("随机 300 组 × 5 方向", not bad, str(bad[:3]))

# ---------------- 7) execute() 端到端 ----------------
ret = GemSizeMultipleCrop.execute(torch.rand(2, 13, 21, 3), 8, "右下")
out_img, info = ret.result[0], ret.result[1]
check("execute 输出", tuple(out_img.shape) == (2, 8, 16, 3) and "1021" not in info and "21×13 → 16×8" in info,
      f"{tuple(out_img.shape)} / {info}")

print()
if fails:
    print("RESULT: FAIL ->", fails)
    sys.exit(1)
print("RESULT: 全部通过")