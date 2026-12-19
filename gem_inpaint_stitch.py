# -*- coding: utf-8 -*-
"""ItsGemTools · Inpaint Stitch 清晰度可调版

复刻 ComfyUI-Inpaint-CropAndStitch 的「✂️ Inpaint Stitch」(InpaintStitchImproved)
的贴回行为：拿 Inpaint Crop 给的 stitcher，把重绘结果按原几何贴回画布，遮罩外
像素原样直通（mask=0 处 1.0*canvas，位级不变）。

区别只有一个方向：重采样与细节恢复全部变成可调控件。

原版丢细节的固定设定（实测 1200x1500 头部区域，20MP->原尺寸）：
- downscale_algorithm=bilinear → 高频 -28.6%（8bit 路径）/ -41.5%（PIL-F 浮点路径）
- rescale_i 走 F.to_pil_image，float 被量化成 8bit 再插值

本节点把这几项全部拆成参数：
- resample / float_resample：换核（lanczos 8bit 只 -11.3%，bicubic -16%，box -11.5%），以及走不走 8bit
  （实测：缩小倍率 >1 时 PIL 8bit 路径带支持缩放核，比 PIL-F 浮点路径更锐，所以默认走 8bit）
- pre_sharpen：在重绘原图（如 20MP 工作层）上先补偿，再降采样
- sharpen + radius：降采样后做 unsharp，只在遮罩内生效
- detail_back + detail_radius + detail_limit + detail_mode：从原图 crop 取高频，按强度补回遮罩内
  内部细节（重绘与本图几何不一致时强度过大会双影，所以默认 0，需要手动开）
  detail_radius 只在 mode=gauss 下生效；sigma 越低不代表越细——实测 0.4 的 detail 幅值
  只有 0.16/255、0.3 掉到 0.016/255（高斯核退化成恒等），要“更细”应换 detail_mode：
  gauss(0.5)=0.40/255、box3=1.18/255、laplacian8=1.33/255
- feather_px / shrink_px：边界过渡与内缩（边缘对接用）

注意 detail_back 的来源是 stitcher 里的 canvas_image（即 Inpaint Crop 的原始
裁切内容），所以不需要额外接原图输入。

零新增依赖：torch + PIL + comfy_api。

v2（2026-11-27）：按“只做按比例回贴 + 修边”诉求调整
- sharpen 默认 0.3 → 0.0：默认链路里不再有任何主动画质处理
- 新增 resample="area"：物理正确的超采样积分（torch F.interpolate area），
  实测与理想积分 PSNR 53.5dB，优于 8bit-lanczos 52.5dB，代价是更软
- report 改为审计输出：每张图给出「节点净改动 max/mean」与「遮罩内高频
  重绘缩回 vs 原图」，净改动为 0 即可证明节点没动像素，损失只来自缩放倍率
_version: v2
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from comfy_api.latest import io

NODE_ID = "GemInpaintStitch"
DISPLAY_NAME = "Inpaint Stitch 清晰度可调 (ItsGemTools)"

RESAMPLE_MODES = ["lanczos", "area", "bicubic", "bilinear", "box", "nearest"]
DETAIL_MODES = ["gauss", "box3", "laplacian8"]
_PIL_KERNEL = {
    "lanczos": Image.LANCZOS,
    "bicubic": Image.BICUBIC,
    "bilinear": Image.BILINEAR,
    "box": Image.BOX,
    "nearest": Image.NEAREST,
}


# ---------------------------------------------------------------- 基础工具
def _sanitize(bhwc: torch.Tensor, name: str) -> torch.Tensor:
    """统一成 float32 BHWC，4D；NaN/Inf 归零。"""
    if bhwc.ndim == 3:
        bhwc = bhwc.unsqueeze(0)
    if bhwc.ndim != 4:
        raise ValueError(f"{name} 期望 4D BHWC 张量，收到 {tuple(bhwc.shape)}")
    if not bhwc.is_floating_point():
        bhwc = bhwc.float()
    return torch.nan_to_num(bhwc.float(), nan=0.0, posinf=1.0, neginf=0.0)


def _resize_float(bhwc: torch.Tensor, width: int, height: int, mode: str) -> torch.Tensor:
    """浮点重采样：逐通道 PIL "F" 模式，不经 uint8 量化（位深不损失）。

    mode="area" 走 torch 面积积分（每个目标像素 = 源像素的精确加权平均），
    这是超采样缩回物理上最正确的做法：不产生振铃，也不引入量化噪声。
    """
    width, height = max(1, int(width)), max(1, int(height))
    if bhwc.shape[2] == width and bhwc.shape[1] == height:
        return bhwc
    if mode == "area":
        x = bhwc.permute(0, 3, 1, 2).to(torch.float32)
        x = F.interpolate(x, size=(height, width), mode="area")
        return x.permute(0, 2, 3, 1).clamp_(0.0, 1.0).to(bhwc.device)
    kernel = _PIL_KERNEL.get(mode, Image.LANCZOS)
    frames = []
    for frame in bhwc.detach().cpu().numpy().astype("float32", copy=False):
        channels = [
            torch.from_numpy(
                np.asarray(
                    Image.fromarray(np.ascontiguousarray(frame[:, :, c]), mode="F").resize(
                        (width, height), kernel
                    ),
                    dtype="float32",
                )
            )
            for c in range(frame.shape[-1])
        ]
        frames.append(torch.stack(channels, dim=-1))
    return torch.stack(frames, dim=0).clamp_(0.0, 1.0).to(bhwc.device)


def _resize_uint8(bhwc: torch.Tensor, width: int, height: int, mode: str) -> torch.Tensor:
    """复刻原版链路：float -> PIL(8bit) -> resize -> float，用于对照位深影响。"""
    width, height = max(1, int(width)), max(1, int(height))
    if bhwc.shape[2] == width and bhwc.shape[1] == height:
        return bhwc
    kernel = _PIL_KERNEL.get(mode, Image.BILINEAR)
    if mode == "area":
        # 面积积分本身就在浮点域，走 8bit 只会多一次量化，因此直接交给浮点路径
        return _resize_float(bhwc, width, height, "area")
    results = []
    for frame in bhwc.detach().cpu().numpy():
        c = frame.shape[-1]
        u8 = (np.clip(frame, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        if c == 1:
            pil = Image.fromarray(u8[..., 0], mode="L")
            resized = np.asarray(pil.resize((width, height), kernel), dtype=np.float32) / 255.0
            resized = resized[..., None]
        else:
            pil_mode = {2: "LA", 3: "RGB"}.get(c, "RGBA")
            pil = Image.fromarray(u8, mode=pil_mode)
            resized = np.asarray(pil.resize((width, height), kernel), dtype=np.float32) / 255.0
            if resized.ndim == 2:
                resized = resized[..., None]
            resized = resized[..., :c]
        results.append(torch.from_numpy(resized))
    out = torch.stack(results, dim=0)
    if out.shape[-1] != bhwc.shape[-1]:
        out = out[..., : bhwc.shape[-1]]
    return out.clamp_(0.0, 1.0).to(bhwc.device)


def _gauss_kernel(sigma: float, dtype: torch.dtype, device) -> torch.Tensor:
    radius = max(1, int(round(4.0 * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / float(sigma)) ** 2)
    return (k / k.sum()).to(dtype)


def _blur(bhwc: torch.Tensor, sigma: float) -> torch.Tensor:
    """可分离高斯模糊，支持任意通道数（含单通道 mask）。"""
    if sigma is None or sigma <= 0:
        return bhwc
    in_ch = bhwc.shape[-1]
    x = bhwc.permute(0, 3, 1, 2).contiguous()  # B,C,H,W
    k = _gauss_kernel(sigma, x.dtype, x.device)
    r = (k.numel() - 1) // 2
    x = F.pad(x, (r, r, 0, 0), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(in_ch, 1, 1, 1), groups=in_ch)
    x = F.pad(x, (0, 0, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(in_ch, 1, 1, 1), groups=in_ch)
    return x.permute(0, 2, 3, 1).contiguous()


def _unsharp(bhwc: torch.Tensor, amount: float, radius: float) -> torch.Tensor:
    if amount <= 0:
        return bhwc
    return (bhwc + float(amount) * (bhwc - _blur(bhwc, radius))).clamp_(0.0, 1.0)


def _box3(bhwc: torch.Tensor) -> torch.Tensor:
    """3x3 均值（含自身），用作最细一档的盒式低通。"""
    in_ch = bhwc.shape[-1]
    x = bhwc.permute(0, 3, 1, 2).contiguous()
    k = torch.ones(in_ch, 1, 3, 3, dtype=x.dtype, device=x.device) / 9.0
    x = F.pad(x, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(x, k, groups=in_ch).permute(0, 2, 3, 1).contiguous()


def _neighbor8(bhwc: torch.Tensor) -> torch.Tensor:
    """8 邻域均值（不含自身）——频率响应最靠上的一档。"""
    in_ch = bhwc.shape[-1]
    x = bhwc.permute(0, 3, 1, 2).contiguous()
    k = torch.ones(in_ch, 1, 3, 3, dtype=x.dtype, device=x.device) / 8.0
    k[:, :, 1, 1] = 0.0
    x = F.pad(x, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(x, k, groups=in_ch).permute(0, 2, 3, 1).contiguous()


def _detail_highpass(bhwc: torch.Tensor, mode: str, radius: float) -> torch.Tensor:
    """取原图高频层。mode 决定"多细"：gauss 走 sigma，box3/laplacian8 固定 1px 邻域。"""
    if mode == "box3":
        return bhwc - _box3(bhwc)
    if mode == "laplacian8":
        return bhwc - _neighbor8(bhwc)
    return bhwc - _blur(bhwc, radius)


def _shrink_mask(mask_bhw: torch.Tensor, pixels: int) -> torch.Tensor:
    """内缩遮罩：腐蚀 mask 的 1 区域（k=max_pool(1-mask)）。"""
    if pixels <= 0:
        return mask_bhw
    k = 2 * int(pixels) + 1
    x = (1.0 - mask_bhw).unsqueeze(1)  # B,1,H,W
    eroded = 1.0 - F.max_pool2d(x, k, stride=1, padding=k // 2)
    return eroded.squeeze(1).clamp_(0.0, 1.0)


def _feather_mask(mask_bhw: torch.Tensor, pixels: float) -> torch.Tensor:
    if pixels <= 0:
        return mask_bhw
    return _blur(mask_bhw.unsqueeze(-1), pixels * 0.5).squeeze(-1).clamp_(0.0, 1.0)


def _masked_hf(bhwc: torch.Tensor, mask: torch.Tensor) -> float:
    """遮罩区内的高频强度（8 邻域高通绝对均值 ×255），用于审计“细节还剩多少”。"""
    if bhwc.shape[1] < 3 or bhwc.shape[2] < 3:
        return 0.0
    g = bhwc.mean(-1, keepdim=True)
    hp = (4.0 * g[:, 1:-1, 1:-1] - g[:, :-2, 1:-1] - g[:, 2:, 1:-1]
          - g[:, 1:-1, :-2] - g[:, 1:-1, 2:]).abs()
    w = mask[:, 1:-1, 1:-1]
    if float(w.sum()) <= 0:
        return 0.0
    return float((hp * w).sum() / w.sum()) * 255.0


def _masked_absdiff(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor):
    """遮罩区内 a 与 b 的平均/最大像素差（×255）——即“本节点自己对像素动了多少”。"""
    ch = min(a.shape[-1], b.shape[-1])
    d = (a[..., :ch] - b[..., :ch]).abs()
    w = mask
    covered = float(w.sum()) * ch
    if covered <= 0:
        return 0.0, 0.0
    return float((d * w).sum() / covered) * 255.0, float(d.max()) * 255.0


def _pick(value, index: int):
    """stitcher 里既有标量也有逐图列表；统一取值。"""
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("stitcher 里的列表为空")
        return value[min(index, len(value) - 1)]
    return value


# ---------------------------------------------------------------- 核心
def stitch_core(
    stitcher: dict,
    inpainted: torch.Tensor,
    resample: str = "lanczos",
    float_resample: bool = False,
    pre_sharpen: float = 0.0,
    pre_sharpen_radius: float = 2.0,
    sharpen: float = 0.0,
    sharpen_radius: float = 1.2,
    detail_back: float = 0.0,
    detail_radius: float = 1.5,
    detail_limit: float = 0.25,
    feather_px: int = 0,
    shrink_px: int = 0,
    detail_mode: str = "gauss",
    detail_replace: float = 0.0,
    recover: float = 0.0,
):
    """按 stitcher 的几何贴回，返回 (image_bhwc, report)。"""
    if not isinstance(stitcher, dict) or "canvas_image" not in stitcher:
        raise ValueError("需要 Inpaint Crop 节点输出的 stitcher（缺 canvas_image）")

    inpainted = _sanitize(inpainted, "inpainted_image")
    batch = inpainted.shape[0]
    out_list = []
    notes = []

    for i in range(batch):
        target_w = int(_pick(stitcher["cropped_to_canvas_w"], i))
        target_h = int(_pick(stitcher["cropped_to_canvas_h"], i))
        ctc_x = int(_pick(stitcher["cropped_to_canvas_x"], i))
        ctc_y = int(_pick(stitcher["cropped_to_canvas_y"], i))
        cto_x = int(_pick(stitcher["canvas_to_orig_x"], i))
        cto_y = int(_pick(stitcher["canvas_to_orig_y"], i))
        cto_w = int(_pick(stitcher["canvas_to_orig_w"], i))
        cto_h = int(_pick(stitcher["canvas_to_orig_h"], i))

        canvas = _pick(stitcher["canvas_image"], i)
        # 必须 clone：canvas 是 stitcher 里被缓存复用的同一张量。若原地写回，
        # 改参数重跑（crop 走 cache）会拿“上一次贴过的画布”再贴一次，
        # 等于对同一区域反复降采样，越调越糊。
        canvas = _sanitize(canvas, "canvas_image").clone()
        if canvas.shape[0] != 1:
            canvas = canvas[:1]
        mask = _pick(stitcher["cropped_mask_for_blend"], i)
        if mask.ndim == 3:
            mask = mask[:1]

        cur = inpainted[i:i + 1]
        scale = cur.shape[2] / float(max(1, target_w))

        # 1) 重绘层预锐化：在降采样之前补偿核的低通（radius 按当前像素计）
        if pre_sharpen > 0:
            cur = _unsharp(cur, pre_sharpen, pre_sharpen_radius)

        # 2) 降采样到裁切尺寸（"pure" 留存缩放后的原始状态，供审计比对）
        resized = (
            _resize_float(cur, target_w, target_h, resample)
            if float_resample
            else _resize_uint8(cur, target_w, target_h, resample)
        )
        # 尺寸本来就一致时 resize 会原样返回视图，后续 inplace clamp 会改写
        # inpainted 输入本身，这里先脱离视图
        resized = resized.clone()
        pure = resized.clone()

        # 3) 遮罩（对应目标尺寸），做内缩 / 羽化
        m = mask.float()
        if m.shape[1] != target_h or m.shape[2] != target_w:
            m = _resize_float(m.unsqueeze(-1), target_w, target_h, "bilinear").squeeze(-1)
        m = _shrink_mask(m, int(shrink_px))
        m = _feather_mask(m, float(feather_px))
        m = m.clamp(0.0, 1.0).unsqueeze(-1)  # 1,H,W,1

        # 2b) 画布对应区域（原图内容），后续所有“处理”都只与它发生关系
        canvas_crop = canvas[:, ctc_y:ctc_y + target_h, ctc_x:ctc_x + target_w]
        ch = min(canvas_crop.shape[-1], resized.shape[-1])
        if resized.shape[-1] != canvas_crop.shape[-1]:
            resized = resized[..., :ch] if resized.shape[-1] > ch else resized.repeat(1, 1, 1, ch)[..., :ch]

        # 2c) 盖上比例 recover：直接把原图按比例混回来
        #     1.0 = 完全原图（节点只做“比例缩放 + 遮罩盖上 + 边缘羽化”，不做任何画质处理）
        #     0.5 = 原图 / 重绘各一半，用于压住重绘的结构漂移
        if recover > 0:
            mix = float(recover) * m
            resized = ((1.0 - mix) * resized + mix * canvas_crop[..., :ch]).clamp_(0.0, 1.0)

        # 4a) 高频替换（复原级）：结构/低频留重绘，纹理/高频换成原图
        #     与 detail_back 的区别：这是替换，不是叠加 —— 不会双影，也不靠相位运气
        if detail_replace > 0:
            hp_orig = _detail_highpass(canvas_crop[..., :ch], detail_mode, detail_radius)
            hp_redraw = _detail_highpass(resized, detail_mode, detail_radius)
            if detail_limit > 0:
                hp_orig = hp_orig.clamp(-detail_limit, detail_limit)
            resized = (resized + float(detail_replace) * (hp_orig - hp_redraw) * m).clamp_(0.0, 1.0)

        # 4b) 高频叠加（微调质感）：在原图高频之上再加一份
        if detail_back > 0:
            detail = _detail_highpass(canvas_crop[..., :ch], detail_mode, detail_radius)
            if detail_limit > 0:
                detail = detail.clamp(-detail_limit, detail_limit)
            resized = (resized + float(detail_back) * detail * m).clamp_(0.0, 1.0)

        # 5) 降采样后锐化（同样只在遮罩内生效）
        if sharpen > 0:
            sharpened = _unsharp(resized, sharpen, sharpen_radius)
            resized = m * sharpened + (1.0 - m) * resized
        resized = resized.clamp_(0.0, 1.0)

        # 6) 按遮罩混合，写回画布，裁回原图区域（原版行为：遮罩外原样）
        c_ch = canvas_crop.shape[-1]
        if resized.shape[-1] != c_ch:
            if resized.shape[-1] > c_ch:
                resized = resized[..., :c_ch]
            else:
                resized = resized.repeat(1, 1, 1, c_ch)[..., :c_ch]
        blended = m * resized.to(canvas_crop.dtype) + (1.0 - m) * canvas_crop
        canvas[:, ctc_y:ctc_y + target_h, ctc_x:ctc_x + target_w] = blended
        out_list.append(canvas[:, cto_y:cto_y + cto_h, cto_x:cto_x + cto_w].clone())

        # 7) 审计：净改动 = 本节点自己对像素动了多少；高频 = 遮罩内细节还剩多少
        c3 = min(3, resized.shape[-1], pure.shape[-1])
        d_mean, d_max = _masked_absdiff(resized[..., :c3], pure[..., :c3], m)
        hf_redraw = _masked_hf(pure[..., :c3], m)
        hf_orig = _masked_hf(canvas_crop[..., :min(3, canvas_crop.shape[-1])], m)
        keep = (hf_redraw / hf_orig - 1.0) * 100.0 if hf_orig > 1e-9 else 0.0

        warn = ""
        if recover >= 0.999:
            warn = "⚠ recover=1.0：重绘结果被原图 100% 覆盖，等于什么都没贴。想要贴回请设 0。 "
        elif recover >= 0.6:
            warn = f"⚠ recover={recover:g}：重绘只占 {100 - recover * 100:.0f}%，修复效果会被大幅冲淡。 "

        notes.append(
            warn
            + f"crop {target_w}x{target_h} <- 重绘 {cur.shape[2]}x{cur.shape[1]}"
            f"（{scale:.2f}x 采样，核 {resample}"
            f"{'，float32' if (float_resample or resample == 'area') else '，8bit'}）"
            f" | 节点净改动 mean {d_mean:.2f}/255 max {d_max:.2f}/255"
            f" | 遮罩内高频 缩回 {hf_redraw:.2f} vs 原图 {hf_orig:.2f}（{keep:+.1f}%）"
            f" | 处理 pre {pre_sharpen:g} post {sharpen:g}"
            f" detail {detail_mode} replace {detail_replace:g} back {detail_back:g} recover {recover:g}"
            f" | 羽化 {feather_px} 内缩 {shrink_px}"
        )

    return torch.cat(out_list, dim=0), "\n".join(notes)


class GemInpaintStitch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name=DISPLAY_NAME,
            category="ItsGemTools/inpaint",
            description=(
                "Inpaint Stitch 的原版复刻，把影响清晰度的环节全部拆成参数，遮罩外仍原样直通。"
                "重绘结果比裁切尺寸大时（例如 20MP 工作层），先按 resample 缩到裁切尺寸，"
                "再按遮罩贴回。默认全部处理项为 0（v2 起），即只做比例缩放 + 遮罩盖上 + 边缘羽化。"
                "report 会给出「节点净改动」与「遮罩内高频 缩回 vs 原图」，净改动为 0 即证明节点没动像素，"
                "剩下的损失只来自缩放倍率本身。"
            ),
            inputs=[
                io.Custom("STITCHER").Input("stitcher", tooltip="Inpaint Crop 输出的 stitcher。"),
                io.Image.Input("inpainted_image", tooltip="重绘后的整块结果（可以是 20MP 工作层尺寸）。"),
                io.Combo.Input("resample", options=RESAMPLE_MODES, default="lanczos",
                               tooltip=("降采样核。area=面积积分（超采样缩回物理上最正确、最干净，"
                                        "实测离理想积分 53.5dB，但视觉更软）；lanczos=锐但有轻微振铃；"
                                        "box 接近 area；bilinear（原版默认）最软。")),
                io.Boolean.Input("float_resample", default=False,
                                 tooltip=("True=PIL 的 32 位浮点(F 模式)重采样；False=PIL 8bit 路径（原版同款）。"
                                          "实测缩小倍率>1 时 8bit 路径带支持缩放核，反而更锐"
                                          "（-11% vs -21% 高频）；对 8bit 源图无位深损失。")),
                io.Float.Input("pre_sharpen", default=0.0, min=0.0, max=1.5, step=0.05,
                               tooltip="降采样前在重绘层做的 MTF 预补偿强度。0=关。半径按重绘层像素计。"),
                io.Float.Input("pre_sharpen_radius", default=2.0, min=0.5, max=6.0, step=0.1,
                               tooltip="预补偿半径（重绘层 px）。20MP 上 2.0 约等于原图 0.6px。"),
                io.Float.Input("sharpen", default=0.0, min=0.0, max=1.5, step=0.05,
                               tooltip=("降采样后锐化强度，只在遮罩内生效。默认 0=完全不做（v2 起），"
                                        "此时节点只做“比例缩放 + 遮罩盖上 + 边缘羽化”。"
                                        "它不能把丢掉的信息加回来，只是在损失之后再抬一次高频。")),
                io.Float.Input("sharpen_radius", default=1.2, min=0.5, max=4.0, step=0.1,
                               tooltip="锐化半径（裁切层 px）。"),
                io.Float.Input("detail_back", default=0.0, min=0.0, max=1.0, step=0.05,
                               tooltip="从原图 crop 取高频回贴到遮罩内的强度。0=关；0.2~0.4 补细节；过大双影。"),
                io.Float.Input("detail_radius", default=1.5, min=0.3, max=4.0, step=0.05,
                               tooltip=("取高频的模糊尺度（px），仅 detail_mode=gauss 生效。"
                                        "注意：不是越小越细——实测 0.5→0.40/255、0.4→0.16/255、"
                                        "0.3→0.016/255，低于 0.5 高斯核退化成恒等、等于关闭。"
                                        "要更细请改用 detail_mode=box3 / laplacian8。")),
                io.Float.Input("detail_limit", default=0.25, min=0.0, max=1.0, step=0.01,
                               tooltip="回贴高频的单点幅值上限，防原图噪点被放大。0=不限。"),
                io.Int.Input("feather_px", default=0, min=0, max=64, step=1,
                               tooltip="遮罩羽化宽度（px），用于软边界；0=复刻原版硬边。"),
                io.Int.Input("shrink_px", default=0, min=0, max=32, step=1,
                               tooltip="遮罩内缩（px），吃掉重绘区外沿一圈，避免原图边缘残留。"),
                io.Combo.Input("detail_mode", options=DETAIL_MODES, default="gauss",
                               tooltip=("取高频的核。gauss=按 detail_radius 的高斯（粗可调）；"
                                        "box3=3x3 均值高通（1px 纹理，幅值约 gauss0.5 的 3 倍）；"
                                        "laplacian8=8 邻域高通（最细且最强，适合毛孔/胡茬/发丝）。")),
                io.Float.Input("detail_replace", default=0.0, min=0.0, max=1.0, step=0.05,
                               tooltip=("复原级：用原图高频【替换】重绘高频，1.0=纹理完全来自原图"
                                        "（低频结构仍由重绘决定，不会双影）。这是“丢细节”的主开关，"
                                        "建议 0.7~1.0；detail_back 是在此之上的额外叠加。")),
                io.Float.Input("recover", default=0.0, min=0.0, max=1.0, step=0.05,
                               tooltip=("盖上比例：把原图按比例直接混回遮罩内。1.0=完全原图，"
                                        "此时节点只做“比例缩放 + 遮罩盖上 + 边缘羽化”，不做任何画质处理；"
                                        "0.5=原图与重绘各半，用来压住重绘的结构漂移。"
                                        "配合 sharpen=0 / detail_*=0 使用。")),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(cls, stitcher, inpainted_image, resample="lanczos", float_resample=False,
                pre_sharpen=0.0, pre_sharpen_radius=2.0, sharpen=0.0, sharpen_radius=1.2,
                detail_back=0.0, detail_radius=1.5, detail_limit=0.25,
                feather_px=0, shrink_px=0, detail_mode="gauss", detail_replace=0.0,
                recover=0.0) -> io.NodeOutput:
        image, report = stitch_core(
            stitcher, inpainted_image, resample, float_resample,
            pre_sharpen, pre_sharpen_radius, sharpen, sharpen_radius,
            detail_back, detail_radius, detail_limit, feather_px, shrink_px,
            detail_mode, detail_replace, recover,
        )
        return io.NodeOutput(image, report)


NODE_CLASS_MAPPINGS = {NODE_ID: GemInpaintStitch}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: DISPLAY_NAME}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "GemInpaintStitch",
    "stitch_core",
]
