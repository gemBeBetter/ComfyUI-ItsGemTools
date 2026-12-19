# -*- coding: utf-8 -*-
"""QwenImage2.1 文字块重绘管线（ItsGemTools 隔离模块）。

在自有节点内直接实例化/调用 Comfy 现成节点类，逐块在内存里流转；**不经过
``/prompt`` 二次提交子工作流**，因此不会和后端串行调度形成死锁。模型 / CLIP / VAE
懒加载为单例，跨块复用。

复用的现成节点（均取自 Comfy 的 NODE_CLASS_MAPPINGS）：
  CLIPLoader / UNETLoader / VAELoader / GemTiledUpscale / TextEncodeQwenImage21 /
  KSampler / VAEDecode / GemTiledUpscaleStitch。
"""
import sys

import torch

# ----------------------------------------------------------------------------
# 锁定模型名与采样/切块口径（对齐流水线，勿改）
# ----------------------------------------------------------------------------
CLIP_NAME = "qwen3vl_8b_bf16.safetensors"
UNET_NAME = "qwen_image_2.1_int8_convrot.safetensors"
VAE_NAME = "qwen_image_2.1_vae_bf16.safetensors"

CAPTION_STRONG = (
    "Recover blurry, compression-artifacted printed text into sharp, clean, correct "
    "characters. Rebuild merged, broken or missing strokes with proper glyph shapes. "
    "Erase the faint blurred residual strokes, ghost outlines and old smudged glyph "
    "traces from the source; redraw every character cleanly from the specified text "
    "only, without carrying over blurred artifacts, doubled edges or leftover traces. "
    "Keep the background, portrait, colors, texture and layout untouched; restore only "
    "the text. Do not invent text that is not present.")

NEGATIVE = ("blurry smeared text, ghost outline, residual strokes, doubled edges, faded "
            "faint traces, compression noise, wrong characters, extra invented text, "
            "altered background, changed colors, distorted portrait")

# 追加到正向词末尾的逐字对齐指令；{inject} 占位会被大脑识出的目标文字替换。
# 留空（节点 widget 清空）则不追加该指令；擦除背景字时可改成纯擦除口径且不带 {inject}。
ALIGN_INSTRUCTION = (
    "The text in this crop must read exactly as follows, character for "
    "character: {inject}. Do not alter, rewrite or invent these characters.")

# 合并块/特殊版式的布局提示（按块的 dir / 成员数 / 行数自动选择，插在基础词与
# 对齐指令之间）。缘由：多个原始框合并成一块后，通用提示词没有交代行数、阅读
# 顺序与非文字元素，模型会并线、串行或把条码一起重画。
LAYOUT_H_MULTI = (
    "This crop keeps several printed text lines merged together. Preserve exactly "
    "the same number of lines and the same reading order as the source; place each "
    "line on its own row at the matching position, and do not merge, split, reorder "
    "or redistribute the lines.")

LAYOUT_VERTICAL = (
    "The text is arranged vertically, with characters stacked top to bottom. Keep "
    "the same column order and stacking direction; do not rotate the characters or "
    "rearrange them into horizontal rows.")

LAYOUT_MIXED = (
    "This crop contains printed text together with non-text elements such as a "
    "barcode, rules, lines or a pattern. Redraw only the text characters exactly as "
    "specified and leave every barcode, line pattern and non-text graphic untouched.")

LAYOUT_HINTS = {
    "h_multi": LAYOUT_H_MULTI,
    "v": LAYOUT_VERTICAL,
    "mix": LAYOUT_MIXED,
}

# GemTiledUpscale 锁定切块参数
TILE_CFG = dict(
    megapixels=3.145728,
    tile_megapixels=3.6,
    overlap=256,
    multiple=32,
    max_growth=64,
    enforce_qwen_tile_limit=True,
)


# ----------------------------------------------------------------------------
# VL 现写完整修复提示词（对齐 course/text/qwen 流的 504/505/506）
# ----------------------------------------------------------------------------
# qwen 流 504 CLIPLoader 指向的识字模型；与重绘 clip 相互独立，单独懒加载。
VL_CLIP_NAME = "qwen3VL8BHereticINT8W4A8_int8.safetensors"

# qwen 流 505 StringConcatenate 的"提示词专家"模板，逐字照抄，勿改。
VL_EXPERT_TEMPLATE = (
    "你是提示词专家：\n"
    "1 识别图中的所有文字和数字及字母和符号，符号要描述精准，字母区分大小写，看不清的前后推理，推理要合理。\n"
    "2 生成图片文字修复提示词，让图片编辑模型按你的要求修复或重写图片中的所有文字，字母和符号，字体与原图一致，要描述准确不要乱写，你要求图片中的文字、字母、符号版式，版式布局颜色不要改变，强一致性，背景保持原色，背景中的非文字原素保留不要做任何改动。\n"
    "3 不要带与提示词内容无关的描述性语言，将识别出的字按以下模板输出提示词：\n"
    "保持图像整体背景颜色、色调、纹理与画面比例完全不变，将图中背景变清晰些，将图中所有文字修复得清晰锐利、笔画完整、边缘干净，不出现模糊、重影或缺笔。需要清晰化并强一致保留原有文字内容包括：[你描述字的位置，禁止乱写]「你描述对应字的内容」「你要将画面中所有文字内容按上述格式准确描述出来」，所有文字的颜色、字重、字号、字体风格与原始画面保持强一致性，不得偏色或变色。背景的[你描述背景的原有样式]保持原有色号，不出现色偏或明暗变化。"
)

# qwen 流 506 TextGenerate 的采样参数（widget 顺序），VL 现写提示词时复用。
VL_GEN = dict(
    max_length=300,
    temperature=0.3,
    top_k=64,
    top_p=0.95,
    min_p=0.05,
    repetition_penalty=1.05,
    presence_penalty=0.0,
    seed=20260925,
    mtp=True,
)


def _mappings():
    """取 Comfy 核心节点注册表（NODE_CLASS_MAPPINGS）。"""
    nodes_mod = sys.modules.get("nodes")
    return getattr(nodes_mod, "NODE_CLASS_MAPPINGS", {}) if nodes_mod else {}


class QwenRestorePipeline:
    """逐块重绘管线；model/clip/vae 单例懒加载，跨块复用。

    模型来源优先级：节点连线注入的 CLIP/MODEL/VAE > 按节点 widget 模型名内部加载。
    widget 模型名变化时自动清缓存重载。
    """

    def __init__(self):
        self._model = None
        self._clip = None
        self._vae = None
        self._ext_model = None
        self._ext_clip = None
        self._ext_vae = None
        self._names = (CLIP_NAME, UNET_NAME, VAE_NAME)
        self._loaded_names = None
        # VL 识字写提示词用的独立 clip（qwen 流 504），懒加载、跨块复用
        self._vl_clip = None
        self._ext_vl_clip = None
        self._vl_clip_name = VL_CLIP_NAME
        self._vl_loaded_name = None

    def configure(self, clip=None, model=None, vae=None,
                  clip_name=CLIP_NAME, unet_name=UNET_NAME, vae_name=VAE_NAME,
                  vl_clip=None, vl_clip_name=VL_CLIP_NAME):
        """记录外部注入对象与回退模型名；名字变化时使内部缓存失效。"""
        self._ext_clip = clip
        self._ext_model = model
        self._ext_vae = vae
        names = (clip_name, unet_name, vae_name)
        if self._loaded_names is not None and self._loaded_names != names:
            self._model = self._clip = self._vae = None
            self._loaded_names = None
        self._names = names
        # VL clip：外部注入优先；名字变化时清缓存重载
        self._ext_vl_clip = vl_clip
        if self._vl_loaded_name is not None and self._vl_loaded_name != vl_clip_name:
            self._vl_clip = None
            self._vl_loaded_name = None
        self._vl_clip_name = vl_clip_name

    def _ensure_loaded(self):
        m = _mappings()
        # 外部注入对象优先；未注入的槽位走内部按名加载
        self._clip = self._ext_clip if self._ext_clip is not None else self._clip
        self._vae = self._ext_vae if self._ext_vae is not None else self._vae
        self._model = self._ext_model if self._ext_model is not None else self._model
        if self._model is not None and self._clip is not None and self._vae is not None:
            return
        missing = [name for name in ("CLIPLoader", "VAELoader", "UNETLoader")
                   if name not in m]
        if missing:
            raise RuntimeError(f"QwenRestorePipeline 缺少 Comfy 内置节点: {missing}")
        clip_name, unet_name, vae_name = self._names
        if self._clip is None:
            self._clip = m["CLIPLoader"]().load_clip(clip_name, "qwen_image")[0]
        if self._vae is None:
            self._vae = m["VAELoader"]().load_vae(vae_name)[0]
        if self._model is None:
            self._model = m["UNETLoader"]().load_unet(unet_name, "default")[0]
        self._loaded_names = self._names

    @staticmethod
    def _build_prompt(inject, positive=None, instruction=None, layout=None):
        base = (positive or "").strip() or CAPTION_STRONG
        parts = [base]
        layout_text = LAYOUT_HINTS.get(layout or "")
        if layout_text:
            parts.append(layout_text)
        # None 回落内置对齐模板；显式空串表示关闭后缀。
        tmpl = ALIGN_INSTRUCTION if instruction is None else instruction
        tmpl = (tmpl or "").strip()
        if tmpl:
            parts.append(tmpl.replace("{inject}", str(inject)))
        return "\n".join(parts)

    def _get_vl_clip(self):
        """加载/复用 qwen 流 504 的识字 CLIP；外部注入优先。"""
        if self._ext_vl_clip is not None:
            return self._ext_vl_clip
        if self._vl_clip is not None and self._vl_loaded_name == self._vl_clip_name:
            return self._vl_clip
        m = _mappings()
        if "CLIPLoader" not in m:
            raise RuntimeError("VL 识字缺少 Comfy 内置 CLIPLoader 节点")
        self._vl_clip = m["CLIPLoader"]().load_clip(
            self._vl_clip_name, "qwen_image", "default")[0]
        self._vl_loaded_name = self._vl_clip_name
        return self._vl_clip

    def _vl_build_prompt(self, block_image, seed=None, max_length=None):
        """qwen 流环节①：VL 看着放大切片，按专家模板现写完整修复提示词。

        与画布上 506(TextGenerate) 底层同为 clip.tokenize + clip.generate，采样参数
        取 VL_GEN（对齐 506 widget）。返回可直接喂给重绘编码器的完整提示词字符串。
        """
        vl_clip = self._get_vl_clip()
        g = dict(VL_GEN)
        if max_length:
            g["max_length"] = int(max_length)
        if seed is not None:
            g["seed"] = int(seed)
        tokens = vl_clip.tokenize(
            VL_EXPERT_TEMPLATE, image=block_image, skip_template=False, system_prompt="")
        ids = vl_clip.generate(
            tokens, do_sample=True, max_length=g["max_length"],
            temperature=g["temperature"], top_k=g["top_k"], top_p=g["top_p"],
            min_p=g["min_p"], repetition_penalty=g["repetition_penalty"],
            seed=g["seed"], presence_penalty=g["presence_penalty"], mtp=g["mtp"])
        text = vl_clip.decode(ids)
        if "</think>" in text:  # 剥离 reasoning（与 TextGenerate/Brain 一致）
            text = text.split("</think>", 1)[1]
        return text.strip()

    def restore_block(self, block_image, inject, seed, steps, cfg, denoise,
                      sampler_name="euler", scheduler="simple",
                      tile_megapixels=3.6, overlap=256,
                      keep_colors=1.0, max_align_shift=64, negative=None,
                      positive=None, instruction=None, megapixels=None,
                      layout=None, use_vl_prompt=False,
                      vl_clip_name=VL_CLIP_NAME, vl_max_length=300,
                      external_prompt=None):
        """重绘单个文字块。

        Args:
            block_image: IMAGE 张量 [1, H, W, 3]，值域 0~1（已放大到目标块尺寸）。
            inject: 注入手端的目标文本。
            seed/steps/cfg/denoise: 采样参数。
            sampler_name/scheduler: 采样器与调度器（默认 euler / simple）。
            tile_megapixels/overlap: 切块单块像素上限与重叠 px。
            keep_colors: 缝合时保留原块色彩强度（0~1）。
            max_align_shift: 缝合配准最大平移 px。
            negative: 负向提示词；为空用内置 NEGATIVE。
            positive: 正向提示词；为空用内置 CAPTION_STRONG。
            instruction: 逐字对齐模板；{inject} 为占位。
            megapixels: 本次重绘的目标总像素（百万像素）。None 用 TILE_CFG 的
                3.145728；给定则按该面积重新规划，用于把单块喂图尺寸压进
                Qwen-Image-Edit 的舒适区（512~2048 / 单 tile 一图）。
            layout: 布局提示键（h_multi / v / mix），合并块按版式自动传入。
        Returns:
            修好块的 IMAGE 张量 [1, h, w, 3]，值域 0~1。
        """
        self._ensure_loaded()
        m = _mappings()
        if external_prompt is not None and str(external_prompt).strip():
            # v8：画布显式 VL 节点已生成好提示词，直接使用，节点内部不再调 VL
            prompt = str(external_prompt).strip()
        elif use_vl_prompt:
            # qwen 流：VL 现写完整修复提示词，替代 inject 短文本口径
            if vl_clip_name and vl_clip_name != self._vl_clip_name:
                self._vl_clip_name = vl_clip_name
            prompt = self._vl_build_prompt(block_image, seed=seed, max_length=vl_max_length)
        else:
            prompt = self._build_prompt(inject, positive, instruction, layout=layout)
        negative = negative or NEGATIVE
        tile_cfg = dict(TILE_CFG)
        # 逐块目标像素：让采样尺寸由舒适区决定，而不是固定 3.15MP。
        if megapixels is not None and float(megapixels) > 0:
            tile_cfg["megapixels"] = float(megapixels)
        tile_cfg["tile_megapixels"] = tile_megapixels
        tile_cfg["overlap"] = overlap

        # 1) 切块（tile 列表 + stitcher）
        ups = m["GemTiledUpscale"]()
        tiles, stitcher, _before, _w, _h, _rep = ups.split(
            block_image, upscale_model=None, **tile_cfg)

        encoder = m["TextEncodeQwenImage21"]
        sampler = m["KSampler"]()
        decoder = m["VAEDecode"]()

        # 2) 逐 tile 编码 → 采样 → 解码
        redrawn = []
        for tile in tiles:
            out = encoder.execute(
                clip=self._clip,
                prompt=prompt,
                negative_prompt=negative,
                vae=self._vae,
                resolution=0,
                images={"image_1": tile},
            )
            positive, negative_cond, latent = out.result[0], out.result[1], out.result[2]
            # KSampler.sample 返回单元素元组 (out,)；画布上框架自动解包，
            # 节点内直调必须手动取 [0]，否则 VAEDecode 对元组做 ["samples"] 索引报错。
            lat = sampler.sample(
                self._model, seed, steps, cfg, sampler_name, scheduler,
                positive, negative_cond, latent, denoise)[0]
            img = decoder.decode(self._vae, lat)[0]
            redrawn.append(img)

        # 3) 缝合回成图
        stitch = m["GemTiledUpscaleStitch"]()
        pictures, _diag = stitch.stitch(
            redrawn, stitcher, keep_colors=keep_colors, align_mode="translation",
            max_align_shift=max_align_shift, blend_band=0)
        if isinstance(pictures, (list, tuple)):
            pictures = pictures[0]
        return pictures
