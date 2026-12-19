# -*- coding: utf-8 -*-
"""ItsGemTools · LoRA 堆栈（GemLoraStack）

把 rgthree 的「Lora Loader Stack」和「Power Lora Loader」两边的能力合成一个节点：

  1) 输入 model 必填；clip 可选——接了就走 clip，没接也不报错（只给 model 打补丁）。
  2) 手动加 Lora：节点上的「＋ Add Lora」想加几个加几个，行内下拉直接挑文件。
  3) Strength 独立：每行一份 strength，并且每行都自带一个外部输入口
     `strength_<行 id>`（FLOAT）。接了线就用外部值，没接线就用行里的数值。
     外部值只覆盖"强度"，不改变这一行用哪个 Lora、也不改变开关状态。
  4) 开关：每行一个独立开关 + 表头一个「Toggle All」总开关。

为什么配置是一段 JSON（隐藏 widget `loras`）：
  行数不固定，ComfyUI 的 widget 数量不能动态增减，所以整份列表存成一个隐藏的
  STRING widget，由前端面板（itsgemtools_lora_stack.js）编辑；后端解析后按顺序应用。
  每行有稳定的 id，外部强度口按 `strength_<id>` 命名，所以删行/换行不会串线。

为什么 optional 用 _FlexOptional：
  前端会动态传入 `strength_<id>` 这种"声明里没有"的输入名。ComfyUI 在
  get_input_data / validate_inputs 里是拿输入名去 optional 表里查的，普通 dict 查不到
  就会把值丢掉（等于外部强度永远不生效），所以这里用一个"任何 key 都存在"的 dict，
  未知 key 一律按 `*`（AnyType）受理。model / clip 仍按真实类型登记。

_version: v1
"""

import json

import folder_paths
from nodes import LoraLoader

NODE_ID = "GemLoraStack"

# 行数上限：只是防止配置被写坏后无限循环，正常用不到这么多
MAX_LORAS = 32

# 强度口前缀（与前端保持一致）
SOCKET_PREFIX = "strength_"

# 视为"没选 Lora"的名字
_EMPTY_NAMES = ("", "none", "null")


class _FlexOptional(dict):
    """optional 表：认识的 key 返回真实类型，不认识的 key 一律当 AnyType 收下。

    ComfyUI 侧只会做两件事：`key in optional` 与 `optional[key]`。
    所以 __contains__ 恒为 True、__getitem__ 对未知 key 返回 ("*",) 即可；
    真实声明的 model / clip 仍然返回带类型的那一条。
    """

    def __init__(self, flex_type="*", data=None):
        super().__init__()
        self._flex_type = flex_type
        self._data = dict(data or {})
        for key, value in self._data.items():
            dict.__setitem__(self, key, value)

    def __contains__(self, key):  # noqa: D105 - 恒真，见类注释
        return True

    def __getitem__(self, key):
        if key in self._data:
            return self._data[key]
        return (self._flex_type,)

    def get(self, key, default=None):
        if key in self._data:
            return self._data[key]
        return (self._flex_type,)


def parse_config(raw):
    """把隐藏 widget 里的 JSON 解析成 (总开关, 行列表)。

    宽容处理：字符串/字典/列表都认；坏值只丢掉那一行，不抛异常（不让 UI 状态毁掉整次运行）。
    `enabled` 是表头总开关，缺省为 True（老配置照常生效）。
    """
    data = raw
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "ignore")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return True, []
        try:
            data = json.loads(text)
        except Exception:
            return True, []

    enabled = True
    if isinstance(data, dict) and "enabled" in data:
        enabled = bool(data.get("enabled"))

    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return enabled, []

    out = []
    for index, item in enumerate(items[:MAX_LORAS]):
        if not isinstance(item, dict):
            continue
        name_raw = item.get("lora")
        name = "" if name_raw is None else str(name_raw).strip()
        try:
            strength = float(item.get("strength", 1.0))
        except (TypeError, ValueError):
            strength = 1.0
        # id 缺失时退回位置序号，保证外部强度口仍能对上
        row_id = item.get("id")
        if not isinstance(row_id, int) or row_id <= 0:
            row_id = index + 1
        out.append({
            "id": row_id,
            "on": bool(item.get("on", True)),
            "lora": name,
            "strength": strength,
        })
    return enabled, out


def parse_items(raw):
    """只要行列表（兼容老调用）。"""
    return parse_config(raw)[1]


def resolve_strength(item, kwargs):
    """这一行最终生效的强度：外部接线值优先，否则用行内数值。"""
    external = kwargs.get(f"{SOCKET_PREFIX}{item['id']}")
    if external is None:
        return item["strength"], False
    try:
        return float(external), True
    except (TypeError, ValueError):
        return item["strength"], False


class GemLoraStack:
    """多 LoRA 堆栈：动态行 + 单行开关 + 总开关 + 单行外部强度输入。"""

    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 - ComfyUI 约定
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "要打 LoRA 的扩散模型。"}),
                "loras": ("STRING", {
                    "default": "[]",
                    "multiline": False,
                    "tooltip": "Lora 列表（JSON），由节点面板维护，一般不用手改。",
                }),
            },
            "optional": _FlexOptional("*", {
                "clip": ("CLIP", {"tooltip": "可选。接了就把同一强度同时打到 CLIP 上；不接只处理 MODEL。"}),
            }),
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("MODEL", "CLIP")
    OUTPUT_TOOLTIPS = (
        "打完 LoRA 的模型。",
        "打完 LoRA 的 CLIP；没接 clip 输入时为 None。",
    )
    FUNCTION = "load_loras"
    CATEGORY = "ItsGemTools/loaders"
    DESCRIPTION = (
        "多 LoRA 堆栈：想加几个加几个，每行独立开关 + 每行独立强度（可从外部接线）。\n"
        "model 必填；clip 可选，没接也不报错。"
    )

    def load_loras(self, model, loras="[]", clip=None, **kwargs):
        enabled, items = parse_config(loras)
        if not enabled:
            # 表头总开关关掉：整栈直通，模型原样往下走
            if items:
                print("[ItsGemTools·LoraStack] 总开关已关闭，全部 LoRA 直通")
            return (model, clip)

        loader = LoraLoader()
        applied = []
        skipped = []

        for item in items:
            if not item["on"]:
                continue
            name = item["lora"]
            if name.strip().lower() in _EMPTY_NAMES:
                continue

            strength, external = resolve_strength(item, kwargs)
            if strength == 0:
                skipped.append(f"{name}（强度 0）")
                continue

            if folder_paths.get_full_path("loras", name) is None:
                skipped.append(f"{name}（文件不存在）")
                print(f"[ItsGemTools·LoraStack] 找不到 Lora：{name}，已跳过")
                continue

            # clip 没接时给 0，交给 comfy 内部按 None 处理
            strength_clip = strength if clip is not None else 0.0
            try:
                model, clip = loader.load_lora(model, clip, name, strength, strength_clip)
            except Exception as exc:  # 单个坏文件不该让整条链断掉
                skipped.append(f"{name}（{type(exc).__name__}）")
                print(f"[ItsGemTools·LoraStack] 加载失败：{name} -> {type(exc).__name__}: {exc}")
                continue

            mark = "←" if external else ""
            applied.append(f"{name}@{strength:g}{mark}")

        if applied:
            print(f"[ItsGemTools·LoraStack] 生效 {len(applied)} 个：" + ", ".join(applied))
        if skipped:
            print("[ItsGemTools·LoraStack] 跳过：" + ", ".join(skipped))
        if not applied and items:
            print("[ItsGemTools·LoraStack] 本次没有生效的 Lora（全部关闭/未选择/被跳过）")

        return (model, clip)


NODE_CLASS_MAPPINGS = {NODE_ID: GemLoraStack}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: "LoRA Stack (ItsGemTools)"}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "GemLoraStack",
    "parse_items",
    "parse_config",
    "resolve_strength",
]