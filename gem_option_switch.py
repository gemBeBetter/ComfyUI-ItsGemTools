# -*- coding: utf-8 -*-
"""ItsGemTools · 选项开关（Option Switch）

一个"无输入、多输出"的单选开关：节点上只做一件事——从若干选项里挑一个，
把该选项配置的一串值按位置输出到输口 1..N（N = 值个数）。

约束（与需求一一对应）：
  1) 单选：任何时候只有一个选项生效，其余选项的值不参与输出。
  2) 选项 1~10 个，名称可自定义。
  3) 值位置 1~20 个，每个选项在每个位置上都有一个值。
  4) 类型按"位置"共享：同一位置所有选项的值类型必须一致，所以类型表只有一份，
     改类型不会出现两份互相打架的定义。
  5) 每个值位置有名称（labels），同样按位置共享、所有选项共用一套，前端把它显示成输出口的名字。
     labels[i] 为空表示用默认「值N」。

为什么配置是一段 JSON 而不是 20 个 widget：
  值要按类型出真值（INT 就是 int、FLOAT 就是 float、BOOLEAN 就是 bool），
  而 ComfyUI 的 widget 只能给字符串。所以整份配置存成一个隐藏的 JSON widget，
  由前端面板（itsgemtools_option_switch.js）编辑、按同一份类型表刷新输出口类型，
  后端在 execute 里解析并按类型强转。

类型只开放"字面量"五种：INT / FLOAT / STRING / BOOLEAN / ANY。
IMAGE / MASK / LATENT 之类的对象类型没有输入就产不出值，放了也是空口，不做。

_version: v1
"""

import json

from comfy_api.latest import io

NODE_ID = "GemOptionSwitch"

MAX_OPTIONS = 10
MAX_VALUES = 20
LITERAL_TYPES = ("INT", "FLOAT", "STRING", "BOOLEAN", "ANY")

# 默认配置：2 个选项 × 3 个值（INT / FLOAT / STRING），开箱就能看出结构
DEFAULT_CONFIG = {
    "version": 1,
    "types": ["INT", "FLOAT", "STRING"],
    "labels": ["", "", ""],
    "options": [
        {"name": "选项1", "values": ["512", "0.8", "a"]},
        {"name": "选项2", "values": ["768", "1.0", "b"]},
    ],
}
DEFAULT_CONFIG_JSON = json.dumps(DEFAULT_CONFIG, ensure_ascii=False, separators=(",", ":"))

_TRUE_WORDS = {"1", "true", "yes", "on", "是", "开", "真"}
_FALSE_WORDS = {"0", "false", "no", "off", "否", "关", "假", ""}


def _pad(values, size, fill=""):
    """把列表补齐/截断到固定长度，保证每个选项的 values 与 types 对齐。

    非列表（比如手滑写成字符串 "oops"）按空列表处理——否则字符串会被逐字拆成 ['o','o',...]。
    """
    items = list(values) if isinstance(values, (list, tuple)) else []
    out = ["" if v is None else v for v in items[:size]]
    out.extend([fill] * (size - len(out)))
    return out


def _unique_names(names):
    """选项名去重（重名会让下拉框和 selected 对不上），重复的补 (2)/(3)。"""
    seen = {}
    out = []
    for index, raw in enumerate(names):
        name = str(raw or "").strip() or f"选项{index + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name} ({seen[name]})"
        else:
            seen[name] = 1
        out.append(name)
    return out


def _unique_labels(labels):
    """值名称去重（重名会让输出口看起来一样），重复的补 (2)/(3)；空名保留为空（= 用默认值N）。"""
    seen = {}
    out = []
    for raw in labels:
        name = str(raw or "").strip()[:40]
        if name:
            if name in seen:
                seen[name] += 1
                name = f"{name} ({seen[name]})"
            else:
                seen[name] = 1
        out.append(name)
    return out


def normalize_config(raw):
    """把任意输入（JSON 字符串 / dict / 坏数据）收拾成一份合法配置。

    非法输入不抛异常：坏 JSON 退回默认配置，字段超限就截断，
    这样单个工作流里手改坏了配置也不会把整个节点跑崩。
    """
    cfg = raw
    if isinstance(raw, str):
        text = raw.strip()
        cfg = None
        if text:
            try:
                cfg = json.loads(text)
            except Exception:
                cfg = None
    if not isinstance(cfg, dict):
        cfg = DEFAULT_CONFIG

    types = []
    for item in (cfg.get("types") or [])[:MAX_VALUES]:
        name = str(item or "").strip().upper()
        types.append(name if name in LITERAL_TYPES else "STRING")
    if not types:
        types = ["STRING"]
    size = len(types)

    options = []
    for index, opt in enumerate((cfg.get("options") or [])[:MAX_OPTIONS]):
        if not isinstance(opt, dict):
            opt = {}
        options.append({
            "name": str(opt.get("name") or "").strip() or f"选项{index + 1}",
            "values": _pad(opt.get("values") or [], size),
        })
    if not options:
        options = [{"name": "选项1", "values": _pad([], size)}]

    names = _unique_names([o["name"] for o in options])
    # 值名称：所有选项共用一套，按位置对齐；空串交给前端显示默认「值N」
    labels = _unique_labels(_pad(cfg.get("labels") or [], size))
    return {
        "version": 1,
        "types": types,
        "labels": labels,
        "options": [{"name": n, "values": o["values"]} for n, o in zip(names, options)],
    }


def _to_bool(text):
    word = str(text).strip().lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    return False


def _auto(text):
    """ANY 口：能当数字就当数字，能当布尔就当布尔，剩下按字符串给。"""
    word = str(text).strip()
    if word == "":
        return ""
    try:
        if word.isdigit() or (word.startswith(("-", "+")) and word[1:].isdigit()):
            return int(word)
    except Exception:
        pass
    try:
        return float(word)
    except Exception:
        pass
    lowered = word.lower()
    if lowered in _TRUE_WORDS or lowered in _FALSE_WORDS:
        return lowered in _TRUE_WORDS
    return str(text)


def coerce_value(raw, type_name):
    """把配置里的字符串按目标类型转成真值；转换失败给安全默认值（不抛异常）。"""
    kind = str(type_name or "STRING").strip().upper()
    text = "" if raw is None else str(raw)

    if kind == "INT":
        try:
            return int(round(float(text.strip() or 0)))
        except Exception:
            return 0
    if kind == "FLOAT":
        try:
            return float(text.strip() or 0.0)
        except Exception:
            return 0.0
    if kind == "BOOLEAN":
        return _to_bool(text)
    if kind == "ANY":
        return _auto(text)
    return text


def _bad_value(raw, type_name):
    """判一个值能不能按目标类型落地；能落地返回 None，否则返回原因。"""
    kind = str(type_name or "STRING").strip().upper()
    text = "" if raw is None else str(raw).strip()
    if kind == "INT":
        if text == "":
            return "空值不能当 INT"
        try:
            number = float(text)
        except Exception:
            return f"“{text}”不是整数"
        if number != int(number):
            return f"“{text}”不是整数"
        return None
    if kind == "FLOAT":
        if text == "":
            return "空值不能当 FLOAT"
        try:
            float(text)
        except Exception:
            return f"“{text}”不是数字"
        return None
    if kind == "BOOLEAN":
        if text.lower() not in _TRUE_WORDS | _FALSE_WORDS:
            return f"“{text}”不是布尔值（true / false）"
        return None
    return None


def check_config(cfg):
    """整份配置体检：返回第一条错误的中文说明，全通过返回 None。"""
    types = cfg["types"]
    for index, opt in enumerate(cfg["options"], start=1):
        for slot, (value, kind) in enumerate(zip(opt["values"], types), start=1):
            reason = _bad_value(value, kind)
            if reason:
                return f"选项{index}「{opt['name']}」第 {slot} 个值（{kind}）：{reason}"
    return None


def pick_option(cfg, selected):
    """按名称找当前选项；名字被改过/对不上时退回第一个（单选永不失联）。"""
    name = str(selected or "").strip()
    for opt in cfg["options"]:
        if opt["name"] == name:
            return opt
    return cfg["options"][0]


class GemOptionSwitch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=NODE_ID,
            display_name="选项开关 (ItsGemTools)",
            category="ItsGemTools/工具",
            description=(
                "无输入的单选题开关：选一个选项，把它配置的那串值按位置从输口 1..N 出去。\n"
                "选项最多 10 个、值最多 20 个；同一位置的值类型对所有选项共享"
                "（INT / FLOAT / STRING / BOOLEAN / ANY）。\n"
                "点节点上的「编辑选项」增删选项、改名、加值、改类型；每个值还能自定义名称，"
                "名称所有选项共用并直接显示在输出口上，改完输出口个数与类型会自动跟上。\n"
                "典型用法：一个开关切换几套采样参数 / 提示词 / 分辨率，全工作流只改这一处。"
            ),
            inputs=[
                io.String.Input(
                    "selected",
                    default="选项1",
                    tooltip="当前生效的选项（单选）。画布上显示为下拉框，由「编辑选项」面板同步。",
                    socketless=True,
                ),
                io.String.Input(
                    "option_config",
                    default=DEFAULT_CONFIG_JSON,
                    tooltip="选项与值的 JSON 配置，由「编辑选项」面板维护，一般不用手改。",
                    socketless=True,
                ),
            ],
            outputs=[io.AnyType.Output(display_name=f"值{index + 1}") for index in range(MAX_VALUES)],
        )

    @classmethod
    def validate_inputs(cls, selected, option_config):
        cfg = normalize_config(option_config)
        reason = check_config(cfg)
        if reason:
            return f"[选项开关] 配置有问题：{reason}"
        return True

    @classmethod
    def execute(cls, selected, option_config) -> io.NodeOutput:
        cfg = normalize_config(option_config)
        option = pick_option(cfg, selected)
        values = [coerce_value(v, t) for v, t in zip(option["values"], cfg["types"])]
        # 输出口固定 20 个（前端按值个数裁掉多余的），没用到的补 None
        values.extend([None] * (MAX_VALUES - len(values)))
        return io.NodeOutput(*values)


NODE_CLASS_MAPPINGS = {NODE_ID: GemOptionSwitch}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: "选项开关 (ItsGemTools)"}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "GemOptionSwitch",
    "normalize_config",
    "coerce_value",
    "check_config",
]