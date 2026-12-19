import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

// ============================================================
// ItsGemTools · LoRA 堆栈（GemLoraStack）前端
// ------------------------------------------------------------
// 把 rgthree 的 Lora Loader Stack（逐行独立强度）与 Power Lora Loader（Add / Toggle）
// 合体成一个节点，整块面板直接画在画布上（不用 DOM 覆盖层）：
//
//   [●] 全部开关                                    2/3      <- 表头（全局总开关）
//        强度      Lora                                  <- 列标题 + 分隔线
//   ○  [●]  ◀ 1.00 ▶        H3_cunnilingus_v2.safetensors  ✕  <- 行（有外部强度时只留开关+名字+删除）
//   ○  [●]  ◀ 0.75 ▶        qwen21/Qwen-Image-2.1-…        ✕
//   [                ＋ Add Lora                ]              <- 紫色按钮
//
// 表头的「全部开关」是全局总开关：只 gate 整栈要不要生效，不去改每行的开关；
// 每行的胶囊开关只管自己那一行。两者互不影响。
//
// 左侧插槽（○）是每行独立的外部强度入口 `strength_<行 id>`：
//   · 用 ComfyUI 原生的「widget 输入槽」机制（input.widget），位置由前端自己算，最稳；
//   · 统一贴最左列 x=10，和 model / clip 同一条竖线，方便一条线连续往下接；
//   · 没连线时不影响使用：不报错、不占位、亮度不变。
//
// 数据存哪：后端只有一个隐藏的 STRING widget `loras`（整份列表的 JSON）。
//   · ComfyUI 的 widget 数量不能动态增减，所以列表只能存 JSON；
//   · 行 widget 全部 serialize=false，不会污染 widgets_values；
//   · 行 id 稳定，`strength_<id>` 跟着行走，删行/换行不串线。
//
// 独立性：只认 GemLoraStack 自己，不碰其它包的节点与原型。
// ============================================================

const NODE_TYPE = "GemLoraStack";
const STATE_WIDGET = "loras";
const SOCKET_PREFIX = "strength_";
const ROW_PREFIX = "itsgem_lora_row_";
const HEADER_NAME = "itsgem_lora_head";
const CAPTION_NAME = "itsgem_lora_caption";
const ADD_NAME = "itsgem_lora_add";
const MAX_ROWS = 32;
const NONE_LABEL = "None";
const BRAND = "#c4a6ff";
const BUTTON_PURPLE = "#6b4ac9";   // ＋ Add Lora 的背景紫
const TOGGLE_ON = "#89B";          // 与 3# 节点（rgthree）一致的开关亮色
const TOGGLE_OFF = "#888";
const SLOT_LABEL_HIDDEN = "\u200B"; // 插槽文字标签用零宽空格，避免压住行内内容

// 高度基准
const ROW_H = 20;    // = LiteGraph.NODE_WIDGET_HEIGHT，行距 24
const HEAD_H = 20;
const CAP_H = 16;
const ADD_H = 24;

// 行内横向布局（节点局部坐标）
const MARGIN = 10;
const SOCKET_X = 10;    // 与 model / clip 同一条竖线
const CARD_X = 16;
const TOGGLE_X = 22;
const NUM_X = 60;
const ARROW_W = 9;
const NUM_W = 32;
const PART_GAP = 3;
const NUMBER_TOTAL = ARROW_W * 2 + NUM_W + PART_GAP * 2; // 56
const NAME_X = NUM_X + NUMBER_TOTAL + 10;                // 126

// ---------- 小工具 ----------
function T(zh, en) {
    return window.__ITSGEM_I18N ? window.__ITSGEM_I18N.t(zh, en) : en;
}

const LG = () => window.LiteGraph || {};
function colText() { return LG().WIDGET_TEXT_COLOR || "#ddd"; }
function colText2() { return LG().WIDGET_SECONDARY_TEXT_COLOR || "#888"; }
function colBg() { return LG().WIDGET_BGCOLOR || "#222"; }
function colOutline() { return LG().WIDGET_OUTLINE_COLOR || "#666"; }
function editorAlpha() { return app?.canvas?.editor_alpha ?? 1; }
function lowQuality() { return ((app?.canvas?.ds?.scale ?? 1) <= 0.5); }

function roundRectPath(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (lowQuality() || typeof ctx.roundRect !== "function") {
        ctx.rect(x, y, w, h);
        return;
    }
    ctx.roundRect(x, y, w, h, r);
}

function fitString(ctx, str, maxWidth) {
    const text = String(str ?? "");
    if (maxWidth <= 0) return "";
    if (ctx.measureText(text).width <= maxWidth) return text;
    const ellipsis = "…";
    const ellWidth = ctx.measureText(ellipsis).width;
    if (maxWidth <= ellWidth) return ellipsis;
    let lo = 0;
    let hi = text.length;
    while (lo < hi) {
        const mid = Math.ceil((lo + hi) / 2);
        if (ctx.measureText(text.slice(0, mid)).width + ellWidth <= maxWidth) lo = mid;
        else hi = mid - 1;
    }
    return text.slice(0, lo) + ellipsis;
}

function inBounds(pos, bounds) {
    if (!bounds || bounds.length < 2) return false;
    const [x, w] = bounds;
    return pos[0] >= x && pos[0] <= x + w;
}

function rowLayout(width) {
    const w = Math.max(200, Number(width) || 0);
    const cardX = CARD_X;
    const cardW = Math.max(80, w - CARD_X - MARGIN);
    const delW = 16;
    const delX = w - MARGIN - delW;
    return {
        socketX: SOCKET_X,
        cardX,
        cardW,
        toggleX: TOGGLE_X,
        strengthX: NUM_X,
        nameX: NAME_X,
        nameRight: delX - 8,
        delX,
        delW,
    };
}

// ---------- 画布控件绘制（对齐 3# 节点的观感） ----------
function drawToggle(ctx, { posX, posY, height, value }) {
    const low = lowQuality();
    const radius = height * 0.36;
    const bgWidth = height * 1.5;
    ctx.save();
    if (!low) {
        roundRectPath(ctx, posX + 4, posY + 4, bgWidth - 8, height - 8, height * 0.5);
        ctx.globalAlpha *= 0.25;
        ctx.fillStyle = "rgba(255,255,255,0.45)";
        ctx.fill();
        ctx.globalAlpha = editorAlpha();
    }
    ctx.fillStyle = value ? TOGGLE_ON : TOGGLE_OFF;
    const knobX = low || !value ? posX + height * 0.5 : posX + height;
    ctx.beginPath();
    ctx.arc(knobX, posY + height * 0.5, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    return [posX, bgWidth];
}

function drawNumber(ctx, { posX, posY, height, value, color }) {
    const low = lowQuality();
    const midY = posY + height / 2;
    let x = posX;
    ctx.save();
    ctx.fillStyle = color || colText();
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    // ◀
    if (!low) {
        ctx.beginPath();
        ctx.moveTo(x + ARROW_W, midY - 5);
        ctx.lineTo(x + ARROW_W, midY + 5);
        ctx.lineTo(x, midY);
        ctx.closePath();
        ctx.fill();
    }
    const dec = [x, ARROW_W];
    x += ARROW_W + PART_GAP;

    // 数值
    const text = Number(value ?? 0).toFixed(2);
    ctx.fillText(text, x + NUM_W / 2, midY);
    const val = [x, NUM_W];
    x += NUM_W + PART_GAP;

    // ▶
    if (!low) {
        ctx.beginPath();
        ctx.moveTo(x, midY - 5);
        ctx.lineTo(x, midY + 5);
        ctx.lineTo(x + ARROW_W, midY);
        ctx.closePath();
        ctx.fill();
    }
    const inc = [x, ARROW_W];
    ctx.restore();
    return { dec, val, inc, endX: x + ARROW_W };
}

function drawButton(ctx, { x, y, w, h, text, pressed, bg, border }) {
    ctx.save();
    roundRectPath(ctx, x, y + (pressed ? 1 : 0), w, h, 4);
    ctx.fillStyle = bg || "rgba(255,255,255,0.06)";
    ctx.fill();
    ctx.strokeStyle = border || colOutline();
    ctx.lineWidth = 1;
    ctx.stroke();
    if (!lowQuality()) {
        ctx.fillStyle = colText();
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(fitString(ctx, text, w - 16), x + w / 2, y + h / 2 + (pressed ? 1 : 0));
    }
    ctx.restore();
}

// ---------- Lora 文件列表 ----------
let loraCache = null;
let loraCacheAt = 0;
let loraLoading = null;

// 列表过期时间：新放进 models/loras 的文件，最多 30 秒后就能在下拉里看到
const LORA_CACHE_TTL = 30000;

function loraListStale() {
    return !loraCache || Date.now() - loraCacheAt > LORA_CACHE_TTL;
}

async function loadLoras(force) {
    if (loraCache && !force) return loraCache;
    if (loraLoading && !force) return loraLoading;
    const fetchList = async (nodeType, inputName) => {
        try {
            const path = `/object_info/${encodeURIComponent(nodeType)}`;
            const res = await api.fetchApi(typeof api.apiURL === "function" ? api.apiURL(path) : path);
            if (!res?.ok) return null;
            const data = await res.json();
            const spec = data?.[nodeType]?.input?.required?.[inputName];
            const values = spec?.[0];
            return Array.isArray(values) ? values.slice() : null;
        } catch (_) {
            return null;
        }
    };
    loraLoading = (async () => {
        // 用核心 LoraLoader 的 combo 作为来源：不依赖任何第三方包
        let list = await fetchList("LoraLoader", "lora_name");
        if (!list) list = await fetchList("LoraLoaderModelOnly", "lora_name");
        if (list) {
            loraCache = list;
            loraCacheAt = Date.now();
        }
        loraLoading = null;
        return loraCache || [];
    })();
    return loraLoading;
}

// ---------- 状态：JSON 是落盘快照，行 widget 是运行时唯一真源 ----------
function normalizeItem(raw, index) {
    if (!raw || typeof raw !== "object") return null;
    const nameRaw = raw.lora ?? raw.name;
    const lora = nameRaw == null || nameRaw === "" ? NONE_LABEL : String(nameRaw);
    let strength = Number(raw.strength);
    if (!Number.isFinite(strength)) strength = 1;
    let id = Number(raw.id);
    if (!Number.isInteger(id) || id <= 0) id = index + 1;
    return { id, on: raw.on !== false, lora, strength };
}

function stateWidgetOf(node) {
    return (node?.widgets || []).find((w) => w?.name === STATE_WIDGET) ?? null;
}

function readConfig(node) {
    const widget = stateWidgetOf(node);
    let data = null;
    const text = typeof widget?.value === "string" ? widget.value.trim() : "";
    if (text) {
        try { data = JSON.parse(text); } catch (_) { data = null; }
    }
    let enabled = true;
    if (data && !Array.isArray(data) && "enabled" in data) enabled = data.enabled !== false;
    const list = Array.isArray(data) ? data : (Array.isArray(data?.items) ? data.items : []);
    const items = [];
    list.slice(0, MAX_ROWS).forEach((raw, index) => {
        const item = normalizeItem(raw, index);
        if (item) items.push(item);
    });
    const used = new Set();
    for (const item of items) {
        while (used.has(item.id)) item.id += 1;
        used.add(item.id);
    }
    return { enabled, items };
}

// 表头总开关（全局）存在节点实例上，落盘进 JSON 的 enabled 字段
function masterOn(node) {
    const state = node?.__gemLS;
    return state ? state.enabled !== false : true;
}

function setMaster(node, value) {
    if (!node?.__gemLS) return;
    node.__gemLS.enabled = !!value;
}

function rowsOf(node) {
    return (node?.widgets || []).filter((w) => w?._gemLS === "row");
}

function itemsOf(node) {
    return rowsOf(node).map((w) => w.value);
}

function writeState(node) {
    const widget = stateWidgetOf(node);
    if (!widget) return;
    widget.value = JSON.stringify({
        version: 1,
        enabled: masterOn(node),
        items: itemsOf(node).map((item) => ({
            id: item.id,
            on: !!item.on,
            lora: item.lora,
            strength: Number(item.strength),
        })),
    });
}

function nextId(items) {
    return items.reduce((max, item) => Math.max(max, Number(item.id) || 0), 0) + 1;
}

// ---------- 外部强度插槽 ----------
function socketName(item) {
    return `${SOCKET_PREFIX}${item.id}`;
}

function inputOf(node, item) {
    const name = socketName(item);
    return (node.inputs || []).find((input) => input?.name === name) || null;
}

function isLinked(input) {
    return !!input && input.link !== null && input.link !== undefined;
}

function strengthInputsOf(node) {
    return (node?.inputs || [])
        .map((input, index) => [input, index])
        .filter(([input]) => typeof input?.name === "string" && input.name.startsWith(SOCKET_PREFIX));
}

// 让 strength_<id> 这些口跟着行存在，并把它们挂到行 widget 上：
//   input.widget = { name: 行 widget 名 }  →  前端自己把口摆到 [10, 行中线]
// 这是 ComfyUI 原生机制，绘制 / 拖线 / 命中判定用的是同一套坐标，不会错位。
function syncSockets(node) {
    if (!node.inputs) node.inputs = [];
    const rows = rowsOf(node);
    const wanted = new Map();
    for (const row of rows) wanted.set(socketName(row.value), row);

    // 先清掉多余的
    for (const [input, index] of strengthInputsOf(node).reverse()) {
        if (wanted.has(input.name)) continue;
        if (isLinked(input)) {
            try { node.disconnectInput(index); } catch (_) { /* 忽略 */ }
        }
        node.removeInput(index);
    }

    // 再补齐 / 重新挂钩
    for (const [name, row] of wanted) {
        let input = (node.inputs || []).find((i) => i?.name === name);
        if (!input) input = node.addInput(name, "*");
        if (!input) continue;
        // 通配类型：外部接 FLOAT / INT / 换算节点都不会被类型检查挡掉
        input.type = "*";
        input.label = SLOT_LABEL_HIDDEN;   // 行内已有文字，插槽标签就别画出来
        input.alwaysVisible = true;        // widget 输入槽默认只在悬停时画，这里常显
        input.pos = undefined;             // 交给前端自己算，别沿用旧坐标
        input.widget = { name: row.name };
        delete input._widget;
    }
}

// 兜底：万一前端没替我们摆位（比如 widget 名字对不上），按行中线自己补一次。
// 只在明显错位时写，避免每帧抖动。
function enforceSocketPos(node, item, y) {
    const input = inputOf(node, item);
    if (!input) return null;
    const cur = input.pos;
    if (!cur || Math.abs(cur[0] - SOCKET_X) > 0.5 || Math.abs(cur[1] - y) > 0.5) {
        input.pos = [SOCKET_X, y];
    }
    return input;
}

// ---------- 通用 widget 鼠标分发 ----------
function dispatchMouse(self, event, pos, node) {
    const type = event?.type;
    if (type === "pointerdown") {
        self._down = [pos[0], pos[1]];
        self._moves = [];
        self._clicks = [];
        self._dragged = false;
        let handled = false;
        for (const area of Object.values(self.hitAreas || {})) {
            if (!inBounds(pos, area.bounds)) continue;
            if (area.onMove) self._moves.push(area);
            if (area.onClick) self._clicks.push(area);
            if (area.onDown && area.onDown(event, pos, node, area) === true) handled = true;
        }
        return handled || undefined;
    }
    if (type === "pointerup") {
        if (!self._down) return false;
        const clicks = self._clicks || [];
        self._down = null;
        self._moves = [];
        self._clicks = [];
        let handled = false;
        for (const area of clicks) {
            if (!inBounds(pos, area.bounds)) continue;
            if (area.onClick(event, pos, node, area) === true) handled = true;
        }
        return handled || undefined;
    }
    if (type === "pointermove") {
        if (self._down && self._moves?.length) {
            for (const area of self._moves) area.onMove(event, pos, node, area);
        }
        return true;
    }
    return false;
}

// 所有自绘 widget 的共同底座
class GemWidget {
    constructor(kind, name, height) {
        this._gemLS = kind;
        this.name = name;
        this.type = "custom";
        this.options = { serialize: false };
        this.serialize = false;  // 前端按 serialize 字段决定要不要写进 widgets_values
        this.value = "";
        this.last_y = 0;
        this.hitAreas = {};
    }

    computeSize(width) { return [width ?? 0, this._h ?? ROW_H]; }

    mouse(event, pos, node) { return dispatchMouse(this, event, pos, node); }
}

// ---------- 表头：只有全局总开关 ----------
class HeaderWidget extends GemWidget {
    constructor() {
        super("head", HEADER_NAME, HEAD_H);
        const flip = (e, p, node) => {
            setMaster(node, !masterOn(node));
            commit(node);
            this._down = null;
            return true;
        };
        this.hitAreas = {
            toggle: { bounds: [0, 0], onDown: flip },
            label: { bounds: [0, 0], onDown: flip },
        };
    }

    draw(ctx, node, width, y, height) {
        const h = Math.max(16, (height ?? HEAD_H) - 4);
        const posY = y + 2;
        const midY = posY + h / 2;
        const items = itemsOf(node);
        const on = masterOn(node);
        const L = rowLayout(width);
        this.last_y = y;

        ctx.save();
        ctx.globalAlpha = editorAlpha() * (items.length ? 1 : 0.45);
        this.hitAreas.toggle.bounds = drawToggle(ctx, { posX: L.toggleX, posY, height: h, value: on });

        if (!lowQuality()) {
            ctx.fillStyle = colText();
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.globalAlpha = editorAlpha() * (on ? 0.72 : 0.45);
            const label = T("全部开关", "Toggle All");
            const labelX = L.toggleX + 30 + 8;
            ctx.fillText(label, labelX, midY);
            this.hitAreas.label.bounds = [labelX, Math.max(16, ctx.measureText(label).width)];

            if (items.length) {
                const active = items.filter((item) => item.on).length;
                ctx.globalAlpha = editorAlpha() * 0.45;
                ctx.fillStyle = colText2();
                ctx.textAlign = "right";
                ctx.fillText(`${active}/${items.length}`, width - MARGIN, midY);
            }
        }
        ctx.restore();
    }
}

// ---------- 列标题：强度 / Lora + 分隔线 ----------
class CaptionWidget extends GemWidget {
    constructor() {
        super("caption", CAPTION_NAME, CAP_H);
    }

    draw(ctx, node, width, y, height) {
        this.last_y = y;
        const L = rowLayout(width);
        const h = height ?? CAP_H;
        if (lowQuality()) return;
        ctx.save();
        ctx.globalAlpha = editorAlpha() * 0.45;
        ctx.fillStyle = colText2();
        ctx.textBaseline = "middle";

        // 「强度」压在数值列正中
        ctx.textAlign = "center";
        ctx.fillText(T("强度", "Strength"), L.strengthX + NUMBER_TOTAL / 2, y + h / 2 - 1);

        // 「Lora」压在名字列左侧
        ctx.textAlign = "left";
        ctx.fillText("Lora", L.nameX, y + h / 2 - 1);

        // 底下那条线
        ctx.restore();
        ctx.save();
        ctx.globalAlpha = editorAlpha() * 0.55;
        ctx.strokeStyle = colOutline();
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(L.cardX, y + h - 0.5);
        ctx.lineTo(width - MARGIN, y + h - 0.5);
        ctx.stroke();
        ctx.restore();
    }

    mouse() { return false; }
}

// ---------- 单行 ----------
class RowWidget extends GemWidget {
    constructor(node, value) {
        super("row", ROW_PREFIX + value.id, ROW_H);
        this.value = value;   // { id, on, lora, strength }
        this.node = node;
        this.hitAreas = {
            toggle: { bounds: [0, 0], onDown: () => { this.value.on = !this.value.on; commit(this.node); this._down = null; return true; } },
            dec: { bounds: [0, 0], onClick: () => { this.step(-1); return true; } },
            val: { bounds: [0, 0], onClick: (event) => { this.prompt(event); return true; } },
            inc: { bounds: [0, 0], onClick: () => { this.step(1); return true; } },
            drag: { bounds: [0, 0], onMove: (event) => { this.drag(event); } },
            name: { bounds: [0, 0], onClick: (event) => { this.pick(event); return true; } },
            del: { bounds: [0, 0], onClick: () => { removeRow(this.node, this.value.id); return true; } },
        };
    }

    setLora(name) {
        this.value.lora = name || NONE_LABEL;
        commit(this.node);
    }

    step(direction) {
        this.value.strength = Math.round((Number(this.value.strength) + 0.05 * direction) * 100) / 100;
        commit(this.node);
    }

    drag(event) {
        const dx = Number(event?.deltaX) || 0;
        if (!dx) return;
        this._dragged = true;
        this.value.strength = Math.round((Number(this.value.strength) + dx * 0.02) * 100) / 100;
        commit(this.node);
    }

    prompt(event) {
        if (this._dragged) return;
        const canvas = app.canvas;
        if (typeof canvas?.prompt !== "function") return;
        canvas.prompt(T("强度", "Strength"), this.value.strength, (raw) => {
            const value = Number(raw);
            if (Number.isFinite(value)) {
                this.value.strength = value;
                commit(this.node);
            }
        }, event);
    }

    async pick(event) {
        const loras = await loadLoras(loraListStale());
        const menu = LG().ContextMenu;
        if (!menu) return;
        const items = [
            { content: T("（不放 Lora）", "(no lora)"), callback: () => this.setLora(NONE_LABEL) },
            null,
        ];
        if (!loras.length) items.push({ content: T("（没找到 Lora 文件）", "(no lora files)"), disabled: true });
        for (const name of loras) items.push({ content: name, callback: () => this.setLora(name) });
        new menu(items, { event, title: T("选择 Lora", "Pick a Lora") });
    }

    draw(ctx, node, width, y, height) {
        const h = Math.max(16, (height ?? ROW_H) - 4);
        const posY = y + 2;
        const midY = posY + h / 2;
        const L = rowLayout(width);
        const low = lowQuality();
        const item = this.value;
        const input = enforceSocketPos(node, item, y + (height ?? ROW_H) / 2);
        const linked = isLinked(input);
        this.last_y = y;

        ctx.save();
        // 行底：接线的行描边用品牌色
        roundRectPath(ctx, L.cardX, posY, L.cardW, h, 5);
        ctx.fillStyle = colBg();
        ctx.fill();
        if (!low) {
            ctx.strokeStyle = linked ? BRAND : colOutline();
            ctx.lineWidth = 1;
            ctx.stroke();
        }

        const dim = (masterOn(node) ? 1 : 0.45) * (item.on ? 1 : 0.55);
        ctx.globalAlpha = editorAlpha() * dim;

        // 开关
        this.hitAreas.toggle.bounds = drawToggle(ctx, { posX: L.toggleX, posY, height: h, value: !!item.on });

        // 强度（左）。接了外部接口就整块隐藏，位置让给 Lora 名字
        let nameX = L.nameX;
        if (linked) {
            this.hitAreas.dec.bounds = [0, 0];
            this.hitAreas.val.bounds = [0, 0];
            this.hitAreas.inc.bounds = [0, 0];
            this.hitAreas.drag.bounds = [0, 0];
            nameX = L.toggleX + 30 + 10;
        } else {
            const num = drawNumber(ctx, {
                posX: L.strengthX,
                posY,
                height: h,
                value: Number(item.strength),
                color: null,
            });
            this.hitAreas.dec.bounds = num.dec;
            this.hitAreas.val.bounds = num.val;
            this.hitAreas.inc.bounds = num.inc;
            this.hitAreas.drag.bounds = [num.dec[0], num.endX - num.dec[0]];
        }

        // 右侧 Lora 名字（有外部强度时依然可点、可切换）
        if (!low) {
            const hasLora = item.lora && item.lora !== NONE_LABEL;
            ctx.fillStyle = hasLora ? colText() : colText2();
            ctx.textAlign = "right";
            ctx.textBaseline = "middle";
            const text = hasLora ? item.lora : T("（点这里选 Lora）", "(click to pick)");
            const avail = L.nameRight - nameX;
            ctx.fillText(fitString(ctx, text, avail), L.nameRight, midY);
            this.hitAreas.name.bounds = [nameX, Math.max(0, avail)];

            // 行尾删除（有外部强度时同样保留）
            ctx.fillStyle = colText2();
            ctx.textAlign = "center";
            ctx.globalAlpha = editorAlpha() * dim * 0.8;
            ctx.fillText("✕", L.delX + L.delW / 2, midY);
        }
        this.hitAreas.del.bounds = [L.delX, L.delW];
        if (low) this.hitAreas.name.bounds = [nameX, Math.max(0, L.nameRight - nameX)];

        ctx.restore();
    }
}

// ---------- 加行按钮 ----------
class AddButtonWidget extends GemWidget {
    constructor() {
        super("add", ADD_NAME, ADD_H);
        this._pressed = false;
    }

    draw(ctx, node, width, y, height) {
        this.last_y = y;
        const h = (height ?? ADD_H) - 2;
        ctx.globalAlpha = editorAlpha();
        drawButton(ctx, {
            x: MARGIN,
            y: y + 1,
            w: width - MARGIN * 2,
            h,
            text: `＋ ${T("Add Lora", "Add Lora")}`,
            pressed: this._pressed,
            bg: this._pressed ? "#5b41b8" : BUTTON_PURPLE,
            border: BRAND,
        });
    }

    mouse(event, pos, node) {
        const type = event?.type;
        if (type === "pointerdown") {
            this._pressed = true;
            this._down = [pos[0], pos[1]];
            app.canvas?.setDirty?.(true, true);
            return true;
        }
        if (type === "pointerup") {
            const wasPressed = this._pressed;
            this._pressed = false;
            this._down = null;
            app.canvas?.setDirty?.(true, true);
            if (wasPressed) {
                addRow(node, event);
                return true;
            }
            return false;
        }
        return false;
    }
}

// ---------- 结构：一次成型（先整体拆掉再按顺序重建，绝不重复） ----------
const OURS = new Set([HEADER_NAME, CAPTION_NAME, ADD_NAME]);

function teardown(node) {
    if (!Array.isArray(node.widgets)) return;
    for (const widget of node.widgets.slice()) {
        if (!widget) continue;
        if (widget._gemLS || OURS.has(widget.name)) {
            try { node.removeWidget(widget); } catch (_) { /* 忽略 */ }
        }
    }
    // 保险：万一 removeWidget 没拿掉，这里按名字再滤一遍（loras 那个状态 widget 必须留着）
    node.widgets = node.widgets.filter(
        (w) => w && (w.name === STATE_WIDGET || (!w._gemLS && !OURS.has(w.name))),
    );
}

function build(node, items) {
    if (!node) return;
    const list = Array.isArray(items) ? items : itemsOf(node);
    teardown(node);
    node.addCustomWidget(new HeaderWidget());
    if (list.length) node.addCustomWidget(new CaptionWidget());
    for (const item of list) node.addCustomWidget(new RowWidget(node, item));
    node.addCustomWidget(new AddButtonWidget());
    syncSockets(node);
    fitHeight(node);
    node.setDirtyCanvas?.(true, true);
}

function fitHeight(node) {
    if (!node?.widgets) return;
    let need = 0;
    for (const widget of node.widgets) {
        if (!widget || widget.hidden) continue;
        const size = typeof widget.computeSize === "function" ? widget.computeSize(node.size?.[0]) : null;
        const h = Array.isArray(size) ? size[1] : ROW_H;
        need += Math.max(0, h) + 4;
    }
    const slots = (node.inputs || []).filter((i) => !i?.widget).length;
    const body = Math.max(60, 24 + slots * 20 + need + 8);
    const width = Math.max(Number(node.size?.[0]) || 0, 340);
    const height = Math.max(body, 60);
    if (width !== node.size?.[0] || Math.abs(height - (node.size?.[1] || 0)) > 1) {
        node.setSize([width, height]);
    }
}

function commit(node) {
    writeState(node);
    syncSockets(node);
    node.setDirtyCanvas?.(true, true);
}

function addRow(node, event) {
    const items = itemsOf(node);
    if (items.length >= MAX_ROWS) return;
    const item = { id: nextId(items), on: true, lora: NONE_LABEL, strength: 1 };
    items.push(item);
    build(node, items);
    commit(node);
    const row = rowsOf(node).find((w) => w.value.id === item.id);
    if (row && event) row.pick(event);
}

function removeRow(node, id) {
    const items = itemsOf(node).filter((item) => item.id !== id);
    build(node, items);
    commit(node);
}

// ---------- 装载 ----------
function setupNode(node) {
    if (!node || node.__gemLS) return;
    const stateWidget = stateWidgetOf(node);
    if (!stateWidget) return; // 后端没起来时先什么都不做

    // 隐藏的 JSON widget：不占高度、不画
    stateWidget.hidden = true;
    stateWidget.computeSize = () => [0, -4];
    stateWidget.draw = () => {};

    const state = { abort: new AbortController() };
    node.__gemLS = state;

    if (window.LiteGraph?.vueNodesMode) {
        console.warn("[ItsGemTools·LoraStack] 当前是 Nodes 2.0（Vue）节点模式，画布自绘面板不显示；切回经典画布节点模式即可。");
    }

    node.setSize([Math.max(Number(node.size?.[0]) || 0, 340), 60]);
    const cfg = readConfig(node);
    state.enabled = cfg.enabled;
    build(node, cfg.items);
    commit(node);

    window.addEventListener("itsgem-lang-change", () => node.setDirtyCanvas?.(true, true), { signal: state.abort.signal });
    loadLoras(false).then(() => node.setDirtyCanvas?.(true, true));
}

function rebuild(node) {
    if (!node?.__gemLS) return;
    const cfg = readConfig(node);
    node.__gemLS.enabled = cfg.enabled;
    build(node, cfg.items);
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "ItsGemTools.loraStack",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_TYPE) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            setupNode(this);
            return result;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            if (this.__gemLS) rebuild(this);
            else setupNode(this);
            return result;
        };

        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const result = onConnectionsChange?.apply(this, arguments);
            this.setDirtyCanvas?.(true, true);
            return result;
        };

        const onResize = nodeType.prototype.onResize;
        nodeType.prototype.onResize = function () {
            const result = onResize?.apply(this, arguments);
            this.setDirtyCanvas?.(true, true);
            return result;
        };

        // 模型列表变化（新放了 lora 文件）时刷新本地缓存
        const refreshComboInNode = nodeType.prototype.refreshComboInNode;
        nodeType.prototype.refreshComboInNode = function () {
            const result = refreshComboInNode?.apply(this, arguments);
            loadLoras(true).then(() => this.setDirtyCanvas?.(true, true));
            return result;
        };

        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            const state = this.__gemLS;
            if (state?.abort) state.abort.abort();
            this.__gemLS = null;
            return onRemoved?.apply(this, arguments);
        };
    },
});