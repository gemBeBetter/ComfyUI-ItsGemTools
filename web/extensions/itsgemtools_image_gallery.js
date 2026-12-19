import { api } from "../../../scripts/api.js";
import { app } from "../../../scripts/app.js";

// ============================================================
// ItsGemTools 多图加载预览 / Image Gallery (ItsGemTools)
// 节点键 GemImageGallery，后端模块 gem_image_gallery.py。
//
// 面板：顶部是已添加文件夹的 chips（可单独移除）、缩略图缩放 −/+、「添加文件夹」；
// 下方可滚动网格展示全部图片缩略图 + 文件名。每张图对应一个独立 IMAGE 输出槽
// （img_1 … img_N，上限 MAX_SLOTS，与后端 gem_image_gallery.py 的 MAX_SLOTS 对齐），
// 可分别拉线连到不同下游节点（如 Image Compare A/B），同一个槽原生支持一槽多连；
// 超出槽位上限的图片统一走 batch 批次槽。
//
// 外连圆点直接画在对应缩略图右上角：利用原生槽位预留的 `pos`（节点局部坐标）字段，
// 把 img 槽圆点定位到缩略图位置，命中测试、起拖、连线收尾全部走原生链路，不私摸
// 拉线内部状态机。空位槽圆点藏到节点外；末尾 batch/mask/filename/count 固定槽留在
// 右边缘。
//
// 状态持久化：文件夹名单存 `folders` widget（JSON 数组），随工作流保存 / 撤销 /
// API 调用；选中高亮只是面板本地状态，缩略图瓦片尺寸存 localStorage。
// 只问本包 /itsgemtools/image_gallery/* 路由，不依赖其它节点包。
// ============================================================

const NODE_NAME = "GemImageGallery";
const PANEL_WIDGET = "itsgem_gallery_panel";
const CSS_ID = "itsgem-image-gallery-css-v7";
const BRAND = "#c4a6ff"; // 淡紫：本包统一主题色
const BRAND_RGB = "196,166,255";
const BRAND_INK = "#2a1b45";
// overlay 连线配色（与圆点同系浅蓝；按类型兜底）
const WIRE_COLOR = "#64b5f6";
const ROUTE_BASE = "/itsgemtools/image_gallery";
const MIN_WIDTH = 320;
const MIN_HEIGHT = 220;
const WIDTH_PADDING = 15;
const WATCHED = ["source", "folders", "subfolders", "sort"];
const COLS_KEY = "itsgem_gallery_cols";
const COLS_MIN = 1;
const COLS_MAX = 3;
// 缩略图请求边长（列数决定格子大小，请求尺寸固定取清晰上限）
const THUMB_EDGE = 160;
// 与后端 gem_image_gallery.py 的 MAX_SLOTS 保持一致
const MAX_SLOTS = 24;

// 双语：优先取 i18n 扩展，未加载时回退英文
function T(zh, en) {
    return window.__ITSGEM_I18N ? window.__ITSGEM_I18N.t(zh, en) : en;
}

function ensureCss() {
    if (document.getElementById(CSS_ID)) return;
    const style = document.createElement("style");
    style.id = CSS_ID;
    style.textContent = `
.itsgem-ig{box-sizing:border-box;overflow:hidden;position:relative;display:flex;flex-direction:column;gap:6px;width:100%;height:100%;padding:2px 6px 6px;color:#e2dcf5;font:11px/1.3 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
.itsgem-ig-bar{flex:none;display:flex;align-items:center;gap:5px;min-height:22px;flex-wrap:wrap;}
.itsgem-ig-chips{display:flex;align-items:center;gap:4px;flex:1 1 auto;min-width:0;flex-wrap:wrap;}
.itsgem-ig-chips-label{flex:none;color:#8a82a0;font-size:10px;}
.itsgem-ig-chip{box-sizing:border-box;display:inline-flex;align-items:center;gap:4px;height:20px;padding:0 6px 0 8px;border:1px solid rgba(${BRAND_RGB},.5);border-radius:10px;background:rgba(${BRAND_RGB},.14);color:${BRAND};font:700 9.5px/18px "Segoe UI",sans-serif;max-width:150px;}
.itsgem-ig-chip span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.itsgem-ig-chip button{flex:none;width:14px;height:14px;padding:0;border:0;border-radius:50%;background:transparent;color:${BRAND};font:700 11px/14px "Segoe UI",sans-serif;cursor:pointer;}
.itsgem-ig-chip button:hover{background:rgba(${BRAND_RGB},.25);color:#fff;}
.itsgem-ig-chip.warn{border-color:#c98a2b;background:rgba(201,138,43,.16);color:#ffd9a0;}
.itsgem-ig-gap{flex:1 1 auto;}
.itsgem-ig-btn{flex:none;box-sizing:border-box;height:22px;padding:0 8px;border:1px solid #2c2a38;border-radius:5px;background:#14111c;color:#cdc3e6;font:700 10px/20px "Segoe UI",sans-serif;letter-spacing:.03em;cursor:pointer;}
.itsgem-ig-btn:hover{color:#fff;border-color:${BRAND};}
.itsgem-ig-btn.icon{padding:0 7px;font-size:13px;line-height:18px;}
.itsgem-ig-btn.primary{border-color:${BRAND};background:rgba(${BRAND_RGB},.16);color:#f2ecff;}
.itsgem-ig-btn.primary:hover{background:${BRAND};color:${BRAND_INK};}
.itsgem-ig-status{flex:none;color:#9a90b0;font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.itsgem-ig-grid{flex:none;box-sizing:border-box;display:grid;grid-template-columns:repeat(var(--cols,3),1fr);grid-auto-rows:max-content;align-content:start;gap:7px;padding:6px;border:1px solid rgba(${BRAND_RGB},.22);border-radius:6px;background:#0d0b14;}
.itsgem-ig-cell{display:flex;flex-direction:column;gap:3px;min-width:0;padding:0;border:0;background:transparent;cursor:pointer;text-align:left;font:inherit;}
.itsgem-ig-thumb{position:relative;box-sizing:border-box;aspect-ratio:1;overflow:hidden;border:1px solid #262233;border-radius:5px;background:#1b1826;}
.itsgem-ig-thumb img{display:block;width:100%;height:100%;object-fit:cover;opacity:.55;transition:opacity .12s;}
.itsgem-ig-cell:hover .itsgem-ig-thumb img{opacity:.9;}
.itsgem-ig-cell.sel .itsgem-ig-thumb{border-color:rgba(${BRAND_RGB},.9);outline:2px solid ${BRAND};outline-offset:-2px;}
.itsgem-ig-cell.sel .itsgem-ig-thumb img{opacity:1;}
.itsgem-ig-dot{position:absolute;top:4px;right:4px;width:11px;height:11px;border-radius:50%;background:#64b5f6;border:2px solid #0d0b14;box-shadow:0 0 0 1px rgba(255,255,255,.3);pointer-events:none;}
/* 出线覆盖层：独立 2D canvas 浮在 DOM 面板之上，用原生 ds 变换在图坐标系绘制，
   与原生 canvas 连线同一坐标系，节点内 / 外段在边缘自然衔接；不拦截指针 */
.itsgem-ig-wire-canvas{position:absolute;inset:0;width:100%;height:100%;z-index:10;pointer-events:none;display:block;}
.itsgem-ig-badge{position:absolute;top:3px;left:3px;display:none;min-width:15px;padding:0 4px;border-radius:8px;background:${BRAND};color:${BRAND_INK};font:700 9.5px/15px "Segoe UI",sans-serif;text-align:center;}
.itsgem-ig-cell.sel .itsgem-ig-badge{display:block;}
.itsgem-ig-name{font:9px/1.25 "Segoe UI",sans-serif;color:#b9b0d6;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.itsgem-ig-cell.sel .itsgem-ig-name{color:#f2ecff;}
.itsgem-ig-note{grid-column:1/-1;align-self:center;padding:22px 12px;color:#9a90b0;font-size:11.5px;line-height:1.45;text-align:center;}
.itsgem-ig-browse{position:fixed;z-index:10000;box-sizing:border-box;display:flex;flex-direction:column;width:270px;max-height:330px;border:1px solid rgba(${BRAND_RGB},.5);border-radius:8px;background:#12101a;box-shadow:0 12px 32px rgba(0,0,0,.6);color:#e2dcf5;font:11.5px/1.3 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
.itsgem-ig-browse-path{flex:none;padding:8px 10px 6px;border-bottom:1px solid #211d2e;color:#8a82a0;font:10.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;overflow-wrap:anywhere;}
.itsgem-ig-browse-path b{color:#f0ebfb;font-weight:600;}
.itsgem-ig-browse-list{flex:1 1 auto;min-height:40px;overflow-y:auto;padding:4px;scrollbar-width:thin;}
.itsgem-ig-browse-row{display:block;width:100%;box-sizing:border-box;padding:5px 8px;border:0;border-radius:5px;background:transparent;color:#e2dcf5;font:inherit;text-align:left;cursor:pointer;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.itsgem-ig-browse-row:hover{background:rgba(${BRAND_RGB},.16);color:#fff;}
.itsgem-ig-browse-row.up{color:#9a90b0;}
.itsgem-ig-browse-none{padding:8px;color:#8a82a0;}
.itsgem-ig-browse-foot{flex:none;display:flex;gap:6px;justify-content:flex-end;padding:6px 8px;border-top:1px solid #211d2e;}
.itsgem-ig-browse-foot .use{background:${BRAND};border-color:${BRAND};color:${BRAND_INK};}
`;
    document.head.appendChild(style);
}

function el(tag, className = "", text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
}

function query(params) {
    return Object.entries(params)
        .filter(([, value]) => value !== undefined && value !== null && value !== "")
        .map(([key, value]) => `${encodeURIComponent(key)}=${encodeURIComponent(String(value))}`)
        .join("&");
}

function listAddress(shown) {
    return `${ROUTE_BASE}/list?${query({
        source: shown.source,
        folders: JSON.stringify(shown.folders),
        subfolders: shown.subfolders ? 1 : 0,
        sort: shown.sort,
    })}`;
}

function foldersAddress(shown, folder) {
    return `${ROUTE_BASE}/folders?${query({ source: shown.source, folder })}`;
}

function thumbAddress(shown, item, size) {
    return `${ROUTE_BASE}/thumb?${query({ source: shown.source, folder: item.folder, name: item.name, v: item.v, size })}`;
}

// ---------- widget 读写 ----------
function widgetOf(node, name) {
    return node.widgets?.find((widget) => widget?.name === name) ?? null;
}

function parseFolders(text) {
    const raw = String(text ?? "").trim();
    if (!raw) return [];
    try {
        const value = JSON.parse(raw);
        const arr = Array.isArray(value) ? value : [value];
        return [...new Set(arr.map((item) => String(item).replaceAll("\\", "/").trim()))];
    } catch {
        return [];
    }
}

function settings(node) {
    const value = (name, fallback) => widgetOf(node, name)?.value ?? fallback;
    return {
        source: String(value("source", "input")),
        folders: parseFolders(value("folders", "[]")),
        subfolders: Boolean(value("subfolders", false)),
        sort: String(value("sort", "name")),
    };
}

function commitWidgetValue(node, widget, value) {
    const previous = widget.value;
    widget.value = value;
    widget.callback?.(value, app.canvas, node);
    node.onWidgetChanged?.(widget.name, value, previous, widget);
}

function write(node, name, value) {
    const widget = widgetOf(node, name);
    if (!widget || widget.value === value) return false;
    commitWidgetValue(node, widget, value);
    return true;
}

function writeFolders(node, folders) {
    write(node, "folders", JSON.stringify(folders));
}

// 别家节点包也在补同一批原型方法，永远 chain，不要直接赋值。
function chainCallback(proto, name, fn) {
    const prior = proto[name];
    proto[name] = function (...args) {
        const result = prior?.apply(this, args);
        fn.apply(this, args);
        return result;
    };
}

function keepDomWidgetWidthAuto(widget) {
    if (!widget) return widget;
    try {
        Object.defineProperty(widget, "width", {
            get() { return undefined; },
            set() { /* 忽略种下的固定宽度 */ },
            configurable: true,
        });
    } catch (e) { /* 冻结的 widget 保持原行为 */ }
    return widget;
}

// 面板吃掉节点多出来的高度：删掉 computeSize，用 computeLayoutSize 参与剩余高度分配。
function fillNodeHeight(widget, { minWidth = 0, minHeight = 0, minNodeSize } = {}) {
    if (!widget) return widget;
    delete widget.computeSize;
    widget.computeLayoutSize = () => ({ minWidth: Math.max(0, minWidth - WIDTH_PADDING), minHeight });
    widget.options ??= {};
    if (minNodeSize) widget.options.minNodeSize = minNodeSize;
    return widget;
}

// 本节点前 MAX_SLOTS 个 img 槽用 `pos` 定位到缩略图上，并不沿右边缘竖排；但原生
// computeSize 会按 outputs.length 逐个预留 NODE_SLOT_HEIGHT 的竖排槽高，28 个输出槽
// 会把节点撑出几千像素，面板被顶到可视区外。这里在实例级覆写 computeSize：高度只按
// 标题栏 + 各可见 widget 累加，宽度取原生结果与最小宽度的较大值，不再按输出槽竖排计数。
// 面板不滚动、3 列全铺开：节点高度按标题栏 + 工具条 + 状态行 + 网格内容总高自适应，
// 不再给网格留固定视口高度。
function measurePanelHeight(state) {
    const node = state.node;
    const gridH = state.grid?.scrollHeight || MIN_HEIGHT;
    const barH = state.bar?.offsetHeight || 22;
    const statusH = state.status?.offsetHeight || 16;
    const gap = 12;
    const height = 26 + barH + statusH + gridH + gap;
    return [Math.max(node.size[0], MIN_WIDTH), Math.max(height, MIN_HEIGHT)];
}

function fitPanelHeight(state) {
    if (!state?.alive) return;
    const [width, height] = measurePanelHeight(state);
    const cur = state.node.size;
    if (Math.abs(cur[1] - height) < 2 && Math.abs(cur[0] - width) < 2) return;
    state.node.setSize?.([width, height]);
}

function fitNodeSize(node) {
    if (!node || node.__itsgemSizeWrapped) return;
    node.__itsgemSizeWrapped = true;
    const origCompute = typeof node.computeSize === "function" ? node.computeSize.bind(node) : null;
    node.computeSize = function () {
        const st = this.__itsgemGallery;
        if (st && st.grid) return measurePanelHeight(st);
        const base = origCompute ? origCompute() : [MIN_WIDTH, MIN_HEIGHT];
        let width = base[0];
        let height = 26; // 标题栏
        for (const widget of this.widgets || []) {
            if (typeof this.isWidgetRowVisible === "function" && !this.isWidgetRowVisible(widget)) continue;
            let rowHeight;
            if (widget.computeLayoutSize) {
                const ls = widget.computeLayoutSize(this);
                rowHeight = ls.minHeight + 4;
                if (ls.minWidth) width = Math.max(width, ls.minWidth);
            } else if (widget.computeSize) {
                rowHeight = widget.computeSize(width)[1] + 4;
            } else {
                rowHeight = 28;
            }
            height += rowHeight;
        }
        return [Math.max(width, MIN_WIDTH), Math.max(height + 8, MIN_HEIGHT)];
    };
}

// 前 MAX_SLOTS 个 img 槽把圆点定位到面板缩略图上（slot.pos 落在网格滚动区内，
// Y 可能很大）。原生 arrange() 会先 _measureSlots 算出所有槽位包围盒，再把包围盒
// 底部的局部 Y 作为 widget 起始位置传给 _arrangeWidgets。这些定位槽不沿右边缘
// 竖排，本就不该参与节点边缘槽位的布局；一旦计入，包围盒底部的大 Y 会把 widget
// 整列下推、节点被撑到几千像素（实测 2643 / 4256）。这里实例级把 widget 起始 Y
// 钳回标题栏之下；圆点坐标（slot.pos）本身只用于绘制与命中，不受影响。
function clampWidgetStart(node) {
    if (!node || node.__itsgemStartClamped) return;
    node.__itsgemStartClamped = true;
    const orig = typeof node._arrangeWidgets === "function" ? node._arrangeWidgets.bind(node) : null;
    node._arrangeWidgets = function (startY) {
        const floor = this.widgets_start_y ?? 26;
        return orig ? orig.call(this, floor) : undefined;
    };
}

let changeTimer = null;
function notifyChange() {
    if (changeTimer) clearTimeout(changeTimer);
    changeTimer = setTimeout(() => {
        changeTimer = null;
        try {
            const workflow = app?.extensionManager?.workflow?.activeWorkflow ?? app?.workflowManager?.activeWorkflow;
            const tracker = workflow?.changeTracker;
            if (!tracker) return;
            if (typeof tracker.captureCanvasState === "function") tracker.captureCanvasState();
            else tracker.checkState?.();
        } catch (e) { /* 尽力而为：写值本身已经成功 */ }
    }, 120);
}

function loadCols() {
    let cols = COLS_MAX;
    try { cols = Number(window.localStorage?.getItem?.(COLS_KEY)) || cols; } catch (e) { /* ignore */ }
    return Math.max(COLS_MIN, Math.min(COLS_MAX, cols));
}

function saveCols(cols) {
    try { window.localStorage?.setItem?.(COLS_KEY, String(cols)); } catch (e) { /* ignore */ }
}

// ---------- 输出槽：圆点贴到缩略图上 ----------
// 后端固定声明 MAX_SLOTS 个 img 槽 + 4 个固定槽，前端不增不删。原生槽位预留了
// `pos`（节点局部坐标）字段：设了 pos 的槽位圆点画在该坐标、不沿右边缘排列，命中
// 测试 / 起拖 / 连线收尾全部走原生链路。
// 换算与 adjustMouseEvent 对称：canvasX = (clientX - rect.left)/scale - offset，
// 局部坐标 = 图坐标 - node.pos。
function thumbLocalOrigin(node, thumbEl) {
    const canvas = app.canvas;
    const ds = canvas?.ds;
    if (!canvas?.canvas || !ds || !thumbEl?.isConnected) return null;
    const canvasRect = canvas.canvas.getBoundingClientRect();
    const r = thumbEl.getBoundingClientRect();
    return [
        (r.left - canvasRect.left) / ds.scale - ds.offset[0] - node.pos[0],
        (r.top - canvasRect.top) / ds.scale - ds.offset[1] - node.pos[1],
        r.width / ds.scale,
    ];
}

function syncSlots(state) {
    const node = state.node;
    if (!node.outputs) return;
    const ds = app.canvas?.ds;
    const radius = ds ? 7 / ds.scale : 7;
    state.slotPos = new Map();
    const shown = state.list.slice(0, MAX_SLOTS);
    for (let i = 0; i < MAX_SLOTS; i += 1) {
        const slot = node.outputs[i];
        if (!slot) continue;
        slot.type = "IMAGE";
        // 隐藏 img 槽右侧文字：renderingLabel 取 label || localized_name || name
        slot.label = "";
        slot.localized_name = "";
        slot.name = "";
        const picture = shown[i];
        const cell = picture ? state.cells.get(picture.key) : null;
        const thumb = cell?.querySelector?.(".itsgem-ig-thumb");
        const origin = thumb ? thumbLocalOrigin(node, thumb) : null;
        // 面板 3 列全铺开、不滚动，节点高度跟随内容撑高，所有缩略图都在节点内；
        // 有缩略图就把圆点贴到其右上角，空位槽藏到节点外。
        if (origin) {
            // 圆点中心落在缩略图右上角内侧
            const pos = [origin[0] + origin[2] - radius, origin[1] + radius];
            slot.pos = pos;
            state.slotPos.set(picture.key, pos);
        } else {
            // 空位槽：藏到节点外，不在右边缘露出
            slot.pos = [-200, -200];
        }
    }
    // 末尾固定槽 batch / mask / filename / count 全部不露出：圆点、文字与已挂出线一并隐藏。
    const fixedNames = ["batch", "mask", "filename", "count"];
    const hiddenFixed = new Set(["batch", "mask", "filename", "count"]);
    node.outputs.slice(MAX_SLOTS).forEach((slot, index) => {
        if (!slot) return;
        const name = slot.name || fixedNames[index];
        if (hiddenFixed.has(name)) {
            // 断开该槽已有出线，避免连线悬空留在节点边缘
            try { node.disconnectOutput?.(MAX_SLOTS + index); } catch (e) { /* 尽力而为 */ }
            slot.pos = [-200, -200];
            slot.label = "";
            slot.localized_name = "";
            slot.name = "";
        }
    });
    node.setDirtyCanvas?.(true, true);
    redrawWires(state);
}

// ---------- 出线覆盖层 ----------
// 原生连线画在主 canvas 上，本节点面板是不透明 DOM 覆盖层，节点内一段出线被盖住。
// 这里在主 canvas 同级叠一层透明 2D canvas（pointer-events:none），复用原生 ds 变换，
// 在图坐标系把本节点出线（含拖拽中的临时预览线）整条画出来；坐标系与原生一致，
// 节点内 / 外段在节点边缘自然衔接，不再因 DOM 局部坐标错位而断裂。
function linkById(graph, id) {
    if (!graph?.links) return null;
    if (typeof graph.links.get === "function") return graph.links.get(id) ?? null;
    return graph.links[id] ?? null;
}

function oppositeDir(dir) {
    switch (dir) {
        case "left": return "right";
        case "right": return "left";
        case "up": return "down";
        case "down": return "up";
        default: return "none";
    }
}

function dirOffset(dir, t) {
    switch (dir) {
        case "left": return { x: -t, y: 0 };
        case "right": return { x: t, y: 0 };
        case "up": return { x: 0, y: -t };
        case "down": return { x: 0, y: t };
        default: return { x: 0, y: 0 };
    }
}

// 与原生 calculateControlPoints 对齐：距离 * 0.25，下限 30，按方向偏移
function controlPoints(s, e, sdir, edir) {
    const dist = Math.hypot(e[0] - s[0], e[1] - s[1]);
    const a = Math.max(30, dist * 0.25);
    const o1 = dirOffset(sdir, a);
    const o2 = dirOffset(edir, a);
    return [[s[0] + o1.x, s[1] + o1.y], [e[0] + o2.x, e[1] + o2.y]];
}

function pointInNode(node, p) {
    if (!p || !node.pos || !node.size) return false;
    return p.x >= node.pos[0] && p.x <= node.pos[0] + node.size[0]
        && p.y >= node.pos[1] && p.y <= node.pos[1] + node.size[1];
}

function ensureWireCanvas(state) {
    const main = app.canvas?.canvas;
    if (!main) return null;
    let cv = state.wireCanvas;
    if (!cv || !cv.isConnected) {
        cv = document.createElement("canvas");
        cv.className = "itsgem-ig-wire-canvas";
        main.parentElement?.appendChild(cv);
        state.wireCanvas = cv;
        cv._painted = false;
    }
    if (cv.width !== main.width || cv.height !== main.height) {
        cv.width = main.width;
        cv.height = main.height;
        cv._painted = false;
    }
    return cv;
}

function establishedSegments(state) {
    const node = state.node;
    const graph = app.graph;
    const segs = [];
    const seen = new Set();
    if (!graph || !node.outputs) return segs;
    node.outputs.forEach((slot, si) => {
        if (!slot || !slot.links) return;
        for (const id of Object.values(slot.links)) {
            const link = linkById(graph, id);
            if (!link) continue;
            const target = graph.getNodeById?.(link.target_id);
            if (!target) continue;
            let eOut, tOut;
            try {
                eOut = node.getConnectionPos(false, si, [0, 0]);
                tOut = target.getConnectionPos(true, link.target_slot, [0, 0]);
            } catch (e) { continue; }
            const key = `${si}:${id}:${link.target_id}:${link.target_slot}`;
            if (seen.has(key)) continue;
            seen.add(key);
            const [c1, c2] = controlPoints(eOut, tOut, "right", "left");
            segs.push({ p1: eOut, p2: tOut, c1, c2, color: null });
        }
    });
    return segs;
}

function draggingSegments(state) {
    const lc = app.canvas?.linkConnector;
    const segs = [];
    if (!lc?.isConnecting || !Array.isArray(lc.renderLinks)) return segs;
    for (const r of lc.renderLinks) {
        const fp = r.fixedPoint, dp = r.dragPoint;
        if (!fp || !dp) continue;
        // 只补画固定端落在本节点内的临时线（从本节点输出槽起拖）；其余由原生 canvas 负责
        if (!pointInNode(state.node, fp)) continue;
        const fromInput = !!r.fromInput;
        const s = fromInput ? [dp.x, dp.y] : [fp.x, fp.y];
        const e = fromInput ? [fp.x, fp.y] : [dp.x, dp.y];
        const sdir = fromInput ? (r.dragDirection || oppositeDir(r.fixedDirection)) : r.fixedDirection;
        const edir = fromInput ? r.fixedDirection : (r.dragDirection || oppositeDir(r.fixedDirection));
        const [c1, c2] = controlPoints(s, e, sdir || "right", edir || "left");
        segs.push({ p1: s, p2: e, c1, c2, color: r.color || null });
    }
    return segs;
}

function drawSeg(ctx, seg) {
    ctx.beginPath();
    ctx.moveTo(seg.p1[0], seg.p1[1]);
    ctx.bezierCurveTo(seg.c1[0], seg.c1[1], seg.c2[0], seg.c2[1], seg.p2[0], seg.p2[1]);
    ctx.strokeStyle = "rgba(0,0,0,0.5)";
    ctx.lineWidth = 3.5;
    ctx.lineCap = "round";
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(seg.p1[0], seg.p1[1]);
    ctx.bezierCurveTo(seg.c1[0], seg.c1[1], seg.c2[0], seg.c2[1], seg.p2[0], seg.p2[1]);
    ctx.strokeStyle = seg.color || WIRE_COLOR;
    ctx.lineWidth = 2;
    ctx.lineCap = "round";
    ctx.stroke();
}

function redrawWires(state) {
    if (!state.alive) return;
    const cv = ensureWireCanvas(state);
    const ds = app.canvas?.ds;
    if (!cv || !ds) return;
    const segs = [...establishedSegments(state), ...draggingSegments(state)];
    const sig = segs.map((s) =>
        `${Math.round(s.p1[0])},${Math.round(s.p1[1])},${Math.round(s.p2[0])},${Math.round(s.p2[1])},${s.color || ""}`
    ).join("|");
    if (state.wireSig === sig && cv._painted) return;
    state.wireSig = sig;

    const ctx = cv.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ds.toCanvasContext(ctx);
    // 只补画被 DOM 面板盖住的节点内段；节点外段完全交给原生 canvas，
    // 两段共用同一条贝塞尔、同一槽位起点，在节点边缘自然衔接，不重复描外段形成双线。
    const node = state.node;
    ctx.save();
    ctx.beginPath();
    ctx.rect(node.pos[0], node.pos[1], node.size[0], node.size[1]);
    ctx.clip();
    for (const seg of segs) drawSeg(ctx, seg);
    ctx.restore();
    cv._painted = true;
}

// 节点局部坐标 → 屏幕 client 坐标（与 thumbLocalOrigin / adjustMouseEvent 对称换算）
function localToScreen(node, local) {
    const canvas = app.canvas?.canvas;
    const ds = app.canvas?.ds;
    if (!canvas || !ds) return null;
    const rect = canvas.getBoundingClientRect();
    const cx = local[0] + node.pos[0];
    const cy = local[1] + node.pos[1];
    return [
        rect.left + (cx + ds.offset[0]) * ds.scale,
        rect.top + (cy + ds.offset[1]) * ds.scale,
    ];
}

// DOM 覆盖层会截获指针事件；命中圆点热区时把事件重新派发给 canvas，
// 起拖 / 连线收尾仍由原生链路处理（参照原生图像 widget 的 forwardEventToCanvas）。
function forwardToCanvas(event) {
    const canvas = app.canvas?.canvas;
    if (!canvas) return false;
    event.preventDefault();
    event.stopPropagation();
    if (event instanceof PointerEvent) canvas.dispatchEvent(new PointerEvent(event.type, event));
    else canvas.dispatchEvent(new MouseEvent(event.type, event));
    return true;
}

// ---------- 文件夹浏览弹窗 ----------
let openBrowse = null;

function closeBrowse() {
    if (!openBrowse) return;
    openBrowse.abort.abort();
    openBrowse.root.remove();
    openBrowse = null;
}

async function showBrowse(state, anchor) {
    closeBrowse();
    const abort = new AbortController();
    const root = el("div", "itsgem-ig-browse");
    const path = el("div", "itsgem-ig-browse-path");
    const list = el("div", "itsgem-ig-browse-list");
    const foot = el("div", "itsgem-ig-browse-foot");
    const cancel = el("button", "itsgem-ig-btn", T("取消", "Cancel"));
    const use = el("button", "itsgem-ig-btn use", T("添加此文件夹", "Add folder"));
    cancel.type = "button"; use.type = "button";
    foot.append(cancel, use);
    root.append(path, list, foot);

    let current = "";

    const render = async () => {
        const shown = settings(state.node);
        path.innerHTML = "";
        path.append(T("当前位置", "Location"), ": ", el("b", "", current || T("根目录", "root")));
        list.replaceChildren();
        try {
            const response = await api.fetchApi(api.apiURL(foldersAddress(shown, current)));
            const data = await response.json().catch(() => ({}));
            if (!root.isConnected) return;
            const folders = Array.isArray(data?.folders) ? data.folders : [];
            if (current) {
                const up = el("button", "itsgem-ig-browse-row up", T("↑ 上一层", "↑ up"));
                up.type = "button";
                up.addEventListener("click", () => { current = current.split("/").slice(0, -1).join("/"); render(); });
                list.append(up);
            }
            for (const name of folders) {
                const row = el("button", "itsgem-ig-browse-row", name);
                row.type = "button"; row.title = name;
                row.addEventListener("click", () => { current = current ? `${current}/${name}` : name; render(); });
                list.append(row);
            }
            if (!folders.length && !current) list.append(el("div", "itsgem-ig-browse-none", T("根目录下没有子文件夹。", "No subfolders at the root.")));
        } catch {
            list.replaceChildren(el("div", "itsgem-ig-browse-none", T("目录读不了。", "Folders cannot be read.")));
        }
    };

    use.addEventListener("click", () => {
        const now = settings(state.node);
        if (current && !now.folders.includes(current)) {
            writeFolders(state.node, [...now.folders, current]);
            notifyChange();
        }
        closeBrowse();
        state.refresh();
    });
    cancel.addEventListener("click", closeBrowse);
    document.body.append(root);
    const BROWSE_W = 270;
    // 优先向下展开；下方放不下且上方有空间时翻到触发按钮上方，避免浮层压住
    // Add 按钮导致第二次点击点不到、弹窗打不开；上下都不足时再钳回视口内。
    const place = () => {
        const box = (anchor ?? state.root).getBoundingClientRect();
        const H = root.offsetHeight || 330;
        const gap = 4;
        const left = Math.max(8, Math.min(window.innerWidth - BROWSE_W - 8, box.left));
        const down = box.bottom + gap;
        let top;
        if (down + H <= window.innerHeight - 8) {
            top = down;
        } else if (box.top - gap - H >= 8) {
            top = box.top - gap - H;
        } else {
            top = Math.max(8, Math.min(window.innerHeight - H - 8, down));
        }
        root.style.left = `${left}px`;
        root.style.top = `${top}px`;
    };
    place();
    window.addEventListener("pointerdown", (event) => { if (!root.contains(event.target)) closeBrowse(); }, { capture: true, signal: abort.signal });
    window.addEventListener("keydown", (event) => { if (event.key === "Escape") closeBrowse(); }, { capture: true, signal: abort.signal });
    root.addEventListener("wheel", (event) => event.stopPropagation(), { signal: abort.signal });
    openBrowse = { root, abort };
    await render();
    place();
}

// ---------- 瓦片 ----------
function cellFor(state, picture) {
    const cell = el("button", "itsgem-ig-cell");
    cell.type = "button";
    cell.dataset.key = picture.key;
    cell.title = picture.key;
    const thumb = el("div", "itsgem-ig-thumb");
    const img = el("img");
    img.alt = "";
    img.decoding = "async";
    img.draggable = false;
    img.dataset.src = api.apiURL(thumbAddress(state.shown, picture, THUMB_EDGE));
    const badge = el("span", "itsgem-ig-badge");
    const dot = el("span", "itsgem-ig-dot");
    thumb.append(img, badge, dot);
    const name = el("div", "itsgem-ig-name", picture.name);
    cell.append(thumb, name);
    state.watcher?.observe(cell);
    return cell;
}

function rebuild(state) {
    state.watcher?.disconnect();
    state.grid.replaceChildren();
    state.cells = new Map();
    const hint = (text) => state.grid.append(el("div", "itsgem-ig-note", text));
    if (state.error) {
        hint(state.error);
    } else if (!state.list.length) {
        hint(state.busy ? T("正在读取文件夹…", "Looking in the folder...")
            : T("还没有图片。点「添加文件夹」选择 ComfyUI input / output 里的目录。",
                "No pictures yet. Press Add folder to pick a directory inside ComfyUI's input / output."));
    } else {
        for (const picture of state.list) {
            const cell = cellFor(state, picture);
            state.cells.set(picture.key, cell);
            state.grid.append(cell);
        }
    }
    paint(state);
    syncSlots(state);
    // DOM 刚插入 / 列数刚切换时布局可能未稳定，连续两帧再校准圆点坐标与节点高度
    requestAnimationFrame(() => {
        if (!state.alive) return;
        syncSlots(state);
        fitPanelHeight(state);
        requestAnimationFrame(() => {
            if (!state.alive) return;
            syncSlots(state);
            fitPanelHeight(state);
        });
    });
    // 列宽 / 行高异步稳定后再兜底量一次高度（grid 自身 box 被节点固定，内容溢出不会触发 ResizeObserver）
    setTimeout(() => {
        if (!state.alive) return;
        syncSlots(state);
        fitPanelHeight(state);
    }, 180);
}

function paint(state) {
    const order = new Map(state.list.map((picture, index) => [picture.key, index + 1]));
    for (const [key, cell] of state.cells) {
        const place = order.get(key) ?? 0;
        const selected = key === state.selectedKey;
        cell.classList.toggle("sel", selected);
        const badge = cell.querySelector(".itsgem-ig-badge");
        badge.textContent = place ? String(place) : "";
    }
    // chips
    state.chips.replaceChildren();
    const label = el("span", "itsgem-ig-chips-label", T("已添加文件夹", "Folders"));
    state.chips.append(label);
    if (!settings(state.node).folders.length) {
        const chip = el("span", "itsgem-ig-chip warn", T("根目录", "root"));
        state.chips.append(chip);
    }
    for (const folder of settings(state.node).folders) {
        const chip = el("span", "itsgem-ig-chip");
        const text = el("span", "", folder);
        text.title = folder;
        const remove = el("button", "", "×");
        remove.type = "button";
        remove.title = T("移除此文件夹", "Remove this folder");
        remove.addEventListener("click", () => {
            const current = settings(state.node).folders.filter((item) => item !== folder);
            writeFolders(state.node, current);
            notifyChange();
            state.refresh();
        });
        chip.append(text, remove);
        state.chips.append(chip);
    }
    // 状态行
    const total = state.list.length;
    let line;
    if (state.error) line = { text: T("文件夹读不了", "Folder cannot be read"), warn: true };
    else if (state.busy) line = { text: T("读取中…", "looking..."), warn: false };
    else if (!total) line = { text: T("共 0 张", "0 pictures"), warn: false };
    else if (total > MAX_SLOTS) line = { text: T(`共 ${total} 张 · 前 ${MAX_SLOTS} 张独立出线，其余走 batch`, `${total} pictures · first ${MAX_SLOTS} on their own slots, rest on batch`), warn: false };
    else line = { text: T(`共 ${total} 张 · 每张独立出线`, `${total} pictures · one slot each`), warn: false };
    state.status.textContent = line.text;
    state.status.classList.toggle("warn", line.warn);
    if (state.loadedLine) state.status.title = state.loadedLine;
}

async function refresh(state) {
    if (!state.alive) return;
    const now = settings(state.node);
    const token = ++state.token;
    state.busy = true;
    state.shown = { source: now.source, folders: now.folders, subfolders: now.subfolders, sort: now.sort };
    try {
        const response = await api.fetchApi(api.apiURL(listAddress(state.shown)));
        const data = await response.json().catch(() => ({}));
        if (token !== state.token || !state.alive) return;
        if (response.ok) {
            state.list = Array.isArray(data.pictures) ? data.pictures : [];
            state.error = "";
            if (state.selectedKey && !state.list.some((p) => p.key === state.selectedKey)) {
                state.selectedKey = state.list[0]?.key ?? null;
            }
        } else {
            state.list = [];
            state.error = String(data?.error ?? T("这个文件夹读不了。", "This folder cannot be read."))
                .replace(/^Image Gallery \(ItsGemTools\):?\s*/, "");
        }
    } catch {
        if (token !== state.token || !state.alive) return;
        state.list = [];
        state.error = T("文件夹没加载出来，点刷新再试一次。", "The folder did not load. Press reload to try again.");
    }
    state.busy = false;
    rebuild(state);
}

function scheduleRefresh(state, delay = 160) {
    clearTimeout(state.timer);
    state.timer = setTimeout(() => refresh(state), delay);
}

function selectPicture(state, key) {
    state.selectedKey = key;
    paint(state);
}

// ---------- 面板 ----------
function buildPanel(node) {
    if (node.__itsgemGallery) return node.__itsgemGallery;
    ensureCss();
    const root = el("div", "itsgem-ig");
    const bar = el("div", "itsgem-ig-bar");
    const chips = el("div", "itsgem-ig-chips");
    const zoomOut = el("button", "itsgem-ig-btn icon", "−");
    const zoomIn = el("button", "itsgem-ig-btn icon", "+");
    const add = el("button", "itsgem-ig-btn primary", T("添加文件夹", "Add folder"));
    const reload = el("button", "itsgem-ig-btn icon", "↻");
    const status = el("span", "itsgem-ig-status");
    for (const button of [zoomOut, zoomIn, add, reload]) button.type = "button";
    zoomOut.title = T("减少列数", "Fewer columns");
    zoomIn.title = T("增加列数", "More columns");
    add.title = T("从 ComfyUI input / output 目录树添加一个文件夹。", "Add a folder from ComfyUI's input / output tree.");
    reload.title = T("重新读取文件夹。", "Look in the folders again.");
    bar.append(chips, el("span", "itsgem-ig-gap"), zoomOut, zoomIn, add, reload);
    const grid = el("div", "itsgem-ig-grid");
    root.append(bar, status, grid);

    const widget = node.addDOMWidget(PANEL_WIDGET, "itsgem_gallery", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => MIN_HEIGHT,
    });
    widget.serialize = false;
    keepDomWidgetWidthAuto(widget);
    fillNodeHeight(widget, { minWidth: MIN_WIDTH, minHeight: MIN_HEIGHT, minNodeSize: [MIN_WIDTH, 90] });
    fitNodeSize(node);
    clampWidgetStart(node);

    const abort = new AbortController();
    const state = node.__itsgemGallery = {
        node, root, widget, bar, chips, grid, wireCanvas: null, add, reload, zoomOut, zoomIn, status, abort,
        alive: true, list: [], cells: new Map(), slotPos: new Map(), selectedKey: null,
        shown: { source: "input", folders: [], subfolders: false, sort: "name" },
        token: 0, timer: null, busy: true, error: "", loadedLine: "", cols: loadCols(),
        resizeObserver: null, wireSig: "", wireRaf: 0,
    };
    root.style.setProperty("--cols", String(state.cols));

    state.watcher = typeof IntersectionObserver === "function"
        ? new IntersectionObserver((entries) => {
            for (const entry of entries) {
                if (!entry.isIntersecting) continue;
                const img = entry.target.querySelector("img");
                if (img?.dataset?.src) { img.src = img.dataset.src; delete img.dataset.src; }
                state.watcher.unobserve(entry.target);
            }
        }, { root: grid, rootMargin: "160px" })
        : null;

    // 网格尺寸变化（列数切换、缩略图加载、窗口缩放）后重算节点高度与圆点坐标
    if (typeof ResizeObserver === "function") {
        state.resizeObserver = new ResizeObserver(() => {
            if (!state.alive) return;
            fitPanelHeight(state);
            syncSlots(state);
            redrawWires(state);
        });
        state.resizeObserver.observe(grid);
    }

    // 兜底帧循环：节点拖动、目标节点移动、画布平移缩放都会改变出线局部几何，
    // redrawWires 内部带签名缓存，几何未变时直接返回，不重复绘制。
    const wireLoop = () => {
        if (!state.alive) return;
        try { redrawWires(state); } catch (err) { /* 单帧异常不阻断后续 RAF */ }
        state.wireRaf = requestAnimationFrame(wireLoop);
    };
    state.wireRaf = requestAnimationFrame(wireLoop);

    const signal = abort.signal;
    grid.addEventListener("click", (event) => {
        const cell = event.target.closest?.(".itsgem-ig-cell");
        if (!cell) return;
        selectPicture(state, cell.dataset.key);
    }, { signal });

    // 圆点热区：左键落在缩略图右上角圆点附近时，把指针事件转发给 canvas，
    // 由原生链路起拖拉线；其余位置保留面板自身的点选高亮。
    const HOT_RADIUS = 12;
    grid.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) return;
        const cell = event.target.closest?.(".itsgem-ig-cell");
        const local = cell && state.slotPos?.get(cell.dataset.key);
        if (!local) return;
        const screen = localToScreen(state.node, local);
        if (!screen) return;
        const dx = event.clientX - screen[0];
        const dy = event.clientY - screen[1];
        if (dx * dx + dy * dy <= HOT_RADIUS * HOT_RADIUS) forwardToCanvas(event);
    }, { signal });

    // 窗口尺寸变化时缩略图位置变化，重算槽位圆点坐标
    let slotRaf = 0;
    const relayoutSlots = () => {
        cancelAnimationFrame(slotRaf);
        slotRaf = requestAnimationFrame(() => { if (state.alive) syncSlots(state); });
    };
    window.addEventListener("resize", relayoutSlots, { signal });
    state.relayoutSlots = relayoutSlots;

    const applyCols = () => {
        root.style.setProperty("--cols", String(state.cols));
        saveCols(state.cols);
        rebuild(state);
    };
    zoomOut.addEventListener("click", () => {
        if (state.cols <= COLS_MIN) return;
        state.cols -= 1;
        applyCols();
    }, { signal });
    zoomIn.addEventListener("click", () => {
        if (state.cols >= COLS_MAX) return;
        state.cols += 1;
        applyCols();
    }, { signal });
    reload.addEventListener("click", () => refresh(state), { signal });
    add.addEventListener("click", () => showBrowse(state, add), { signal });

    // 设置变化：重读列表，或只刷新选中态 / chips
    for (const name of WATCHED) {
        const target = widgetOf(node, name);
        if (!target) continue;
        chainCallback(target, "callback", () => {
            if (!state.alive) return;
            const now = settings(node);
            const key = `${now.source}|${now.folders.join("/")}|${now.subfolders}|${now.sort}`;
            if (key === state.key) { paint(state); return; }
            state.key = key;
            state.busy = true;
            paint(state);
            scheduleRefresh(state);
        });
    }

    state.refresh = () => refresh(state);

    const now = settings(node);
    state.key = `${now.source}|${now.folders.join("/")}|${now.subfolders}|${now.sort}`;
    rebuild(state);
    scheduleRefresh(state, 60);

    chainCallback(node, "onAdded", () => {
        if (state.sized) return;
        state.sized = true;
        // 新节点按 computeSize 收敛高度（面板 widget 再吃掉节点多余的高度）；
        // 恢复出图的节点在 onConfigure 里已置 sized，保留其保存的尺寸。
        const cs = node.computeSize?.();
        if (cs && Number.isFinite(cs[1])) {
            node.setSize?.([Math.max(node.size[0], cs[0], MIN_WIDTH), cs[1]]);
        }
    });

    window.addEventListener("itsgem-lang-change", () => {
        if (!state.alive) return;
        add.textContent = T("添加文件夹", "Add folder");
        rebuild(state);
    }, { signal });

    return state;
}

app.registerExtension({
    name: "ItsGemTools.ImageGallery",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_NAME) return;
        chainCallback(nodeType.prototype, "onNodeCreated", function () {
            buildPanel(this);
        });
        chainCallback(nodeType.prototype, "onConfigure", function (info) {
            const state = buildPanel(this);
            if (info?.size) state.sized = true;
            queueMicrotask(() => scheduleRefresh(state, 30));
        });
        chainCallback(nodeType.prototype, "onExecuted", function (output) {
            const state = this.__itsgemGallery;
            const note = output?.itsgemtools_image_gallery?.[0];
            if (!state?.alive || !note) return;
            const total = Number(note.count) || 0;
            state.loadedLine = total
                ? T(`上一次运行输出 ${total} 张。`, `Last run output ${total} pictures.`)
                : "";
            paint(state);
        });
        chainCallback(nodeType.prototype, "onConnectionsChange", function () {
            const state = this.__itsgemGallery;
            if (!state?.alive) return;
            requestAnimationFrame(() => { if (state.alive) redrawWires(state); });
        });
        chainCallback(nodeType.prototype, "onRemoved", function () {
            const state = this.__itsgemGallery;
            if (!state) return;
            state.alive = false;
            clearTimeout(state.timer);
            cancelAnimationFrame(state.wireRaf);
            state.watcher?.disconnect();
            state.resizeObserver?.disconnect();
            state.wireCanvas?.remove();
            state.wireCanvas = null;
            state.abort.abort();
            closeBrowse();
            this.__itsgemGallery = null;
        });
    },
    nodeCreated(node) {
        if (node?.comfyClass === NODE_NAME || node?.type === NODE_NAME) buildPanel(node);
    },
});
