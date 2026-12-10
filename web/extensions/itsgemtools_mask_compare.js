import { api } from "../../../scripts/api.js";
import { app } from "../../../scripts/app.js";

// ============================================================
// ItsGemTools Mask Compare A/B 面板
// 与 Image Compare A/B（itsgemtools_compare.js）同一套交互：SLIDE 滑动对比 / A-B 切换。
// 差别在遮罩没有颜色，所以 A 染淡紫、B 染青绿（alpha 就是遮罩值，羽化软边仍读得出过渡），
// 底部标题栏额外给出各自尺寸 / 覆盖率与两张遮罩的 IoU。
// 本文件自包含：样式、布局、事件转发全部独立，不依赖 compare 扩展是否加载。
// ============================================================

const NODE_NAME = "ItsGemMaskCompare";
const PANEL_WIDGET = "itsgem_mask_compare_panel";
const CAPTION_HEIGHT = 24;
const PANEL_MIN_HEIGHT = 144 + CAPTION_HEIGHT;
const WIDGET_FRAME = 20;
const BADGE_WIDTH = 22;
const BRAND = "#c4a6ff"; // 淡紫（本包统一主题色）
// 与后端 gem_mask_compare.py 的 TINT_A / TINT_B 保持一致
const TINT_A = "#c4a6ff";
const TINT_B = "#56e0c8";
const CSS_ID = "itsgem-maskcmp-ui-v1";

// 双语：优先取 i18n 扩展，未加载时回退英文
function T(zh, en) {
    return window.__ITSGEM_I18N ? window.__ITSGEM_I18N.t(zh, en) : en;
}

function responsivePreviewHeight(widthValue, minimum = 112, maximum = 420) {
    const width = Math.max(0, Number(widthValue) || 0);
    const scaled = Math.round(Math.max(0, width - 12) * 9 / 16);
    return Math.max(minimum, Math.min(maximum, scaled));
}
const DEFAULT_NODE_SIZE = [
    420,
    responsivePreviewHeight(420, 132, 520) + 12 + CAPTION_HEIGHT + 60,
];

// ---------- 纯逻辑 ----------
const COMPARE_MODES = ["slide", "toggle"];

function normalizeCompareMode(value) {
    return COMPARE_MODES.includes(value) ? value : COMPARE_MODES[0];
}

function clipFraction(pointerX, rectLeft, rectWidth) {
    const width = Number(rectWidth);
    if (!Number.isFinite(width) || width <= 0) return 0;
    const fraction = (Number(pointerX) - Number(rectLeft)) / width;
    if (!Number.isFinite(fraction)) return 0;
    return Math.max(0, Math.min(1, fraction));
}

function slideFraction(pointerX, rectLeft, rectWidth, leaving = false) {
    const fraction = clipFraction(pointerX, rectLeft, rectWidth);
    if (leaving) return fraction < 0.5 ? 0 : 1;
    if (fraction <= 0.06) return 0;
    if (fraction >= 0.94) return 1;
    return fraction;
}

function compareClip(fraction) {
    const value = Number(fraction);
    const clamped = Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
    return {
        clipPath: `inset(0 ${((1 - clamped) * 100).toFixed(2)}% 0 0)`,
        seamLeft: `${(clamped * 100).toFixed(2)}%`,
        seamVisible: clamped > 0 && clamped < 1,
    };
}

function compareBadges(fraction, stageWidth, badgeWidth = BADGE_WIDTH, gap = 5) {
    const width = Number(stageWidth);
    const value = Number(fraction);
    if (!Number.isFinite(width) || width <= 0) return { a: null, b: null };
    const clamped = Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
    const centred = Math.round((width - badgeWidth) / 2);
    if (clamped <= 0) return { a: null, b: centred };
    if (clamped >= 1) return { a: centred, b: null };
    const seam = clamped * width;
    const a = Math.round(seam - gap - badgeWidth);
    const b = Math.round(seam + gap);
    return { a: a >= 4 ? a : null, b: b + badgeWidth <= width - 4 ? b : null };
}

function findMaskPreviews(message) {
    const a = message?.a_masks?.[0] ?? null;
    const b = message?.b_masks?.[0] ?? null;
    return a?.filename && b?.filename ? { a, b } : null;
}

function findMaskStats(message) {
    const stats = message?.mask_stats?.[0] ?? null;
    return stats?.a && stats?.b ? stats : null;
}

function percent(value) {
    const num = Number(value);
    if (!Number.isFinite(num)) return "—";
    return `${(num * 100).toFixed(1)}%`;
}

// 底部标题栏：尺寸 + 覆盖率 + IoU。两张遮罩尺寸一致时只写一次尺寸，别重复。
function statsCaption(stats) {
    if (!stats) return "";
    const a = stats.a;
    const b = stats.b;
    const sameSize = a.width === b.width && a.height === b.height;
    const parts = [];
    parts.push(sameSize ? `${a.width}×${a.height}` : `A ${a.width}×${a.height} · B ${b.width}×${b.height}`);
    parts.push(`A ${T("覆盖", "cover")} ${percent(a.coverage)}`);
    parts.push(`B ${T("覆盖", "cover")} ${percent(b.coverage)}`);
    if (typeof stats.iou === "number") parts.push(`IoU ${percent(stats.iou)}`);
    else parts.push(T("IoU 需同尺寸", "IoU needs equal size"));
    return parts.join(" · ");
}

// ---------- 小工具 ----------
function outputKey(node, root = null) {
    if (!node || node.id === null || node.id === undefined) return null;
    const graph = node.graph;
    return graph && root && graph !== root && graph.id ? `${graph.id}:${node.id}` : String(node.id);
}

function chainCallback(proto, hook, fn) {
    const orig = proto[hook];
    proto[hook] = function (...args) {
        const r = orig ? orig.apply(this, args) : undefined;
        fn.apply(this, args);
        return r;
    };
}

function mediaViewQuery(metaValue, fallbackType = "temp") {
    const meta = typeof metaValue === "string" ? { filename: metaValue, type: fallbackType } : (metaValue || {});
    return new URLSearchParams({
        filename: String(meta.filename || ""),
        subfolder: String(meta.subfolder || ""),
        type: String(meta.type || fallbackType),
        t: String(Date.now()),
    }).toString();
}

function makeToolButton(label, title) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "itsgem-maskcmp-tool";
    button.textContent = label;
    button.title = title;
    return button;
}

// ---------- 面板高度/宽度联动（与 compare 面板同一机制） ----------
// computeSize 存在 -> 高度固定；computeLayoutSize 存在 -> 参与剩余高度分配。
// 所以删掉 computeSize，改声明最小尺寸，让 flex:1 的 stage 吃掉节点多出来的高度。
function fillNodeHeight(widget, { minWidth = 0, minHeight = 0, minNodeSize } = {}) {
    if (!widget) return widget;
    delete widget.computeSize;
    widget.computeLayoutSize = () => ({
        minWidth: Math.max(0, minWidth),
        minHeight,
    });
    widget.options ??= {};
    if (minNodeSize) widget.options.minNodeSize = minNodeSize;
    return widget;
}

function keepDomWidgetWidthAuto(widget) {
    if (!widget) return widget;
    try {
        Object.defineProperty(widget, "width", {
            get() { return undefined; },
            set() { /* 忽略前端种下的固定宽度 */ },
            configurable: true,
        });
    } catch (e) { /* 忽略 */ }
    return widget;
}

// ---------- CSS ----------
function ensureMaskCompareCss() {
    if (document.getElementById(CSS_ID)) return;
    const style = document.createElement("style");
    style.id = CSS_ID;
    style.textContent = `
.itsgem-maskcmp-root{box-sizing:border-box;width:100%;height:100%;display:flex;flex-direction:column;gap:6px;padding:2px 6px 6px;color:#d8eeee;font:11px/1.35 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;overflow:hidden;}
.itsgem-maskcmp-stage{position:relative;flex:1 1 auto;min-height:112px;overflow:hidden;border:1px solid rgba(196,166,255,.38);border-radius:6px;background-color:#0f0d16;box-shadow:inset 0 0 0 1px rgba(255,255,255,.025);touch-action:none;}
.itsgem-maskcmp-stage img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;user-select:none;-webkit-user-drag:none;}
.itsgem-maskcmp-stage.is-empty img{visibility:hidden;}
.itsgem-maskcmp-seam{position:absolute;top:0;bottom:0;z-index:2;width:1px;margin-left:-0.5px;background:${BRAND};box-shadow:0 0 4px rgba(196,166,255,.55);opacity:0;pointer-events:none;}
.itsgem-maskcmp-status{position:absolute;left:7px;top:7px;z-index:3;max-width:calc(100% - 112px);padding:3px 6px;border-radius:4px;background:rgba(0,0,0,.7);color:#b8d3d1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;pointer-events:none;backdrop-filter:blur(4px);}
.itsgem-maskcmp-status:empty{display:none;}
.itsgem-maskcmp-stage.is-empty .itsgem-maskcmp-status{left:50%;top:50%;max-width:82%;transform:translate(-50%,-50%);color:#78908e;text-align:center;white-space:normal;}
.itsgem-maskcmp-footer{display:flex;align-items:center;gap:8px;flex:none;height:${CAPTION_HEIGHT}px;}
.itsgem-maskcmp-tools{display:flex;gap:4px;flex:none;opacity:.9;}
.itsgem-maskcmp-tools:hover{opacity:1;}
.itsgem-maskcmp-identity{position:absolute;left:0;right:0;top:7px;height:22px;z-index:3;pointer-events:none;}
.itsgem-maskcmp-identity span{position:absolute;top:0;width:${BADGE_WIDTH}px;height:22px;border-radius:4px;background:rgba(0,0,0,.72);font-weight:700;text-align:center;line-height:22px;}
.itsgem-maskcmp-identity span[data-side="A"]{color:${TINT_A};box-shadow:inset 0 0 0 1px rgba(196,166,255,.45);}
.itsgem-maskcmp-identity span[data-side="B"]{color:${TINT_B};box-shadow:inset 0 0 0 1px rgba(86,224,200,.45);}
.itsgem-maskcmp-identity span[hidden]{display:none;}
.itsgem-maskcmp-stage.is-empty .itsgem-maskcmp-identity{display:none;}
.itsgem-maskcmp-caption{flex:1;min-width:0;height:${CAPTION_HEIGHT}px;overflow:hidden;color:#8ba3a1;font-size:10px;line-height:${CAPTION_HEIGHT}px;text-align:center;white-space:nowrap;text-overflow:ellipsis;}
.itsgem-maskcmp-tool{box-sizing:border-box;height:22px;min-width:24px;padding:0 6px;border:1px solid rgba(196,166,255,.55);border-radius:4px;background:rgba(0,0,0,.66);color:#e0d9f5;font:700 9px/20px "Segoe UI",sans-serif;cursor:pointer;}
.itsgem-maskcmp-tool:hover{border-color:${BRAND};color:#fff;background:rgba(80,55,150,.78);}
.itsgem-maskcmp-tool.active{border-color:${BRAND};color:${BRAND};box-shadow:0 0 7px rgba(196,166,255,.3);}
`;
    document.head.appendChild(style);
}

// ---------- 面板 ----------
function getMode(node) {
    node.properties ??= {};
    node.properties.itsgem_mask_compare_mode = normalizeCompareMode(node.properties.itsgem_mask_compare_mode);
    return node.properties.itsgem_mask_compare_mode;
}

function refreshLang(state) {
    if (!state) return;
    state.status.textContent = state.emptyText ?? "";
    state.slideButton.textContent = T("滑动", "SLIDE");
    state.slideButton.title = T("滑动：分割线跟随指针移动，逐步揭示 B 遮罩", "Slide: divider follows the pointer to reveal mask B");
    state.aButton.title = T("锁定预览 A（关闭滑动）", "Lock preview A (slide off)");
    state.bButton.title = T("锁定预览 B（关闭滑动）", "Lock preview B (slide off)");
    state.identity.title = state.seamVisible
        ? T("A 在分割线左侧 · B 在右侧", "A left of the seam · B right")
        : T(`显示 ${state.fraction === 0 ? "B" : "A"}`, `Showing ${state.fraction === 0 ? "B" : "A"}`);
}

function applyClip(state) {
    const { clipPath, seamLeft, seamVisible } = compareClip(state.fraction);
    state.imageA.style.clipPath = clipPath;
    state.seam.style.left = seamLeft;
    state.seam.style.opacity = seamVisible ? "1" : "0";
    state.seamVisible = seamVisible;
    const places = compareBadges(state.fraction, state.stage.clientWidth || 0);
    for (const [badge, left] of [[state.identityLeft, places.a], [state.identityRight, places.b]]) {
        badge.hidden = left == null;
        if (left != null) badge.style.left = `${left}px`;
    }
    refreshLang(state);
}

function setEmpty(state, text) {
    state.stage.classList.add("is-empty");
    state.emptyText = text;
    state.status.textContent = text;
    state.caption.textContent = "";
    state.caption.title = "";
}

function setReady(state) {
    state.stage.classList.remove("is-empty");
    state.emptyText = "";
    state.status.textContent = "";
    const text = statsCaption(state.stats);
    state.caption.textContent = text;
    state.caption.title = text;
}

function updateModeButtons(state) {
    const mode = getMode(state.node);
    state.slideButton.classList.toggle("active", mode === "slide");
    state.aButton.classList.toggle("active", mode === "toggle" && !state.showingB);
    state.bButton.classList.toggle("active", mode === "toggle" && state.showingB);
}

function applyToggle(state) {
    state.fraction = state.showingB ? 0 : 1;
    applyClip(state);
    updateModeButtons(state);
    state.node.setDirtyCanvas?.(true, true);
}

function loadPreviews(state, refs, stats) {
    state.refs = refs;
    state.stats = stats ?? null;
    state.loaded = 0;
    setEmpty(state, T("加载遮罩预览…", "Loading mask previews…"));
    state.imageA.src = api.apiURL(`/view?${mediaViewQuery(refs.a, "temp")}`);
    state.imageB.src = api.apiURL(`/view?${mediaViewQuery(refs.b, "temp")}`);
}

function buildPanel(node) {
    if (node.__itsgemMaskCompare) return node.__itsgemMaskCompare;
    ensureMaskCompareCss();

    const root = document.createElement("div");
    root.className = "itsgem-maskcmp-root";
    const stage = document.createElement("div");
    stage.className = "itsgem-maskcmp-stage is-empty";
    const imageA = document.createElement("img");
    const imageB = document.createElement("img");
    const seam = document.createElement("div");
    seam.className = "itsgem-maskcmp-seam";
    const status = document.createElement("div");
    status.className = "itsgem-maskcmp-status";
    status.textContent = T("运行以加载 A/B 遮罩预览", "Run to load A/B mask preview");
    const identity = document.createElement("div");
    identity.className = "itsgem-maskcmp-identity";
    const identityLeft = document.createElement("span");
    const identityRight = document.createElement("span");
    identityLeft.textContent = "A";
    identityRight.textContent = "B";
    identityLeft.dataset.side = "A";
    identityRight.dataset.side = "B";
    identity.append(identityLeft, identityRight);

    const tools = document.createElement("div");
    tools.className = "itsgem-maskcmp-tools";
    const slideButton = makeToolButton(T("滑动", "SLIDE"), T("滑动：分割线跟随指针移动，逐步揭示 B 遮罩", "Slide: divider follows the pointer to reveal mask B"));
    const aButton = makeToolButton("A", T("锁定预览 A（关闭滑动）", "Lock preview A (slide off)"));
    const bButton = makeToolButton("B", T("锁定预览 B（关闭滑动）", "Lock preview B (slide off)"));
    tools.append(slideButton, aButton, bButton);

    stage.append(imageB, imageA, seam, status, identity);
    const caption = document.createElement("div");
    caption.className = "itsgem-maskcmp-caption";
    const footer = document.createElement("div");
    footer.className = "itsgem-maskcmp-footer";
    footer.append(caption, tools);
    root.append(stage, footer);

    const widget = node.addDOMWidget(PANEL_WIDGET, "itsgem_mask_compare", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => PANEL_MIN_HEIGHT + WIDGET_FRAME,
    });
    fillNodeHeight(widget, {
        minWidth: 0,
        minHeight: PANEL_MIN_HEIGHT + WIDGET_FRAME,
        minNodeSize: [320, 220],
    });
    keepDomWidgetWidthAuto(widget);

    const abort = new AbortController();
    const emptyHint = T("运行以加载 A/B 遮罩预览", "Run to load A/B mask preview");
    const state = node.__itsgemMaskCompare = {
        node, root, stage, imageA, imageB, seam, status, caption, identity, identityLeft, identityRight,
        slideButton, aButton, bButton,
        widget, abort, refs: null, stats: null, fraction: 1, loaded: 0, showingB: false, seamVisible: false,
        // 空态文案放这里：refreshLang 会按它重写 status，直接写 textContent 会被下一次刷新清空
        emptyText: emptyHint,
    };
    status.textContent = emptyHint;
    applyClip(state);
    updateModeButtons(state);

    const signal = abort.signal;
    // ---- 滚轮：LiteGraph 把 wheel 绑在 <canvas> 元素自身上，DOM 面板叠在上面会把它吞掉。
    // 转交 app.canvas.processMouseWheel，行为与鼠标在画布空白处完全一致
    // （跟随 Comfy.Canvas.MouseWheelScroll、Ctrl/⌘ 强制缩放、Shift 横向、锚点在指针处）。
    const forwardWheelToCanvas = (event) => {
        const canvas = app.canvas;
        if (typeof canvas?.processMouseWheel !== "function") return;
        canvas.processMouseWheel(event);
        event.stopPropagation();
    };
    // passive:false —— processMouseWheel 内部要 e.preventDefault()
    root.addEventListener("wheel", forwardWheelToCanvas, { signal, passive: false });

    // ---- 中键拖动画布：同源问题（pointerdown/move/up 也只绑在 <canvas> 上）。
    // 参照 ComfyUI 自身的 forwardMiddleButtonToCanvas 与 AusBoss 的 canvas_passthrough：
    // 命中中键（或画布开着 Ctrl+Shift 拖拽缩放）就把整串指针事件原样转交画布，
    // 由画布自己的 _processMiddleButton 负责拖动阈值/光标，这里不自算 offset。
    // move/up 挂 window：拖出面板仍跟手，在窗口外松手也能收尾。
    let forwardedPointer = null;
    const startsGraphDrag = (event) =>
        event.button === 1
        || event.buttons === 4
        || Boolean(app.canvas?.dragZoomEnabled && event.ctrlKey && event.shiftKey && !event.altKey && event.buttons);
    const forwardPointerDown = (event) => {
        const canvas = app.canvas;
        if (typeof canvas?.processMouseDown !== "function") return;
        if (!startsGraphDrag(event)) return;
        // 上一根指针若没收到收尾（例如在窗口外松手、系统没再派发事件），
        // 这里直接归零，避免后续拖拽/分割线永久卡在"正在拖"的状态。
        forwardedPointer = null;
        forwardedPointer = event.pointerId;
        event.preventDefault();
        event.stopPropagation();
        canvas.processMouseDown(event);
    };
    const forwardPointerMove = (event) => {
        if (forwardedPointer === null || event.pointerId !== forwardedPointer) return;
        const canvas = app.canvas;
        if (typeof canvas?.processMouseMove !== "function") {
            forwardedPointer = null;
            return;
        }
        if (event.buttons === 0) {
            forwardedPointer = null;
            canvas.processMouseUp?.(event);
            return;
        }
        canvas.processMouseMove(event);
    };
    const forwardPointerEnd = (event) => {
        if (forwardedPointer === null || event.pointerId !== forwardedPointer) return;
        forwardedPointer = null;
        app.canvas?.processMouseUp?.(event);
    };
    root.addEventListener("pointerdown", forwardPointerDown, { signal });
    window.addEventListener("pointermove", forwardPointerMove, { signal });
    window.addEventListener("pointerup", forwardPointerEnd, { signal });
    window.addEventListener("pointercancel", forwardPointerEnd, { signal });

    window.addEventListener("itsgem-lang-change", () => refreshLang(state), { signal });
    const resized = new ResizeObserver(() => applyClip(state));
    resized.observe(stage);
    signal.addEventListener("abort", () => resized.disconnect());

    slideButton.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        node.properties.itsgem_mask_compare_mode = "slide";
        state.showingB = false;
        state.fraction = 1;
        applyClip(state);
        updateModeButtons(state);
        node.setDirtyCanvas?.(true, true);
    }, { signal });

    for (const [button, showingB] of [[aButton, false], [bButton, true]]) {
        button.addEventListener("click", (event) => {
            event.preventDefault();
            event.stopPropagation();
            node.properties.itsgem_mask_compare_mode = "toggle";
            node.properties.itsgem_mask_compare_side = showingB ? "B" : "A";
            state.showingB = showingB;
            applyToggle(state);
        }, { signal });
    }

    stage.addEventListener("pointermove", (event) => {
        // 中键拖动画布期间不让分割线跟着乱动；
        // 若这次移动已经没有任何按键按下，说明上一次拖拽没收到收尾，顺手释放
        if (forwardedPointer !== null && event.buttons === 0) forwardedPointer = null;
        if (forwardedPointer !== null) return;
        if (tools.contains(event.target)) return;
        if (!state.refs || getMode(node) !== "slide") return;
        const rect = stage.getBoundingClientRect();
        state.fraction = slideFraction(event.clientX, rect.left, rect.width);
        applyClip(state);
    }, { signal });

    stage.addEventListener("pointerleave", (event) => {
        if (!state.refs || getMode(node) !== "slide") return;
        const rect = stage.getBoundingClientRect();
        state.fraction = slideFraction(event.clientX, rect.left, rect.width, true);
        applyClip(state);
    }, { signal });

    const onImageLoad = () => {
        state.loaded += 1;
        if (state.loaded >= 2) {
            setReady(state);
            node.setDirtyCanvas?.(true, true);
        }
    };
    imageA.addEventListener("load", onImageLoad, { signal });
    imageB.addEventListener("load", onImageLoad, { signal });
    const onImageError = () => setEmpty(state, T("遮罩预览加载失败", "Failed to load mask previews"));
    imageA.addEventListener("error", onImageError, { signal });
    imageB.addEventListener("error", onImageError, { signal });

    return state;
}

function applyOutputs(node, message) {
    const state = node.__itsgemMaskCompare;
    if (!state) return false;
    const refs = findMaskPreviews(message);
    if (!refs) return false;
    loadPreviews(state, refs, findMaskStats(message));
    return true;
}

function showStoredResult(node) {
    const state = node.__itsgemMaskCompare;
    if (!state || state.refs) return;
    applyOutputs(node, app.nodeOutputs?.[outputKey(node, app.rootGraph ?? app.graph)]);
}

// 命中执行缓存（execution_cached）时 ComfyUI 不会给节点发 onExecuted，
// 面板会一直停在空态——"打开已保存的工作流直接点运行"就是这种最常见的场景。
// 这里自己按 prompt_id 回查历史输出，把这一次的缓存预览补进面板。
async function applyCachedOutputs(promptId) {
    if (!promptId) return;
    const ours = (app.graph?._nodes ?? []).filter(n => n?.comfyClass === NODE_NAME);
    if (!ours.length) return;
    let entry = null;
    try {
        const resp = await fetch(api.apiURL(`/history/${encodeURIComponent(promptId)}`), { cache: "no-store" });
        if (!resp.ok) return;
        const hist = await resp.json();
        entry = hist?.[promptId] ?? null;
    } catch (e) {
        return;
    }
    const outputs = entry?.outputs;
    if (!outputs) return;
    let touched = false;
    for (const node of ours) {
        const message = outputs[String(node.id)];
        if (message) touched = applyOutputs(node, message) || touched;
    }
    if (touched) app.canvas?.setDirty?.(true, true);
}

app.registerExtension({
    name: "ItsGemTools.MaskCompare",
    setup() {
        // 缓存命中时补一次输出：只在本次任务的缓存节点里含本节点时才回查
        api.addEventListener("execution_cached", (event) => {
            const detail = event?.detail ?? {};
            const ids = (detail.nodes ?? []).map(String);
            if (!ids.length) return;
            const ours = (app.graph?._nodes ?? [])
                .filter(n => n?.comfyClass === NODE_NAME)
                .map(n => String(n.id));
            if (!ours.some(id => ids.includes(id))) return;
            applyCachedOutputs(detail.prompt_id);
        });
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_NAME) return;
        chainCallback(nodeType.prototype, "onNodeCreated", function () {
            buildPanel(this);
            this.setSize?.([
                Math.max(DEFAULT_NODE_SIZE[0], this.size?.[0] ?? 0),
                Math.max(DEFAULT_NODE_SIZE[1], this.size?.[1] ?? 0),
            ]);
        });
        chainCallback(nodeType.prototype, "onConfigure", function () {
            queueMicrotask(() => {
                const state = buildPanel(this);
                state.showingB = this.properties?.itsgem_mask_compare_side === "B";
                if (getMode(this) === "toggle") applyToggle(state);
                else updateModeButtons(state);
            });
        });
        chainCallback(nodeType.prototype, "onExecuted", function (message) {
            const state = buildPanel(this);
            const refs = findMaskPreviews(message);
            if (refs) loadPreviews(state, refs, findMaskStats(message));
            else setEmpty(state, T("执行完成但没有遮罩预览", "Finished without mask previews"));
            app.canvas?.setDirty?.(true, true);
        });
        chainCallback(nodeType.prototype, "onRemoved", function () {
            this.__itsgemMaskCompare?.abort?.abort();
            this.__itsgemMaskCompare = null;
        });
    },
    onNodeOutputsUpdated() {
        setTimeout(() => {
            for (const node of app.graph?._nodes ?? []) {
                if (node?.comfyClass === NODE_NAME) showStoredResult(node);
            }
        }, 0);
    },
    nodeCreated(node) {
        if (node?.comfyClass === NODE_NAME || node?.type === NODE_NAME) buildPanel(node);
    },
});