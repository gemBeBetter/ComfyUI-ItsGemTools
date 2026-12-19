import { app } from "../../../scripts/app.js";

// ============================================================
// ItsGemTools · 画布拖拽对齐参考线（全局）
// _version: v1
// ------------------------------------------------------------
// 功能：拖动节点 / 分组 / 多选时，自动与周围未移动节点、分组的
//       左边 / 中线 / 右边、上边 / 中线 / 下边比对，在阈值内磁吸贴齐，
//       并画出命中的贯穿对齐线（中线用虚线，端点画小圆点）。
// 范围：全局画布所有节点（不区分是否本包节点）。
// 配色：沿用 ItsGemTools 淡紫主题。
// 交互：按住 Shift 拖动时跳过吸附，交给 ComfyUI 网格吸附。
// 避让：检测到 AusBoss / Pixaroma 等其它吸附扩展开启时，本模块退避，
//       避免两套磁吸互相拉扯。
//
// 实现要点（与 AusBoss 已验证方案同构，独立复刻、不跨包引用）：
//  - 监听挂在 window（capture 阶段），跑在 LiteGraph 自带拖拽之后；
//  - 每帧按“起点 + 指针位移 + 吸附偏移”重放，吸附量不逐帧累积；
//  - 前景绘制走 canvas.onDrawForeground 链式回调，不覆盖既有 hook；
//  - 经典画布与 Nodes 2.0（Vue）两种渲染模式都兼容。
// ============================================================

const SETTING = "ItsGemTools.SnapLines";

// 其它包的吸附开关；任一开启则本模块不接管拖拽。
const OTHER_SNAPPERS = ["AusBoss.Canvas.SnapLines", "Pixaroma.Align.Enabled"];

// ---- 主题与手感参数 ----
const GUIDE_COLOR = "#c4a6ff"; // 淡紫（主题边框色）
const SNAP_SCREEN_PX = 8; // 屏幕像素：线距多近算命中（再按缩放归一化）
const MARK_PX = 2.5; // 端点圆点半径（屏幕像素）
const OVERHANG_PX = 6; // 参考线两端伸出目标框的长度（屏幕像素）

const state = {
  enabled: true,
  before: null, // Map<item, { kind, pos, size, rect }> 按下瞬间快照
  corner: null, // 经典模式拖拽调整的角（如 "SE"）
  drag: null, // 进行中的拖拽；{ idle: true } 表示本次手势不接管
  guides: [],
  frame: 0,
  pending: null,
};

// ------------------------------------------------------------
// 几何纯函数（图坐标单位，不依赖 LiteGraph）
// ------------------------------------------------------------

const SPAN = { x: ["x", "w"], y: ["y", "h"] };
const ACROSS = { x: "y", y: "x" };
const SAME_LINE = 0.5; // 图单位：两条线这么近视为同一条
const TIE = 1e-6;

function linesOf(rect, axis) {
  const [start, size] = SPAN[axis];
  return [rect[start], rect[start] + rect[size] / 2, rect[start] + rect[size]];
}

// 两矩形在 across 轴上的间距（重叠为 0）；同排 / 同列在并列时优先。
function gapAcross(a, b, axis) {
  const [start, size] = SPAN[ACROSS[axis]];
  return Math.max(0, b[start] - (a[start] + a[size]), a[start] - (b[start] + b[size]));
}

// 沿 axis 能落到某条目标线上的最短位移；阈值内无命中返回 null。
function nearestCatch(lines, rect, targets, axis, reach) {
  let best = null;
  for (const target of targets) {
    const gap = gapAcross(rect, target, axis);
    for (const to of linesOf(target, axis)) {
      for (const from of lines) {
        const shift = to - from;
        const size = Math.abs(shift);
        if (size > reach) continue;
        const better =
          !best || size < best.size - TIE || (size <= best.size + TIE && gap < best.gap);
        if (better) best = { shift, size, gap };
      }
    }
  }
  return best ? best.shift : null;
}

// 拖拽落点：每个轴要补的位移（未命中为 0）。
function snapMove(rect, targets, reach) {
  const dx = nearestCatch(linesOf(rect, "x"), rect, targets, "x", reach);
  const dy = nearestCatch(linesOf(rect, "y"), rect, targets, "y", reach);
  return { dx: dx ?? 0, dy: dy ?? 0 };
}

// 被移动矩形自身的三条线（中线标记 middle），用于生成参考线。
function rectLines(rect) {
  const lines = [];
  for (const axis of ["x", "y"]) {
    const [start, middle, end] = linesOf(rect, axis);
    lines.push({ axis, at: start, middle: false });
    lines.push({ axis, at: middle, middle: true });
    lines.push({ axis, at: end, middle: false });
  }
  return lines;
}

// 每条与目标共享的线生成一条参考线：横跨被拖框与所有命中目标，marks 记录端点。
function guidesFor(rect, targets, lines) {
  const guides = [];
  for (const { axis, at, middle } of lines) {
    if (guides.some((g) => g.axis === axis && Math.abs(g.at - at) <= SAME_LINE)) continue;
    const on = targets.filter((t) =>
      linesOf(t, axis).some((line) => Math.abs(line - at) <= SAME_LINE)
    );
    if (!on.length) continue;
    const [start, size] = SPAN[ACROSS[axis]];
    const marks = [];
    for (const box of [rect, ...on]) marks.push(box[start], box[start] + box[size]);
    guides.push({ axis, at, middle, from: Math.min(...marks), to: Math.max(...marks), marks });
  }
  return guides;
}

function overlaps(a, b) {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

// 节点中心点是否落在某分组内。
function insideAny(rect, groups) {
  const cx = rect.x + rect.w / 2;
  const cy = rect.y + rect.h / 2;
  return groups.some(
    (g) => cx >= g.x && cx <= g.x + g.w && cy >= g.y && cy <= g.y + g.h
  );
}

function unionOf(rects) {
  if (!rects.length) return null;
  const left = Math.min(...rects.map((r) => r.x));
  const top = Math.min(...rects.map((r) => r.y));
  const right = Math.max(...rects.map((r) => r.x + r.w));
  const bottom = Math.max(...rects.map((r) => r.y + r.h));
  return { x: left, y: top, w: right - left, h: bottom - top };
}

// ------------------------------------------------------------
// 轮廓测量
// ------------------------------------------------------------

function boundsOf(item) {
  const box = item?.boundingRect;
  if (!box || !(box[2] > 0) || !(box[3] > 0)) return null;
  return { x: box[0], y: box[1], w: box[2], h: box[3] };
}

// Nodes 2.0 的节点 DOM 元素按 id 索引，一次遍历供多个节点测量。
function nodeElements() {
  const elements = new Map();
  if (globalThis.LiteGraph?.vueNodesMode !== true) return elements;
  for (const el of document.querySelectorAll("[data-node-id]")) {
    elements.set(el.getAttribute("data-node-id"), el);
  }
  return elements;
}

function graphRectOf(element, canvas) {
  const box = element.getBoundingClientRect();
  if (!(box.width > 0) || !(box.height > 0)) return null;
  const view = canvas.canvas.getBoundingClientRect();
  const { scale, offset } = canvas.ds;
  return {
    x: (box.left - view.left) / scale - offset[0],
    y: (box.top - view.top) / scale - offset[1],
    w: box.width / scale,
    h: box.height / scale,
  };
}

function outlineOf(item, canvas, { elements = null } = {}) {
  if (
    globalThis.LiteGraph?.vueNodesMode === true &&
    item?.id != null &&
    canvas?.canvas &&
    canvas.ds
  ) {
    const element = elements
      ? elements.get(String(item.id))
      : document.querySelector(`[data-node-id="${CSS.escape(String(item.id))}"]`);
    const rect = element && graphRectOf(element, canvas);
    if (rect) return rect;
  }
  return boundsOf(item);
}

// ------------------------------------------------------------
// 状态与手势
// ------------------------------------------------------------

function settingOn(id) {
  try {
    return app.ui?.settings?.getSettingValue?.(id) === true;
  } catch {
    return false;
  }
}

function vueNodes() {
  return globalThis.LiteGraph?.vueNodesMode === true;
}

function itemsOf(graph) {
  const nodes = graph?._nodes ?? graph?.nodes ?? [];
  const groups = graph?._groups ?? graph?.groups ?? [];
  const reroutes = graph?.reroutes?.values ? [...graph.reroutes.values()] : [];
  return { nodes, groups, reroutes };
}

function pair(value) {
  return value ? [value[0], value[1]] : null;
}

// 按下瞬间记录每个可移动项的位置 / 尺寸 / 轮廓；未移动项整段拖拽都用这份快照。
function takeBefore(canvas) {
  const before = new Map();
  const { nodes, groups, reroutes } = itemsOf(canvas.graph);
  const keep = (item, kind, rect) => {
    if (item?.pos) before.set(item, { kind, pos: pair(item.pos), size: pair(item.size), rect });
  };
  const elements = nodeElements();
  for (const node of nodes) keep(node, "node", outlineOf(node, canvas, { elements }));
  for (const group of groups) keep(group, "group", boundsOf(group));
  for (const reroute of reroutes) keep(reroute, "reroute", null);
  return before;
}

function graphPoint(canvas, event) {
  const box = canvas.canvas.getBoundingClientRect();
  const { scale, offset } = canvas.ds;
  return [
    (event.clientX - box.left) / scale - offset[0],
    (event.clientY - box.top) / scale - offset[1],
  ];
}

function reachOf(canvas) {
  return SNAP_SCREEN_PX / (canvas.ds?.scale || 1);
}

function viewOf(canvas, reach) {
  const area = canvas.visible_area;
  if (!area) return null;
  return { x: area[0] - reach, y: area[1] - reach, w: area[2] + 2 * reach, h: area[3] + 2 * reach };
}

// 可作为对齐目标的项：在视口内、且本次没有被移动。
function targetsFor(canvas, moving, { skipGrouped = false } = {}) {
  const view = viewOf(canvas, reachOf(canvas));
  const seen = (rect) => !view || overlaps(rect, view);
  const groupRects = [];
  const nodeRects = [];
  for (const [item, { kind, rect }] of state.before) {
    if (!rect || moving.has(item)) continue;
    if (kind === "group") groupRects.push(rect);
    else if (kind === "node") nodeRects.push(rect);
  }
  const targets = groupRects.filter(seen);
  for (const rect of nodeRects) {
    if (!seen(rect)) continue;
    if (skipGrouped && insideAny(rect, groupRects)) continue;
    targets.push(rect);
  }
  return targets;
}

function setGuides(guides) {
  if (!guides.length && !state.guides.length) return;
  state.guides = guides;
  app.canvas?.setDirty?.(true, false);
}

function sameSize(a, b) {
  if (!a || !b) return a === b;
  return a[0] === b[0] && a[1] === b[1];
}

// 首次发生位移后：识别哪些项在动、各自起点、对齐用轮廓。
function startMove(canvas, event) {
  const { nodes, groups, reroutes } = itemsOf(canvas.graph);
  const movers = [];
  for (const item of [...nodes, ...groups, ...reroutes]) {
    if (!item?.pos || item.pinned) continue;
    const was = state.before.get(item);
    if (!was) {
      if (item.selected) movers.push(item); // Alt 拖拽复制出的新项
      continue;
    }
    if (item.pos[0] !== was.pos[0] || item.pos[1] !== was.pos[1]) movers.push(item);
  }
  if (!movers.length) return null;
  for (const item of movers) {
    const was = state.before.get(item);
    if (was && !sameSize(pair(item.size), was.size)) return { idle: true }; // 调整尺寸，不走位置吸附
  }
  const outlines = [];
  for (const item of movers) {
    if (!item.size) continue; // reroute 跟随移动但太小，不参与对齐
    const was = state.before.get(item);
    if (!was) {
      item.updateArea?.(canvas.ctx);
      const rect = outlineOf(item, canvas);
      if (rect) outlines.push(rect);
      continue;
    }
    const rect = was.rect;
    if (!rect) continue;
    outlines.push({
      ...rect,
      x: rect.x + item.pos[0] - was.pos[0],
      y: rect.y + item.pos[1] - was.pos[1],
    });
  }
  const box = unionOf(outlines);
  if (!box) return { idle: true };
  const moving = new Set(movers);
  return {
    anchor: graphPoint(canvas, event),
    box,
    items: movers.map((item) => ({ item, start: pair(item.pos) })),
    moving,
    skipGrouped: movers.some((item) => groups.includes(item)),
  };
}

function place(item, x, y) {
  if (item.pos[0] === x && item.pos[1] === y) return;
  item.pos = [x, y];
}

function stepMove(canvas, drag, event) {
  const point = graphPoint(canvas, event);
  const dx = point[0] - drag.anchor[0];
  const dy = point[1] - drag.anchor[1];
  const raw = { ...drag.box, x: drag.box.x + dx, y: drag.box.y + dy };
  let shift = { dx: 0, dy: 0 };
  let targets = [];
  if (!event.shiftKey) {
    targets = targetsFor(canvas, drag.moving, drag);
    shift = snapMove(raw, targets, reachOf(canvas));
  }
  for (const { item, start } of drag.items) {
    place(item, start[0] + dx + shift.dx, start[1] + dy + shift.dy);
  }
  const placed = { ...raw, x: raw.x + shift.dx, y: raw.y + shift.dy };
  setGuides(targets.length ? guidesFor(placed, targets, rectLines(placed)) : []);
  canvas.setDirty?.(true, true);
}

function step(event) {
  const canvas = app.canvas;
  if (!state.before || !canvas?.graph || !canvas.canvas || !canvas.ds) return;
  if (!state.drag) state.drag = startMove(canvas, event);
  if (state.drag && !state.drag.idle) stepMove(canvas, state.drag, event);
}

function onPointerDown(event) {
  end();
  if (event.button !== 0 || !state.enabled) return;
  if (globalThis.LiteGraph?.alwaysSnapToGrid) return; // 网格吸附已接管整次落点
  if (OTHER_SNAPPERS.some(settingOn)) return;
  if (app.canvas?.graph && app.canvas.canvas && app.canvas.ds) {
    state.before = takeBefore(app.canvas);
  }
}

function afterPointerDown() {
  // LiteGraph 在自带 pointerdown 里记录调整角，这里补读一次。
  if (state.before) state.corner = cornerOf(app.canvas) ?? state.corner;
}

function cornerOf(canvas) {
  const corner = canvas?.pointer?.resizeDirection;
  return typeof corner === "string" && corner ? corner : null;
}

function onPointerMove(event) {
  if (!state.before) return;
  if (!(event.buttons & 1)) return end();
  if (!vueNodes()) return step(event);
  // Nodes 2.0 在同一事件排队的帧回调里写节点位置，排到其后、只保留最新事件。
  state.pending = event;
  if (state.frame) return;
  state.frame = requestAnimationFrame(() => {
    state.frame = 0;
    const latest = state.pending;
    state.pending = null;
    if (latest && state.before) step(latest);
  });
}

function end() {
  state.before = null;
  state.corner = null;
  state.drag = null;
  state.pending = null;
  setGuides([]);
}

// ------------------------------------------------------------
// 参考线绘制（前景层，链式回调）
// ------------------------------------------------------------

function drawGuides(canvas, ctx) {
  if (!state.guides.length || !canvas?.ds) return;
  let pen = ctx;
  const overlay = vueNodes() ? canvas.overlayCtx : null;
  if (overlay && canvas.overlayCanvas) {
    pen = overlay;
    pen.save();
    const ratio = canvas.overlayCanvas.width / (canvas.overlayCanvas.clientWidth || 1);
    pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    canvas.ds.toCanvasContext(pen);
  } else {
    pen.save();
  }
  const unit = 1 / (canvas.ds.scale || 1);
  const overhang = OVERHANG_PX * unit;
  pen.strokeStyle = GUIDE_COLOR;
  pen.fillStyle = GUIDE_COLOR;
  pen.lineWidth = unit;
  for (const guide of state.guides) {
    pen.setLineDash(guide.middle ? [4 * unit, 3 * unit] : []);
    pen.beginPath();
    if (guide.axis === "x") {
      pen.moveTo(guide.at, guide.from - overhang);
      pen.lineTo(guide.at, guide.to + overhang);
    } else {
      pen.moveTo(guide.from - overhang, guide.at);
      pen.lineTo(guide.to + overhang, guide.at);
    }
    pen.stroke();
    // 端点小圆点
    pen.beginPath();
    for (const mark of guide.marks) {
      const [x, y] = guide.axis === "x" ? [guide.at, mark] : [mark, guide.at];
      pen.moveTo(x + MARK_PX * unit, y);
      pen.arc(x, y, MARK_PX * unit, 0, Math.PI * 2);
    }
    pen.fill();
  }
  pen.restore();
}

// 链式包装：不覆盖先于本扩展挂上的同名回调。
function chainCallback(proto, name, fn) {
  const prior = proto[name];
  proto[name] = function (...args) {
    const result = prior?.apply(this, args);
    fn.apply(this, args);
    return result;
  };
}

let foregroundHooked = false;
function install() {
  window.addEventListener("pointerdown", onPointerDown, true);
  window.addEventListener("pointerdown", afterPointerDown);
  window.addEventListener("pointermove", onPointerMove);
  // capture：经典画布会阻止 pointerup 冒泡。
  window.addEventListener("pointerup", end, true);
  window.addEventListener("pointercancel", end, true);
  window.addEventListener("blur", end);

  if (app.canvas && !foregroundHooked) {
    chainCallback(app.canvas, "onDrawForeground", function (ctx) {
      drawGuides(this, ctx);
    });
    foregroundHooked = true;
  }
}

function registerSetting() {
  try {
    app.ui?.settings?.addSetting?.({
      id: SETTING,
      name: "Drag alignment guides (ItsGemTools)",
      type: "boolean",
      defaultValue: true,
      tooltip:
        "Drag nodes or groups near others and they snap to matching edges and centers, with a purple guide line showing the alignment. Hold Shift to skip it.",
      onChange(value) {
        state.enabled = value !== false;
        if (!state.enabled) end();
      },
    });
  } catch (e) {
    console.warn("[ItsGemTools.SnapLines] setting register failed:", e);
  }
}

app.registerExtension({
  name: "ItsGemTools.SnapLines",
  setup() {
    // 部分前端 onChange 只在后续编辑时触发，这里读一次已存值。
    state.enabled = app.ui?.settings?.getSettingValue?.(SETTING) !== false;
    registerSetting();
    install();
    // 兜底：setup 阶段 app.canvas 可能尚未就绪，短轮询补挂前景回调（幂等）。
    const timer = setInterval(() => {
      if (app.canvas) {
        if (!foregroundHooked) {
          chainCallback(app.canvas, "onDrawForeground", function (ctx) {
            drawGuides(this, ctx);
          });
          foregroundHooked = true;
        }
        clearInterval(timer);
      }
    }, 500);
  },
});
