import { app } from "../../../scripts/app.js";
import { openInfoCard } from "../shared/settings_menu.mjs";

// ============================================================
// ItsGemTools 外观：淡紫色主题（参考 AusBoss Appearance 的实现方式）
//  - 标题栏/主体着淡紫系（node.color / node.bgcolor）
//  - 节点边框淡紫（onDrawForeground 描边，Nodes 2.0 下走 DOM 时自动还原主题）
//  - 标题栏右侧的「?」帮助徽标（与 AusBoss 同一套几何与样式），点开说明卡
//  - 用轮询补装，不依赖 nodeCreated 钩子（新版前端钩子对已有节点不触发）
// 仅作用于本包全部盒子型节点（Label 为透明自绘节点，由 itsgemtools_label.js 独立处理），不影响其他节点。
// ============================================================

// 标题栏「?」徽标：几何与 AusBoss shared/help_badge.mjs 一致
const BADGE_RADIUS = 7;
const BADGE_MARGIN = 16; // 徽标圆心距节点右边
const MIN_WIDTH_FOR_BADGE = 140;
const TITLE_CENTER_Y = -15; // LiteGraph 标题栏 30px 的一半
const badgeCenter = (width) => [width - BADGE_MARGIN, TITLE_CENTER_Y];
const badgeVisible = (node) => !node.flags?.collapsed && (node.size?.[0] ?? 0) >= MIN_WIDTH_FOR_BADGE;
const hitsBadge = (pos, width) => {
    const [cx, cy] = badgeCenter(width);
    return pos[0] >= cx - 10 && pos[0] <= cx + 10 && pos[1] >= cy - 11 && pos[1] <= cy + 11;
};

// 说明卡内容：直接取节点注册时的 DESCRIPTION 与各口 tooltip（与 AusBoss helpSections 同构）
function helpSections(nodeData) {
    const sections = [];
    if (nodeData?.description) sections.push({ text: nodeData.description });
    const items = [];
    for (const group of ["required", "optional"]) {
        for (const [name, spec] of Object.entries(nodeData?.input?.[group] ?? {})) {
            const options = Array.isArray(spec) ? spec[1] : undefined;
            const detail = options && typeof options === "object" ? options.tooltip : undefined;
            items.push({ term: name, detail: detail || undefined });
        }
    }
    if (items.length) sections.push({ heading: "Inputs", items });
    const names = nodeData?.output_name ?? [];
    const tooltips = nodeData?.output_tooltips ?? [];
    const outputs = names.map((name, index) => ({ term: name, detail: tooltips[index] || undefined }));
    if (outputs.length) sections.push({ heading: "Outputs", items: outputs });
    return sections;
}

function openHelpCard(node, event) {
    const nodeData = node.constructor?.nodeData;
    const clientX = event?.clientX ?? window.innerWidth / 2;
    const clientY = event?.clientY ?? 80;
    openInfoCard({
        anchor: { left: clientX - 150, top: clientY, bottom: clientY + 6 },
        title: node.title || nodeData?.display_name || "About this node",
        sections: helpSections(nodeData),
    });
}

function drawHelpBadge(ctx, node) {
    try {
        if (!badgeVisible(node)) return;
        const [x, y] = badgeCenter(node.size[0]);
        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, BADGE_RADIUS, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(255,255,255,0.50)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = "rgba(255,255,255,0.80)";
        ctx.font = "bold 9px system-ui";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("?", x, y + 0.5);
        ctx.restore();
    } catch (e) { /* 忽略 */ }
}

const NODE_TYPES = new Set([
    "maskfeather",
    "SetImageAlpha",
    "SetMaskedAlpha",
    "AdjustColor",
    "AdjustEffect",
    "Adjust",
    "SkinBeauty",
    "LayerComposite",
    "BeforeAfterPreview",
    "ItsGemImageCompare",
    "SetImageVar",
    "GetImageVar",
    "GemTiledUpscale",
    "GemTiledUpscaleStitch",
    // 方形固定边长切块（成对 GemTiledUpscaleStitch 使用）
    "GemTiledSquareUpscale",
    "GemColorCalibrator",
    "GemImageCropByMask",
    "GemImageFolder",
    "GemImageGallery",
    "GemSaveImageAdvanced",
    "Fast Groups Bypasser (ItsGemTools)",
    // 抠图子包（rembg，复刻 BiRefNet / BEN / Inspyrenet）
    "GemBiRefNetLoadModel",
    "GemBiRefNetRembg",
    "GemBiRefNetRembgAdvanced",
    "GemBenLoadModel",
    "GemBenUltra",
    "GemInspyrenetRembg",
    // 图像处理（多图拼接）
    "GemImageConcatMulti",
    // 文字块预览（逐环节看块比例/字数/位置）
    "GemBlocksPreview",
    // 切片规划（只切不修）+ 按路径读图
    "GemBlocksPlan",
    "GemImageFromPath",
    // Inpaint Crop / Stitch（GPL-3.0 复刻，自有 ID）
    // 说明：原版 ID（InpaintCropImproved / InpaintStitchImproved）在未装原包时会作为兼容别名
    // 注册，但仍沿用默认外观——避免把本机已装原包的第三方节点一起染色。
    "GemInpaintCrop",
    "GemInpaintStitchClassic",
    "GemInpaintStitch",
    // 裁切 / 旋转 / 留白（复刻 AusBoss Image Crop + Rotate + Pad）
    "GemCropRotatePad",
    // 遮罩生长羽化（复刻 comfyui-kjnodes 的 GrowMaskWithBlur）
    "GemMaskGrowBlur",
    // 精细抠像（复刻 ComfyUI-RMBG 的 AILab_SDMatte）
    "GemSDMatte",
    // 尺寸工具（边长倍数检查 + 裁掉余数）
    "GemSizeMultipleCrop",
    // 工具（选项开关：单选，按位置输出多组值）
    "GemOptionSwitch",
    // 遮罩对比 A/B（与 Image Compare A/B 同一套滑动/切换交互）
    "ItsGemMaskCompare",
    // 模型加载（多 LoRA 堆栈：动态行 + 开关 + 外部强度口）
    "GemLoraStack",
]);

const TITLE_COLOR = "#8a63d2"; // 标题栏：淡紫
const BODY_COLOR = "#241f38";  // 主体：深紫黑
const BORDER_COLOR = "#c4a6ff"; // 边框：淡紫

// 标题文字颜色：与 AusBoss shared/appearance.mjs 的 titleInk 同一判定
// （Rec.601 亮度 > 0.6 用深墨，否则白墨）。淡紫 #8a63d2 亮度约 0.48 → 白墨，
// 与 AusBoss 深色标题栏上的白字视觉一致。
function titleInk(hex) {
    const m = /^#([0-9a-f]{6})$/i.exec(String(hex ?? "").trim());
    if (!m) return "#ffffff";
    const rgb = parseInt(m[1], 16);
    const lum = (0.299 * ((rgb >> 16) & 0xff) + 0.587 * ((rgb >> 8) & 0xff) + 0.114 * (rgb & 0xff)) / 255;
    return lum > 0.6 ? "#1a1a1a" : "#ffffff";
}

// 由前端绘制标题：包一层 drawTitleText，把我们节点在淡紫标题栏上的墨色换成白墨。
// 与 AusBoss 同一处“唯一的例外”做法：保存原函数、永远委托、只替换默认墨色。
function installTitleInk() {
    // 本机前端没有 window.LiteGraph 全局，原型只能从真实节点实例上取：
    // 拿到任意一个节点的原型就是 LGraphNode.prototype。
    let proto = window.LiteGraph?.LGraphNode?.prototype;
    if (typeof proto?.drawTitleText !== "function") {
        const nodes = app?.graph?._nodes ?? app?.graph?.nodes ?? [];
        const any = nodes.find((n) => n && typeof n.drawTitleText === "function");
        proto = any ? Object.getPrototypeOf(any) : null;
    }
    if (typeof proto?.drawTitleText !== "function") return false;
    if (proto.drawTitleText.itsgemTitleInk) return true;
    const original = proto.drawTitleText;
    function drawTitleTextWithInk(ctx, options, ...rest) {
        const color = typeof this?.color === "string" ? this.color.trim().toLowerCase() : "";
        if (options && NODE_TYPES.has(this?.type) && color === TITLE_COLOR) {
            options = { ...options, default_title_color: titleInk(color) };
        }
        return original.call(this, ctx, options, ...rest);
    }
    drawTitleTextWithInk.itsgemTitleInk = true;
    proto.drawTitleText = drawTitleTextWithInk;
    return true;
}

function installSkin(node) {
    if (node.__itsgemtools_skin) return;
    node.__itsgemtools_skin = true;

    // 1) 着色（参考 AusBoss applyScheme：赋值而不是 delete，保持 Vue 渲染的响应性）
    node.color = TITLE_COLOR;
    node.bgcolor = BODY_COLOR;

    // 2) 标题墨色：前端默认墨在淡紫底上发灰，这里实例级覆盖成白墨
    // （与 AusBoss 深色标题栏上的白字同观感）；原型层可能被缓存引用，
    // 实例属性优先，最稳。
    if (typeof node.drawTitleText === "function" && !node.drawTitleText.itsgemNodeInk) {
        const inherited = node.drawTitleText;
        const wrapped = function (ctx, options, ...rest) {
            if (options) options = { ...options, default_title_color: "#ffffff" };
            return inherited.call(this, ctx, options, ...rest);
        };
        wrapped.itsgemNodeInk = true;
        node.drawTitleText = wrapped;
    }

    // 3) 淡紫边框：在节点局部坐标画一个比节点略大的圆角矩形描边
    const orig = typeof node.onDrawForeground === "function" ? node.onDrawForeground : null;
    node.onDrawForeground = function (ctx, canvas) {
        try {
            // 折叠（Collapse）时跳过自定义描边：前端折叠只保留标题栏，
            // 若仍按 size 画整框会残留一条未收起的框线（与官方节点折叠行为对齐）。
            if (this.collapsed || this.flags?.collapsed) {
                return orig ? orig.call(this, ctx, canvas) : undefined;
            }
            const s = this.size || [0, 0];
            if (s[0] > 0 && s[1] > 0) {
                ctx.save();
                ctx.strokeStyle = BORDER_COLOR;
                ctx.lineWidth = 2;
                ctx.globalAlpha = 0.95;
                ctx.beginPath();
                if (typeof ctx.roundRect === "function") ctx.roundRect(-2, -2, s[0] + 4, s[1] + 4, 10);
                else ctx.rect(-2, -2, s[0] + 4, s[1] + 4);
                ctx.stroke();
                ctx.restore();
            }
        } catch (e) { /* 忽略 */ }
        drawHelpBadge(ctx, this);
        return orig ? orig.call(this, ctx, canvas) : undefined;
    };

    // 3) 标题栏「?」徽标可点：命中就打开说明卡，并吞掉这次按下（避免顺手拖动节点）
    const origDown = typeof node.onMouseDown === "function" ? node.onMouseDown : null;
    node.onMouseDown = function (event, pos, canvas) {
        try {
            if (pos && badgeVisible(this) && hitsBadge(pos, this.size?.[0] ?? 0)) {
                openHelpCard(this, event);
                return true;
            }
        } catch (e) { /* 忽略 */ }
        return origDown ? origDown.call(this, event, pos, canvas) : false;
    };
}

// 轮询补装：覆盖工作流加载、节点添加、任意创建路径
setInterval(() => {
    const g = app && app.graph;
    if (!g) return;
    const nodes = (typeof g.getNodes === "function" ? g.getNodes() : g._nodes) || [];
    for (const n of nodes) {
        try {
            if (NODE_TYPES.has(n.type) && !n.__itsgemtools_skin) installSkin(n);
        } catch (e) { /* 忽略 */ }
    }
}, 400);

app.registerExtension({
    name: "ItsGemTools.Appearance",
    setup() {
        // 原型可能在 setup 时还没被任何节点实例化过，重试到装上为止
        if (installTitleInk()) return;
        let tries = 0;
        const tick = setInterval(() => {
            if (installTitleInk() || (tries += 1) > 60) clearInterval(tick);
        }, 250);
    },
    nodeCreated(node) {
        if (node && NODE_TYPES.has(node.type)) installSkin(node);
    },
});
