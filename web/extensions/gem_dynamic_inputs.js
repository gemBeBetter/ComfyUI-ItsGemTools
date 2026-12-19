import { app } from "../../../scripts/app.js";

// ============================================================
// ItsGemTools 动态输入槽
//  只为 GemImageConcatMulti 服务：改 inputcount 后点 “Update inputs”，
//  按 image_1..image_N 重建输入槽（槽类型 IMAGE,MASK，两者都能接）。
//  独立性：白名单式，只认本节点；不碰其它包的节点，也不改 LiteGraph 原型。
// ============================================================

const TARGETS = new Set(["GemImageConcatMulti"]);
const PREFIX = "image_";
const SLOT_TYPE = "IMAGE,MASK";
const COUNT_WIDGET = "inputcount";
const BUTTON_LABEL = "Update inputs";

function slotIndex(node, name) {
    return (node.inputs || []).findIndex((i) => i?.name === name);
}

function rebuildSlots(node) {
    if (!node.inputs) node.inputs = [];
    const countWidget = node.widgets?.find((w) => w.name === COUNT_WIDGET);
    if (!countWidget) return;

    const target = Math.max(2, Number(countWidget.value) || 2);
    const current = node.inputs.filter((i) => typeof i?.name === "string" && i.name.startsWith(PREFIX)).length;
    if (target === current) return;

    if (target < current) {
        for (let i = current; i > target; i--) {
            const idx = slotIndex(node, `${PREFIX}${i}`);
            if (idx >= 0) node.removeInput(idx);
        }
    } else {
        for (let i = current + 1; i <= target; i++) node.addInput(`${PREFIX}${i}`, SLOT_TYPE);
    }

    if (node.size && node.computeSize) node.setSize([node.size[0], node.computeSize()[1]]);
    node.setDirtyCanvas?.(true, true);
}

function setupDynamicInputs(node) {
    if (node.__gemDynInputs) return;
    node.__gemDynInputs = true;

    if (!node.widgets?.some((w) => w.name === BUTTON_LABEL)) {
        node.addWidget("button", BUTTON_LABEL, null, () => rebuildSlots(node));
    }

    const countWidget = node.widgets?.find((w) => w.name === COUNT_WIDGET);
    if (countWidget) {
        const original = countWidget.callback;
        countWidget.callback = function (value, canvas) {
            const r = original ? original.apply(this, arguments) : undefined;
            if (!canvas) rebuildSlots(node); // 无 canvas 参数 = 加载工作流，补齐槽位
            return r;
        };
    }
}

app.registerExtension({
    name: "ItsGemTools.dynamicInputs",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!TARGETS.has(nodeData?.name)) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            setupDynamicInputs(this);
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            if (this.__gemDynInputs) rebuildSlots(this);
            return r;
        };
    },
});
