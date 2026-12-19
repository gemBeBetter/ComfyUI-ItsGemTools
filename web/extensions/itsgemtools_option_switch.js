import { app } from "../../../scripts/app.js";
import { ComfyWidgets } from "../../../scripts/widgets.js";

// ============================================================
// ItsGemTools 选项开关（Option Switch）
// ------------------------------------------------------------
// 一个"无输入"的单选开关：节点上选一个选项，把该选项的那串值按位置输出。
//
// 三件事都在这里：
//   1) 把后端声明的 `selected`（STRING widget）换成真正的下拉框；
//   2) 把 `option_config`（JSON）藏起来，不让它在画布上占一行；
//   3) 提供「编辑选项」面板：增删选项 / 改名 / 加值 / 改每个位置的类型，
//      保存后按同一份类型表重建输出口（个数 + 类型 + 名字）。
//
// 独立性：白名单式，只认 GemOptionSwitch 自己，不碰其它包的节点与原型。
// ============================================================

const NODE_TYPE = "GemOptionSwitch";
const SEL_WIDGET = "selected";
const CFG_WIDGET = "option_config";
const MAX_OPTIONS = 10;
const MAX_VALUES = 20;
const TYPES = ["INT", "FLOAT", "STRING", "BOOLEAN", "ANY"];
const CSS_ID = "itsgem-option-switch-css-v1";
const BRAND = "#c4a6ff";
const BRAND_RGB = "196,166,255";
const BRAND_INK = "#1a1226";

const DEFAULT_CONFIG = {
    version: 1,
    types: ["INT", "FLOAT", "STRING"],
    labels: ["", "", ""],
    options: [
        { name: "选项1", values: ["512", "0.8", "a"] },
        { name: "选项2", values: ["768", "1.0", "b"] },
    ],
};

const PLACEHOLDER = {
    INT: "整数，如 512",
    FLOAT: "小数，如 0.8",
    STRING: "任意文本",
    BOOLEAN: "",
    ANY: "自动判断类型",
};

// 双语：优先取 i18n 扩展，未加载时回退英文
function T(zh, en) {
    return window.__ITSGEM_I18N ? window.__ITSGEM_I18N.t(zh, en) : en;
}

function el(tag, className = "", text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
}

function widgetOf(node, name) {
    return node?.widgets?.find((widget) => widget?.name === name) ?? null;
}

// ---------- 配置读写 ----------
function uniqueNames(names) {
    const used = new Map();
    return names.map((raw, index) => {
        let name = String(raw == null ? "" : raw).trim() || `选项${index + 1}`;
        if (used.has(name)) {
            const count = used.get(name) + 1;
            used.set(name, count);
            name = `${name} (${count})`;
        } else {
            used.set(name, 1);
        }
        return name;
    });
}

function normalizeConfig(raw) {
    let cfg = raw;
    if (typeof raw === "string") {
        const text = raw.trim();
        cfg = null;
        if (text) {
            try { cfg = JSON.parse(text); } catch (_) { cfg = null; }
        }
    }
    if (!cfg || typeof cfg !== "object") cfg = DEFAULT_CONFIG;

    const types = (Array.isArray(cfg.types) ? cfg.types : [])
        .slice(0, MAX_VALUES)
        .map((t) => {
            const name = String(t == null ? "" : t).trim().toUpperCase();
            return TYPES.includes(name) ? name : "STRING";
        });
    if (!types.length) types.push("STRING");

    const rawOptions = (Array.isArray(cfg.options) ? cfg.options : []).slice(0, MAX_OPTIONS);
    const options = rawOptions.map((opt, index) => {
        const source = opt && typeof opt === "object" ? opt : {};
        const values = Array.isArray(source.values) ? source.values : [];
        const out = values.slice(0, types.length).map((v) => (v == null ? "" : String(v)));
        while (out.length < types.length) out.push("");
        return {
            name: String(source.name == null ? "" : source.name).trim() || `选项${index + 1}`,
            values: out,
        };
    });
    if (!options.length) options.push({ name: "选项1", values: types.map(() => "") });

    const names = uniqueNames(options.map((o) => o.name));
    options.forEach((o, i) => { o.name = names[i]; });

    // 值名称：所有选项共用一套，按位置对齐；空串 = 用默认「值N」
    const rawLabels = Array.isArray(cfg.labels) ? cfg.labels : [];
    const labels = types.map((_, index) => String(rawLabels[index] == null ? "" : rawLabels[index]).trim());
    return { version: 1, types, labels, options };
}

function readConfig(node) {
    return normalizeConfig(widgetOf(node, CFG_WIDGET)?.value);
}

function currentSelected(node) {
    return String(widgetOf(node, SEL_WIDGET)?.value ?? "").trim();
}

function defaultFor(type) {
    if (type === "BOOLEAN") return "false";
    if (type === "INT") return "0";
    if (type === "FLOAT") return "0.0";
    return "";
}

function isTrueWord(text) {
    return /^(1|true|yes|on|是|开|真)$/i.test(String(text ?? "").trim());
}

function adaptValue(raw, type) {
    const text = String(raw == null ? "" : raw).trim();
    if (type === "BOOLEAN") return isTrueWord(text) ? "true" : "false";
    if (type === "INT") return /^[-+]?\d+$/.test(text) ? text : "0";
    if (type === "FLOAT") return text !== "" && Number.isFinite(Number(text)) ? text : "0.0";
    return String(raw == null ? "" : raw);
}

function badValue(raw, type) {
    const text = String(raw == null ? "" : raw).trim();
    if (type === "INT") {
        if (text === "") return T("空值不能当 INT", "Empty is not a valid INT");
        const num = Number(text);
        if (!Number.isFinite(num) || !Number.isInteger(num)) return T(`“${text}”不是整数`, `"${text}" is not an integer`);
        return "";
    }
    if (type === "FLOAT") {
        if (text === "") return T("空值不能当 FLOAT", "Empty is not a valid FLOAT");
        if (!Number.isFinite(Number(text))) return T(`“${text}”不是数字`, `"${text}" is not a number`);
        return "";
    }
    if (type === "BOOLEAN") {
        if (text.toLowerCase() !== "true" && text.toLowerCase() !== "false") {
            return T(`“${text}”不是布尔值`, `"${text}" is not a boolean`);
        }
        return "";
    }
    return "";
}

// ---------- 节点外观：下拉框 / 隐藏 JSON / 输出口 ----------
function hideWidget(widget) {
    if (!widget || widget.__gemOSHidden) return;
    widget.__gemOSHidden = true;
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};
}

function setComboValues(node, cfg, preferred) {
    const combo = node.__gemOSCombo;
    if (!combo) return;
    const names = cfg.options.map((o) => o.name);
    if (combo.options) combo.options.values = names.slice();
    const current = String(combo.value ?? "").trim();
    let next = names[0] || "";
    if (names.includes(current)) next = current;
    else if (preferred && names.includes(preferred)) next = preferred;
    combo.value = next;
    node.setDirtyCanvas?.(true, true);
}

function applyOutputs(node, cfg) {
    const count = cfg.types.length;
    if (!Array.isArray(node.outputs)) node.outputs = [];
    while (node.outputs.length > count) node.removeOutput(node.outputs.length - 1);
    while (node.outputs.length < count) node.addOutput(`value_${node.outputs.length + 1}`, "*");
    node.outputs.forEach((out, index) => {
        if (!out) return;
        out.name = `value_${index + 1}`;
        // 输出口显示名：自定义名称优先，没填就退回「值N」（跟随界面语言）
        const label = String(cfg.labels?.[index] ?? "").trim();
        out.label = label || T(`值${index + 1}`, `value ${index + 1}`);
        out.type = cfg.types[index] === "ANY" ? "*" : cfg.types[index];
    });
    resizeNode(node);
}

function resizeNode(node) {
    try {
        const size = node.computeSize?.();
        if (!size) return;
        const width = Math.max(Number(node.size?.[0]) || 0, 240);
        node.setSize?.([width, size[1]]);
        node.setDirtyCanvas?.(true, true);
    } catch (_) { /* 尺寸只是锦上添花，失败不影响功能 */ }
}

function setupNode(node) {
    if (!node || node.__gemOSReady) return;
    const selWidget = widgetOf(node, SEL_WIDGET);
    const cfgWidget = widgetOf(node, CFG_WIDGET);
    if (!selWidget || !cfgWidget) return;
    node.__gemOSReady = true;

    const cfg = readConfig(node);

    // 1) selected：STRING widget → 下拉框（同名同位置，序列化顺序不变）
    let combo = null;
    try {
        combo = ComfyWidgets?.COMBO?.(node, SEL_WIDGET, [cfg.options.map((o) => o.name), {}], app)?.widget || null;
    } catch (_) {
        combo = null;
    }
    if (combo && combo !== selWidget) {
        // 旧 STRING widget 必须摘掉，否则画布上会并排出现"下拉框 + 输入框"两行 selected
        const at = node.widgets.indexOf(selWidget);
        const from = node.widgets.indexOf(combo);
        if (from >= 0) node.widgets.splice(from, 1);
        if (at >= 0) node.widgets.splice(at, 1);
        node.widgets.splice(at >= 0 ? at : 0, 0, combo);
    } else {
        // 兜底：拿不到 COMBO 工厂时，就地把原 widget 伪装成下拉（至少能点开换值）
        combo = selWidget;
        combo.type = "combo";
        combo.options = Object.assign({}, combo.options || {}, { values: [] });
    }
    node.__gemOSCombo = combo;

    // 2) 配置 JSON 不上脸
    hideWidget(cfgWidget);

    // 3) 编辑按钮
    if (!node.widgets.some((w) => w?.__gemOSBtn)) {
        const label = T("⚙ 编辑选项", "⚙ Edit options");
        const btn = node.addWidget("button", label, null, () => openEditor(node));
        if (btn) {
            btn.__gemOSBtn = true;
            btn.serialize = false;
            btn.serializeValue = () => undefined;
        }
    }

    setComboValues(node, cfg, currentSelected(node));
    applyOutputs(node, cfg);
}

// ---------- 编辑面板 ----------
function ensureCss() {
    if (document.getElementById(CSS_ID)) return;
    const style = document.createElement("style");
    style.id = CSS_ID;
    style.textContent = `
.itsgem-os-back{position:fixed;inset:0;z-index:10000;display:flex;align-items:center;justify-content:center;background:rgba(6,5,10,.66);}
.itsgem-os-panel{box-sizing:border-box;display:flex;flex-direction:column;width:min(700px,94vw);max-height:86vh;border:1px solid rgba(${BRAND_RGB},.55);border-radius:10px;background:#12101a;box-shadow:0 24px 64px rgba(0,0,0,.72);color:#e2dcf5;font:12px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;}
.itsgem-os-head{flex:none;display:flex;align-items:center;gap:8px;padding:12px 14px;border-bottom:1px solid #241f38;}
.itsgem-os-head b{color:#f4efff;font-size:13.5px;letter-spacing:.02em;}
.itsgem-os-head .sub{color:#8a82a0;font-size:11px;}
.itsgem-os-x{margin-left:auto;width:22px;height:22px;border:1px solid #2c2a38;border-radius:5px;background:#14111c;color:#cdc3e6;font:700 13px/20px "Segoe UI",sans-serif;cursor:pointer;}
.itsgem-os-x:hover{color:#fff;border-color:${BRAND};}
.itsgem-os-body{flex:1 1 auto;min-height:0;display:flex;flex-direction:column;gap:9px;padding:12px 14px;overflow:auto;scrollbar-width:thin;}
.itsgem-os-row{display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
.itsgem-os-row label{color:#9a90b0;font-size:11px;white-space:nowrap;}
.itsgem-os-gap{flex:1 1 auto;}
.itsgem-os-select,.itsgem-os-input{box-sizing:border-box;height:24px;padding:0 7px;border:1px solid #2c2a38;border-radius:5px;background:#0d0b14;color:#e8e2f7;font:12px/22px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;outline:none;}
.itsgem-os-input{width:100%;}
.itsgem-os-select{cursor:pointer;}
.itsgem-os-select:focus,.itsgem-os-input:focus{border-color:${BRAND};}
.itsgem-os-input.bad,.itsgem-os-select.bad{border-color:#e06a6a;box-shadow:0 0 0 1px rgba(224,106,106,.4);}
.itsgem-os-name{width:150px;flex:none;}
.itsgem-os-row .itsgem-os-btn{flex:none;}
.itsgem-os-btn{box-sizing:border-box;height:24px;padding:0 10px;border:1px solid #2c2a38;border-radius:5px;background:#14111c;color:#cdc3e6;font:700 10.5px/22px "Segoe UI",sans-serif;letter-spacing:.03em;cursor:pointer;white-space:nowrap;}
.itsgem-os-btn:hover{color:#fff;border-color:${BRAND};}
.itsgem-os-btn[disabled]{opacity:.36;cursor:default;border-color:#2c2a38;color:#cdc3e6;}
.itsgem-os-btn.primary{background:${BRAND};border-color:${BRAND};color:${BRAND_INK};}
.itsgem-os-btn.primary:hover{background:#d9c4ff;border-color:#d9c4ff;color:${BRAND_INK};}
.itsgem-os-btn.step{width:24px;padding:0;font-size:13px;}
.itsgem-os-tip{padding:6px 9px;border-left:2px solid rgba(${BRAND_RGB},.6);border-radius:0 5px 5px 0;background:rgba(${BRAND_RGB},.08);color:#a9a0c2;font-size:11px;}
.itsgem-os-table{display:flex;flex-direction:column;gap:5px;padding:8px;border:1px solid rgba(${BRAND_RGB},.2);border-radius:8px;background:#0d0b14;}
.itsgem-os-tr{display:grid;grid-template-columns:22px 132px 88px minmax(0,1fr);align-items:center;gap:8px;}
.itsgem-os-lbl{width:100%;}
.itsgem-os-tr.head{color:#8a82a0;font-size:10px;letter-spacing:.08em;text-transform:uppercase;}
.itsgem-os-idx{color:#8a82a0;font-size:11px;text-align:right;font-variant-numeric:tabular-nums;}
.itsgem-os-foot{flex:none;display:flex;align-items:center;gap:8px;padding:10px 14px;border-top:1px solid #241f38;}
.itsgem-os-count{min-width:22px;text-align:center;color:#f4efff;font-weight:700;font-variant-numeric:tabular-nums;}
.itsgem-os-msg{flex:1 1 140px;min-width:0;color:#ff9b9b;font-size:11px;line-height:1.35;overflow-wrap:anywhere;}
.itsgem-os-foot .itsgem-os-btn{flex:none;}
`;
    document.head.appendChild(style);
}

function openEditor(node) {
    if (node.__gemOSEditor) {
        node.__gemOSEditor.root?.focus?.();
        return;
    }
    ensureCss();

    const cfg = readConfig(node);
    const state = {
        types: cfg.types.slice(),
        labels: cfg.labels.slice(),
        options: cfg.options.map((o) => ({ name: o.name, values: o.values.slice() })),
        active: 0,
        selIndex: -1,
    };
    const selected = currentSelected(node);
    const found = state.options.findIndex((o) => o.name === selected);
    state.selIndex = found;
    state.active = found >= 0 ? found : 0;

    const back = el("div", "itsgem-os-back");
    const panel = el("div", "itsgem-os-panel");
    panel.tabIndex = -1;

    // 头部
    const head = el("div", "itsgem-os-head");
    head.append(el("b", "", T("选项开关 · 编辑", "Option Switch · Edit")));
    head.append(el("span", "sub", T("单选 · 最多 10 个选项 / 20 个值", "single pick · max 10 options / 20 values")));
    const closeBtn = el("button", "itsgem-os-x", "×");
    closeBtn.type = "button";
    closeBtn.title = T("关闭（不保存）", "Close without saving");
    head.append(closeBtn);

    const body = el("div", "itsgem-os-body");

    // 第一行：当前编辑的选项 + 名称
    const rowTop = el("div", "itsgem-os-row");
    rowTop.append(el("label", "", T("选项", "Option")));
    const optSelect = el("select", "itsgem-os-select");
    rowTop.append(optSelect);
    const addOption = el("button", "itsgem-os-btn", T("＋ 选项", "+ Option"));
    const copyOption = el("button", "itsgem-os-btn", "+ copy");
    const delOption = el("button", "itsgem-os-btn", T("－ 删除", "- Remove"));
    addOption.type = "button";
    copyOption.type = "button";
    delOption.type = "button";
    addOption.title = T("新增一个选项（最多 10 个）", "Add an option (max 10)");
    copyOption.title = T("复制当前选项：名称加 _copy，类型与值照搬", "Duplicate the current option: name gets _copy, same values");
    delOption.title = T("删除当前选项（至少保留 1 个）", "Remove the current option (keep at least 1)");
    rowTop.append(addOption, copyOption, delOption, el("span", "itsgem-os-gap"));
    rowTop.append(el("label", "", T("名称", "Name")));
    const nameInput = el("input", "itsgem-os-input itsgem-os-name");
    nameInput.type = "text";
    nameInput.maxLength = 60;
    nameInput.placeholder = T("给这个选项起个名字", "Name this option");
    rowTop.append(nameInput);

    const tip = el("div", "itsgem-os-tip", T(
        "类型按“值位置”共享：改第 2 个值的类型，所有选项的第 2 个值一起变。名称也按位置共享，会显示在节点右侧的输出口上。",
        "Types and names are shared per value slot: changing slot 2 retypes slot 2 for every option, and the name is shown on that output port."));

    const table = el("div", "itsgem-os-table");
    body.append(rowTop, tip, table);

    // 底栏：值个数 + 提示 + 取消/保存
    const foot = el("div", "itsgem-os-foot");
    foot.append(el("label", "", T("值个数", "Values")));
    const minusBtn = el("button", "itsgem-os-btn step", "−");
    const countEl = el("span", "itsgem-os-count", "0");
    const plusBtn = el("button", "itsgem-os-btn step", "＋");
    minusBtn.type = "button";
    plusBtn.type = "button";
    minusBtn.title = T("少一个值（至少 1 个）", "Remove one value slot (min 1)");
    plusBtn.title = T("多一个值（最多 20 个）", "Add one value slot (max 20)");
    foot.append(minusBtn, countEl, plusBtn);
    const msg = el("span", "itsgem-os-msg", "");
    foot.append(msg);
    const cancel = el("button", "itsgem-os-btn", T("取消", "Cancel"));
    const save = el("button", "itsgem-os-btn primary", T("保存", "Save"));
    cancel.type = "button";
    save.type = "button";
    foot.append(cancel, save);

    panel.append(head, body, foot);
    back.append(panel);

    const abort = new AbortController();
    const { signal } = abort;

    function close() {
        abort.abort();
        back.remove();
        node.__gemOSEditor = null;
    }

    // ---------- 渲染 ----------
    function render() {
        const option = state.options[state.active];
        // 任何一次改动都让上一次的「减线确认」作废
        state.pendingTrim = null;

        optSelect.textContent = "";
        state.options.forEach((item, index) => {
            const op = el("option", "", item.name);
            op.value = String(index);
            optSelect.append(op);
        });
        optSelect.value = String(state.active);

        if (document.activeElement !== nameInput) nameInput.value = option.name;
        countEl.textContent = String(state.types.length);

        addOption.disabled = state.options.length >= MAX_OPTIONS;
        copyOption.disabled = state.options.length >= MAX_OPTIONS;
        delOption.disabled = state.options.length <= 1;
        plusBtn.disabled = state.types.length >= MAX_VALUES;
        minusBtn.disabled = state.types.length <= 1;

        table.textContent = "";
        const headRow = el("div", "itsgem-os-tr head");
        headRow.append(
            el("span", "", "#"),
            el("span", "", T("名称", "Name")),
            el("span", "", T("类型", "Type")),
            el("span", "", T("值", "Value")));
        table.append(headRow);
        state.types.forEach((type, index) => table.append(valueRow(index, type)));
    }

    function valueRow(index, type) {
        const row = el("div", "itsgem-os-tr");
        row.append(el("span", "itsgem-os-idx", String(index + 1)));

        // 值名称：所有选项共用，直接作为输出口的显示名
        const labelInput = el("input", "itsgem-os-input itsgem-os-lbl");
        labelInput.type = "text";
        labelInput.maxLength = 40;
        labelInput.value = String(state.labels[index] ?? "");
        labelInput.placeholder = T(`默认「值${index + 1}」`, `default "value ${index + 1}"`);
        labelInput.title = T("这个值的名称（所有选项共用，显示在输出口上）", "Name of this value (shared by all options, shown on the output port)");
        labelInput.addEventListener("input", () => {
            state.labels[index] = labelInput.value;
            labelInput.classList.remove("bad");
            msg.textContent = "";
        }, { signal });
        row.append(labelInput);

        const typeSelect = el("select", "itsgem-os-select");
        TYPES.forEach((name) => {
            const op = el("option", "", name);
            op.value = name;
            typeSelect.append(op);
        });
        typeSelect.value = type;
        typeSelect.title = T("这个位置的类型（所有选项共用）", "Type of this slot (shared by all options)");
        typeSelect.addEventListener("change", () => {
            const next = typeSelect.value;
            state.types[index] = next;
            // 类型变了，把这一列所有选项的值按新类型收一遍，避免留下非法内容
            state.options.forEach((item) => { item.values[index] = adaptValue(item.values[index], next); });
            render();
        }, { signal });
        row.append(typeSelect);

        let cell;
        if (type === "BOOLEAN") {
            cell = el("select", "itsgem-os-select itsgem-os-val");
            ["true", "false"].forEach((word) => {
                const op = el("option", "", word);
                op.value = word;
                cell.append(op);
            });
            const current = isTrueWord(state.options[state.active].values[index]) ? "true" : "false";
            state.options[state.active].values[index] = current;
            cell.value = current;
            cell.addEventListener("change", () => {
                state.options[state.active].values[index] = cell.value;
                cell.classList.remove("bad");
            }, { signal });
        } else {
            cell = el("input", "itsgem-os-input itsgem-os-val");
            cell.type = "text";
            cell.value = String(state.options[state.active].values[index] ?? "");
            cell.placeholder = PLACEHOLDER[type] || "";
            cell.addEventListener("input", () => {
                state.options[state.active].values[index] = cell.value;
                cell.classList.remove("bad");
                msg.textContent = "";
            }, { signal });
        }
        row.append(cell);
        return row;
    }

    function markBad(slot) {
        const rows = table.querySelectorAll(".itsgem-os-tr");
        const row = rows[slot + 1];
        if (!row) return;
        const cell = row.querySelector(".itsgem-os-val");
        cell?.classList.add("bad");
        cell?.focus?.();
    }

    function markBadLabel(slot) {
        const rows = table.querySelectorAll(".itsgem-os-tr");
        const row = rows[slot + 1];
        if (!row) return;
        const input = row.querySelector(".itsgem-os-lbl");
        input?.classList.add("bad");
        input?.focus?.();
    }

    // ---------- 交互 ----------
    optSelect.addEventListener("change", () => {
        state.active = Number(optSelect.value) || 0;
        msg.textContent = "";
        render();
    }, { signal });

    nameInput.addEventListener("input", () => {
        const option = state.options[state.active];
        if (!option) return;
        option.name = nameInput.value;
        const chip = optSelect.options[state.active];
        if (chip) chip.textContent = nameInput.value.trim() || "…";
    }, { signal });

    addOption.addEventListener("click", () => {
        if (state.options.length >= MAX_OPTIONS) return;
        let index = state.options.length + 1;
        let name = T(`选项${index}`, `Option ${index}`);
        while (state.options.some((o) => o.name === name)) {
            index += 1;
            name = T(`选项${index}`, `Option ${index}`);
        }
        state.options.push({ name, values: state.types.map(defaultFor) });
        state.active = state.options.length - 1;
        msg.textContent = "";
        render();
    }, { signal });

    // 复制当前选项：名称加 _copy（重名再补 (2)），类型共享、值照搬
    copyOption.addEventListener("click", () => {
        if (state.options.length >= MAX_OPTIONS) return;
        const source = state.options[state.active];
        if (!source) return;
        // 连点复制时别叠成 a_copy_copy_copy：先剥掉已有的 _copy / _copy (2)，再补后缀
        const raw = String(source.name ?? "").trim() || T("选项", "Option");
        const stem = raw.replace(/\s*_copy(\s*\(\d+\))?$/i, "").trim() || raw;
        const base = `${stem}_copy`;
        let name = base;
        let suffix = 2;
        while (state.options.some((o) => o.name === name)) {
            name = `${base} (${suffix})`;
            suffix += 1;
        }
        state.options.push({ name, values: source.values.slice() });
        state.active = state.options.length - 1;
        msg.textContent = "";
        render();
    }, { signal });

    delOption.addEventListener("click", () => {
        if (state.options.length <= 1) return;
        state.options.splice(state.active, 1);
        if (state.selIndex === state.active) state.selIndex = -1;
        else if (state.selIndex > state.active) state.selIndex -= 1;
        state.active = Math.min(state.active, state.options.length - 1);
        msg.textContent = "";
        render();
    }, { signal });

    plusBtn.addEventListener("click", () => {
        if (state.types.length >= MAX_VALUES) return;
        const type = state.types[state.types.length - 1] || "STRING";
        state.types.push(type);
        state.labels.push("");
        state.options.forEach((item) => item.values.push(defaultFor(type)));
        render();
    }, { signal });

    minusBtn.addEventListener("click", () => {
        if (state.types.length <= 1) return;
        state.types.pop();
        state.labels.pop();
        state.options.forEach((item) => item.values.pop());
        render();
    }, { signal });

    cancel.addEventListener("click", close);
    closeBtn.addEventListener("click", close);
    back.addEventListener("pointerdown", (event) => {
        if (event.target === back) close();
    }, { signal });
    window.addEventListener("keydown", (event) => {
        if (event.key === "Escape") close();
    }, { signal });
    // 别让面板里的滚轮/按键串到画布（缩放、删除节点）
    for (const type of ["pointerdown", "wheel", "keydown", "contextmenu"]) {
        panel.addEventListener(type, (event) => event.stopPropagation(), { signal });
    }

    save.addEventListener("click", () => {
        msg.textContent = "";

        // 名称：空名 / 重名当场拦下，不去偷偷改别的选项
        const edited = state.options[state.active];
        const nameNow = String(edited?.name ?? "").trim();
        if (!nameNow) {
            msg.textContent = T("选项名称不能为空", "Option name cannot be empty");
            return;
        }
        const clash = state.options.findIndex(
            (o, i) => i !== state.active && String(o.name ?? "").trim() === nameNow);
        if (clash >= 0) {
            msg.textContent = T(
                `名称「${nameNow}」和另一个选项重复了，换一个`,
                `Name "${nameNow}" is already used by another option`);
            return;
        }
        edited.name = nameNow;

        // 值名称：留空 = 用默认「值N」；重名会让人分不清输出口，直接拦下
        const labels = state.types.map((_, index) => String(state.labels[index] ?? "").trim());
        const seenLabel = new Map();
        for (let index = 0; index < labels.length; index += 1) {
            const label = labels[index];
            if (!label) continue;
            if (seenLabel.has(label)) {
                msg.textContent = T(
                    `值名称「${label}」重复了（第 ${seenLabel.get(label) + 1} 个和第 ${index + 1} 个值），换一个`,
                    `Value name "${label}" is used twice (slots ${seenLabel.get(label) + 1} and ${index + 1})`);
                markBadLabel(index);
                return;
            }
            seenLabel.set(label, index);
        }
        state.labels = labels;

        // 值体检：第一处不合格就停，指到具体选项 / 位置
        let bad = null;
        for (let slot = 0; slot < state.types.length && !bad; slot += 1) {
            for (let i = 0; i < state.options.length && !bad; i += 1) {
                const reason = badValue(state.options[i].values[slot], state.types[slot]);
                if (reason) bad = { slot, option: i, reason };
            }
        }
        if (bad) {
            state.active = bad.option;
            render();
            msg.textContent = T(
                `选项「${state.options[bad.option].name}」第 ${bad.slot + 1} 个值：${bad.reason}`,
                `Option "${state.options[bad.option].name}", value ${bad.slot + 1}: ${bad.reason}`);
            markBad(bad.slot);
            return;
        }

        // 值个数变少会砍掉输出口，后段还有线就先提示，再点一次才执行（不用原生弹窗，别卡住页面）
        const nextCount = state.types.length;
        let linked = 0;
        if (nextCount < node.outputs.length) {
            for (let i = nextCount; i < node.outputs.length; i += 1) {
                linked += node.outputs[i]?.links?.length || 0;
            }
        }
        if (linked) {
            const want = `trim:${nextCount}:${linked}`;
            if (state.pendingTrim !== want) {
                state.pendingTrim = want;
                msg.textContent = T(
                    `减少值个数会断开 ${linked} 条已经连好的线，确认的话再点一次「保存」`,
                    `Fewer value slots will disconnect ${linked} link(s) - click Save again to confirm`);
                return;
            }
        }
        state.pendingTrim = null;

        const nextConfig = {
            version: 1,
            types: state.types.slice(),
            labels: state.labels.slice(),
            options: state.options.map((o) => ({ name: o.name, values: o.values.slice() })),
        };
        const cfgWidget = widgetOf(node, CFG_WIDGET);
        if (cfgWidget) cfgWidget.value = JSON.stringify(nextConfig);

        const keep = state.selIndex >= 0 && state.selIndex < state.options.length
            ? state.options[state.selIndex].name
            : state.options[state.active]?.name;
        setComboValues(node, nextConfig, keep);
        applyOutputs(node, nextConfig);
        node.setDirtyCanvas?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);
        close();
    });

    render();
    document.body.append(back);
    panel.focus?.();
    node.__gemOSEditor = { root: panel, state };
}

// ---------- 注册 ----------
app.registerExtension({
    name: "ItsGemTools.OptionSwitch",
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
            if (this.__gemOSReady) {
                const cfg = readConfig(this);
                setComboValues(this, cfg);
                applyOutputs(this, cfg);
            }
            return result;
        };
    },
    nodeCreated(node) {
        if (node?.type === NODE_TYPE) setupNode(node);
    },
});

// 轮询兜底：新版前端对已有节点不一定触发 nodeCreated（工作流加载 / 粘贴 / 撤销）
setInterval(() => {
    try {
        const graph = app && app.graph;
        if (!graph) return;
        const nodes = (typeof graph.getNodes === "function" ? graph.getNodes() : graph._nodes) || [];
        for (const node of nodes) {
            if (node?.type === NODE_TYPE && !node.__gemOSReady) setupNode(node);
        }
    } catch (_) { /* 忽略 */ }
}, 1200);