// 中文界面上，本包自己画出来的控件（面板、按钮、菜单）也显示中文。
// 规则在 ../shared/i18n.mjs，词表在 ../shared/i18n_zh.mjs；
// 语言在页面加载时读一次，设置里改了语言需要刷新页面。
import { app } from "../../../scripts/app.js";
import { chineseActive, followFaces, useLocaleSource } from "../shared/i18n.mjs";

app.registerExtension({
  name: "itsgem.i18n",
  async setup() {
    useLocaleSource(() => app.ui?.settings?.getSettingValue?.("Comfy.Locale"));
    if (chineseActive()) followFaces(document.body);
  },
});