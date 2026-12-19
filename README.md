# ComfyUI-ItsGemTools

**剪映 / Photoshop 式调色面板 + 面部处理（美颜）自定义节点包，零 AI 模型、纯算法、实时预览。**

- **调色（Adjust）**：复现剪映「调节」与「效果」两套面板——色温 / 色调 / 饱和度 / 自然饱和度 / 亮度 / 对比度 / 高光 / 阴影 / 白色 / 黑色 / 光感 + 锐化 / 清晰 / 颗粒 / 褪色 / 暗角，共 18 个拖动条，色彩参数带**渐变色条**与白色指示线，拖动即自动刷新预览。
- **面部处理（Skin Beauty）**：复现剪映「美颜美体 → 皮肤管理」——磨皮 / 美白 / 匀肤 / 丰盈 / 祛斑祛痘 / 祛法令纹 / 祛黑眼圈 / 清晰，内置肤色检测，**只作用于皮肤**，可选 SAM3 面部 MASK 做**精准分区**，边缘自动羽化。
- 配套：图层合成（PNG 叠加 / 画中画）、掩码双向羽化、前后对比预览、Image Compare A/B 滑动对比、中英双语界面、淡紫主题。

全部为传统图像处理算法（torch 实现），**不加载任何大模型，实时出图**，适合在 4090 等任意 GPU/CPU 上流畅调参。

---

## 功能亮点

| 节点 | 对应剪映 / PS 功能 | 说明 |
|---|---|---|
| **Adjust Color & Effect** | 剪映「调节 + 效果」 / PS Camera Raw | 18 个拖动条一把调完：色彩 4 + 明度 7 + 光感 1 + 效果 5；色温/色调/饱和度/自然饱和度带彩色渐变轨道；`auto_refresh` 开启后 1 秒防抖自动刷新预览 |
| **Skin Beauty** | 剪映「美颜美体 → 皮肤管理」 | 磨皮、美白、匀肤、丰盈、祛斑祛痘、祛法令纹、祛黑眼圈、清晰；内置肤色检测默认只作用皮肤；可选 MASK 精准分区；`feather` 控制边缘羽化 |
| **Layer Composite** | PS 图层 / 剪映画中画 | 两张 PNG 叠加为一张；RGBA 透明通道自动识别；6 种混合模式；不透明度；等比居中或拉伸 |
| **maskfeather** | PS 蒙版羽化 | 按有符号欧氏距离对掩码双向羽化（向内/向外像素可分别控制），输出透明 PNG |
| **Set Image Alpha / Set Masked Alpha** | 图层透明度控制 | 整图或仅遮罩区域设定 Alpha |
| **Before/After Preview** | 剪映对比视图 | 原图与调色结果并排实时对比 |
| **Image Compare A/B** | 修图软件对比模式 | SLIDE 滑动逐帧揭示 A/B，A/B 一键切换，面板内嵌预览 |
| **Mask Compare A/B** | 遮罩前后对比（grow / blur / 重绘前后差多少） | 与 Image Compare 同一套交互，输入换成 MASK：A 染淡紫、B 染青绿（alpha 即遮罩值，羽化软边看得见过渡），底部给出各自尺寸 / 覆盖率与两张遮罩的 IoU；`mask_a` 原样透传，可串在遮罩流程中间 |
| **Tiled Upscale / Tiled Upscale Stitch** | 分块放大（Qwen 编辑链） | 复刻 AusBoss 切块/拼回逻辑；Stitch 端新增 FFT 相位相关亚像素几何配准，消除 QwenImage 2.1 + 自训 LoRA 重绘导致的接缝偏移 / 重影；32 倍数对齐，纯 torch 零额外依赖 |
| **Tiled Square Upscale** | 正方形固定边长切块（对齐 2048 训练切片） | 所有 tile 恒为 `tile_size × tile_size`（默认 2048²，宽高比 1.0）；起点在图内均分、首尾贴边、每块完整不缩水；输出接口与 Tiled Upscale 完全一致，拼回直接用现有 Tiled Upscale Stitch |
| **Color Calibrator** | 双图颜色校准 | 复刻 BlueBox `ColorCalibratorBlueBox`：自动对比两图检测变化区 → 遮罩外逐通道仿射校色 → 锚点对比度回压 → 遮罩外低频回贴（高频保留）或原图回贴；输出 image / mask / changed_ratio |
| **Image Crop By Mask** | 按遮罩自动裁切 | 复刻 KJNodes `ImageCropByMask`：按 mask 非零区外接框裁图，零 widget、与原版逐像素一致；空遮罩 / 混合尺寸 / 遮罩分辨率不符三条原版会崩的路径改为安全降级 |
| **Size Multiple Crop（边长倍数裁剪）** | 尺寸对齐（倍数校验） | 进 VAE / 分块 / 缩放节点之前，把宽高不是 a 整数倍的余数切掉：左上 / 右上 / 左下 / 右下 / 四周居中五向可选，不缩放不补边；`info` 口回报 原尺寸→新尺寸 与每边切了几像素 |
| **Image Folder（批量出图）** | 相册式批量取图 | 复刻 AusBoss `Image Folder 🆎`：瓦片相册里点选照片（单击勾选 / Shift 段选 / All / None / Add / ↻）、`one per run` 每跑一次出一张并自动推进、input/output 目录树 Browse、外部文件夹一键复制进 input；9 个 widget / 5 个输出与原版一一对应，工作流可原位替换 |
| **Image Gallery（多图加载预览）** | 文件夹图片浏览器 + 图像源 | 添加一个或多个文件夹，网格预览全部图片缩略图与文件名；每张图一个独立 IMAGE 输出槽（`img_1` …，上限 24），圆点贴在对应缩略图右上角直接起拖，可分别拉线连到不同下游（如 Compare A/B），一个槽原生支持一槽多连；超出上限的图片统一走 `batch` 批次槽；`−`/`+` 切换 1~3 列、懒加载、名单随工作流保存；`batch/mask/filename/count` 固定槽连结点全部隐藏 |
| **Set / Get Image Variable** | 跨节点传递图片 | 全局图像变量：Set 写入（image 透传）、Get 按 key 读取，大型工作流免拉长线 |
| **Label** | 工作流注释 / 分区说明 | 浮动文字标签：双击就地改文案（回车或点外部生效），字号 / 字体 / 字色 / 对齐 / 背景（含 8 位 HEX 半透明）/ 内边距 / 圆角 / 角度全可调，支持 `\n` 换行 |
| **Option Switch（选项开关）** | 参数预设开关（rgthree / KJNodes 的 Any Switch 语义） | 无输入，单选切一整套参数：选项最多 10 个、每个选项最多 20 个值；类型与值名称都按位置共享（INT / FLOAT / STRING / BOOLEAN / ANY），每个值可自定义名称并直接显示在输出口上；`+ copy` 一键复制当前选项（名称加 `_copy`）；选中哪个选项，就把那套值按位置送到对应输出口，口数与类型随配置自动伸缩 |
| **LoRA Stack（LoRA 堆栈）** | rgthree `Lora Loader Stack` + `Power Lora Loader` 合体 | `model` 必填、`clip` 可选（不接不报错）；`＋ Add Lora` 想加几行加几行，加完直接弹菜单选文件；表头 `Toggle All` 是**全局**总开关（关掉整栈直通，不改每行开关）、每行胶囊开关只管自己；列标题 `强度 / Lora` 单独一行贴在 Lora 列表上方；`＋ Add Lora` 为紫色按钮；外部强度插槽贴最左列（和 model/clip 同一条竖线，原生 widget 输入槽），接上线就只隐藏该行强度、名字仍可切换、✕ 仍可删行；行内从左到右是「插槽 → 胶囊开关 → ◀ 强度 ▶ → Lora 名 → ✕」 |

> **接口排序规范**：本包所有节点统一遵循——含 `image` 与 `mask` 输入时，**image 在上、mask 在下**；同时含 `foreground` / `background` 时，**foreground 在上、background 在下**。避免交叉连线，提升工作流可读性。

## 特色

- **纯算法零依赖模型**：磨皮、美白、调色全部用频率分离 / 肤色加权 / 亮度分区等传统算法实现，实时可调，不吃显存。
- **精准面部处理（可选 SAM3 分区）**：把 `SAM3_Detect` 输出的面部/皮肤 MASK 接进 `Skin Beauty` 的 `mask` 输入，即可只处理人脸区域，边缘自动羽化过渡，等效剪映「单人脸 + 皮肤管理」模式。
- **剪映式交互**：渐变色条、白色指示线、拖动条数值框分离布局、自动刷新防抖（1 秒停稳才刷）、淡紫主题外观。
- **中英双语**：节点标题与对比面板按钮跟随 ComfyUI 界面语言自动切换，也可节点右键菜单手动固定。

## 安装

### 方式一：ComfyUI Manager（已收录后）打开 ComfyUI Manager → 安装自定义节点 → 搜索 **ItsGemTools** → 安装。

### 方式二：git clone
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/<你的GitHub名>/ComfyUI-ItsGemTools.git
```

### 方式三：手动
将 `ComfyUI-ItsGemTools` 文件夹放入 `ComfyUI/custom_nodes/`，确认结构：
```
ComfyUI/custom_nodes/ComfyUI-ItsGemTools/
├── __init__.py
├── nodes.py
├── itsgem_image_folder.py        # 批量出图（文件夹）后端：节点 + 三条 /itsgemtools/image_folder 路由
└── web/extensions/
    ├── itsgemtools_auto_refresh.js
    ├── itsgemtools_compare.js
    ├── itsgemtools_appearance.js
    ├── itsgemtools_i18n.js
    ├── itsgemtools_label.js
    ├── itsgemtools_setget.js
    └── itsgemtools_image_folder.js
```

**然后重启 ComfyUI**（前端扩展需重启加载；若改过扩展文件建议浏览器 Ctrl+Shift+R 硬刷新）。

在节点搜索框搜索：`Adjust Color & Effect`、`Skin Beauty`、`Layer Composite`、`maskfeather`、`Before/After Preview`、`Image Compare A/B`、`Label`、`Color Calibrator`、`Image Folder`。

## 快速上手

### 1. 调色（剪映「调节 + 效果」）
```
Load Image → Adjust Color & Effect（色温=-10、对比度=20、清晰=15）→ Preview Image
```
拖任意参数，预览 1 秒停稳后自动刷新；色温/色调/饱和度/自然饱和度四行带渐变色条。

### 2. 美颜（剪映「皮肤管理」）
```
Load Image → Skin Beauty（磨皮=50、美白=30、祛黑眼圈=20）→ Preview Image
```
- 不加 MASK：自动检测肤色，只对皮肤区磨皮/美白。
- 加 SAM3 精准分区：
```
Load Image
 → CheckpointLoaderSimple(sam3.1_multiplex_fp16.safetensors)
 → CLIPTextEncode("face, skin.") → SAM3_Detect (MASK)
 → Skin Beauty 的 mask 输入
```

### 3. 图层合成（两张 PNG 叠一张）
```
Load Image(背景) + Load Image(透明PNG前景) → Layer Composite → Preview / Save
```
前景带 Alpha 通道自动识别；想用 MASK 当透明度就接 `foreground_mask`。

### 4. 前后对比
```
Load Image ─┬─> Adjust Color & Effect ─┬─> after ─┐
            └─> before ────────────────┴─> Before/After Preview -> Preview Image
```

### 5. 批量出图（一文件夹照片，每跑一张）
```
Image Folder（source=input、folder=case、勾好 7 张、run=one per run、after_run=next）
 → 你的重绘 / 裁剪链 → Save Image（文件名前缀带 %index%）
```
面板上点照片勾选（Shift 单击连选一段），`A` 全选 / `N` 全不选；想用别的文件夹点 `Browse`，想把硬盘上的图库搬进来就 `Add → 整个文件夹`。

## 节点详解

### Adjust Color & Effect（节点键 `Adjust`）
18 个拖动条，全部 0 基准、步进 1，中文提示悬停可见：

| 组 | 参数 |
|---|---|
| 色彩 | 色温、色调、饱和度、自然饱和度（带渐变色条） |
| 明度 | 亮度、对比度、高光、阴影、白色、黑色 |
| 光感 | 光感（剪映特色：通透感） |
| 效果 | 锐化、清晰、颗粒、褪色、暗角 |
| 开关 | auto_refresh（仅本节点自动刷新预览，不影响全局） |

旧节点 `Adjust Color` / `Adjust Effect` 保留兼容，历史工作流不受影响。

### Skin Beauty（节点键 `SkinBeauty`）
| 参数 | 效果 |
|---|---|
| 磨皮 | 频率分离平滑皮肤高频细节（瑕疵/毛孔） |
| 美白 | 肤色区提亮，高光保护不过曝 |
| 匀肤 | 肤色不均匀区域向平均肤色统一 |
| 丰盈 | 柔焦 + 中暗区高光提升，饱满光泽 |
| 祛斑祛痘 | 局部平滑细节密集区（斑点/痘印） |
| 祛法令纹 | 脸部暗部宽幅平滑 |
| 祛黑眼圈 | 眼部暗区提亮 |
| 清晰 | 局部对比度增强（通透） |
| 羽化 | 区域边缘过渡柔和度（默认 20） |
| 输入 | `image` 必填；`mask` 可选（SAM3 等任意 MASK） |

区域权重 = **肤色检测 ∩ 外部 MASK**，再整体羽化 → 等效「单人脸 + 皮肤管理」。

### Layer Composite（节点键 `LayerComposite`）
- 前景 Alpha 优先级：4 通道 RGBA → 可选 `foreground_mask` → 不透明
- 混合模式：normal / multiply / screen / overlay / soft_light / hard_light
- `opacity` 不透明度 0–100；`fit`：stretch 铺满 / contain 等比居中

### maskfeather（节点键 `maskfeather`，旧名 SAM3DistanceFeather）
对 MASK 按阈值二值化后，以有符号欧氏距离向内外双向羽化（`inner_feather_px` / `outer_feather_px`），输出 4 通道透明 PNG 与羽化后 MASK。输出端顺序：`rgba_image`（IMAGE）在上、`feathered_mask`（MASK）在下。

### Before/After Preview
`before` + `after` 两图并排（可选间隔），缩放到同一尺寸实时对比。

### Image Compare A/B（节点键 `ItsGemImageCompare`，显示名 Image Compare A/B）
面板内嵌预览：SLIDE 滑动分割线逐步揭示 B 图，A/B 一键切换；尺寸标注、状态提示；模式随工作流保存。不覆盖 ComfyUI 内置 Compare Images 节点。
- **预览区不吞滚轮**：鼠标停在预览上滚动时，事件转交画布处理，行为与把鼠标放在画布空白处完全一致——跟随设置 `Comfy.Canvas.MouseWheelScroll`（`zoom` 滚轮缩放 / `panning` 滚轮平移），Ctrl/⌘ 强制缩放，Shift 横向，缩放锚点在指针处。
- **预览区不吞中键**：鼠标按在预览上按住中键拖拽，画布照常平移（拖出面板也跟手、在面板外松手也正常收尾）；滚轮/中键都转交给画布自己的处理器，拖动阈值、`Ctrl+Shift` 拖拽缩放开关、光标表现与在画布空白处操作完全一致。左键点击/拖拽面板的行为不变。

### Mask Compare A/B（节点键 `ItsGemMaskCompare`，显示名 Mask Compare A/B）
和 Image Compare A/B 同一套交互，只是输入换成两张 MASK：SLIDE 拖动分割线逐段揭示 B，A / B 按钮整面切换，模式随工作流保存。
- **为什么要染色**：遮罩本身没有颜色，两张灰度遮罩叠在一起只能看出"有没有差"，看不出"哪张是哪张"。这里把遮罩值当 alpha、A 染淡紫 `#c4a6ff`、B 染青绿 `#56e0c8`，面板底色是深色——有遮罩的地方发亮、没有的地方透明，羽化软边仍然读得出过渡，A/B 各是什么颜色一眼分开（徽标颜色与画面颜色一一对应）。
- **底部数据条**：`1024×1024 · A cover 38.4% · B cover 37.9% · IoU 96.2%`。覆盖率就是遮罩均值；IoU 在两张遮罩**同尺寸**时才给（不同尺寸没有可比空间，宁可显示"需同尺寸"也不做隐式缩放），全空视为完全一致 = 100%。
- **透传**：`mask_a` 原样输出，节点可串在流程中间（Grow → 本节点 → Set Latent Noise Mask）。
- **预览区不吞滚轮 / 不吞中键**：与 Image Compare 面板同一套转发（转交画布自己的 `processMouseWheel` / `processMouseDown`），滚轮缩放、中键平移、拖出面板跟手的行为与把鼠标放在画布空白处完全一致。
- **命中执行缓存也会出图**：打开已保存的工作流直接点运行时，ComfyUI 走 `execution_cached`、不会给节点发 `onExecuted`，面板会一直空着。本节点自己按 `prompt_id` 回查历史输出补图，不用先改一个参数再跑。

### Set Image Variable / Get Image Variable（节点键 `SetImageVar` / `GetImageVar`）
全局图像变量（进程内存储），方便大型工作流跨节点传递图片、避免拉长线：
```
Set Image Variable（key=my_image，image=任意 IMAGE）→ 串在流程中
... 任意位置放 Get Image Variable（key=my_image）→ 输出刚才存入的 image
```
- Set：`key` 变量名 + 可选 `image`（不连 image 也可，仅声明变量名）；连 image 时原样透传输出。Set 标记为输出节点（OUTPUT_NODE）：ComfyUI 只执行"输出可达集"，若不标记，未连线的 Set 会被当作孤立节点跳过执行、变量永远为空
- Get：`key` 变量名，输出存入的 IMAGE；**零等待、无依赖**——Set 是执行根（OUTPUT_NODE），同一运行内必然先于 Get 执行并写入；节点已禁止输出缓存（IS_CHANGED），每次运行都重新读取变量。仅当单独运行/部分执行且 Set 未执行时，输出 1×1 占位黑图并在节点上提示，流程不中断
- 存储位于内存，重启 ComfyUI 后清空

### Label（节点键 `Label (ItsGemTools)`）
浮动文字标签，给工作流分区、写说明用；**渲染与编辑全在前端完成**（后端仅注册空实现类让后端认识类型，不参与任何执行逻辑），文本 = 节点标题：
- **改文案**：双击节点 → 就地弹出输入框，改完**按回车或点击节点外区域**立即生效，Esc 取消；标题支持 `\n` 字面序列换行
- **改样式**：右键 → Properties：字号 / 字体 / 字色 / 对齐（left / center / right）/ 背景色 / 内边距 / 圆角 / 角度（度）
- **半透明**：颜色支持 8 位 HEX——`#FFFFFF` 不透明白，`#FFFFFF88` 半透明白、`#00000066` 半透明黑（背景与文字均支持）
- **固定**：右键 → Pin 把标签钉在画布上并让点击穿透，再次右键取消
- **命名**：`Label (ItsGemTools)` 带品牌后缀，与 rgthree 等第三方 `Label (…)` 互不冲突、不会被合并覆盖；搜索框输入 `label` 即可前缀命中

### Fast Groups Bypasser（节点键 `Fast Groups Bypasser (ItsGemTools)`）
复刻 rgthree-comfy 的 `Fast Groups Bypasser (rgthree)`，改成**本包淡紫主题**、文案与行为按自有习惯重写；**纯前端虚拟节点**（后端仅注册空实现让后端认识类型，不参与任何执行）：
- **它和组是怎么建立关系的（重点）**：**不靠连线**。节点定期（450ms）枚举当前工作流全部分组，对每个组判断「**哪些节点的中心点落在该组的矩形框内**」，这些节点就是这个组的成员。所以把节点拖进组框 = 归这个开关管，拖出去 = 自动不管；组改名、拖动、新建、删除都会自动跟上，无需刷新
- **一行 = 一个组**：行左侧的小色条就是该组在画布上的边框颜色；右侧显示 `启用 / 关闭 / 部分关闭` 与圆点，**状态是从组内节点的真实 `mode` 读回来的**——你在别处手动关掉其中一个节点，这行立刻变「部分关闭」
- **点一下**：整组在 `启用(0)` ↔ `关闭(4，即 ComfyUI 的 Bypass/旁路)` 之间翻转（存量大组内只要还有启用节点就整体关闭，否则整体启用）
- **右侧箭头**：把画布定位并缩放到该组
- **右键 → Properties**：`matchTitle`（只保留标题匹配的组，支持正则，如 `放大|缩小`）、`matchColors`（只保留指定颜色的组，逗号分隔，支持颜色名与 `#rrggbb`）、`showAllGraphs`（默认关闭：只列当前画布可见的组；打开后才把子图内部的组也列进来）、`sort`（position / alphanumeric / custom alphabet）、`customSortAlphabet`（自定义排序字母表）、`toggleRestriction`（`max one` / `always one`，单选式分组）
- **右键菜单**：全部关闭 / 全部启用 / 全部翻转 / 重新扫描分组；节点上按 `?` 或右键 Help 看内置说明
- **命名隔离**：带 `(ItsGemTools)` 后缀，与 rgthree 原节点**互不冲突、可同画布共存**；分类 `ItsGemTools`，已登记进 `itsgemtools_appearance.js` 的 `NODE_TYPES`
- **一处主动改进**：组内的 `Note` / `MarkdownNote` / `Label (ItsGemTools)` 与节点自身**不参与开关切换**——否则整组关闭会把标签和备注一起变灰看不见

### Tiled Upscale / Tiled Upscale Stitch（节点键 `GemTiledUpscale` / `GemTiledUpscaleStitch`）
复刻自 ComfyUI-AusBoss 的 `Tiled Upscale 🆎` / `Tiled Upscale Stitch 🆎`（切块 / 拼回逻辑与原版一致），并在 **Stitch 端新增 tile 级亚像素几何配准**，专治 QwenImage 2.1 + 自训 LoRA 重绘导致的接缝偏移 / 重影：
- **用法**：`Tiled Upscale (ItsGemTools)` 切 tile（megapixels / tile_megapixels / overlap / multiple / max_growth / enforce_qwen_tile_limit，32 倍数对齐）→ 采样器逐 tile 重绘 → `Tiled Upscale Stitch (ItsGemTools)` 拼回。与原 AusBoss 节点**成对替换**（stitcher 互相不兼容）。
- **对齐机制**：每个重绘 tile 与**已拼入的邻接 tile 卡通输出**做 **FFT 相位相关**（纯 torch，无 cv2 依赖），估计亚像素平移并归位后再混合（左/上邻居各测一次取峰更高者，诊断输出 `shift=(…) via left|up`）；**全分辨率估计**（长边超 2048 才降采样），避免小缩略图把大 tile 的几像素位移抹成亚像素噪声——这是大图偏移"修了又犯"的隐藏来源。
  - **为什么不拿源照片当配准参考**：Qwen 卡通化后与照片特征域差异太大，相位相关峰只有 0.02~0.03（阈值 0.10），全部 `skipped`、接缝零修正——正是重影 / 偏移的根源。参考改为卡通输出后同域对齐，峰显著提升、能真正测出相邻相对错位。
  - **配准参考用原始内容而非拼接快照**：窄带混合会让先写邻居在共享区 mask 让出（权重≈0），快照共享区内容≈0 会再次导致配准失败；配准参考单独维护"未乘 mask 的原始重绘累加"，共享区始终保留邻居完整内容。
- **可靠度保护**：低纹理（纯色 / 均匀区）或位移超过 `max_align_shift` 时自动跳过配准，退化为原版行为，绝不错误配准；边界 8px 羽化过渡防图像最外缘撕裂。
- **全带对称渐变（`blend_band=0`，默认；抑制幽灵下巴）**：幻觉是单个 tile 在共享区随机生成、相邻 tile 不会在同一位置生成同样内容。全带渐变（与 AusBoss `_ramp` 一致）让共享区两 tile 权重 0↔1 横跨整个 overlap、和恒=1，**后写 tile 权重从 0 渐升，单 tile 幻觉被相邻正常内容平均稀释**（合成场景幻觉可见度 0.70→0.48；真实 AusBoss 成图幽灵区幻觉像素=0）。配准先对齐几何，全带平均的内容一致、无错位重影；配准即使 `skipped` 也退化为 AusBoss 实测干净的行为。全带路径不做 tone match，早期"共享区 gain<1 压暗亮毛衣"的问题从根源不存在。
- **窄带独占混合（`blend_band>0`，可选）**：相邻 tile 互相看不到对方输出、Qwen 各画一遍接缝区内容，若全带平均在个别场景出现宽重影带，可让 **overlap 主体由后写 tile 独占**（单侧内容，无双影），只在紧贴边界的 `blend_band` 像素内 0↔1 渐变，重影带从 overlap 宽缩到 2×band。**代价是后写 tile 在共享区的随机幻觉会被完整保留（幽灵下巴）**，故仅在全带确实重影且无幻觉时使用。
- **窄带 mask 缝隙修复（"黑色分隔线"真正根因）**：用户多轮实测黑线（over256 版 x=932 单列纯黑、横缝 y=1160/2320 暗行）在 edge fix 后仍未消除，最终定位根因在 `_gem_ramp_edge` 权重本身：旧 fall（先写 tile 让出区）的 body 0 区紧贴共享边界，而 rise（后写 tile）渐变从 0 开始——**边界处两个 tile 的 mask 都=0，`weight=0` → `total/weight.clamp_min(1e-6)=0` 黑缝**，resample 后成单列黑线。修复后 fall 渐变带紧贴共享边界（1→0），body 0 区移到内侧，与邻居 rise（0→1）精确对接，**overlap 区权重和恒=1，无 weight=0 位置**。
- **Qwen tile 边缘黑边填充（辅助防线）**：若 Qwen 重绘 tile 本身带边缘暗边伪影（实测 1~2px 整列黑边），拼接时逐边检测 tile 边缘 band（默认 8px）内**最暗列/行**均值是否比内侧带暗超 `_GEM_TILE_EDGE_DARK`（0.098，0-1 像素域），是则用内侧内容复制填充该边。**用"边缘带整体均值"检测会因黑边过窄被稀释而漏检**（1px 黑边在 8px 带中只拉低 ~0.07 < 阈值），必须按最暗列/行判定。
- **块间色调拉齐（"格子感"叠加因素，空间衰减）**：Qwen 各 tile 独立重绘的亮度/色调本身不齐（实测 tile 间中心亮度差可达 118.6~236.2）。拼接时对左/上已拼邻居共享区逐通道最小二乘 gain+bias，**通过空间衰减场只在接缝 band 附近对齐（接缝处=1、向 tile 内部衰减到 0，reach=max(band×2,96)）**，块间亮度/色调一致又不波及 tile 内部。不做整 tile 硬套：旧实现把暗共享区拟合的 gain<1 应用到整个 tile，会把下部亮白毛衣错误压暗（实测行2 均值 -28.4、越往下越暗）。窄带混合（`blend_band>0`）时执行；`blend_band=0` 旧全带兼容路径不做，保持旧行为。
- **Qwen 上限防呆（`enforce_qwen_tile_limit`，默认开）**：Qwen-Image 2.1 官方硬上限 2048×2048（4.19MP）。安全工作点对齐 AusBoss 切块口径（`tile_mp×1.125×1.03`，tile4≈4.6MP），本开关会在单 tile 超过安全线 **4.6MP** 时自动调低 `tile_megapixels` 重规划，并在 `report` 输出里写明"已自动降为 x（单块 y MP）"；自然 1×2 宽 tile（≤4.6MP）保留、无垂直缝切脸，小图不误钳，`tile_megapixels=8` 翻倍单块仍会被钳，关闭则完全按填的参数切。
- **Qwen 防呆同时收紧 tile 宽高比（上限 2.2 → 1.6）**：输入被缩成细长竖图时，网格可能选出 2.2:1 的超扁横条 tile，Qwen 在扁条上重绘构图保持差、内容变形，且扁条低频内容把配准峰压低导致全部 `skipped`（表现为"变形"）。开启防呆时强制 tile 接近方形（如 576×1024 → 8MP 从 5×1 扁条 2112×960 变为 2×3 网格 1184×1440），方图/横图/小图不受影响；关闭开关仍按通用 2.2 切。
- **成图严格等比（零比例误差）**：成图尺寸与 `before` 对照输出**像素级严格等比**于源图（`result_multiple=1` 默认），不再被 32 对齐取整带偏——如 576×1024 → 8MP 成图 2121×3771（误差 0.009%）。`redraw`/`tiles` 仍 32 对齐、tile 布局不变，Stitch 端负责把拼好的重绘层精确重采样到严格等比成图尺寸。
- **redraw 工作层取整对齐 AusBoss（`_gem_redraw_size`）**：工作层宽高各自独立就近 half-up 到 32（复刻 AusBoss `megapixel_size`），而非比例误差优先枚举，保证 tile 网格/boxes 与 AusBoss 完全一致（如 1088×1920→8MP 得 redraw 2144×3744、tile2 起点 1728、共享区 288），让斜向手臂/手套等结构在 tile 内有足够上下文，消除下半身斜向羽化模糊。该口径只影响内部工作层，最终仍 resample 到严格等比 result，成图零比例误差不变。
- **参数**：`align_mode`（translation 默认 / off 还原版行为）、`max_align_shift`（默认 64px，zoom / 重构图漂移大的工作流可调大）、`blend_band`（0=全带渐变默认、抑制幻觉；>0=窄带独占可选，带宽 32~96）、`keep_colors`（原版颜色保持，默认 1）。
- **兼容性**：只依赖 `torch` / `numpy` / `Pillow`（ComfyUI 自带），无新增依赖。

### Tiled Square Upscale（节点键 `GemTiledSquareUpscale`，显示名 Tiled Square Upscale (ItsGemTools)）
**为什么另开一个节点**：现有 `Tiled Upscale` 的网格是「最少块数 + 尽量接近方形」的解，tile 宽高各自独立取整，**结果并不是正方形**——同为 1088×1920 出 16MP，它给的是 8 块 `1568×1440`（宽高比 1.089）。LoRA 训练切片是 2048×2048，推理喂非方片属于训练/推理分布不一致，重绘稳定性自然差一截。本节点把边长钉死为一个值，**所有 tile 恒为 `tile_size × tile_size`**，同一张图变成 6 块 `2048×2048`。现有 `Tiled Upscale` / `Tiled Upscale Stitch` 零改动。
- **切法（参考 ComfyUI-SeedVR2 的 `tiled_encode`/`tiled_decode`）**：固定边长 + `stride = 边长 - overlap` 推进，不为凑整把 tile 改形状；tile 起点在 `[0, 轴长-边长]` 内**等分**，因此每块都是完整 S×S、全部落在图内、首尾精确贴边，每轴相邻重叠处处相等（整数均分允许 ±1px）。
  - 与 SeedVR 的差异（也是必须改的地方）：SeedVR 是纯卷积 VAE，边缘 tile 只剩几十像素照样能算；Qwen 是扩散模型，tile 尺寸必须恒定，所以不能像它那样把最后一块截短。
  - 代价：边长固定后，实际重叠可能大于填的 `overlap`（如 3040px 宽用 2048 块 → 2 列、重叠 1056px），`report` 里会写出真实的 `overlap W x H`。多给的是上下文，不会留缝。
- **拼接**：stitcher 与旧节点同类型（`itsgem_tile_stitcher`，`version 3`，`square: true`），**直接接现有 `Tiled Upscale Stitch`**，颜色匹配 / FFT 配准 / 色调拉齐 / 边缘黑边修复全部照用，没有新增拼回节点。
  - 合的方式不需要照搬 SeedVR：它的「逐 tile 累加 + 计数归一化」与现有 Stitch 的「加权累加 + 权重归一化」等价，而 SeedVR 没有 tile 级配准（它是 VAE 内部、不存在内容漂移问题）。
- **参数（与 Tiled Upscale 对齐，方便和 Qwen 链对接）**：`image` / `megapixels`（0 = 保持原尺寸）+ 可选 `upscale_model` / `tile_size`（切方、切大：默认 **2048 = 上限 = 训练切片 = 块最少**，显存吃不下自己填，**最小 512 最大 2048**，非 32 倍数按 `multiple` 就近取整）/ `overlap` / `multiple`（32 适配 Qwen）/ `max_growth`。小图（工作层短边不足 2048）边长自动退到工作层短边，不报错。
- **成图尺寸怎么算（megapixels 与 tile_size 各管什么）**：`megapixels` **只决定成图尺寸**，`tile_size` **只决定切成几块**，两者互不影响。
  - 边长倍数 `k = √(megapixels × 1e6 ÷ (输入宽 × 输入高))`，**输出 ≈ 输入宽高 × k**，长宽比与输入完全一致（比例误差只来自整数取整，≤1px）。
  - 例：1088×1920（2.09MP）出 16MP → `k = √(16 ÷ 2.09) = 2.77` → **3011×5314**；同一张给 8MP → k=1.96 → 2131×3760。
  - 记忆法：`k` 就是「面积放大倍数开根号」，所以 `4×` 面积 = `2×` 边长。
  - 节点的 `width` / `height` 两个输出口就是算好的成图尺寸，可直接喂给下游尺寸参数；`report` 里也会写明。
- **输出**：`tiles`（列表，块块同尺寸）、`stitcher`、`before`、`width`、`height`、`report` —— 名称与顺序同 `Tiled Upscale`。
- **`max_growth` 干什么**：它是**工作层（模型参与重绘的分辨率）的上限闸门**，只封顶、不是目标。工作层 MP = `min(目标MP, max(单块MP, 原图MP × max_growth))`；被封顶时，超出部分由普通 lanczos 放大补齐（模型不再往里加细节）。单块 MP 兜底（2048² = 4.19MP）保证至少能切出一整块方 tile，所以 `max_growth` 只在 `原图MP × growth` 落在「单块MP ~ 目标MP」之间时才真正生效。例：1024×1536（1.57MP）出 32MP、tile 2048——growth=1/2 → 工作层 4.2MP（2 块）；4 → 6.3MP；8 → 12.7MP（6 块）；64 → 32MP（12 块）。调小省显存省时间但细节靠插值，调大更细但耗时随工作层暴涨，默认 8 够用、64 ≈ 关闭。
- **安全边界**：`overlap` 最多吃到半个 tile（再大只会把块数翻成几百块、没有额外信息量）；总块数超过 144 时直接报错并提示「调大 tile_size 或降低 megapixels」，不硬跑。
- **tile_size 怎么选**（边长完全交给你填，只给建议不改参数）：方块是必要条件、不是充分条件。同为 1088×1920 出 16MP，把方块边长从 512 排到 2048，**总采样量几乎不变（24.6~29.4MP）**，变的是块数与上下文：

  | 边长 | 网格 | 块数 | 总采样量 | 实际重叠 |
  |---|---|---|---|---|
  | 512 | 8×14 | 112 | 29.4 MP | 155×143 |
  | 768 | 5×9 | 45 | 26.5 MP | 208×200 |
  | 1024 | 4×6 | 24 | 25.2 MP | 363×166 |
  | 1536 | 3×4 | 12 | 28.3 MP | 800×277 |
  | 2048 | 2×3 | 6 | 25.2 MP | 1088×416 |

  块越小不省算力，却让「单块固定开销 × 块数」和接缝数成倍上涨，且每块看到的全局上下文更少（窄块缺上下文会脑补结构）。所以能在显存里放下就顶到 2048；要省显存一档一档降（1536 → 1024），别一步跳到 512。`tile_size` 不是 32 倍数时按 `multiple` 就近取整（填 1000 实际切 992），`report` 里写的是真实值。
- **回归**：`devtests/test_tiled_square.py` 全绿——1357 组尺寸/MP/边长/重叠组合全部「方块、等大、落在图内、无空洞、首尾贴边、间距差 ≤1px」（另有 43 组超 144 块按预期拒绝）；`tile_size` 夹在 512~2048（填 4096 得 2048、填 128 得 512）；1088×1920 → 16MP 切 6 块 2048²、原样送回 Stitch 后与 `before` 平均差 0.0021；全 1 tile 拼回 min>0.999（全带渐变）、窄带路径无黑缝；overlap 夹到 side/2 与 144 块上限都有专项用例；现有 `Tiled Upscale` 网格快照仍为 1568×1440 / 8 块（未被改动）。

### Color Calibrator（节点键 `GemColorCalibrator`，显示名 Color Calibrator (ItsGemTools)）
复刻 BlueBox `ColorCalibratorBlueBox`（zhoutingxi/ComfyUI-BlueBox，MIT）——**算法思路按原版实现，代码在本包内重写；原版节点零改动，两节点键名/显示名互不冲突、可同画布共存**。典型场景：`image_original` = 原图、`image_edited` = AI 改图（换脸 / 重绘 / 调色），把改图区域的颜色"校准回"原图观感，同时保留编辑内容：
- **自动遮罩**（不接 `mask` 时）：逐像素比较两图，`threshold` 判定变化区 → 开运算（`open_k`，去孤立噪点）→ 闭运算（`close_k`，填内部小洞）→ 膨胀（`expand`，外扩包含边缘过渡）。`mask` 已接时跳过自动检测，直接用给定遮罩。
- **校色**：用遮罩外（可靠区，严格排除变化区）逐通道加权统计估计 **scale + shift 仿射**（scale 钳制 0.5~2.0），`strength` 控制校正强度（0 = 完全不改，1 = 全量校正）。
- **对比度回压**：遮罩外前后对比估计对比度拉伸倍数 `a`（钳制 0.3~3.0），围绕编辑图自身黑场把整图跨度缩回 `/a`——找回原图对比度又不钉死到原图绝对范围。
- **`outside_mode`**：
  - `edited`（默认）：高斯金字塔 3 层低频融合——遮罩外低频回贴原图、高频保留编辑图（改图纹理不丢，只换底色 / 环境光）。
  - `original`：遮罩外严格回贴原图（无过渡细节）。
- **输出**：`image` 校正图（RGBA 跟随输入）、`mask` 检测/使用的遮罩、`changed_ratio` 变化区占比。节点自带 512px 上限的结果 + 遮罩双预览。
- **依赖**：torch / numpy / PIL；`expand` 超过 32px 时优先用 scipy 半分辨率 EDT 加速，**scipy 缺失自动退化为 GPU max_pool**（结果一致，仅大半径略慢），不影响使用。
- **命名**：`Color Calibrator (ItsGemTools)` 带品牌后缀，与 BlueBox 的 `Color Calibrator (BlueBox)` 互不冲突、不会被合并覆盖；搜索框输入 `color calibrator` 即可前缀命中。

### Image Crop By Mask（节点键 `GemImageCropByMask`，显示名 Image Crop By Mask (ItsGemTools)）
复刻 KJNodes `ImageCropByMask`（comfyui-kjnodes / `nodes/image_nodes.py`）——**算法按原版实现，代码在本包内重写；kjnodes 原版零改动，两个节点键名/显示名互不冲突、可同画布共存**。典型场景：`SAM3_Detect` 出人脸遮罩 → `GrowMask` 扩边 → 本节点裁出人脸图 → 再送 `CenterCropImages` 对齐尺寸进 LoRA 数据集。
- **算法**：与原版逐行一致——遮罩先 `round()` 再判 `>0`（等价 0.5 硬边阈值），逐张取非零区的 `rows/cols` 首末索引作为外接框，用该框裁出对应图；batch 项数多于遮罩项数时沿用原版的"末项复用"（`min(b, mask.shape[0]-1)`）。
- **接口**：只有 `image` + `mask` 两个输入、`image` 一个输出，**零 widget**，因此工作流里可把 `ImageCropByMask` 原位换成 `GemImageCropByMask`（连线、尺寸、位置都不用动）；RGBA 输入会原样透传第 4 通道。
- **三条安全降级（原版会直接报错，这里不报错并打印告警）**：
  - **空遮罩（全 0）**：原版在 `torch.where(...)[0][[0,-1]]` 上抛 IndexError；本节点退化为返回**整帧**，整条链路不断（batch 里混一张空遮罩也不会连累其他帧）。
  - **batch 内各帧外接框尺寸不同**：原版 `torch.cat` 尺寸不一致直接崩；本节点把每张裁图**居中补零**到 batch 内最大尺寸后拼接，输出统一尺寸。
  - **mask 分辨率与图不一致**：原版会越界索引出错；本节点用**最近邻**把遮罩缩放到图尺寸后继续（硬边不插值，避免糊边扩框）。
- **兼容性**：只依赖 `torch`，ComfyUI 自带，无新增依赖。

### Image Folder（节点键 `GemImageFolder`，显示名 Image Folder (ItsGemTools)）
复刻 AusBoss `Image Folder 🆎`（ComfyUI-AusBoss-main / `nodes/node_image_folder.py` + `nodes/_image_folder_helpers.py` + `js/`）——**后端算法与前端交互按原版实现，代码在本包内重写；AusBoss 原版零改动，两节点键名/显示名互不冲突、可同画布共存**。典型用途：一次挑好一文件夹照片，`one per run` 每跑一次自动换下一张，配合重绘 / 裁剪链批量出图。

- **9 个 widget 与原版同样顺序、同样选项**：`source`（input / output）→ `folder`（空 = 该根目录本身）→ `subfolders` → `sort`（name / newest first / oldest first）→ `pictures`（勾选结果的 JSON 数组，空 = 全选）→ `run`（all in one run / one per run）→ `position`（第几张，从 1 计）→ `after_run`（next / stay / random）→ `at_the_end`（stop the run / start over）。tooltip 原文照搬。
- **5 个输出与原版一致**：`image` / `mask` / `filename` / `index` / `count`，前四个 `OUTPUT_IS_LIST=True`、`count` 为单值，因此下游按列表展开的行为与原版逐条相同。
- **相册面板**（节点上直接铺满高度，不用滚轮翻页）：瓦片墙 + IntersectionObserver 懒加载缩略图；**单击勾选**、**Shift 单击段选**，顶部计数条显示 `X of Y picked` / `next N` / `all done`；`All` / `None` / `Add` / `↻` 一键操作；`one per run` 模式下当前那张带白色 ring，双击可直接定位到 `Picture`。
- **Browse 弹窗**只看 input / output 两棵目录树，选完写回 `folder`；**Add 菜单**可加单张图片或整个文件夹——外部文件夹通过浏览器 `/upload/image` 复制进 input（三并发、超过 3000 张 / 1GB 先弹确认框、同名覆盖写），也支持直接把文件夹 / 图片拖进节点。
- **`after_run` 在编辑器侧生效**：每次排队（`afterQueued`）按 next / stay / random 推进 `position`，一次运行本身只按 `position` 取图；这正是原版"排 10 次自动走完 10 张"的语义。`at_the_end=stop the run` 时越界会带消息停下，`start over` 则回到第一张继续。
- **图片读取**：`load_picture` 与原版逐像素一致（RGBA 拆出 mask、无透明区给 64×64 全零 mask 当"没有遮罩"），`filename` 只给文件名、`index` 从 1 计。
- **位姿可继承**：`onConfigure` 会恢复工作流里存的 folder 与勾选，`onExecuted` 记下已跑完的项与文件名提示行，删节点时自动清掉缩略图缓存与请求。
- **命名隔离**：路由 `/itsgemtools/image_folder/{folders,list,thumb}`（面板靠这三条取目录、取列表、取缩略图）、UI key `itsgemtools_image_folder`、报错前缀 `Image Folder (ItsGemTools):`、分类 `ItsGemTools/image`；前端主题用本包淡紫 `#c4a6ff`，文案跟随本包中英切换（`itsgem-lang-change`），本节点已登记进 `itsgemtools_appearance.js` 的 `NODE_TYPES`（标题栏 `#8a63d2` / 主体 `#241f38` / 描边 `#c4a6ff`，与本包其他节点一致）。
- **一处安全降级（真实启动下行为不变）**：原版在 import 时直接读 `PromptServer.instance`，没有服务器时（离线测试 / CI）会 AttributeError 把整个包带崩；这里先判空再注册路由。
- **兼容性**：后端只用标准库 + PIL（缩略图），前端单文件内联、无 npm 依赖。

### Image Gallery（节点键 `GemImageGallery`，显示名 Image Gallery (ItsGemTools)）
本包自研的文件夹图片浏览器 + 图像源，与 `Image Folder`（批量出图流水线）互补：Gallery 负责"看得到、选得出、接得上"，Folder 负责"逐张跑工作流"。典型用途：在节点上直接浏览素材文件夹，把不同图片分别接到 Image Compare A/B、调色链、拼接节点等任意 image 入参。

- **4 个 widget**：`source`（input / output）→ `folders`（已添加文件夹的 JSON 数组，空 = 根目录本身，面板 chips 管理）→ `subfolders` → `sort`（name / newest first / oldest first）。
- **逐图独立输出槽**：前 `MAX_SLOTS`（24）个槽位 `img_1` … `img_24`，每张图保持原生分辨率单独出线；空位后端填 `None`。槽位由后端固定声明，前端不增不删（避免不同渲染模式下槽位数组代理不一致导致翻倍），img 槽右侧文字隐藏；利用原生槽位预留的 `pos`（节点局部坐标）字段，把圆点直接定位到对应缩略图右上角，空位槽圆点藏到节点外。末尾 4 个固定槽 `batch`（全部图片叠成 BHWC 批次，异尺寸双线性对齐到第一张）/ `mask`（批次 mask，最近邻对齐）/ `filename`（逗号拼接全部文件名）/ `count` 的圆点、文字与已有出线全部隐藏（`pos` 藏到节点外、清空名称标签、断开既有连线），右边缘不再露出固定槽点；后端契约与输出顺序保持不变。
- **从缩略图直接拉线**：每张缩略图右上角的圆点即输出锚点；按下圆点热区时，DOM 覆盖层把真实指针事件（沿用活跃 pointerId）转发给画布，命中测试、起拖、连线收尾全部复用 ComfyUI 原生链路，不私摸拉线内部状态机。不同图片可分别连到不同节点，同一个槽原生支持一槽多连。超出 24 张的图片不单独开槽，统一从 `batch` 槽输出。面板之上另叠一层独立透明 2D canvas（`pointer-events:none`，不拦截热区），复用原生画布变换在图坐标系复刻贝塞尔，按节点矩形裁剪只补画被不透明面板盖住的**节点内段**——可直接看出线对应哪张图；节点外段完全交给原生 canvas，两段共用同一条曲线与槽位起点，边缘自然衔接；拖拽中的临时预览线（固定端落在本节点内）一并补画、节点外裁剪。随连线增删、节点 / 目标移动、画布缩放与拖拽实时重绘。
- **面板交互**：顶部 chips 列出每个已添加文件夹（× 单独移除）；`−` / `+` 切换网格列数（1~3，列数偏好存 localStorage）；「添加文件夹」弹 input / output 目录树浏览层，选中追加进名单；浏览层优先向下展开，下方空间不足且按钮上方有空间时翻到按钮上方，不遮挡触发按钮；网格按列数全铺开、不滚动，IntersectionObserver 懒加载；单击仅做本地选中高亮（紫色描边 + 序号角标），不改变出线；状态行显示张数与独立出线 / 批次提示。
- **状态持久化**：文件夹名单存 widget，随工作流保存 / 撤销 / API 调用；`onConfigure` 恢复槽位与名单，`onExecuted` 回执上次输出张数，`onRemoved` 清理监听与弹窗。
- **命名隔离**：路由 `/itsgemtools/image_gallery/{folders,list,thumb}`、UI key `itsgemtools_image_gallery`、独立缩略图缓存、报错前缀 `Image Gallery (ItsGemTools):`、分类 `ItsGemTools/image`；已登记进淡紫主题白名单与中英双语表。
- **安全边界**：只扫描 ComfyUI 的 input / output 目录，根目录之外的绝对路径在文本层拒绝，不做磁盘解析；与包内其它节点、AusBoss、ComfyUI 公共组件零耦合。
- **兼容性**：后端只用标准库 + torch + PIL，前端单文件内联、无 npm 依赖。

### Text Restore Batch（节点键 `GemTextRestoreBatch`，显示名 Text Restore Batch (ItsGemTools)）
批量文字修复的"重绘 + 回贴"段：吃 `DETECT_GROUPS` 划出的文字块，逐块调用包内 `QwenRestorePipeline.restore_block` 用 Qwen-Image-2.1 Edit 重绘，再交 `GemTextPasteBack` 贴回原图。**所有参数默认值等价于旧行为**（`comfort_fit=False`、`comfort_split=False`），旧画布打开即照旧执行。

- **舒适区适配（`comfort_fit`，默认关）**：开启后每块不再固定按 `tile_megapixels` 喂图，而是按"Qwen 看得清小字"的条件定尺寸——核心判据是**字高**（`min_glyph`，默认 64px ≈ 4 个 VAE latent 格；96px 更稳）、**面积**（`min_area`，默认 0.25MP）与**长边上限**（`max_long`，默认 2048，对齐 2.1 官方 2K 档）；`max_upscale`（默认 8.0）封顶放大倍数防糊图硬拉。**短边 `min_short`（默认 512）只做报告标注、不做硬约束**——窄条块若按短边硬拉会被放大十几倍反而失真。
- **长宽比拆块（`comfort_split`，默认关）**：`max_ratio`（默认 2.0，须 ≤1.6~2.0）控制单块最大长宽比。超过就按 `_split_block` 沿文字行方向切片——`split_overlap`（默认 12px，实际取 `max(split_overlap, 字高×0.35)`）保证切片边缘有重叠，多行文本按行分别切片再拼回，行结构不丢。
- **`max_ratio` 是唯一真正决定"修得清不清"的旋钮**：收小它会同时把两件事一起做到——**段更方 + 每段字更少**，而这两个正是 Qwen-Image-Edit 舒适区的两个独立正因子。实拍目录块（741×86 / 24 字）实测：`2.0` → 6 段、比例 1.60~1.79（偏扁）；`1.4` → 9 段、比例 **1.13~1.31**、每段约 5 字；`1.2` → 11 段更方但最慢。同一份实测里"整条目录（8.7:1、40 字）偏糊、切一半（3.8:1、12 字）明显清楚"——说明不需要额外的字数上限参数，比例收窄本身就压住了字数（作者实测 `max_chars` 型约束在现有算法下永远触发不到，故未引入）。一整条 1300×150 在 `1.4` 下会被切到 12 段（段数上限）顶格。
- **为什么必须拆块（偏移的真正来源）**：`restore_block` 内部走 `GemTiledUpscale`，其 `enforce_qwen_tile_limit` 会把 tile 长宽比钳到 **1.6:1**、单块上限 **4.6MP**。于是一个 8:1 的超宽块会被内部自动切成多个 ≈1.6:1 的 tile，而**每个 tile 拿到的都是同一段完整 `inject` 文本**——模型于是在每个 tile 里把整段字重写一遍，表现为字串行、整体偏移。只在块层缩放解决不了，必须**先在块层把长宽比拆到 ≤`max_ratio`**、让每个子段只拿自己那段字（拆块时 `inject` 按子段切分）。这是"偏移修了又犯"的机制性根因，不是比例无解。
- **拆块后省一次大图中间态**：`comfort_fit` 开启时 `big = crop` 不再先 resize，目标像素交给 split 内部等比规划，少一份中间大图。
- **空段跳过**：拆出的子段若判不出文字（`inject` 为空），`status="skip"`，主循环直接跳过——不重绘、不贴回，避免空 inject 把字抹掉。
- **报告格式**：每个块一行 `{bid}\trestored\t{W}x{H} mpX.XX\t{inject}`；拆过块的加一行 `{bid}\tsplit\tN 段 / 原比例 x:1`；触发软约束时附 `{bid}\twarn\t{...}`（如 `short<512`，窄条正常现象）。接 `Show Text (ItsGemTools)` 直接看。
- **参数**：`scale`（检测层放大）、`seed`、`steps`（默认 30；简单局部 4~8、难细节 30 收敛）、`cfg`（默认 3.0；cfg=1 时 ComfyUI 跳过负向条件，小字/数字建议 2~3）、`denoise`、`sampler_name` / `scheduler`（euler / simple）、`tile_megapixels`（默认 3.6）、`overlap`（默认 256）、`keep_colors`（默认 1）、`max_align_shift`（默认 64px，配准允许最大平移）、`clip_name` / `unet_name` / `vae_name`（三模型可在节点上切换，已连线时以下游连线为准）、`positive_prompt` / `instruction` / `negative_prompt`（可由上游 QwenVL 看图生成后接入）、`comfort_fit` / `comfort_split` / `max_ratio` / `split_overlap` / `min_short` / `min_area` / `max_long` / `min_glyph` / `max_upscale`（舒适区九参，见上）。
- **前端提示**：`seed` 之后 ComfyUI 前端会强制补一个 `control_after_generate`，所以画布 `widgets_values` 是 **27 位**（后端 schema 26 个 widget）；API 调用不受影响（API 是按键名传值）。

### Blocks Plan（节点键 `GemBlocksPlan`，显示名 Blocks Plan 切片规划 (ItsGemTools)）

只切块、不重绘的"切片侦察"节点。切块本来是 `Text Restore Batch` 内部的一步，跑一次要加载模型、等重绘，切片对不对来不及看；这个节点把切块与尺寸估算剥出来，纯计算、秒级返回。

| 输入 | 说明 |
|---|---|
| `image` | 源图，必须与 detect / brain 同一张 |
| `blocks` | 接 Brain 的 `blocks`（看全量）或 Filter 的 `ok_blocks`（看要修的） |
| `split` | 开 = 超线才切；关 = 整块带走 |
| `max_ratio` | 容忍线，默认 **3.7（33:9）**。没超就不切也不做二次调整；超了才沿长边切，切到每段都不超它即止 |
| `split_overlap` | 相邻段重叠像素，实际取 `max(本值, 0.35×字高)` |
| `fit` | 开 = 估算目标喂图尺寸（字高≥64 / 面积≥0.25MP / 长边≤2048 / 最多 8×），不影响切不切 |

**字数与字号都不参与切的判断**，段数只由"每段不超过 `max_ratio`"决定。旧版按字数卡段数会把长条切成 2~3 字的碎块，每块放大到上限也凑不够面积，等于把糊图交给模型 —— 已拿掉。

输出 `blocks`（可直接交 RestoreBatch 重绘，用的是同一套 `_split_block`，口径一致）、`preview`（切片联系表，标签带 `k放大倍数->目标宽高`）、`plan`（一段一行的文字明细，含 inject 原文）。

明细末尾会自动给出三条诊断：`r>1.6`（多 tile 风险）段数、`短边<512` 段数、**面积不足段数**（放大到上限仍够不到 `min_area`），并按 `min_area/(段高²×max_upscale²)` 反推"这批块的 `max_ratio` 至少要多少"。

> 面积不足是最要命的一种碎：`30x32` 的段放大 8× 只有 `240x256 = 0.06MP`，距 0.25MP 差 4 倍，等于把糊图交给模型。小字图（字高 <64px）正确的做法是**先整体预放大 2~4 倍再检测**，而不是把 `max_ratio` 一降再降。

### Image From Path（节点键 `GemImageFromPath`，显示名 Image From Path (ItsGemTools)）

按绝对路径直读一张图，支持 UNC 共享路径（`\\192.168.0.205\projects\...\a.png`），绕开 `LoadImage` 只能从 input 目录挑文件的限制。输出 `image` 与 `path_used`；路径不存在时抛出带完整路径的错误，不会静默返回空图。

### Blocks Preview（节点键 `GemBlocksPreview`，显示名 Blocks Preview (ItsGemTools)）
批量修字流的"透视镜"：把任意阶段的 `DETECT_GROUPS` 画成一张能看的图，专治"知道效果不好但不知道坏在哪一环"。纯 PIL 绘制，不加载模型、不写盘，接 `Preview Image` / `Preview Any` 即可查看。

- **`sheet`（默认）**：把每块从原图裁出来、等比缩到统一高度拼成联系表，每格标注 `{id} {宽}x{高} r{长宽比} c{字数}`，`skip` 段单独标。**看的是"这块够不够方、字够不够少"**——Qwen 舒适区的两个正因子一眼可见。
- **`overlay`**：在源图上画红框 + 黑底黄字编号，看漏检、串块、框是否贴住文字、跨段是否串到隔壁。
- **`both`**：上下拼成一张，位置与内容对照着看。
- **`max_blocks`**（默认 24）：块多时先看前 N 块（按从上到下、从左到右排序）；**`cols`**（默认 0 = 自动，块少 2 列 / 中等 3 列 / 多则 4 列）。
- **典型接法**：`LoadImage → 本节点 blocks`（看检测原始块）、`GemTextBrainRecognize.blocks`（看识字后的块）、`GemTextBlockFilter.ok_blocks`（看真正送进重绘的块）。三段各挂一个，就能把"检测错 / 识字错 / 过滤错 / 重绘错"当场分开。
- **排错口诀**：框错（overlay）→ 调检测；字数错（sheet 的 c）→ 换识字模型或加纠错；段太扁（sheet 的 r）→ 收小 `max_ratio`；块都正常但结果字错 → 提 `steps` 或降 `cfg`。

### 遮罩生长羽化（节点键 `GemMaskGrowBlur`，显示名 遮罩生长羽化 (ItsGemTools)）

复刻 comfyui-kjnodes 的 `GrowMaskWithBlur`（分类 `KJNodes/masking`）——**粉丝不用为了一个 grow+blur 再装整个 KJNodes**。参数名、默认值、双输出口与上游逐项对应，画布上把原节点换成这个不用重接线。

- **参数（与上游一一对应）**：`mask` → `expand`（正=外扩、负=收缩，单位像素）→ `incremental_expandrate`（每帧再递增多少，做生长动画）→ `tapered_corners`（开=十字核菱形边，关=方块核直角边）→ `flip_input` → `blur_radius` → `lerp_alpha` / `decay_factor`（帧间平滑，不做视频保持 1.0）→ `fill_holes`。输出 `mask` / `mask_inverted`。
- **快路径（`tapered_corners` 关）**：方块核 grow n 像素在形态学上等于"更大方块核"，所以直接用横向 `(2n+1)` 取最大 + 纵向 `(2n+1)` 取最大两次算完，结果与上游逐像素步进**逐位相同**，但**耗时与 n 无关**。实测 1080p 单帧：`expand=100` 上游 30.7ms → 本包 2.8ms（11×），`expand=300` 上游 91.8ms → 3.8ms（24×）。
- **十字核（`tapered_corners` 开，默认）**：菱形不能这样拆，仍按逐像素步进（与上游同形），但先把运算裁到"遮罩包围盒 + 一个 expand 余量"再贴回全图——主体只占画面一小块时（绝大多数抠图场景）耗时按包围盒面积缩，不按整图算。
- **语义细节照抄上游**：窗外界按"背景"处理（膨胀不越出画面边缘）、收缩时画面外按"前景"处理（边缘不被啃）；`fill_holes` 用同一套 `scipy.ndimage.binary_fill_holes`；`blur_radius` 用同一套 PIL 高斯，保证同参数下与 KJ 节点输出一致。
- **回归**：与 kornia 版上游算法逐参数对拍 13 组（expand 0/±6/±5/40、tapered 开关、blur 7.5、fill_holes、incremental、lerp/decay、flip），`mask` 与 `mask_inverted` maxdiff 全为 0（脚本见 `devtests/test_mask_grow_parity.py`、`devtests/bench_mask_grow.py`）。
- **兼容性**：零新增依赖（torch + numpy + scipy + Pillow，均在本包 requirements / ComfyUI 自带）。

### SDMatte 精细抠像（节点键 `GemSDMatte`，显示名 SDMatte 精细抠像 (ItsGemTools)）

复刻 ComfyUI-RMBG 的 `AILab_SDMatte`（分类 `🧪AILab/🧽RMBG`）——**粉丝不用装整包 RMBG 也能出软边 alpha**。分工与上游一致：SAM3 / BiRefNet 给"范围"，SDMatte 出"边界"。

- **模型代码随包 vendor**：`third_party/sdmatte/`（约 36KB，SDMatte 元模型 + CustomUNet + 注意力改造），已去掉 Florence / SAM / YOLO / 训练分支，只剩 matting 一条链；相对上游只改了两处——目录扁平化、去掉硬编码 `.cuda()` 改跟模型设备，算法与权重键名未动。
- **权重复用**：仍是 `models/RMBG/SDMatte/SDMatte.safetensors`（约 4.85GB），装过 RMBG 的直接复用；缺文件时按需 `snapshot_download` 补齐（只拉当前变体），国内可用 `HF_ENDPOINT=https://hf-mirror.com`。
- **参数（与上游对齐）**：`image` + `mask`（白=前景、黑=背景；不接就退化成全图前景）、`model`（SDMatte / SDMatte_plus）、`device`（Auto/CPU/GPU）、`process_res`（1024 快 / 1536 细）、`transparent_object`（玻璃/纱/水花勾上）、`mask_refine`（关=保留原生软 alpha）、`sensitivity`、`mask_blur`、`mask_offset`、`invert_output`、`unload_model`、`background`（Alpha / Color）、`background_color`。
- **输出三口**：`IMAGE`（Alpha 为 RGBA，Color 为实底 RGB）、`MASK`（alpha 单通道）、`MASK_IMAGE`（遮罩可视化）。
- **显存策略沿用上游**：fp16 autocast + `SlicedAttnProcessor(slice_size=1)`，长边 1536 也不炸；`unload_model` 显式回收。
- **回归**：同权重同参数、同一张 1023×444 输入 + 范围遮罩，与原节点 `MASK` maxdiff = 0.003922（**1/255**，fp16 缩放路径的量化差）、`IMAGE` RGB maxdiff = **0**（脚本见 `devtests/test_sdmatte_parity.py`）。
- **依赖**：`diffusers`（已写进 requirements.txt，纯 Python 包，不动 torch / transformers 版本）；缺 `diffusers` 时节点抛中文提示而不是整个包加载失败。

### 边长倍数裁剪（节点键 `GemSizeMultipleCrop`，显示名 边长倍数裁剪 (ItsGemTools)）

上游常见做法是"缩放到倍数"或"补边到倍数"——缩放会糊、补边会多出一圈假像素。本节点只做减法：**把不满足倍数的那点余数直接切掉**，画面内容一个像素都没动。

- **规则**：宽、高各自 `边长 mod a`；余数为 0 的那条边**完全不动**，有余数的边切掉余数、保留 `边长 - 余数`（必为 a 的整数倍）。
- **切哪一侧（`position`）**：`左上`=切右/下、`右上`=切左/下、`左下`=切右/上、`右下`=切左/上、`四周居中`=上下左右各切一半（奇数余数多出的 1px 给右/下）。宽高同用一个基准，不会出现"一边切左一边切右"。
- **`info` 文字口**：`1023×769 → 1016×768 ｜ 倍数 8 ｜ 四周居中：宽左3 右4，高下1`。接 `PreviewAny` 就能在界面上直接看到切了多少；已满足倍数时写"未处理"。
- **安全边界（不会给你挖坑）**：`a ≤ 1` 原样输出；某条边比 a 还短时该边**保持原样**并在 info 里点名（绝不裁出 0 像素）；已经满足倍数时**零拷贝**直出输入张量，不额外占显存。
- **批次友好**：`[H,W,C]` 单帧、`[B,H,W,C]` 批次/视频帧都吃，同批共用一套裁剪窗，帧间不会跳。
- **典型接法**：`LoadImage → 边长倍数裁剪(32) → VAEEncode`、分块放大链前面挂一个、H3/MiniMax 之类要求 32 倍数的入口前挂一个；切掉的是边缘残条，对构图几乎无感。
- **回归**：`devtests/test_size_multiple_crop.py`（五方向逐像素比对 + 随机 300 组 × 5 方向）；临时实例 API 实跑 100×53 → 96×48。

### 选项开关（节点键 `GemOptionSwitch`，显示名 选项开关 (ItsGemTools)）

上游同类节点（rgthree 的 `Any Switch`、KJNodes 的 `Any Switch (AnyType)`、Impact 的 `Switch (Any)`）都是**先有多个输入口、再挑一个往下传**——必须先连 2～N 根线才能用。本节点反过来：**没有输入口，值直接写在节点里**，一个选项就是一套完整参数，切换选项等于切换整套预设。

- **结构**：`option_config`（隐藏的 JSON 字符串）里存一份 `types[]` + `options[]`；`types` 是**按位置共享**的一份类型表，`options[i].values[j]` 与 `types[j]` 一一对应——这就是"同位置类型必须一致"的强制点：改第 2 位的类型，所有选项的第 2 位一起变，不可能出现 A 选项是整数、B 选项是小数还往同一个口送。
- **编辑面板**（节点上的 `⚙ 编辑选项` 按钮）：选项下拉 + `＋ 选项` / `+ copy` / `－ 删除`（1～10 个）+ 名称输入，下面按位置列出 `# / 名称 / 类型 / 值`，底栏 `值个数 − N ＋`（1～20）。切到 `BOOLEAN` 时该位置的值控件直接变成 `true / false` 下拉，不用手打。
- **`+ copy` 一键复制**：复制当前选项的全部值（类型按位置共享，天然一致），新选项名在原名后加 `_copy` 并自动切到新选项；同名已存在就补 `(2)`、`(3)`，连点也不会叠成 `a_copy_copy_copy`（复制前会先剥掉已有的 `_copy (n)` 后缀）。复制出来的选项只是面板里的草稿，点「保存」才落到 `option_config`。
- **值名称（`labels[]`）**：每个值位置一个名字，同样按位置共享、所有选项共用一套，保存后直接成为该输出口在画布上的显示名（没填就退回默认「值1 / 值2 …」，跟随界面语言）。名字留空 = 用默认；长度上限 40 字；两个位置重名会让端口分不清，保存时当场拦下并指出是哪两位冲突。
- **类型只开放字面量五种**：`INT / FLOAT / STRING / BOOLEAN / ANY`。`IMAGE / MASK / LATENT` 这类对象类型在"无输入"的前提下产不出值（没有上游喂它），所以不提供——要传图请照常用 `Set/Get Image Variable` 或直接连线。
- **输出口自动伸缩**：后端固定声明 20 个 `AnyType`（`*`）输出口（v3 `io.Schema` 不支持动态输出，20 是配置上限），前端按 `值个数` 裁掉多余的并逐个改写 socket 类型，画布上看到的口数与类型永远跟配置一致；`ANY` 位在后端自动判成数字 / 布尔 / 字符串。
- **保存前体检，不悄悄改你的东西**：某位的值与类型不匹配（INT 位填 `1.5`）、选项名称重复、值名称重复、选项名称为空，面板底栏直接给中文原因并停在原地；减少值个数时如果被砍掉的输出口还连着线，会先提示"再点一次保存确认"，**不用原生 confirm 弹窗**（原生弹窗会卡住整个页面）。
- **后端兜底**：配置 JSON 坏掉 → 回退默认配置；选项超 10 / 值超 20 → 截断；值不够 → 按类型补默认值；重名（手改 JSON 才会出现）→ 自动补 `(2)`；提交阶段 `validate_inputs` 再拦一次坏值，报错文案形如 `[选项开关] 配置有问题：选项1「x」第 1 个值（INT）："1.5"不是整数`。
- **典型接法**：`KSampler(steps/seed/cfg)` 三个口各接一个选项开关，做"草稿 / 正常 / 精修"三档；或把 `STRING` 提示词按位置切段，一个开关同时切正负提示词与采样参数。
- **回归**：函数级自检（坏 JSON 回退、30 类型截断到 20、重名补后缀、五种类型强转、`execute` 返回 20 元组、无 `labels` 的老配置照常读、`labels` 补齐/截断/去重/长度上限、`labels` 写成非列表不炸）+ 临时实例 API 实跑（选「大」→ `['1024','0.9','world','False']`；选「小」→ `['512','0.5','hello','True']`；INT 位填 `1.5` → 提交被拦并给出中文原因）；前端编辑面板在最小桩环境里逐项点过（加/删选项、达到 10 / 20 上限后按钮置灰、改类型换控件、非法值/选项重名/值重名拦截、改值名称后输出口标签跟随、清空名称回落默认、减线二次确认、保存后输出口跟随）。

## 中英双语

- 节点标题与 Image Compare 面板按钮跟随 ComfyUI 界面语言自动切换（Settings → Language 选简体中文即显示中文）。
- 也可在**节点右键菜单 → 语言 / Language** 手动固定中文或 English。

## 依赖说明

**结论：本包没有"必须额外安装"的依赖。** 全部节点只依赖 ComfyUI 自带的 `torch`、`numpy`、`Pillow`，直接放进 `custom_nodes` 即可运行；唯一可选的 `scipy` 只服务于 maskfeather 一个节点，缺失时该节点自动降级，其余节点完全不受影响。

### 逐节点依赖

| 节点 | 依赖 | 说明 |
|---|---|---|
| Adjust Color & Effect | torch / numpy | 纯 tensor 算法，ComfyUI 自带 |
| Skin Beauty（美颜） | torch / numpy | 内置肤色检测，ComfyUI 自带 |
| Layer Composite | torch | 混合模式逐通道实现，ComfyUI 自带 |
| maskfeather（羽化） | torch / **scipy（可选）** | 使用 `scipy.ndimage.distance_transform_edt` 计算有符号欧氏距离；**未装 scipy 时该节点报错并提示，其他节点不受影响** |
| Set Image Alpha / Set Masked Alpha | torch | ComfyUI 自带 |
| Color Calibrator | torch / numpy / **scipy（可选）** | `expand` > 32px 时用 scipy 半分辨率 EDT 加速膨胀；**未装 scipy 时自动退化为 GPU max_pool，结果一致、仅大半径略慢** |
| Image Crop By Mask | torch | 纯索引裁切，ComfyUI 自带 |
| Size Multiple Crop（边长倍数裁剪） | torch | 纯索引裁切，零额外依赖 |
| Image Folder（批量出图） | 标准库 / PIL | 后端列目录、排序、读图、缩略图（PIL 由 ComfyUI 自带）；缩略图落盘缓存；前端单文件内联 |
| Image Gallery（多图加载预览） | torch / 标准库 / PIL | 后端列目录、排序、读图、批次对齐与缩略图；前端单文件内联 |
| Before/After Preview | torch | ComfyUI 自带 |
| Image Compare A/B | 前端内联 | 面板预览纯浏览器 JS，零依赖 |
| Label | 前端内联 | 前端画布自绘、双击编辑；后端仅注册空实现类，不参与执行 |
| Option Switch（选项开关） | 标准库 / json | 纯字符串配置解析 + 类型强转，零额外依赖 |

### 前端依赖

无。所有前端扩展（自动刷新 / 色条、对比面板、外观主题、双语、Label 标签、Set/Get 变量菜单、批量出图相册、选项开关面板）全部内联自包含，**不安装任何 npm 包**。

### scipy 需要装吗？

- 如果你**用不到 maskfeather**（羽化）节点 → **不需要装**。
- 如果你**要用 maskfeather** → 用**该 ComfyUI 实例自己的 Python**安装，不要用系统 Python：

```bash
# Windows（ComfyUI Desktop，请把路径换成你实际运行的实例）
C:\...\ComfyUI\.venv\Scripts\python.exe -m pip install scipy

# 或手动在 ComfyUI 目录下激活虚拟环境后：
# .venv\Scripts\activate
# python -m pip install scipy
```

```bash
# Linux / macOS（venv 或 conda 环境同理）
/path/to/ComfyUI/venv/bin/python -m pip install scipy
```

装完**重启 ComfyUI**。不装 scipy 也能正常启动和加载本包所有其他节点。

### 实测环境（开发自测通过）

- Python 3.13 / torch 2.12.1+cu130 / numpy 2.5.1 / scipy 1.18.0（Windows，ComfyUI Desktop）
- 前端：ComfyUI 0.42.x / comfyui-frontend-package 1.55.x

## 兼容性

- 测试环境：ComfyUI 0.42.x / 前端 1.55.x，Windows / ComfyUI Desktop。
- 纯 PyTorch 实现，理论上支持任意平台与任意 GPU/CPU。

## 更新日志

版本历史与变更说明见 [CHANGELOG.md](CHANGELOG.md)。

## 许可证

MIT License（见 [LICENSE](LICENSE)）。
