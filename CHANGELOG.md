# Changelog

本包所有重要变更记录于此。格式基于 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循[语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [1.1.0] - 2026-12-19

### 变更

- **新增 `Tiled Square Upscale`（`GemTiledSquareUpscale`，显示名 Tiled Square Upscale (ItsGemTools)）**：固定边长正方形切块，专治「tile 不是方的」导致的 LoRA 重绘不稳。现有 `Tiled Upscale` / `Tiled Upscale Stitch` **零改动**。
  - 现场：同一张 1088×1920 出 16MP（megapixels=16 / tile_megapixels=2 / overlap=128 / multiple=32），旧网格给 2×4 = **8 块 1568×1440（宽高比 1.089）**；本节点给 2×3 = **6 块 2048×2048**。训练切片就是 2048 方，非方输入属于训练/推理分布不一致。
  - 切法参照 ComfyUI-SeedVR2 的 `tiled_encode`/`tiled_decode`（`src/models/video_vae_v3/modules/attn_video_vae.py`）：**固定边长 + stride(=边长-overlap) 推进，不把 tile 改形状**，tile 起点在 `[0, 轴长-边长]` 内等分 → 每块完整 S×S、全部落在图内、首尾精确贴边、每轴重叠处处相等。**不照搬它截短边缘 tile 的做法**：SeedVR 是纯卷积 VAE，边缘块缩到几十像素也能算；Qwen 是扩散模型，尺寸必须恒定。
  - 合的方式沿用现有 Stitch：SeedVR 的「逐 tile 累加 + 计数归一化」与现有「加权累加 + 权重归一化」等价，且它没有 tile 级 FFT 配准（VAE 内部不存在内容漂移）。stitcher 与旧节点同 kind（`version 3` / `square: true`），**拼回直接接 `Tiled Upscale Stitch`**，不新增拼回节点。
  - 参数与旧节点对齐：`image` / `megapixels` + 可选 `upscale_model` / `tile_size`（切方切大，默认 2048 = 上限 = 训练切片 = 块最少；显存吃不下自己填，**512 ~ 2048**，非 32 倍数按 `multiple` 就近取整；小图自动退到工作层短边）/ `overlap` / `multiple` / `max_growth`；输出 `tiles` / `stitcher` / `before` / `width` / `height` / `report` 与旧节点同名同序。
  - 定尺口径（Gem 定）：默认切方且切大（2048），下限 512（再小丢上下文）、上限 2048（Qwen 硬上限），**取消 `enforce_qwen_tile_limit` 开关**（min/max 已覆盖钳制，开关成了死代码）。
  - 尺寸语义写进 tooltip / `report`：`megapixels` 只决定成图尺寸，`tile_size` 只决定切几块；`k = √(megapixels ÷ 输入MP)`，输出 ≈ 输入宽高 × k，长宽比与输入一致。
  - 代价（如实记录）：边长钉死后实际重叠可能大于填的值（如工作层 3040px 宽 + 2048 块 → 2 列、重叠 1056px），`report` 会写出真实 `overlap W x H`；只多给上下文，不留缝。
  - 安全边界：`overlap` 最多吃到半个 tile（再大只会把块数翻成几百块）；总块数超 144 直接报错并提示「调大 tile_size 或降低 megapixels」，不硬跑。
  - 边长交给用户（`tile_size` 任意 32 倍数，默认 2048 = 训练切片）；`report` 只做提示不改参数：边长 < 1024 且多块时提示「上下文少 / 块数多 / 单块开销要乘块数」，边长 > 2048（关防呆）时提示超硬上限。
  - 实测同一张 1088×1920 出 16MP 的边长权衡：512 → 112 块 / 29.4MP，768 → 45 块 / 26.5MP，1024 → 24 块 / 25.2MP，1536 → 12 块 / 28.3MP，2048 → 6 块 / 25.2MP。**总采样量近似恒定，块数与接缝数随边长变小成倍增长**，所以能塞进显存就顶到 2048，省显存一档一档降。
  - 回归：`devtests/test_tiled_square.py` 全绿——1357 组（源尺寸 × megapixels × tile_size × overlap）全部满足方块 / 等大 / 落在图内 / 无空洞 / 首尾贴边 / 相邻间距差 ≤1px（另 43 组超 144 块按预期拒绝）；`tile_size` 夹在 512~2048（4096→2048、128→512）；小图边长退到工作层短边；overlap 夹到 side/2、144 块上限各有专项用例；1088×1920→16MP 原样送回 Stitch 与 `before` 平均差 0.0021；全 1 tile 拼回 min>0.999（`blend_band=0`）、窄带路径无黑缝；旧 `Tiled Upscale` 网格快照仍为 1568×1440 / 8 块。
  - 外观：`GemTiledSquareUpscale` 已加入 `web/extensions/itsgemtools_appearance.js` 的 `NODE_TYPES`（标题 `#8a63d2` / 主体 `#241f38` / 边框 `#c4a6ff` / 标题白字，与其它 Gem 节点一致）；工作流内分组与占位注释同步换成品牌紫。
  - 交付：`user/default/workflows/public/dev/tile_square.json`（① 切块 / ② Qwen 重绘位 / ③ 拼回 三段分组 + 左侧说明，默认连的是直通，用来核对块形状）。

- **新增 `LoRA 堆栈`（`GemLoraStack`，显示名 LoRA Stack (ItsGemTools)）**：把 rgthree 的 `Lora Loader Stack` 与 `Power Lora Loader` 合成一个节点。
  - 输入：`model` 必填；`clip` 可选——接了就把同一强度同时打到 CLIP，没接只处理 MODEL，**不报错**（`load_lora_for_models` 本身支持 clip=None）。
  - 手动加行：底部 `＋ Add Lora` 想加几行加几行（上限 32），加完立刻弹出 Lora 选择菜单（来源是 `/object_info/LoraLoader` 的 `lora_name`，不依赖 rgthree）；列表 30 秒过期，新放进 `models/loras` 的文件不用重启就能看到。
  - 强度独立：每行一份 `strength`，并且**每行自带外部输入口 `strength_<行 id>`（通配类型，FLOAT / INT 都能接）**——接上线就用外部值，没接线用行内数值；外部值只覆盖强度，不改这一行用哪个 Lora、也不改开关。
  - 开关：**分成两层，互不影响**。表头 `Toggle All` 是全局总开关（存进 JSON 的 `enabled` 字段，关掉时整栈直通、返回原 model/clip，也不再去加载任何 LoRA）；每行的胶囊开关只管自己那一行。点总开关不会改写任何行的开关，点某一行也不会带动总开关或其他行。胶囊样式与 rgthree `Power Lora Loader` 一致。
  - 接了外部强度的行：**只隐藏强度数值块**（◀ x ▶ 整段不画、对应点击区清零），右侧 Lora 名字保留且仍可点选切换、行尾 `✕` 仍可删行；名字自动左移占位，不留空洞。
  - 画布自绘面板（不是 DOM 覆盖层），自上而下：表头 `[胶囊开关] Toggle All`（右侧 `n/m` 生效计数）→ 列标题行 `强度 | Lora` + 分隔线 → 每行 `[○插槽] [胶囊开关] ◀ 1.00 ▶ …… Lora 名 ✕` → 底部紫色 `＋ Add Lora`（不再有提示行）。**列标题与分隔线单独成行放在列表上方，表头里只留总开关**，避免列标题压住「全部开关」文字导致点不到。**外部强度插槽统一贴最左列**（`x=10`，与 model / clip 同一条竖线、行距 24，可以一串往下连续接线）；**强度在左、Lora 名字靠右**。点数值弹输入、点左右箭头 ±0.05、按住数值横向拖动连续调；点行尾 `✕` 删行（有线的先断再摘口）。
  - 插槽摆位：用 ComfyUI 原生的 **widget 输入槽**机制——每行把 `strength_<id>` 挂到该行 widget 上（`input.widget = { name: 行 widget 名 }`），位置由前端 `_arrangeWidgetInputSlots` 每帧算成 `[10, 行中线]`，绘制 / 拖线 / 命中判定共用同一套坐标；再补 `alwaysVisible = true` 让圆点常显（该类型插槽默认只在悬停时画）。不再手写 `input.pos`，也不再需要对 `_measureSlots` 打补丁。`RowWidget.draw` 里保留一次"错位才纠正"的兜底。插槽文字标签用零宽空格隐藏，避免压住行内内容。
  - 结构重建：`build()` 先把本扩展的 widget 整体拆掉再按固定顺序重建（`teardown → head → hint → caption → rows → add`），身份判定用 `_gemLS` 标记而不是 `instanceof`，反复 `onConfigure` / 加删行都不会出现重复控件。
  - 存储：整行列表存进一个隐藏的 STRING widget `loras`（JSON），后端解析后按顺序应用；行 id 稳定，删行/换行不会把外部强度口接错线。前端用 `_FlexOptional`（unknown key 一律按 `*` 受理）来接住动态的 `strength_<id>`，`model`/`clip` 仍按真实类型登记。行 widget 全部 `serialize = false`，不会污染 `widgets_values`。
  - 容错：坏 JSON / 未知结构 → 空列表不抛错；文件不存在 / 强度 0 / 未选 Lora / 已关闭 → 该行跳过并在控制台点名；单个 Lora 加载异常只跳过自身，不断整条链。
  - 回归：函数级后端自检（`enabled=false` 直通且不加载、`enabled=true` 正常加载、缺 `enabled` 的老配置视为开启、纯列表形态、外部强度覆盖、坏 JSON/空串、强度 0 与缺文件跳过）+ 前端桩环境（复刻 `_arrangeWidgets` / `_arrangeWidgetInputSlots`）+ 原有函数级自检（解析、外部强度覆盖、clip 有/无、坏配置 7 组）+ 复刻 `get_input_info` 校验路径（`strength_12` → optional/AnyType、clip → optional/CLIP、model → required/MODEL）+ 前端桩环境（复刻 `_arrangeWidgets` / `_arrangeWidgetInputSlots` 的排布算法）跑通：建节点控件顺序 `loras|head|hint|caption|row1|row2|add` 且无重复、`onConfigure` 重建后仍不重复、每个 `strength_<id>` 都挂在对应行 widget 上且落点 `[10, 行中线]`、列标题在提示下方且位于行上方、加行补口 / 删行清口（`strength_1, strength_3`）、Toggle All 两轮、拖动改值、序列化只写 `loras`、空列表不画列标题。

- **新增 `选项开关`（`GemOptionSwitch`，显示名 选项开关 (ItsGemTools)）**：无输入口的参数预设开关，单选一套值往下送。
  - 结构：`types[]` 一份按位置共享的类型表 + `labels[]` 一份按位置共享的值名称 + `options[]`（每个选项 `values[]` 与 `types[]` 一一对应）；选项 1～10 个、每选项 1～20 个值，选项名可自定义。
  - 值名称：每个值位置可自定义名字，所有选项共用一套，保存后直接作为该输出口在画布上的显示名（`out.label`）；留空退回默认「值1 / 值2 …」并跟随界面语言，长度上限 40 字，两个位置重名会在保存时被拦下并指出冲突的两位。无 `labels` 的老配置照常读（全部按默认名）。
  - 类型定位：只开放字面量 `INT / FLOAT / STRING / BOOLEAN / ANY`——`IMAGE / MASK / LATENT` 这类对象类型在"无输入"前提下产不出值，需要传图请照常用 `Set/Get Image Variable`。
  - 输出口：后端固定声明 20 个 `AnyType`（v3 `io.Schema` 不支持动态输出），前端按 `值个数` 裁剪并把 socket 类型改成配置的类型；`ANY` 在后端自动判成数字 / 布尔 / 字符串。
  - 编辑面板（节点上 `⚙ 编辑选项`）：选项下拉 + `＋ 选项` / `+ copy` / `－ 删除`（上限置灰）+ 名称输入 + 按位置的 `# / 名称 / 类型 / 值` 表格（`BOOLEAN` 位换 `true/false` 下拉）+ 底栏 `值个数 − N ＋`；保存前先体检（值类型不匹配 / 选项名称为空 / 选项名重复 / 值名称重复都当场给中文原因并停在原地），减少值个数且被砍的输出口仍连线时提示"再点一次保存确认"（不用原生 `confirm`，避免卡死页面）。
  - `+ copy`：一键复制当前选项（值照搬、类型按位置共享天然一致），新名 `原名_copy`，重名补 `(2)(3)`；连点复制前会先剥掉已有 `_copy (n)` 后缀，避免叠成 `a_copy_copy_copy`；到 10 个上限与 `＋ 选项` 一起置灰。顺带修掉按钮行被压缩的问题（`.itsgem-os-btn`/名称输入 `flex:none`），`+ copy` 文案不再被切。
  - 后端兜底：坏 JSON 回退默认、超限截断、值不足补默认、手改 JSON 重名自动补 `(2)`（选项名与值名称都补）；`_pad` 对非列表输入按空列表处理（避免 `"oops"` 被逐字拆成 `['o','o',…]`）；`validate_inputs` 在提交阶段再拦一次，报错形如 `[选项开关] 配置有问题：选项1「x」第 1 个值（INT）："1.5"不是整数`。
  - 回归：函数级自检（坏 JSON 回退、30 类型截断到 20、重名补后缀、五种类型强转、`execute` 返回 20 元组、`labels` 补齐 / 去重 / 40 字上限 / 非列表容错 / 老配置兼容）+ 临时实例（8971，CPU）API 实跑（选「大」→ `['1024','0.9','world','False']`，选「小」→ `['512','0.5','hello','True']`，INT 位填 `1.5` → `custom_validation_failed` 且文案正确）；前端编辑面板在最小桩环境逐项点过（加删选项、10/20 上限后按钮 `disabled`、改类型换控件、非法值 / 选项重名 / 值重名拦截、改值名称后输出口标签跟随、清空名称回落默认、增减值位时名称同步收缩、减线二次确认、保存后输出口数量与类型跟随），真实实例页面加载后控制台无本扩展报错。

- **新增 `边长倍数裁剪`（`GemSizeMultipleCrop`）**：进 VAE / 分块 / 缩放类节点之前，先把不符合倍数要求的余数切掉。
  - 参数：`image` + `multiple`（倍数 a，默认 8）+ `position`（左上 / 右上 / 左下 / 右下 / 四周居中）；输出 `image` + `info`（文字口回报 原尺寸→新尺寸、每条边切多少，如 `1023×769 → 1016×768 ｜ 倍数 8 ｜ 四周居中：宽左3 右4，高下1`）。
  - 语义：余数为 0 的边**完全不动**；有余数的边只切余数、保留 `边长 - 余数`（必为 a 的整数倍）。**不缩放、不补边、不改颜色**，画面内容不被拉伸。`四周居中` 时上下/左右各切一半，奇数余数多出的 1px 落在右/下。
  - 安全边界：`a ≤ 1` 原样输出；某条边比 a 还短（保留倍数只剩 0）时该边**保持原样**并在 `info` 里点名，绝不裁出 0 像素的图；已满足倍数时**零拷贝**返回输入张量（`crop_to_plan` 直出同一对象）。支持 `[H,W,C]` 单帧与 `[B,H,W,C]` 批次/视频帧，同批共用一套裁剪窗。
  - 回归：`devtests/test_size_multiple_crop.py` 全绿——单边方案 6 组、五方向取窗内容逐像素比对、零拷贝、批次/单帧/float16/非连续张量、info 文案、随机 300 组 × 5 方向（结果宽高必为倍数、只减不增、不为 0）；另起临时实例（8199，CPU）实跑 `EmptyImage 100×53 → 本节点(8, 右下) → SaveImage`，3 帧输出均为 **96×48**，`/object_info` 的 schema / 显示名 / 分类 / COMBO 选项均正确。

- **新增 `遮罩生长羽化`（`GemMaskGrowBlur`，复刻 comfyui-kjnodes 的 GrowMaskWithBlur）**：
  - 目的：粉丝不用为了一个 grow+blur 再装 KJNodes。参数名/默认值/双输出口（`mask`、`mask_inverted`）与上游一一对应，换节点不用重接线。
  - 算法等价、路径不同：`tapered_corners` 关（方块核）改用"可分离一次卷积"——方块核 grow n 像素 == 横向 (2n+1) 取最大 + 纵向 (2n+1) 取最大，
    与逐像素步进结果完全相同，**耗时与 n 无关**（上游 expand=100 要跑 100 次全图形态学卷积）；`tapered_corners` 开（十字核/菱形）仍逐像素步进，
    但先把运算裁到"遮罩包围盒 + 一个 expand 余量"再贴回全图，主体只占画面一小块时按包围盒面积缩。
  - 回归：与 kornia 版上游算法逐参数对拍 13 组（expand 0/±6/±5/40、tapered 开关、blur 7.5、fill_holes、incremental_expandrate、lerp/decay、flip_input），
    `mask` 与 `mask_inverted` maxdiff 全为 **0.000000**。

- **新增 `SDMatte 精细抠像`（`GemSDMatte`，复刻 ComfyUI-RMBG 的 AILab_SDMatte）**：
  - 目的：粉丝不用装整包 ComfyUI-RMBG 也能出软边 alpha。模型代码 vendor 到 `third_party/sdmatte/`（约 36KB，已去掉 Florence/SAM/BiRefNet 分支与训练代码），
    权重仍用同一份 `models/RMBG/SDMatte/SDMatte.safetensors`（约 4.85GB，已下过直接复用）；缺文件时用 `snapshot_download` 按需补齐（支持 `HF_ENDPOINT` 镜像）。
  - 改动只有两处：目录结构扁平化 + 去掉硬编码 `.cuda()` 改跟模型设备；算法与权重键名未动。显存策略沿用上游（fp16 autocast + SlicedAttnProcessor）。
  - 回归：同权重同参数、同一张 1023×444 输入 + 范围遮罩，与原节点 `MASK` maxdiff = **0.003922（1/255，fp16 缩放量化差）**、`IMAGE` RGB maxdiff = **0.000000**。

- **`Image Compare A/B` 保留 alpha，对比面板改棋盘底（修"接入透明底却一直显示实景"）**：
  - 现象：RMBG/透明底流里把 `JoinImageWithAlpha` 的 RGBA 接进对比节点，面板始终是原照片的实景，
    透明区域完全看不出来，误判成"连线错了 / 透明没生效"。
  - 根因：`_save_temp_preview` 走的 `_first_frame_to_pil` 会把第 4 通道整条剥掉（`array[..., :3]`），
    存出的 temp PNG 是纯 RGB；而 `JoinImageWithAlpha` 只加 alpha、RGB 仍是原图，alpha 一被剥，画面就等于原图全不透明。
  - 修法：`_first_frame_to_pil` / `_save_temp_preview` 新增 `keep_alpha` 参数（默认 `False`，其它预览行为零变化），
    `ImageCompare.compare` 传 `keep_alpha=True` 存 RGBA PNG；面板 `.itsgem-compare-stage` 底色由纯黑改 16px 棋盘格，
    透明区读作"透"而不是"洞"。
  - 新增底色切换（三格统一 `18×18` 色块：黑白棋盘 / 纯黑 / 纯白），放在预览区**上方独立控制条**右端而不是叠在画面里，避免遮挡图像与 A/B 徽标；
    选中态只用柔光晕标（不用紫色描边框，避免色块被框"撑满"）；
    选择写入 `node.properties.itsgem_compare_bg` 随工作流保存；面板最小高度与默认高度各 +26px（`TOPBAR_HEIGHT+TOPBAR_GAP`），
    预览区尺寸不受新增条影响；白底时空状态文字改深色以保证可读。
  - 回归：venv 内实测 8×8 RGBA（左半 alpha=0）→ `mode=RGBA`，存盘重开 alpha@(0,0)=0 / alpha@(7,0)=255；
    `keep_alpha=False` 仍出 RGB（legacy），纯 RGB 输入与灰度输入不受影响；`py_compile`、`node --check` 均通过；
    另用 Chrome headless 渲染三种底色面板，确认棋盘能透出、黑/白为实底、切换器位置不压徽标。

- **补检候选块的高度上限改为 `4×max_bh`（原 `2.2×`），修复"调小 `max_bh` 就把 EAN 数字弄丢"**：
  - 现象：`max_bh` 从 36 降到 26（为了按字号剔掉 27px 的英文刊头 `Caixin Weekly`）之后，补检从"2 框"掉到"1 框"，
    条码块从 `631,890,746,991`（115×101，含 EAN）退回 `631,890,746,954`（115×64，数字不在框内）。
  - 根因：补检挖空后，条码区剩的那块墨迹是 `634,934 105x60` —— 60px 高里只有 8px 是字，上面大半是条纹。
    旧的 `h > 2.2×max_bh` 在 36 时是 79.2（通过），在 26 时降到 57.2，于是这块被错判成"图形区"直接跳过。
    跟补检逻辑、跟倍率都无关，纯粹是阈值卡在字高和条纹之间。
  - 修法：上限放到 `4×max_bh`（26→104、36→144），让这种"条纹 + 小字"的复合候选能进检测；
    误检风险由后面的 `bh > max_bh` 等过滤和 8B 识字兜底。
  - 回归：`max_bh=26` → 9 块，条码块 `631,890,746,991`（115×101，r1.14）与 36 时一致；9 段，Caixin 已剔除。
  - 另加 `GAP_DEBUG=1` 环境变量：打印每个候选墨迹块与其被跳过的原因，排查这类"突然少一框"直接看日志。

- **联系表 `GemBlocksPreview` 格子高度 104 → 200**：8px 的字放进 104px 高的格子等于 1:1 显示，
  拼进整张表后肉眼认不出来，会被误判成"这串字没框进来"。抬到 200 后字高 ≥16px，才看得清。

- **检测加"漏检区补检"`gap_probe`（+`gap_scale`、`gap_pad`）：专治"框里没它"**：
  - 现象：条码条纹下面那串 8px 高的 EAN 数字（`9 772096 125251`）整图检测永远不框。
    裁片 1×/2×/3×/4×、整图 2× 各试一遍都一样 —— 条纹被 det 当成文字行，数字被吞进同一个连通域，整块判成噪声丢弃。
    与字号下限无关（`min_bh` 调低只是让残缺框进来，读出来还是 `"353260242"` 这种半串），也与倍率无关
    （det 内部 `limit_type=min` 本来就把短边拉到 736，外面再放大只是重复插值）。
  - 做法：整图检测后把**已框住的区域挖空**，剩下的墨迹就是"没被认领的字"，逐块裁出来放大 6× 单独检；
    条纹在局部画面里占比变了，det 就能把条纹和数字分开。实测同一块 `105×40` 在 4×/6× 都稳定吐出 `(644.8, 981.8) 62.5x8.8` 的框。
  - 墨迹判据改用"与局部中值背景（`medianBlur 31`）的差异 > 28"，**不用全局 Otsu**：
    封面这类图白底黑字是"暗=字"、蓝底白字是"亮=字"，一刀切会把整片蓝底判成墨迹、补检直接空转。
  - 补检框还要两道收边：① `_widen_h` 顺着这一行扩到墨迹尽头（连续空白 > 2×字高才停），
    因为 det 对小字常只框住一半（13 位 EAN 只框住前 62px，实际串宽 88px），不扩就还是漏字；
    ② `_trim_v` 按行密度（>80% 的实心行）把连带进来的条纹收掉。
  - 与主检测结果按"中心点落在已有框内"或 `IoU > 0.3` 双重去重；`h > 4×max_bh` 的候选视为图形区不送检（见上条：这条线定太紧会漏掉"条纹+小字"那块）。
  - 实测收益：示例图 21 框 → 补检 +2（EAN 数字 `111×11`、钞票面值 `50000`）→ 9 块 / 9 段（补检归队后并回条码块），
    数字串整串在一个框里、一刀没切。代价 CPU 多 6~10s，可关。

- **刀口硬保证：只切在"整列无墨"的字缝上，切不到字；找不到字缝就不切**（`_split_block` / `_snap_cuts`）：
  - `_snap_cuts` 增加"真空隙"判据：窗口内某列的最亮像素都没到字色的 35%（该列没有笔画穿过）才允许下刀，否则该刀作废；返回 `(位置, 是否真空隙)`。
  - 因无字缝而作废时**不再 `n+1` 硬加段**——加了也是在字身上动刀。宁可这一段超线（内部退化成多 tile），也不切开任何一个字；这类块打 `over_ratio_nocut` 标记进明细。
  - **切缝取消重叠**（有灰度图时 `ov=0`）：重叠一旦超过半个字距就会把前一个字切掉一截，`inject` 也会错位一个字符——实测 `Caixin Weekly` 被切成 `"Caixin W"` / `"n Weekly"` 就是这个原因。修后切成 `"Caixin"` / `" Weekly"`，两边字完整。`split_overlap` 默认 12→**0**，只在拿不到像素（离线单测）时才按字宽重叠兜底。
  - 刀口最后**对齐到字符边界**（`round(c/span*len)/len*span`），保证像素切口与 `inject` 的字符切点落在同一位置。
  - 实测 9 段（`max_bh=26` 剔掉 `Caixin Weekly` 后）、每段 inject 都不含半个字。

- **切片两级化：先"字自然聚集分区"，再"往舒适区调整（先扩选区、扩不动才切）"**——用户按理想切块画出 6 个红框后判定 33:9 硬切"还是太碎"。三处改动：
  - `GemTextDetectGroups._group` **重写为两两聚合**（新增 `_same_cluster`）：同一行按水平间隙（`x_tol`×字高）并条目、上下行按重叠与字号相近并栏，并到不能再并为止。原实现按行排序后只与上一组比较，同栏第二行永远对不上第一行（中间隔着别的栏），顶部"一栏两行"因此被拆成两个框——这是"碎"的结构性来源。
  - `GemTextRestoreBatch._split_block` **先扩选区后切**（新增 `_expand_box` / `_ink_ratio`）：比例超 `max_ratio` 时沿短边往外扩到空白里，逐 4px 前进、碰到"有字的条带"立刻停（大字块已被剔除不在块名单里，故必须用像素二次确认），并用其它块坐标当障碍留 0.3×字高缝；短边最多扩到 1.6 倍。扩到不超线就整块不切。扩不动才切，且刀口吸附字间空隙（列能量取 `max` 而非 `sum`，避免"只有一行有字"的列被误判成字缝）、英文/编号单行切在空格上；切完逐段复核比例，超了 `n+1` 重排再吸附（不再在长段中间硬补刀，那会切出一大一小）。新增 `expand_px` / `ratio_after_expand` 记进块里。
  - `_comfort_fit` 新增 `glyph_px` 参数，字高改用检测给的真实字高（`blk["bh"]`）而不是"块高÷行数"：扩过选区后块高变大，旧算法会误判字变大、把放大倍数给少。
  - 检测参数默认与语义更新：`x_tol` 0.5→**0.8**（现在是"同行水平间隙容忍"）、`max_bh` 默认 0 但封面类建议 **36**（大字剔除线）、`group_mode` 的 column 说明改为"按自然聚集分区"。三处 tooltip 全部重写。
  - 实测（`real_cn_0304__v2b` 768×1024，`max_bh=26`）：21 原始框 + 补检 2 → 自然聚集 **9 块**（另剔 3 个大字块：131/43/27px），顶部三栏 `150×55 / 122×51 / 170×51`，中部 `456×84 r5.43` 四周卡住扩不动、就地超线整块不切，**合计 9 段、超 3.70:1 的 2 段**（`87×16`、`456×84`）。对照旧路径 39 段。
  - 画布 `text_restore_step1_slice_v6` 的 detect 参数与 Note（"两级"口径）同步；`text_restore_qwen_v5` 的 detect 参数同步。

- **切片口径改为「33:9 容忍线」，撤回 1.4 方形档（`_split_block` / `GemBlocksPlan` / `GemTextRestoreBatch`）**：用户实测判定 1.4 切得太碎，定下新规则——**比例不超 33:9（≈3.7）就不切、不做二次调整；超了才沿长边切，切到每段都不超 3.7 即止，不追求 1:1**；**字数与字号都不再参与"切不切"的判断**。
  - `_split_block`：删掉 `chars < 2` 早退与 `n = max(2, min(n, 12, chars))` 的字数上限，段数只由 `ceil(span / (max_ratio×frame - 2×ov))` 决定（硬顶 24 只防爆）；竖条的字高不再用 `span/chars` 反推（不再依赖字数）。
  - 默认值：`GemTextRestoreBatch.max_ratio` 2.0 → **3.7**，`GemBlocksPlan.max_ratio` 1.4 → **3.7**，两者 widget 上限 4.0/8.0 → **8.0**，step 0.05。
  - 实测（`real_cn_0304__v2b` 768×1024，21 块）：旧规则（按字数卡）**125 段、114 段面积不足**；新规则 **39 段、超 3.70:1 的段 0 个**。
  - `GemBlocksPlan.plan` 的诊断重写：改报"超过 max_ratio 的段数"，并把面积不足拆成两类——`因切碎而面积不足`（整块够、切开后不够，提示提 `max_ratio` 或关 split）与`整块本身就够不到 min_area`（字太小，最矮块高 Xpx，提示先预放大原图）。原来那条 `r>1.6 多 tile 风险` 作废（33:9 口径下 >1.6 是允许的）。
  - 诊断文案不再在"段碎"时硬推 2.0~2.5，改为"当前容差线是多少、往上提会怎样"。

### 新增

- **新增 `遮罩对比 A/B`（`ItsGemMaskCompare`，显示名 Mask Compare A/B，分类 `ItsGemTools/Mask`）**：仿照 `Image Compare A/B` 做的遮罩版对比节点，交互完全一致（SLIDE 拖动分割线逐段揭示 B、A/B 按钮整面切换、模式随工作流保存），输入换成两张 `MASK`。
  - 独立模块 `gem_mask_compare.py` + `web/extensions/itsgemtools_mask_compare.js`，不往 `nodes.py` 里堆、不共用 compare 扩展的 CSS/状态键（`itsgem-maskcmp-*` / `__itsgemMaskCompare`），两者可以同时装同一工作流里互不影响。`mask_a` 原样透传，节点可串在遮罩流程中间。
  - **着色渲染**：遮罩本身没有颜色，两张灰度叠在一起只能看出"有没有差"、看不出"哪张是哪张"。这里把遮罩值当 alpha、A 染淡紫 `#c4a6ff`、B 染青绿 `#56e0c8`（与面板徽标颜色一一对应），深色底上有遮罩处发亮、无遮罩处透明，羽化软边仍是可读的过渡。
  - **底部数据条**：`W×H · A cover x% · B cover y% · IoU z%`。覆盖率取遮罩均值；IoU 只在两张**同尺寸**时给出（尺寸不同没有可比空间，宁可不给也不隐式缩放），全空遮罩视为完全一致 = 100%。
  - **命中执行缓存也出图**：打开已保存工作流直接点运行时 ComfyUI 走 `execution_cached`、不给节点发 `onExecuted`，面板会一直空着。本节点在 `execution_cached` 里按 `prompt_id` 回查历史输出补图，不必先改个参数再跑一次。
  - **预览区不吞滚轮 / 中键**：与 Image Compare 面板同一套转发（`processMouseWheel` / `processMouseDown`），并加了两条兜底——上一根指针没收到收尾时，下一次按下即归零、移动时 `buttons===0` 也顺手释放，避免分割线永久卡在"正在拖"。
  - 回归：`py_compile` / `node --check` 通过；后端单测（A 左半=1/右半=0，B 左半=1/右半=0.25）→ PNG `RGBA` 64×64、A 像素 `(196,166,255,255)`、B 像素 `(86,224,200,255)`、右半 alpha 分别落 0 / 64，覆盖率 0.5 / 0.625、IoU 0.8，不同尺寸 IoU 为 `None`、全空为 1.0；真实 ComfyUI 实例（隔离端口 8189）经 `/prompt` 执行与 UI 加载工作流两条路径都出图，面板两张 512×512 图加载成功、标题栏 `512×512 · A cover 100.0% · B cover 62.0% · IoU 62.0%` 与后端一致，SLIDE 在 30%/50%/70% 处的 `clipPath` 与分割线位置逐点对齐，A/B 按钮切换 `clipPath` 0%↔100% 正确。

- **分步第 1 段：`GemBlocksPlan` 切片规划 + `GemImageFromPath` 路径读图（画布 `text_restore_step1_slice_v6`）**：用户要求把流水线拆开走——先只出"文字识别 + 切片"，确认片切对了再做重绘。原来切块藏在 `GemTextRestoreBatch` 内部，跑一次要加载模型、等重绘，切片对不对根本来不及看，所以把切块与尺寸估算从重绘里剥成独立节点。
  - **`GemBlocksPlan`**（键 `GemBlocksPlan`，显示 `Blocks Plan 切片规划 (ItsGemTools)`，分类 `ItsGemTools/text`）：required `image, blocks, split, max_ratio, split_overlap, fit`，输出 `blocks / preview / plan`。复用 `GemTextRestoreBatch` 的同一套 `_split_block` / `_comfort_fit`（不是另写一份），因此"这里看到的段 = 重绘时真正送去的那几段"；`plan` 是一段一行的明细（含 `r` 比例、`c` 字数、`k` 放大倍数、目标喂图尺寸、warn、inject 原文）。纯 PIL + torch 计算，不加载模型、不写盘。
  - **明细自带诊断**：末尾自动汇总 `r>1.6` 段数、`短边<512` 段数、**面积不足段数**（放大到上限仍够不到 `min_area` 的段），并按 `min_area /(段高² × max_upscale²)` 反推"这批块的 `max_ratio` 至少要多少"；平均每段字数 <4 时提示"偏碎"。
  - **`GemImageFromPath`**（键 `GemImageFromPath`，显示 `Image From Path (ItsGemTools)`）：按绝对路径直读，支持 UNC 共享路径，绕开 LoadImage 只能列 input 目录的限制；输出 `image` + `path_used`，文件不存在时抛带完整路径的错误。
  - **`GemBlocksPreview` 增强**：`label` 增加 `k{k}->{w}x{h}`（目标喂图尺寸）与 `!warn`；`col_w` 改为同时容纳标签宽度，避免长标签压到相邻格。
  - **修 `GemTextDetectGroups` 参数错位**：`detect()` 签名里 `max_bh` 排在第 9 位，而 `INPUT_TYPES.required` 里排第 2 位 → 前端按 schema 顺序存的 `widgets_values` 会整体右移一位（`pad_cap` 拿到 `0.5`、`x_tol` 拿到 `10` 等）。已把签名顺序与 schema 对齐，并修正 v5 与 step1 两份画布的 detect 参数为 `[8, 0, 0.3, 0.4, 10, 0.5, 0.6, 0.5, true, "column"]`。
  - **实图实测（`real_cn_0304__v2b` 768×1024，RapidOCR 走 CPU）**：检测出 21 块，字高 21~63px。`max_ratio=1.4` → 125 段、平均 3.7 字、**114 段面积不达标**；`2.0` → 74 段、66 段不达标；不拆 → 21 段。结论：小字图直接切碎会让段面积掉到 0.06MP（`30x32 → 240x256`，距 0.25MP 差 4 倍），切块救不了，应先整体预放大再检测。
  - **画布 `text_restore_step1_slice_v6.json`**（18 节点 / 18 连线 / 8 组）：`Image From Path → ImageScaleBy（默认旁路）→ DetectGroups → Brain → Filter → GemBlocksPlan → GemBlocksPreview`，六个预览位（原图 / 检测框 / 切片联系表 / 识别全量 / 明细表 / 过滤报告），示例图走 UNC 路径直读。静态校验（双向连线、类型、wv 位数与 schema 逐位对齐）全过。

- **Blocks Preview 环节透视（节点键 `GemBlocksPreview`，显示名 `Blocks Preview (ItsGemTools)`，分类 `ItsGemTools/text`）**：批量修字流此前只有首尾可见，中间"检测 / 识字 / 过滤 / 重绘"四环出错只能靠报告猜。本节点把任意阶段的 `DETECT_GROUPS` 直接画成图：`sheet`（每块裁出等比拼联系表，每格标 `{id} 宽x高 r{长宽比} c{字数}`，`skip` 段单标）、`overlay`（源图上画红框 + 黑底黄字编号，看漏检/串块/框偏移）、`both`（上下拼）。widget 为 `mode` / `max_blocks`（默认 24）/ `cols`（0 = 自动 2~4 列），输出单张 `preview`。纯 PIL + torch，无模型加载、不写盘。
  - **前端登记**：`itsgemtools_appearance.js` 的 `NODE_TYPES` 白名单已加 `GemBlocksPreview`，走本包淡紫主题（`#8a63d2` / `#241f38` / `#c4a6ff`）。
  - **渲染实测**：dummy 300×420 / 3 块（含 1 个 `skip`）——`sheet → 1×268×1064`、`overlay → 1×300×420`（与源同尺寸）、`both → 1×574×1064`；空 `blocks` → 32×32 占位不崩；30 块按 `max_blocks=24` 截断 → 1×1110×2128。
  - **运行时注册核对**（临时实例 8189，避免占用用户正在跑的 8188）：`object_info['GemBlocksPreview']` 存在，required = `image, blocks, mode, max_blocks, cols`，output = `preview / IMAGE`，category `ItsGemTools/text`，display `Blocks Preview (ItsGemTools)`；查完立即整树关闭、端口归还。

- **`max_ratio` 定为"方形优先档"1.4，并明确它是唯一有效旋钮（曾试过 `max_chars` 后撤销）**：用户实测给出四张对照图——近方形块（≈1.13:1、14 字）重绘极清，一整条目录（≈8.7:1、6 条标题）偏糊，同一条只取一半（≈3.8:1、单段 ~12 字）明显变好。据此先加过"每段字数上限 `max_chars`"，但离线实测发现**它在现有算法里永远触发不到**（比例约束含 `0.35 × 段框高` 的重叠已经把段切得足够细），是个死参数，遂**回滚撤销**，不增加用户已明确表示"看不懂"的参数数量；改为直接把 `max_ratio` 从 2.0 收到 1.4——收窄比例天然同时带来"段更方 + 每段字更少"。
  - **纯函数实测（741×86 / 24 字，Gem 实拍那条目录的一半）**：`2.0` → 6 段、比例 1.60~1.79；`1.4` → 9 段、比例 **1.13~1.31**；`1.2` → 11 段、比例 1.05~1.14。
  - **整条目录 1300×150（图3/图4 复现）**：`2.0` → 7 段、比例 1.59~1.93、约 8 字/段；`1.4` → 12 段（顶到段数上限）、比例 1.07~1.42、约 7 字/段。
  - **不拆基线**：700×620（1.13:1）、200×200 均 1 段不拆；单字块 120×60 虽 2:1 也不拆（`chars<2` 直接返回，避免把字切碎）。
  - **回归防护**：`_check_v5.py` 断言"收小 `max_ratio` 必须带来段更多 / 字更少"、"每段比例 ≤ max_ratio + 0.36"、"拼接后字数不少于原文"、"空 inject 段必须标 skip"。

- **画布 `text_restore_qwen_v5.json`（26 节点 / 30 连线 / 8 紫色分组，`_version="v5"`）**：在 v4 上派生，`max_ratio` 2.0 → 1.4，新增「⑧ 环节预览（逐段看问题）」组，六个环节各挂一处预览：`P1` 原图 → `P2` DetectGroups 自带 `preview`（检测框）→ `P3` GemBlocksPreview(Brain.blocks) → `P4` GemBlocksPreview(Filter.ok_blocks) → `P5` PreviewImage(RestoreBatch.restored) → `P6` PreviewImage(PasteBack.composite)。另把 Note 24 扩成"7 个尺寸参数大白话 + 快速档口径 + 报告读法"，新增 Note 25（六张图排错顺序）、Note 26（检测/识字/过滤速查，贴在②组内）。
  - **校验**：静态（双向连线、类型、必需连线、wv 27 位、`max_ratio=1.4`、分组包住节点、预览无断链）全过；再用运行中 `object_info` 逐节点核对（节点类型存在、`GemBlocksPreview` 的 3 位 widget 与槽名对齐、无多余/缺失槽），v5 与 v4 均 `CANVAS VALID`。

- **Text Restore Batch 舒适区适配与长宽比拆块（节点键 `GemTextRestoreBatch`，模块 `nodes.py` + `text_restore_pipeline.py`）**：把"送进 Qwen-Image-2.1 Edit 的图要落在模型舒适区"从口头经验落成节点参数，并解决"超宽块重绘后字串行 / 整体偏移"的机制性根因。改动全部在本包内，AusBoss 与 ComfyUI 公共组件零改动。
  - **管线侧（`text_restore_pipeline.py`）**：`restore_block` 新增 `megapixels=None` 形参，传值则覆盖 `TILE_CFG["megapixels"]`，让"每块喂图尺寸"由调用方（舒适区）决定而非固定 3.145728MP；不传保持旧行为。
  - **节点侧新增 9 个 widget**（`negative_prompt` 之后依次追加）：`comfort_fit=False`、`comfort_split=False`、`max_ratio=2.0`、`split_overlap=12`、`min_short=512`、`min_area=0.25`、`max_long=2048`、`min_glyph=64`、`max_upscale=8.0`。**默认全部等价旧行为**，旧画布/旧 API 调用打开即照旧，对同机其它在工作流零影响。
  - **`restore_batch` 重写为三段**：① 预处理拆块（`comfort_fit and comfort_split` 时走 `_split_block`，拆出多段时报告写 `split N 段 / 原比例 x:1`）；② 逐（子）块定尺寸（`_comfort_fit`，`comfort_fit` 时 `big = crop` 不再 resize，省一次大图中间态）；③ 逐块重绘并把 `fit_wh` / `comfort_warn` 写回。报告行改为 `{bid}\trestored\t{W}x{H} mpX.XX\t{inject}` + 附行 `{bid}\twarn\t{...}`。空 inject 子段置 `status="skip"`，主循环拦截、不重绘不贴回，防止空提示词抹字。
  - **新增静态方法**：`_ratio`、`_split_block`、`_slice_lines`（多行文本按行切片再拼回，保行结构）、`_comfort_fit`（按字高 / 面积 / 长边 / 放大上限定尺寸）。`_split_block` 的重叠取 `ov = max(split_overlap, round(glyph*0.35))`、`denom = max_ratio*frame - 2*ov`、`n = ceil(span/denom)` 再 `max(2, min(n,12,chars))`——保证**含两侧重叠的段宽本身 ≤ max_ratio × 段框高**，送进模型后内部仍是单 tile。
  - **偏移根因（本轮最重要的机制发现）**：`restore_block` 内部 `GemTiledUpscale` 的 `enforce_qwen_tile_limit` 会把 tile 长宽比钳到 `_GEM_QWEN_MAX_TILE_ASPECT=1.6`、单 tile 上限 `_GEM_SAFE_TILE_PX≈4.6MP`；超宽块因此被内部切成多个 ≈1.6:1 tile，而**每个 tile 拿到的仍是同一段完整 `inject`** → 模型在每个 tile 里重写整段文字，表现为字串行 / 整体偏移。**只在块层缩放解决不了，必须先在块层把长宽比拆到 ≤2:1 并让每个子段只拿自己那段字。**
  - **尺寸判据取舍（实测排除项）**：若对窄条块施加"短边 512 硬约束"，会把 138px 高的窄条放大到十几倍、字反而糊，故 `min_short` 只进报告、不做硬约束；核心判据为字高 + 面积 + 长边。
  - **纯函数实测（ast 从源码抽静态方法，独立进程，不加载 torch/Comfy）**：7 组用例——741×86 两行（Gem 实际崩块）→ 拆 6 段，子块 138~154×86、比例 1.60~1.79、喂图 633~669×374~395、字高 187~198；707×133 单行 → 5 段、比例 1.41~1.77；600×300（2.0:1）→ 不拆；200×200 → 不拆；1500×900 三行（1.67:1）→ 不拆；120×40 单字（3:1）→ 不拆（chars=1）；2600×900（2.9:1）→ 3 段；741×86 长文本 → 7 段、比例 1.58~1.93。所有段比例 ≤1.93、mp ≥0.25、字高 ≥187，仅出现 `short<512` 软标注。
  - **验证**：`py_compile` 通过；后端静态重启后 `GET /object_info/GemTextRestoreBatch` required 由 19 项变 28 项（26 widget + `image`/`blocks`），顺序与画布 `widgets_values` 逐位吻合；`seed` 定义内无 `control_after_generate`。
  - **前端踩坑（已修，同步写入 README）**：ComfyUI 前端对名为 `seed` 的 INT widget **强行补一个 `control_after_generate`**（与后端 schema 无关），画布 `widgets_values` 因此必须是 **27 位**；按 26 位写会导致 seed 之后全部参数右移一位（表现为 `denoise=NaN`、`vae_name` 拿到正向提示词长文）。已用浏览器控制台 `app.graph._nodes.find(...).widgets` 逐位读出 27 项值，确认修正后全部落位正确。
  - **配套画布**：`text_restore_qwen_v4.json`（18 节点 / 22 连线 / 7 个紫色分组，`_version="v4"`），把 QwenVL 看图写提示词 → 舒适区重绘 → 回贴串成一条流；模型加载与调参各自独立分组。
  - **定稿档位 = 快速档（用户实测选定）**：`steps=6`、`cfg=2.0`、`denoise=1.0`，挂 `qwen21/Qwen-Image-2.1-viggle-turbo-v0.3-6step-lora-r128`、`strength_model=1.0`（`UNETLoader → LoraLoaderModelOnly → RestoreBatch.model`）。6 步即该 LoRA 的训练步数，无需再加步；cfg 保留 2.0 而非 1.0 是为留住负向条件（小字/数字更准，cfg=1 时 ComfyUI 跳过负向）。过饱和则降到 1.5，字仍糊或单块 >80 字则回到 8~12 步。三档 LoRA 均在 `models/loras/qwen21/`：`v0.3-6step-lora-r128`（648MB）、`v0.3-6step-lora-r256`（1296MB）、`4step-lora-r64`（324MB）；safetensors 头内 `__metadata__` 只有 peft 配置（alpha 128/256/64）、无推荐 sampling 参数，故步数按文件名口径取。

- **多图加载预览（节点键 `GemImageGallery`，显示名 `Image Gallery (ItsGemTools)`，模块 `gem_image_gallery.py`，前端 `web/extensions/itsgemtools_image_gallery.js`）**：本包自研的文件夹图片浏览器 + 图像源，与 `GemImageFolder`（批量出图流水线）互补；独立模块、独立路由 / 缓存 / UI key，AusBoss 与 ComfyUI 公共组件零改动。
  - **接口（V2 逐图独立槽）**：4 个 widget（`source` input/output、`folders` 文件夹名单 JSON 数组、`subfolders`、`sort` name/newest first/oldest first）；前 24 个输出槽 `img_1` … `img_24` 每张图保持原生分辨率单独出线，空位后端填 `None`；末尾固定 `batch`（BHWC 批次，异尺寸双线性对齐首图）/ `mask`（批次 mask，最近邻对齐）/ `filename`（逗号拼接）/ `count`。
  - **槽位与拉线（V3 圆点贴缩略图）**：槽位由后端固定声明 24 个 img 槽 + 4 个固定槽，前端不增不删（规避不同渲染模式下 outputs 数组代理不一致导致槽位翻倍）；img 槽右侧文字隐藏。利用原生槽位预留的 `pos`（节点局部坐标）字段把圆点直接定位到对应缩略图右上角，空位槽圆点藏到节点外，末尾 `batch/mask/filename/count` 留在右边缘。按下圆点热区时，DOM 覆盖层把真实指针事件（沿用活跃 pointerId）转发给画布，命中测试、起拖、连线收尾全部走原生链路，不私摸拉线内部状态机；不同图片可分别连到不同节点，同一槽原生一槽多连；超出 24 张走 `batch` 槽。
  - **面板**：文件夹 chips（× 单独移除）、缩略图 `−`/`+` 缩放（视图偏好存 localStorage）、「添加文件夹」目录树浏览层、可滚动网格 + 文件名 caption、IntersectionObserver 懒加载、单击本地选中高亮（紫色描边 + 序号角标，不改变出线）；名单存 widget 随工作流持久化，`onConfigure` 恢复、`onExecuted` 回执、`onRemoved` 清理。
  - **命名隔离**：路由 `/itsgemtools/image_gallery/{folders,list,thumb}`、UI key `itsgemtools_image_gallery`、独立缩略图缓存、分类 `ItsGemTools/image`；已登记进 `itsgemtools_appearance.js` 淡紫主题白名单与 `itsgemtools_i18n.js` 双语表。
  - **验证**：① `py_compile` / `node --check` 通过；② 离线脚本 38 项全过——映射注册与既有节点不覆盖、widget/28 槽输出契约、多文件夹合并去重、递归排序、逐图槽原生分辨率与空位 None、批次帧数 / 异尺寸对齐 / mask 批次维度、空目录校验、IS_CHANGED 指纹、绝对路径文本层拒绝、路由与 UI key 隔离；③ 临时实例（端口 8199、独立 `--user-directory`/input/output，不动 8188 运行实例）`GET /object_info/GemImageGallery` 200：category `ItsGemTools/image`、28 个输出名 `img_1`…`img_24` + `batch/mask/filename/count`、入参 `source/folders/subfolders/sort`、`python_module=custom_nodes.ItsGemTools`，list 路由返回 2 张测试图，`/extensions` 已挂载 `itsgemtools_image_gallery.js`；验证实例已整树关闭、8199 释放、无孤儿进程、临时目录已清。V3（圆点贴缩略图 + 热区转发）改造后复跑：`node --check` 通过、离线 38 项全过、8199 冒烟 200 且 28 槽名 / 4 入参 / 路由 / 扩展挂载一致。
  - **V3 布局修复（桌面自测）**：经典渲染下 `arrange()` 会用 `_measureSlots` 槽位包围盒的底部作为 widget 起始 Y；定位到缩略图的 img 槽 `pos.y` 落在滚动网格深处，被计入包围盒后把整列 widget 下推、节点撑到 2643/4256px、面板跑出可视区。实例级覆写 `_arrangeWidgets`，把 widget 起始 Y 钳回标题栏之下（定位槽不参与边缘槽位布局，圆点坐标本身不受影响）；同时 `syncSlots` 只给落在网格可视区内的缩略图贴圆点，滚动区外的槽藏到节点外（canvas 圆点不被 overflow 裁剪，否则会外漂到下方画布）。
  - **桌面自测（CDP 连 8188 全新节点，430 张图目录）**：节点尺寸稳定 `409×370` 不再膨胀；4 个入参 widget 从标题栏下正常起排；面板网格 / 文件名 caption / `430 pictures · first 24 on their own slots, rest on batch` 状态行正常；可视区内 6 张缩略图右上角圆点位置与 `getOutputPos` 一致、canvas 像素为 IMAGE 槽位蓝色，不可见 18 槽藏到节点外；右边缘仅 `batch/mask/filename/count` 四槽竖排；滚动网格后可视槽自动从 0–5 切换到 12–17、圆点跟随重排。`node --check` 通过、离线 38 项全过、8199 冒烟 200 且契约一致。
  - **二次复测（CDP 连 8188，`facev4_batch` 66 张，超过 24 槽上限）**：节点仍 `409×370`；28 槽未翻倍；66 张瓦片 + 文件名 caption + `66 pictures · first 24 on their own slots, rest on batch` 状态行正常；前 6 槽定位可见、6–23 藏到节点外；滚动到 `scrollTop=500` 后可视槽自动从 0–5 切换到 9–14、圆点跟随重排；圆点 canvas 像素读到 IMAGE 蓝 `(100,181,246)`。端到端拉线：CDP 受信鼠标管线从 Gallery `img_1` 圆点拖拽到 `ItsGemImageCompare` 的 `image_a`，连线建立 `origin_id=1 / origin_slot=0 → target_id=2 / target_slot=0`，type `IMAGE`，状态栏 `2 nodes · 1 links`。复测后 `node --check` 通过、离线 38 项全过、8199 冒烟 200（28 槽名 / 4 入参 / list 2 张 / 扩展挂载一致），临时实例整树关闭、8199 释放。
  - **前端小修（文件夹 chip 文字）**：chip 文字节点误用 `el("span", folder)`，把文件夹名传到了 className 位、文字参数缺失，导致 chip 只显示 × 不显示目录名；改为 `el("span", "", folder)`。
  - **V4 布局：3 列全铺开、去滚动、连接点可见（桌面自测）**：按反馈去掉面板网格滚动条，缩略图固定 3 列 `repeat(3,1fr)` 全部铺开、不再分批截断（删除 `limit`/「再显示 N 张」按钮与网格 `scroll` 监听），避免滚动时圆点位置跟着乱动；节点高度改为按标题栏 + 工具条 + 状态行 + 网格内容总高自适应撑开（`measurePanelHeight` / `fitPanelHeight`，`computeSize` 在有 state 时走实测网格 `scrollHeight`）。缩略图内追加可见 DOM 圆点 `.itsgem-ig-dot`（蓝底 `#64b5f6` + 深色描边 + 白晕，11px），`pointer-events:none` 让点击穿透到 grid 委托层，命中热区后仍走原生链路起拖；`syncSlots` 去掉可视区相交判断，全铺开后有缩略图即贴圆点、空位槽藏节点外。CSS_ID 由 v3 升 v4 防缓存。
  - **V4 复测（CDP 连 8188，`facev4_batch` 66 张）**：网格固定 3 列、无滚动条，66 张瓦片 + 文件名 caption 全铺开，节点高约 2482px；24 个 img 槽全部可见、圆点位置为正坐标，66 个 DOM 圆点渲染正常，缩略图 `complete=true`；端到端拉线从第一张图圆点拖拽到 `ItsGemImageCompare` 的 `image_a`，连线建立 `origin_id=1 / origin_slot=0 → target_id=2 / target_slot=0`，type `IMAGE`，状态栏 `2 nodes · 1 links`。`node --check` 通过、离线 38 项全过、8199 临时实例冒烟 200 且 28 槽名 / 4 入参 / 路由 / 扩展挂载一致。
  - **V5 列数切换 + 元信息槽隐藏（桌面自测）**：① 工具条 `−`/`+` 由原来的缩略图请求尺寸调节改为**网格列数 1 / 2 / 3 切换**（`COLS_MIN/MAX`，列数存 localStorage `itsgem_gallery_cols`），网格模板列改 `repeat(var(--cols,3),1fr)`；列数变化后按实测缩略图矩形重算圆点坐标与节点高度。② 末尾固定槽里 `filename` / `count` 两个纯元信息槽（文件名、数量，面板状态行已展示数量）的圆点、文字与已有出线一并隐藏：`disconnectOutput` 断开既有连线、`pos` 藏到节点外、清空 label；`batch`（批次图）/ `mask`（遮罩）保留右边缘出线。③ 高度自适应兜底：`rebuild` 后双 rAF + 180ms 超时再量一次高度与槽位（grid 自身 box 被节点固定，内容溢出不触发 ResizeObserver），并挂 ResizeObserver 观察网格、`fitPanelHeight` 加差值守卫防尺寸回环。CSS_ID 由 v4 升 v5。
  - **V5 复测（CDP 连 8188，`facev4_batch` 66 张）**：默认 3 列；`−`/`+` 在 3→2→1→3 列间切换，网格模板列数、缩略图宽与节点高度跟随重算（1 列节点高 > 3 列），首图圆点坐标实测为正坐标；`filename`/`count` 槽 `pos=[-200,-200]`、label 清空、`links=0`，`batch`/`mask` 保留；端到端拉线从第一张图圆点到 `ItsGemImageCompare` 的 `image_a` 建立 `origin_id=1 / origin_slot=0 → target_id=2 / target_slot=0`，type `IMAGE`，状态栏 `2 nodes · 1 links`。`node --check`（ESM）通过、离线 38 项全过；本轮后端 Python 未改。
  - **V6 出线抬到面板上方（桌面自测）**：原生连线画在 canvas 上，本节点面板是不透明 DOM 覆盖层，节点内一段出线被盖住，看不出线对应哪张缩略图。新增一层透明 SVG overlay（`pointer-events:none`，不拦截圆点热区），复刻原生样条（`getConnectionPos` 取两端图坐标、控制点水平外推 `max(30, 距离×0.25)`，与原生 `calculateControlPoints` 对齐）把本节点已挂出线的**节点内段**补画在面板 / 缩略图之上；节点外段仍由原生 canvas 绘制，两端与曲线衔接一致。连线增删走 `onConnectionsChange` 重绘，另挂 rAF 兜底帧循环（带几何签名缓存，未变不重复写 DOM）覆盖节点拖动、目标节点移动、画布平移缩放；`onRemoved` 取消帧循环。CSS_ID 由 v5 升 v6。
  - **V6 复测（CDP 连 8188，`facev4_batch` 66 张）**：overlay SVG 挂载，首图出线 `M 102.6 223.8 C … → 470.0 74.0`；第二条线（第二张图 → `image_b`）稳定后 4 条 path（两条线 × 黑衬底 / 彩线）齐全，起点分别落在两张缩略图圆点；圆点热区 `elementFromPoint` 仍命中 IMG，起拖链路未被 overlay 拦截；目标节点平移 +90/+50 后 overlay 终点局部坐标同步 +90/+50 跟随重绘。`node --check`（ESM）通过、离线 38 项全过；本轮后端 Python 未改。
  - **V7 固定槽全藏 + 出线覆盖层改独立 canvas（桌面自测）**：① 末尾 4 个固定槽 `batch/mask/filename/count` 的圆点、文字、已有出线全部隐藏（`disconnectOutput` 断开出线、`pos=[-200,-200]`、清空 `name/label/localized_name`），右边缘不再露固定槽点。② 出线补画由 V6 的 DOM 内层 SVG 改为一层独立 2D canvas（`pointer-events:none`，挂主画布同级容器），复用原生 `ds.toCanvasContext` 变换在图坐标系绘制，按节点矩形 `clip()` 只补画被面板盖住的节点内段，节点外段完全交给原生 canvas，两段共用同一条贝塞尔与同一槽位起点。③ 修复两处衔接根因：覆盖层 CSS 补 `width/height:100%`（此前仅 `inset:0`，绝对定位元素收缩到位图固有尺寸、被放大 1.25 倍与主画布错位断裂）；RAF 兜底帧循环加 `try/catch` 隔离，单帧异常不再中断后续重绘。④ 拖拽中的临时预览线：读取 `linkConnector.renderLinks`，固定端落在本节点矩形内的临时线一并补画、节点外裁剪；字段（`fixedPoint/dragPoint/fixedDirection/dragDirection/fromInput/color/type`）与原生 `drawDraggingLink` 对齐。CSS_ID 由 v6 升 v7。
  - **V7 复测（CDP 新窗口连 8188，432 张，Gallery(60,60) → `ItsGemImageCompare`(560,120) slot0）**：强刷加载新源码后重建链路；两层 canvas 矩形对齐 `1508×1506`、覆盖层位图随主画布同步，节点外扫描无覆盖层漏线；4 个固定槽 `name/label/localized_name` 均空、`pos=[-200,-200]`、`links=null`；首槽起点 `eOut=[162.6,256.8]`，贝塞尔连续衔接到 `image_a`，无断裂 / 无双线。覆盖层 established 蓝线 700 像素；注入一条 `renderLinks` 临时线后蓝线升至 1561、几何签名纳入第二段、节点外拖拽端按裁剪不画、清理后归零。`node --check`（ESM）通过、离线 38 项全过；本轮后端 Python 未改。
  - **V8 修复：Add folder 浏览浮层压住触发按钮、二次点不开（前端）**：节点摆在画布偏下位置时，浏览浮层向下空间不足，旧定位只把 `top` 钳到 `innerHeight-338` 上翻，结果浮层盖住了工具条上的「添加文件夹」按钮；浮层 `z-index:10000` 压在按钮之上，第二次点击落在浮层上、按钮收不到 `click`，表现为"点 Add folder 没反应、选目录框弹不出来"。定位改为：优先向下展开；下方放不下且按钮上方有空间时，翻到触发按钮**上方**（与按钮留 4px 间隙，不遮挡）；上下都不足才钳回视口内；`render()` 填完目录后按浮层实际高度再校正一次位置。CDP 探针复现：靠下节点（`pos.y=700`）修复前浮层 `[313,568,270,296]` 与按钮 `[313,852,71,22]` 相交 `obscured=true`；修复逻辑为上方翻转 + 渲染后重定位。
  - **V8 连线层级核查（结论：保持现状）**：像素探针在覆盖层 canvas 面板区域内画测试点，截图确认点浮在缩略图人脸之上——覆盖层已在面板 DOM 之上，节点内段不被面板背景 / 边框压住。残余在下游节点边框处被压的线段，是 litegraph 原生连线的固有层叠（先画连线、后画节点矩形，节点背景 / 边框压在穿过它的连线之上），普通原生节点之间连线行为一致；要把整条线都抬到最顶层需改 litegraph 公共绘制链路，违反公共组件只读原则，按"能修则修、不能修先这样"保持现状。
  - **V8 端到端实测（CDP 新调试窗口连 8188）**：① 开框 → 进 `zoom` 子目录 → 再点「添加文件夹」，浏览框重开并回到 root、九个子目录齐全（程序点击与 CDP 真实鼠标 `mousePressed/Released` 双通道一致）；② 浏览 root → 进 `gallery_test` → 点底部「添加此文件夹」，`folders` 写入 `["gallery_test"]`，列表由根目录 432 张更新为该目录 **4 张**，chips `gallery_test×`、状态 `4 pictures · one slot each`，4 张缩略图（blue/green/purple/red.png）全部解码成功（naturalWidth 110/80/72/96，complete），thumb 路由直连 200 `image/jpeg`。`node --check`（ESM）通过、离线脚本 38 项全过；本轮后端 Python 未改。
  - **待人工确认**：多张图分别连到不同下游节点、单槽一槽多连、真实手势起拖时的临时预览线手感——命中与起拖复用原生槽位链路；CDP 合成鼠标事件进不到 litegraph 槽位命中，拖拽线绘制路径已用注入临时线验证，真实手势由 Gem 过一遍。

- **多图拼接（节点键 `GemImageConcatMulti`，显示名 `多图拼接 (ItsGemTools)`，模块 `gem_image_concat.py`）**：复刻 comfyui-kjnodes 的 `ImageConcatenate Multi`（`ImageConcatMulti`）。上游包为 **GPL-3.0**，故**不搬运其源码，只按相同外部行为独立重写**（`_paste` / `_repeat_last` / `_resize_frames` / `_concat_pair`），上游包与 ComfyUI 公共组件零改动。
  - **接口对齐**：`inputcount` / `image_1`（MatchType 模板 `gem_multi_image_or_mask`，允许 IMAGE|MASK）/ `direction`（right|down|left|up）/ `match_image_size` / `image_2`（可选，IMAGE,MASK）；输出 MatchType 跟随 `image_1`。`accept_all_inputs=True` 承接前端 JS 追加的 `image_3..image_N`，缺槽位按零填充占位，与上游一致。
  - **行为对齐**：输出类型跟随 `image_1`（MASK 侧拿 IMAGE 取前 3 通道均值；IMAGE 侧拿 MASK 按通道复制）；`match_image_size` 时按第二张图原始长宽比缩放到主图基准（bicubic + antialias，逐帧到计算设备后释放）；非拼接轴居中、尺寸不足一侧零填充；batch 数不同时以最后一帧广播；通道不足处补 1.0（白）。
  - **前端配套**：新增 `web/extensions/gem_dynamic_inputs.js`（白名单式，只作用于本节点）：改 `inputcount` 后点 `Update inputs` 按 `image_1..image_N` 重建槽位（槽类型 `IMAGE,MASK`），加载工作流时自动补齐；不碰 LiteGraph 原型与其它包节点。已登记进 `itsgemtools_appearance.js` 的 `NODE_TYPES`，沿用淡紫主题；分类 `ItsGemTools/Image`。
  - **验证**：① 纯 Python 数值对齐 9 种场景（同尺寸 4 图 right、异尺寸 down/up/left、缺槽位、batch 广播、MASK 输出、IMAGE+MASK 混接）与上游算法 **max|Δ| 全为 0**；② 临时实例（**端口 8189、独立输出目录，不动 8188 运行实例**）`GET /object_info/GemImageConcatMulti` 返回 `COMFY_MATCHTYPE_V3` 入参与 `template_id=gem_multi_image_or_mask` 正确；③ 真实图 `0.png`（1248×1872）4 路输入端到端跑 3 组配置（right/true、down/true、right/false），上游与本节点产物**逐像素 max Δ=0**；临时实例已整树关闭、8189 已释放、`__pycache__` 已清。
  - **实测待进行**：需**重启 ComfyUI（后端重载 nodes.py）**后由用户确认：节点库 `ItsGemTools` 下出现「多图拼接」、`Update inputs` 能正确增删槽位、可接 IMAGE/MASK 两类输入。

### 修复

- **`Image Compare A/B` 面板上中键拖拽不再失灵（与"吞滚轮"同源）**：
  - 现象：鼠标按在中间的图片预览区上，按住中键拖拽，画布一动不动；想平移看大图只能先去画布空白处按，手感打断。
  - 根因：LiteGraph 的 `pointerdown/pointermove/pointerup` 和 `wheel` 一样，只绑在 `<canvas>` 元素**自身**（`bindEvents`）。预览面板是 `addDOMWidget` 出来的独立 DOM 兄弟元素，指针落在面板上时画布的事件处理器根本不触发，于是中键被静默吞掉。
  - 修法（照 AusBoss `canvas_passthrough` 与 ComfyUI 自身 `forwardMiddleButtonToCanvas` 的做法，不自算 offset）：面板 `root` 上监听 `pointerdown`，命中"中键按下"（`button===1` 或 `buttons&4`）或"画布开着 Ctrl+Shift 拖拽缩放（`dragZoomEnabled`）时的左键"就把事件原样转交 `app.canvas.processMouseDown`；`pointermove`/`pointerup`/`pointercancel` 挂在 `window`（拖出面板仍跟手、在窗口外松手也能收尾），用 `pointerId` 只跟最初那一根指针，`event.buttons===0` 时补一次 `processMouseUp` 防止吞指针。全部逻辑仍走画布自己的 `_processMiddleButton`，拖动阈值、`allow_dragcanvas` 设置、光标的既有一致性都不变。
  - 顺带：中键转交期间 `stage` 的 `pointermove`（SLIDE 分割线）直接 return，拖画布时分割线不会跟着乱晃；左键在面板上点击/拖拽行为完全不变。
  - 回归（真实浏览器 CDP 受信事件，ComfyUI 0.47.0 前端）：面板预览区中心起手中键拖 `+80/+40` → `ds.offset` 精确 `+80/+40`、`dragging_canvas` 按下后 true→松开 false、`canvas.pointer.isDown` 按下即 true；**阴性对照**：同一点、同一串事件，把面板监听 `abort()` 摘掉后 `pointer.isDown` 恒 false、offset 零变化（即修复前的行为）；左键拖面板不平移画布；滚轮缩放（`scale 1→1.1`）与 A/B 按钮点击均未回归。

- **Fast Groups Bypasser（节点键 `Fast Groups Bypasser (ItsGemTools)`，前端文件 `web/extensions/itsgemtools_fast_groups_bypasser.js`）**：复刻 rgthree-comfy 的 `Fast Groups Bypasser (rgthree)`——**机制等价、代码在本包内独立重写**（rgthree 原版零改动，类型名带 `(ItsGemTools)` 后缀，可与 rgthree 原节点同画布共存）。
  - **关系建立方式（与原版一致）**：纯前端虚拟节点（`isVirtualNode = true`，无输入、不进 prompt、不参与执行）；每 450ms 枚举工作流全部分组，对每个组按「**节点中心点是否落在组矩形内**」算出成员——**不靠连线**，组增删/改名/拖动自动跟上；`recomputeInsideNodes` 之类前端内部方法一概不依赖，只用 `group.bounding` + 节点包围盒自行判定。
  - **交互等价**：一行一组（行底=启用亮紫/旁路暗紫/混合中间色，左侧色条取组边框色），点击整组在 `0(启用) ↔ 4(旁路)` 翻转；右侧箭头定位并缩放该组；状态由组内节点真实 `mode` 读回（别处手动改会立刻显示为「混合」）；右键菜单「全部旁路 / 全部启用 / 全部翻转 / 重新扫描分组」；Properties 七项与原版同名同义（`matchTitle` 正则、`matchColors` 颜色名与 hex 归一化、`showNav`、`showAllGraphs`、`sort`、`customSortAlphabet`、`toggleRestriction` 的 `max one` / `always one`），子图节点 mode 递归切换（等价 `changeModeOfNodes`）。
  - **主题与归类**：标题栏 `#8a63d2` / 主体 `#241f38` / 描边 `#c4a6ff`（沿用本包 `itsgemtools_appearance.js`，节点已登记进 `NODE_TYPES`）；分类 `ItsGemTools`；i18n 中文名 `按组旁路开关`。
  - **一处主动改进**：组内 `Note` / `MarkdownNote` / `Label (ItsGemTools)` 与节点自身被排除在旁路集合外——否则整组旁路会把标签/备注一起变灰，看不见分区说明。
  - **后端配合**：`nodes.py` 新增 `GemFastGroupsBypasser` 空实现类并登记两张映射表（与 `GemLabel` 同款做法，纯前端节点也必须让后端认识类型，否则加载/排队报 missing node）。
  - **验证（真实后端 + 无浏览器逻辑测试台）**：① `py_compile` 通过、新增映射键写入两张表；② 临时实例（**端口 8199、独立 `--user-directory`，不动 8188 运行实例**）启动后 `GET /object_info/Fast%20Groups%20Bypasser%20(ItsGemTools)` **200**，`category` / `description` / `python_module=custom_nodes.ItsGemTools` 正确；`GET /extensions` 已挂载 `itsgemtools_fast_groups_bypasser.js`；验证实例用完**整树关闭、8199 已释放、无孤儿进程**；③ Node 逻辑测试台（把前端文件里的纯逻辑注入假 `LGraphNode`/`LiteGraph`/`app` 后跑）**14 项全过**：3 组识别与 position 排序、组内成员判定（自动排除 Label 与自身）、点击翻转（4↔0）、手动改单节点后显示「混合」、全部旁路/全部启用、`always one` 不允许关掉最后一组、`max one` 开 B 自动关 A、`matchTitle` 正则过滤、`matchColors` hex 归一化过滤、alphanumeric 排序、组删除同步删行、无匹配不抛错。测试台顺带抓出一个真实缺陷并已修：`refreshRows()` 无参调用（`loadedGraphNode` 路径）时包围盒缓存为 `undefined` 导致 `bounds is not a function`。
  - **修复：子图内部分组被平铺到主画布面板（前端）**：现象为主画布上的 FGB 除了当前画布可见的组，还把子图（Subgraph）内部的分组框也列成开关行（现场 `qwen` 流里多出 `Models / Image Size / Conditioning / Sampling / Prompt Enhancer` 5 行），看起来像"非组项"混了进来。根因：默认 `showAllGraphs=true` 时枚举了 `graph.subgraphs` 各子图的 `groups`；且真组校验只判断 `title` 是字符串，未排除节点特征。改动（仅本文件，rgthree / 公共组件零改动）：① `showAllGraphs` 默认改为 **false**，只列当前可见图（`app.canvas.getCurrentGraph()`）的组，需要跨图统一旁路时再在属性里打开；② 严格真组校验 `isLikelyGroup`：除标题为字符串外，显式排除带 `type` / `inputs` / `outputs` 的节点对象，双保险防节点误入行列表；③ `groupRect` 兼容新版 litegraph 组的 `bounds`（复数）字段，旧 `bounding` 与 `_pos/_size` 回退路径保留；④ 帮助文案同步说明默认仅当前画布。**实测（8188 现场）**：`qwen` 工作流 FGB 由 7 行（2 主图组 + 5 子图组）降到 2 行（`识字` / `画图`，成员各 4）；刷新加载新源码后无 FGB 相关控制台报错；`node --check`（ESM）通过。
  - **实测待进行**：需**重启 ComfyUI（后端要重载 nodes.py）**后由用户确认：节点库搜索 `fast groups` 出现两个（ItsGemTools / rgthree）、点行开关能真正翻转组内节点 mode、箭头能定位，Nodes 2.0 与经典渲染下外观一致。

- **Save Image (Advanced+JPG)（节点键 `GemSaveImageAdvanced`，显示名 `Save Image (Advanced+JPG) (ItsGemTools)`）**：复刻 ComfyUI 内置 `Save Image (Advanced)`（`comfy_extras/nodes_images.py` / `SaveImageAdvanced`）——**编码逻辑只读复用、内置节点与 AusBoss 等公共组件零改动、键名/显示名互不冲突可同画布共存**；并追加 JPG，默认保存即 JPG（独立模块 `gem_save_image_advanced.py`，`nodes.py` 只加 import 与两条映射）。
  - **与内置节点逐项对齐**：同样的 `filename_prefix`（`%date:%` / `%batch_num%` / 子目录）、`folder_paths.get_save_image_path` 计数器、`ui.images` 回执、`images` 原样透传、`OUTPUT_NODE`、`--disable-metadata` 生效；png（8/16-bit + channels 的 auto/1/3/4 语义 + `inject_png_metadata`）、exr（`_to_scene_linear` + 16/32-bit float + `inject_exr_metadata` + asset_manager 预览）、avif（`_save_avif` + crf + `inject_avif_metadata`）三条路径直接调用核心编码助手，像素级行为与内置一致。
  - **JPG 默认档（"视觉无损前提下体积尽量小"的落地）**：① 4:4:4 不降采样色度（彩色/文字边缘不糊）；② `optimize=True` Huffman 优化（解码像素不变，只变小）；③ 基线与渐进两种布局各编一遍取更小者（解码像素相同，纯白捡体积）；④ **auto 质量**：以目标 PSNR（默认 47 dB）为下限，在 88–99 区间二分搜最低 quality（本机实测 q99→q100 体积再涨 35%、PSNR 仅 +1 dB，故上界收到 99）。搜索阶段一律 `optimize=False` 快编（量化表与解码像素和定稿完全一致），只在定稿那遍开优化，15 MP 图单张约 0.7–1.5 s。
  - **JPG 通道语义**：JPEG 无 alpha，RGBA 按白底合成（与浏览器 / Photoshop 展平一致），单通道走灰度；png 的 `channels` 语义不受影响。不写任何 EXIF/注释段。
  - **诚实边界**：JPEG 本身有损，这里做到的是**可量化的视觉无损**（PSNR 可查、可调），逐像素无损请把 `format` 切 png。内置节点的"动画 AVIF"多帧封装（`save_mode = animated`）未复刻，只做静态 AVIF。
  - **实测（本机真实 4K 级样图，ComfyUI-VOSR2 用例，4:4:4 + optimize）**：4K 中文小字图 16.4 MB（节点 PNG）→ 默认 JPG 5.41 MB（34.1%）、q97、PSNR 47.13 dB；建筑 12.4 MB → 2.93 MB（24.0%）、q94、47.18 dB；landscape 4.8 MB → 1.83 MB（38.5%）、q98、48.11 dB。对照 fixed q96 三图均为 PNG 的 29.6–30.6%（PSNR 46.2 / 48.4 / 46.1）；4:2:0 q92 可到 14.5–16.3% 但 PSNR 掉到 41.5–44.6（彩色边缘有损，仅作体积对照）。
  - **验证（真实后端跑通，不只离线）**：临时实例（端口 8199、独立 `--user-directory`，避免扰动 8188 上的运行实例）启动 12 s 后 `GET /object_info/GemSaveImageAdvanced` 200；`POST /prompt` 执行 `LoadImage → GemSaveImageAdvanced → PreviewImage` 返回 `status: success`，落盘 `out_00001.jpg`（PIL 可解、progressive、无 EXIF、PSNR 47.60 dB），下游 PreviewImage 正常收图（透传链路成立）；离线另验 png 元数据内嵌（`prompt` tEXt 命中）、exr、avif 三条路径。验证实例用完即整树关闭，8199 确认释放，8188 原实例未动。
  - **实测待进行**：重启 ComfyUI Desktop 后由用户确认 `merge_vae_fixed_v4`（ep10，节点 631 已换成该节点、默认 jpg）的控件展示与出图；该节点在工作流里仍是旁路（mode 4），取消旁路才真正写盘。

- **Image Folder（节点键 `GemImageFolder`，显示名 `Image Folder (ItsGemTools)`）**：复刻 AusBoss `Image Folder 🆎`（ComfyUI-AusBoss-main 2.20.5，MIT / `nodes/node_image_folder.py` + `nodes/_image_folder_helpers.py` + `js/image_folder/index.js` + `js/shared/*`）——**后端实现与前端交互按原版复刻、代码在本包内重写，AusBoss 原版零改动、键名/显示名互不冲突可同画布共存**。
  - **接口逐项对齐**：9 个 widget 同序同选项（`source` input/output、`folder`、`subfolders`、`sort` name / newest first / oldest first、`pictures` 勾选 JSON、`run` all in one run / one per run、`position`、`after_run` next / stay / random、`at_the_end` stop the run / start over），tooltip 原文照搬；5 个输出 `image` / `mask` / `filename` / `index` / `count`，`OUTPUT_IS_LIST=(True,True,True,True,False)`；`IS_CHANGED` 指纹格式、`VALIDATE_INPUTS` 语义、`which()` 到底语义、64×64 空 mask 约定、UI 回执 `{"count","loaded","names"}` 全部同原版。
  - **前端单文件内联**：本包 `WEB_DIRECTORY="./web"`，ComfyUI 只对 `web/extensions` 挂一次静态目录、且只自动加载 `**/*.js`（`.mjs` 只能被 import），所以把上游 `index.js` + `shared/{index,image_folder,panel_layout,widget_card_math,prompt_scope}.mjs` 全部内联成 `web/extensions/itsgemtools_image_folder.js`；改成本包淡紫 `#c4a6ff` 主题、文案走 `window.__ITSGEM_I18N` 并监听 `itsgem-lang-change` 重建。
  - **交互等价**：瓦片墙 + 单击勾选 + Shift 段选 + All / None / Add / ↻、计数条（`X of Y picked` / `next N` / `all done`）、`one per run` 白色 ring 与双击定位 Picture、`afterQueued` 自动推进 position、Browse 弹窗（只看 input/output 目录树）、Add 菜单（图片 / 整个文件夹，浏览器 `/upload/image` 三并发复制进 input、大文件夹确认框、同名覆盖写）、拖拽文件夹/图片、IntersectionObserver 懒加载缩略图、`fillNodeHeight`（删 `computeSize` 用 `computeLayoutSize` 吃满高度）、`onConfigure` 恢复工作流自带 folder/pick、`onExecuted` 记 done 与文件名行、`onRemoved` 清理。
  - **命名隔离**：路由 `/itsgemtools/image_folder/{folders,list,thumb}`、UI key `itsgemtools_image_folder`、报错前缀 `Image Folder (ItsGemTools):`、分类 `ItsGemTools/image`；i18n `NODE_NAMES` 加 `批量出图（文件夹）` / `Image Folder (ItsGemTools)`；`GemImageFolder` 已登记进 `itsgemtools_appearance.js` 的 `NODE_TYPES`，节点沿用本包淡紫外观（标题栏 `#8a63d2` / 主体 `#241f38` / 描边 `#c4a6ff`），不再保留工作流里存的 AusBoss 青绿 `#14424d`。
  - **一处安全降级（真实启动下行为不变）**：原版 import 时直接读 `PromptServer.instance`，无服务器（离线测试 / CI）时 AttributeError 会把整个包带崩；这里先判空再注册路由。
  - **验证（离线，以上游原文为参照）**：`py_compile` / `node --check` 通过；等价性脚本 **296 项全通过**——按文件路径加载上游 `_image_folder_helpers.py`、把上游 `node_image_folder.py` 装进合成包让相对 import 成立、两边用同一对临时 input/output 根，逐函数比对 `clean_folder` / `looks_full` / `place_inside` / `output_name` / `parse_picked` / `choose` / `which` / `fingerprint` / `thumbnail` / `natural_key` / `list_pictures`（四种排序 × 三种 limit）/ `list_folders`，逐像素比对 `load_picture`，逐条比对 `load()` 的 8 组真实跑（image/mask/names/numbers/count/UI note）、`IS_CHANGED`、`VALIDATE_INPUTS`（含空文件夹与多余参数）、三条错误路径，外加真 aiohttp 端到端跑通三条路由（list / folders / thumb 的 200、递归子目录、越界 400、缺图 404、缩略图 JPEG 头）、接口契约（widget 名/顺序/类型/选项）、映射与路由常量、工作流原位替换（widget 数与 `widgets_values_named`、输出插槽名与类型、只改 `type` 后仍合法）、`import custom_nodes.ItsGemTools` 注册检查。
  - **实测待进行**：需重启 ComfyUI 后由用户在 `restorV4_豆包切图_sam3_crop_flow` 工作流里把节点 10（`AUSBOSS_NODES_ImageFolder`）换成 `GemImageFolder` 跑一遍，确认相册面板与三条路由在真实前端（Nodes 2.0 / 经典渲染）下表现正常。

- **Image Crop By Mask（节点键 `GemImageCropByMask`，显示名 `Image Crop By Mask (ItsGemTools)`）**：复刻 KJNodes `ImageCropByMask`（comfyui-kjnodes / `nodes/image_nodes.py`）——算法按原版实现、代码在本包内重写，**kjnodes 原版零改动、键名/显示名互不冲突可同画布共存**。
  - **算法与原版逐行一致**：遮罩先 `round()` 再判 `>0`（等价 0.5 硬边阈值）→ 逐张取非零区 `rows/cols` 首末索引为外接框 → 用该框裁出对应图；batch 项数多于遮罩项数时沿用原版"末项复用"（`min(b, mask.shape[0]-1)`）。
  - **接口零 widget**：只有 `image` + `mask` 输入、`image` 输出，与 `豆包切脸` 工作流里的节点 127 完全一致，可**原位替换**（连线/尺寸/位置不动）；RGBA 输入透传第 4 通道。
  - **三条安全降级（原版会崩、这里只告警）**：① 空遮罩（全 0）原版在 `torch.where(...)[0][[0,-1]]` 抛 IndexError → 退化为返回整帧（batch 内混一张空遮罩也不连累其他帧）；② batch 内各帧外接框尺寸不同时原版 `torch.cat` 尺寸不一致崩 → **居中补零**到 batch 内最大尺寸后拼接；③ mask 分辨率与图不一致原版越界索引出错 → **最近邻**缩放到图尺寸（硬边不插值，避免糊边扩框）。
  - **验证**：`py_compile` 通过；离线等价性测试 **72 项全通过**——其中 60 项把原版 `crop()` 原文照抄作参照（40 组随机矩形遮罩 + 20 组软边遮罩 0.4/0.62 验证 round 阈值语义）逐像素 `torch.equal` 一致，另含 batch3 同尺寸/RGBA 透传、空遮罩整帧、混合外接框居中补零（左右补零 + 中间内容断言）、遮罩尺寸不符、接口契约（输入/返回/分类/映射键/显示名/不与 `ImageCropByMask` 撞键）、工作流实际尺寸（1152×864 遮罩 500×400 框 → 输出 1×500×400×3）。
  - **前端登记**：淡紫主题 `NODE_TYPES` 与 i18n 双语标题（`按遮罩裁切（图像）` / `Image Crop By Mask (ItsGemTools)`）已加入。
  - **实测待进行**：需重启 ComfyUI 后由用户在 `豆包切脸` 工作流里把节点 127 换成新节点跑一遍。

### 变更

- **Save Image (Advanced+JPG) 纳入本包淡紫主题（`web/extensions/itsgemtools_appearance.js`，2026-11-18）**：`GemSaveImageAdvanced` 之前没进 `NODE_TYPES` 白名单，所以一直是 ComfyUI 默认蓝灰外观。已补登记，跟随 `TITLE_COLOR #8a63d2` / `BODY_COLOR #241f38` / `BORDER_COLOR #c4a6ff`。存量节点由 400ms 轮询补装、新节点走 `nodeCreated`，刷新页面即生效（无需重启后端）。

- **按组开关：行状态文案「旁路 / 混合」改为「关闭 / 部分关闭」（前端，2026-11-18）**：`旁路`（Bypass）对非 ComfyUI 老手太抽象，改成与「启用」成对的「关闭」；组内一半启用一半关闭时显示「部分关闭」（原「混合」）。同步改：右键菜单「全部旁路」→「全部关闭」；内置 Help 里补一句「关闭(4) = ComfyUI 的 Bypass/旁路，节点变灰跳过」把术语还给老手；i18n 中文名「按组旁路开关」→「按组开关」。仅前端文件 `web/extensions/itsgemtools_fast_groups_bypasser.js` 与 `itsgemtools_i18n.js`，**刷新页面即生效，无需重启后端**。节点内部行为（`mode 0/4`）不变。

### 修复

- **Image Compare A/B 预览区不再吞掉鼠标滚轮（`web/extensions/itsgemtools_compare.js`，2026-11-09）**：鼠标停在对比预览上时滚轮/缩放完全失效（画布放到很大时尤其明显）。
  - **根因（读前端源码确认，不是猜）**：LiteGraph 的 `bindEvents()` 把 wheel 绑在 `<canvas>` 元素自身（`canvas.addEventListener("wheel", processMouseWheel)`），而 DOM widget 预览面板是叠在 canvas 之上的独立元素，滚轮事件根本不经过 canvas，`processMouseWheel` 永不触发；面板自身也没有任何滚轮处理，于是滚轮被静默吞掉。
  - **修复（照业界成熟做法，不自造算法）**：ComfyUI 自己的 DOM 控件 `bindMultilineTextareaWidget` 就是手动把原始 `wheel` 转交给画布——这里同样在面板 `root` 上加 `wheel` 监听（`passive:false`），命中即 `app.canvas.processMouseWheel(event)` 并 `stopPropagation`。因为直接复用画布同一入口，行为完全跟随 `Comfy.Canvas.MouseWheelScroll` 设置（`zoom` / `panning`）、Ctrl/⌘ 缩放、Shift 横向，缩放锚点仍在指针处。**只新增滚轮转发**：SLIDE 滑动、A/B 切换、面板尺寸/模式保存逻辑零改动。
  - **实测（真实前端，ComfyUI 0.44.0 / frontend 1.57.6，预览区中心 325,403）**：对照（同坐标但 `bubbles:false`，等价修复前的路径）scale 1.00000、offset 不变、`defaultPrevented=false`；修复后冒泡事件 scale 1→1.1、offset 改变、`defaultPrevented=true`；CDP `Input.dispatchMouseEvent(type="mouseWheel", modifiers=2)` 受信事件 scale 1.1→1.21；普通受信滚轮按当前 `zoom` 设置 1.21→1.1。`node --check` 通过；`/extensions/ItsGemTools/extensions/itsgemtools_compare.js` 服务端 200 且含新逻辑。

## [1.0.0] - 2026-11-06

### 新增

- **redraw 工作层取整对齐 AusBoss，消除 case2 下半身斜向模糊/重影**——case2（源图 1088×1920→8MP，tile4/ov256）成图（2129×3759）腰以下裙子/手/麦克风出现沿手臂/手套斜向轮廓的半透明羽化模糊。
  - **排查路径**：工作流确认该 case 用窄带 blend_band=48；A/B 实测全带（0）与窄带（48）右侧模糊都在、配准两次都 `skipped(peak=0.01)`，排除 band 混合与配准；所有几何操作（ramp/keep_colors/edge fix/resample）均为轴对齐或全局，无法产生斜向边界，判定模糊来自模型 tile2 重绘输出本身，且对 tile 几何边界敏感。
  - **决定性对照**：用 AusBoss 节点、同图同 seed 同参数（8MP/tile4/ov256）跑，AusBoss 干净。逐行对比定位到 redraw 尺寸口径差异：旧 `_gem_megapixel_size` 用"比例误差优先枚举"，该 case 选 2144×**3776**（tile2 起点 1760、共享区 256）；AusBoss 用宽高各自独立 half-up，得 2144×**3744**（tile2 起点 1728、共享区 288），手臂斜向结构在 tile2 里有更多上方上下文，避开重绘失败。
  - **修复（只改 ItsGemTools，AusBoss 零改动）**：新增 `_gem_redraw_size`（独立 half-up，复刻 AusBoss `megapixel_size`），plan 的 redraw 工作层改用它；**result 严格等比层（result_multiple=1）不动**，成图仍零比例误差（case2 实测 0.0016%），redraw 只是内部工作层、最后 resample 到 result。离线确认 case2/图1 的 redraw 与 boxes 均与 AusBoss 完全一致。
  - **验证**：py_compile 通过；核心回归 42/42；verify_fullband_align_shift / mask_gap / ghost_fix / edge_fix_unit 全 exit=0。**用户实测待进行**。
  - ——用户在 `qwen21_v3_人脸_发丝` 工作流（8MP/tile4/ov256）跑出正常眼睛上方半透明半睁的第二双眼（带矩形羽化暗块），决定性证据是**全带（blend_band=0）、进 Calibrator 之前的纯 Stitch 输出就有鬼影**，排除 Calibrator 与全/窄带差异，确认是单 tile 模型幻觉：
  - **几何根因**：该场景自然布局是 1×2 宽 tile（2464×1792=4.415MP，无垂直缝），但旧的 3MP 安全线把它钳制降成 2×2 窄 tile（1376×1792），**垂直缝（x≈1081）切到右眼**；窄 tile 只看得到半张脸、缺全局上下文，按"人像"语义脑补出第二双眼，且该位置在 tile 内部非共享区（全带 ramp 权重=1.000），拼接无法稀释。
  - **对齐 AusBoss**：AusBoss 的 tile 上限 = `tile_mp × TILE_SLACK(1.125) × SNAP_SLACK(1.03)`（tile4=4.635MP），不做额外面积钳制，自然宽 tile 保留、无垂直缝。把 `_GEM_SAFE_TILE_PX` 改为 4_600_000：自然宽 tile 4.415MP 通过、无垂直缝；`tile_megapixels=8` 翻倍单块（8.096MP）仍 >4.6 被钳。可能的小幅漂移由 Stitch 端 tile-to-tile 配准（AusBoss 没有的安全网）纠正。
  - **否决的弯路**：宽 tile 面积豁免（近方形宽 tile 实测系统性横向漂移 +1.6~2.9px，会让偏移回归，已回退）；overlap 256→384 让眼睛进入共享区、明显鬼影消失但仍有残留（幻觉结构在非共享区部分）；成图后局部 inpaint（矩形暗块边界不自然、通用误判风险）；FaceDetailer（用户早期淘汰）。
  - **验证**：py_compile 通过；split 离线输出 1×2、tile(2464,1792)、垂直缝=False；核心回归 42/42（2c 防呆断言按 4.6MP 口径更新、新增 tile8 翻倍仍被钳；第5节整链改用自然 1×2 多 tile 验证配准，off 误差 0.0328→translation 0.0001）；verify_fullband_align_shift / mask_gap / edge_fix / tone_spatial / ghost_fix 全通过。**用户实测待进行**。
- **Color Calibrator（节点键 `GemColorCalibrator`，显示名 `Color Calibrator (ItsGemTools)`）**：复刻 BlueBox `ColorCalibratorBlueBox`（zhoutingxi/ComfyUI-BlueBox，MIT）的双图颜色校准节点——
  - **算法对齐原版**：自动对比两图检测变化区（`threshold` 阈值 + `open_k`/`close_k` 开闭运算 + `expand` 膨胀）→ 遮罩外逐通道加权统计仿射校色（scale 钳 0.5~2.0、`strength` 控强度）→ 遮罩外锚点测对比度拉伸倍数（钳 0.3~3.0）围绕编辑图自身黑场回压全图 → `outside_mode=edited` 高斯金字塔 3 层低频融合（遮罩外低频回贴原图、高频保留编辑图）或 `original` 严格回贴；输出 `image` / `mask` / `changed_ratio`。
  - **独立命名不撞名**：显示名带 `(ItsGemTools)` 品牌后缀（搜索框 `color calibrator` 前缀命中），与 BlueBox 原节点键/名互不覆盖，可同画布共存、原版零改动。
  - **依赖策略同包**：仅 torch / numpy / PIL；`expand`>32px 的 EDT 加速优先 scipy，缺失自动退化为 GPU max_pool（结果一致仅略慢），不新增硬依赖。
  - **前端登记**：淡紫主题皮肤 NODE_TYPES 与 i18n 双语标题已加入。
  - **验证**：实例 venv 导入 + 合成双图端到端验证（自动遮罩、校色、对比度回压、两种 outside_mode、mask 直通、RGBA 透传）全通过。
- **幽灵下巴结构性根因确认：窄带独占混合保留单 tile 幻觉，默认混合改回全带对称渐变（`blend_band` 默认 48→0）**——在确认 LoRA/seed 均非根因（关 LoRA 幻觉反而最重 27996 像素、同 LoRA 不同 seed 差异巨大）后，逐行对照 AusBoss 源码定位到**混合机制这一结构性差异**：
  - **机制（`verify_narrow_hall_mechanism`）**：幻觉是单个 tile 在共享区随机生成、相邻 tile 不会在同一位置生成同样内容。**全带对称渐变（AusBoss `_ramp`，共享区两 tile 权重 0↔1 横跨整个 overlap、和恒=1）下，后写 tile 在共享区权重从 0 渐升，幻觉被相邻正常 tile 内容以高权重平均稀释**；而**窄带独占（`_gem_ramp_edge`）让后写 tile 在共享区主体 mask=1 独占，幻觉被完整保留**。合成 1D 场景（真值 0.70、相邻 0.20）：全带幻觉可见度 **0.481**、窄带 **0.699**，全带权重在 y40 仅 0.16；真实 AusBoss 成图 `qwen_00002`（1056×1888）幽灵区幻觉像素 **=0**。
  - **重影与幻觉是同一机制两面**：全带平均错位内容→重影但抑制单 tile 幻觉；窄带独占→无重影但保留幻觉。**修复 = 全带渐变 + 保留配准**：配准先把 tile 几何对齐（对齐后全带平均的内容一致、无错位重影），全带再平均稀释幻觉。配准即使 `skipped`，全带也退化为 AusBoss 实测干净的行为。
  - **明暗问题一并消解**：全带路径（`band=0`）不做 tone match，早期"用共享区 gain<1 硬套整 tile 压暗亮毛衣"的有害校正从根源不存在；全带平均天然平滑接缝色调（AusBoss 无 tone match 亦无明暗问题）。
  - **落地**：`blend_band` 默认 0（全带，推荐）；`>0` 窄带独占保留为可选（仅当全带确实出现重影且无幻觉时）。核心 42/42 + 全部 verify（含新增 `verify_narrow_hall_mechanism`、`verify_fullband_align_shift`）通过。
  - **偏移不回归（`verify_fullband_align_shift`）**：偏移修复分两层——几何防线（3MP/AR1.6/严格等比/切块）独立于 blend，配准在混合前、独立于 band 执行。相同平移漂移下主体条带误差：不配准 **0.0949**、全带+配准 **0.0058**、窄带+配准 **0.0056**（全带 5 块配准成功），全带与窄带校正力相当、均比 baseline 好约 16 倍。全带不引入位置偏移，仅在未对齐时可能产生重影（由配准消除）。

- **GemTiledUpscaleStitch "黑色分隔线/格子"根除：窄带 mask 缝隙修复（主因）+ Qwen tile 边缘黑边填充 + 块间色调拉齐**——用户多轮实测黑线（over256 版 x=932 单列纯黑亮度 0.3/255、横缝 y=1160/2320 暗行）在两轮修复后仍未消除，最终定位**真正根因是窄带 mask 权重缝隙，不是 tile 内容黑边**：
  - **mask 缝隙根因与修复（`_gem_ramp_edge`）**：旧 `_gem_ramp_edge` 的 fall（先写 tile 让出区）把 body 0 区紧贴共享边界（`weights[length-fall:length-band]=0`），而 rise（后写 tile）渐变从 0 开始（`weights[0]=0`）——**边界处两个 tile 的 mask 都=0，`weight=0` → `total/weight.clamp_min(1e-6)=0` 黑缝**，resample 后成单列黑线（横缝同理）。修复后 fall 渐变带紧贴共享边界（边界处权重=1，band 内 1→0），body 0 区移到渐变带内侧；与邻居 rise（0→1）精确对接，**overlap 区权重和恒=1，无 weight=0 位置**。这解释了前两版 edge fix 为何无效：mask=0 时 tile 内容根本不贡献。
  - **边缘黑边填充（`_gem_fix_tile_edge_band`，辅助防线）**：逐边检测 tile 边缘 band（默认 8px）内**最暗列/行**均值比内侧 band 低超阈值（`_GEM_TILE_EDGE_DARK=0.098`，0-1 像素域）时，用内侧内容复制填充该边，消除 Qwen tile 本身可能带的边缘暗边伪影。检测用"最暗列/行"而非"band 整体均值"：1~2px 窄黑边在 8px 带均值中会被稀释（只低 ~0.07 < 阈值），按最暗列/行才能抓到。已在 `_gem_join` 中 keep_colors 之后执行。
  - **块间色调拉齐（`_gem_tone_match` / `_gem_fit_gain_bias`，空间衰减）**：对左/上已拼邻居的共享区分别逐通道最小二乘 gain+bias（`_GEM_TONE_GAIN_MIN/_MAX=0.7/1.3`、`_GEM_TONE_BIAS_MAX=0.18`），按共享区像素数加权平均，消除 Qwen 各 tile 独立重绘造成的块间亮度/色调不一致（"格子感"叠加因素）。**校正通过空间衰减场只在接缝 band 附近生效（接缝处=1、向 tile 内部 linspace 衰减到 0，reach=max(band×2,96)），不做整 tile 硬套**——早期版本把单一 gain/bias 应用到整个 tile，实测行2 tile 用顶部暗背景共享区拟合出 gain<1，把下部亮白毛衣错误压暗（源毛衣 112→209 渐变，成图只到 165，差异与源亮度成正比、越往下越暗，均值 -28.4）。窄带混合（`blend_band>0`）时执行；`blend_band=0` 旧全带渐变兼容路径不做 tone match，保持旧行为。
  - **实测**：`verify_mask_gap` 水平/垂直 overlap 权重和恒=1（边界 [928..980] 全 1.000）；黑边修复 0 → 0.502（内侧 0.506）；接缝 band 色调差 0.100 → 0.025 且 tile 内部主体改动量=0（亮毛衣不再被压暗）；端到端横缝上下差 0.01；42/42 核心回归 + `verify_tone_spatial`（接缝对齐、内部亮主体 0.700 保持、衰减单调）+ `verify_ghost_fix`（窄带单侧相关 0.705 vs A -0.002，band=0 双影对照保持）+ `verify_placed_raw`（5/6 配准、条带 0.0037）+ `verify_edge_tone` + `verify_edge_fix_unit` 全部通过。

- **GemTiledUpscaleStitch 重影根治：tile-to-tile 卡通域配准 + 窄带独占混合（`blend_band` 新参数）**——消除 Qwen 相邻 tile 内容不一致导致的宽重影带：
  - **配准参考域修正**：旧配准拿源照片当参考，Qwen 卡通化后特征域差异太大（实测 peak 仅 0.02~0.03，阈值 0.10），全部 `skipped`、接缝零修正。现改为**已拼入的邻接 tile 卡通输出**做参考（`_gem_align_vs_placed`），左/上邻居各测一次取峰更高者，诊断输出 `shift=(…) via left|up`。
  - **参考污染修复**：窄带混合会让先写邻居在共享区 mask 让出（权重≈0），若直接拿拼接快照当配准参考，共享区内容≈0、配准必失败（实测 peak 0.01~0.02）。现配准参考改用**未乘 mask 的原始重绘内容累加 + 覆盖计数**，共享区保留邻居完整内容。
  - **窄带独占混合（`_gem_ramp_edge`）**：overlap 区主体由后写 tile 独占（单侧内容，无双影），仅在紧贴 tile 边界的 `blend_band`（默认 48）像素内 0↔1 渐变衔接；重影带宽度从 overlap 宽缩到 2×band。`blend_band=0` 还原旧的全带对称渐变行为。
  - **实测**：模拟相邻 tile 相对错位 2~3px 时 5/6 块配准成功、位移全部测准，接缝条带误差 0.1073 → 0.0052（20 倍改善）；42/42 回归通过。

- **Tiled Upscale / Tiled Upscale Stitch（节点键 `GemTiledUpscale` / `GemTiledUpscaleStitch`）**：复刻 ComfyUI-AusBoss 的切块 / 拼回两节点，Stitch 端新增 **tile 级亚像素几何配准**（FFT 相位相关，纯 torch 零新依赖）——
  - **根治接缝偏移**：QwenImage 2.1 编辑模型 + 自训 LoRA 重绘单 tile 时构图会相对源 tile 漂移数像素，原版只做颜色匹配、直接按 box 放回，接缝处即错位 / 重影。本节点先估计每个重绘 tile 相对源 tile 的平移、归位后再混合，实测对 2px 漂移的拼接误差降低 ~76%。
  - **大图配准可靠**：全分辨率相位相关（长边超 2048 才降采样），避免早期"512 缩略图"方案把大 tile 的真实位移抹成亚像素噪声导致估计失效——这是偏移"修了又犯"的隐藏来源。
  - **安全保护**：低纹理 / 位移超 `max_align_shift` 自动跳过配准（退化原版行为）；边界 8px 羽化过渡防图像最外缘撕裂；`align_mode=off` 可还原版行为。
  - **兼容**：与原 AusBoss 节点成对替换（stitcher 互不兼容，异源直接报错提示）；参数接口与原版一致（megapixels / tile_megapixels / overlap / multiple / max_growth / keep_colors）。

- **GemTiledUpscale Qwen 上限防呆（`enforce_qwen_tile_limit`，默认开）**：单 tile 面积超过安全工作点时自动调低 `tile_megapixels` 重规划，并在 `report` 输出明确提示。安全工作点初版为 3MP，后对齐 AusBoss 口径调整为 4.6MP（见顶部条目）。
  - **背景**：Qwen-Image 2.1 官方硬上限 2048×2048（4.19MP），但实测单块贴着上限（如 2144×1952≈4.185MP）时重绘构图仍系统性横向漂移（+1.6~+2.9px），且配准无法完全挽回——这是"调大 tile_megapixels 又复发"的兜底防线。
  - **行为**：如 1088×1920 → 8MP、tile_megapixels=4 时，自动降为 3.28（单块 2144×1344=2.88MP、3 块），成图尺寸不变；小图上参数虽大但实际单块不超限时不误钳；关闭开关则完全按填的参数切。

- **GemTiledUpscale Qwen 防呆模式收紧 tile 宽高比（`_GEM_QWEN_MAX_TILE_ASPECT=1.6`）**：开启 `enforce_qwen_tile_limit` 时，单 tile 宽高比上限从通用 2.2 收紧到 1.6，逼网格选择接近方形的 tile。
  - **背景**：输入经 1024 控制缩成细长竖图（如 576×1024）后，`max_growth` 较大时 redraw=result，网格枚举第一个可行解是单列超扁横条（实测 5×1，tile 2112×960≈2.2:1）。Qwen 在 2.2:1 横条上重绘构图保持差、内容变形（五官/手型），且扁条低频内容使 FFT 配准峰压低全部 `skipped`（peak 0.05~0.09），接缝无修正 → 表现为"变形"。
  - **行为**：同参数下 576×1024 → 8MP 从 5×1 扁条变为 2×3 网格（tile 1184×1440，AR 1.22，6 块），落回 Qwen 舒适区；方图/横图/小图/防呆钳场景（2144×1344 AR 1.60）均不受影响；关闭开关仍按通用 2.2 切（还原老行为）。

- **GemTiledUpscale 成图严格等比（`result_multiple=1` 默认）**：成图尺寸（`result` / `before` 输出 / Stitch 最终输出）改为**像素级严格等比**于源图，不再被 32 对齐取整带偏比例。
  - **背景**：用户以 `before` 输出（源图放大到成图尺寸的对照图）为检查点，发现 576×1024 → 8MP 旧成图 2112×3744 比例 0.5641 vs 源 0.5625，存在 +0.28% 的 32 对齐取整误差——Qwen 参考的就是这个比例，是"上游偏、后面重绘跟着偏"的最后一项来源。
  - **行为**：`redraw` / `tiles` 仍按 `multiple`（默认 32）对齐（tile 布局、切块完全不变），Stitch 端利用已有的"重绘尺寸 → 成图尺寸"补差机制，把拼好的 32 对齐层 lanczos 重采样到严格等比的成图尺寸。576×1024 → 8MP 新成图 **2121×3771**（比例误差 0.009%，亚像素级）；1088×1920 → **2129×3757**。keep_size（megapixels=0）保持原尺寸不受影响。

- **Label（节点键 `Label (ItsGemTools)`）**：浮动文字标签节点，复刻 rgthree Label 的全部视觉功能——
  - 文案 = 节点标题，支持 `\n` 字面序列换行；可调字号、字体、字色、对齐（左 / 中 / 右）、背景色、内边距、圆角、角度（度）。
  - 颜色支持 8 位 HEX 半透明（如 `#FFFFFF88` = 半透明白，背景与文字均支持）。
  - **双击进入就地文案编辑**：双击节点弹出输入框，改完按回车或点击节点外区域即生效，Esc 取消。
  - 纯前端虚拟节点，零依赖、不参与执行；支持右键 Pin 固定后点击穿透。
  - **命名 SEO**：`Label (ItsGemTools)` 带品牌后缀唯一不撞名（不同于 rgthree 的 `Label (rgthree)`），搜索框搜 "label" 时前缀命中且字母序靠前。

### 修复

- **Tiled Upscale Stitch 峰高阈值再次卡狠真实信号（实测 peak=0.13,ratio=258 仍被拒）**
  - 真实重绘 tile（2144×1952，Qwen 卡通化）实测：归一化峰高 **0.12~0.13**、峰比 **234~258**（信号极强，峰高只是被大 tile 内容一致区摊低），0.15 阈值差 0.02 全拒。**阈值校准到 0.10**（噪声伪峰 0.02 仍有 5 倍裕度，真实重绘 0.12~0.13 放行）。同时 diagnostics 的 `skipped` 现在带实测 `peak/ratio`，阈值校准不再靠猜。
  - 峰比门槛 4.0 → 2.5：峰高阈值已把关噪声，峰比可放宽。

- **Tiled Upscale Stitch 归一化峰高阈值过严，真实配准全部被拒（表现为"有偏移还是"）**
  - **根因**：上一版把 `_GEM_ALIGN_MIN_PEAK` 定在 0.3。实测三档数据：不相关噪声伪峰 ≈ **0.020**；真实整 tile 平移峰 ≈ **0.999**；但**全分辨率大图（2144×3776）真实微位移峰只有 ≈ 0.27**——大图上大部分区域内容一致、相位相关峰被摊低是天然现象。0.3 阈值把真实大图配准全判成 `skipped`，重绘漂移原样保留，用户实拍输出相对基准水平偏移 **2.2px** 全部漏配。
  - **修复**：阈值降至 **0.15**，在噪声（0.02）与真实大图信号（0.27）之间留足裕度；37 项回归全绿（噪声仍被拒、已知平移 0.999 仍通过）。用真实输出图对复测：全图配准成功估计 (2.19, -0.26)px。

- **Tiled Upscale 目标尺寸 32 对齐导致纵横比漂移（Qwen 参考图变形 → 重绘跟着偏移）**
  - **根因**：`_gem_megapixel_size` 宽高各自就近取整到 32 倍数，两次取整带偏比例。实测 1088×1920 → 8MP 得到 2144×3744，比例漂移 **+1.06%**——Qwen 看到的是被横向拉宽的参考图，重绘内容跟着变形，纯平移配准救不回来，表现为"怎么修都还有偏移"。
  - **修复**：改为比例优先的枚举取整（宽高各取上下 32 对齐共 4 组合，按比例误差最小 + 面积不低于目标选择）。修复后 1088×1920 → 8MP 得 2144×3776，比例误差 0.20%；新增 2b 回归（4 组尺寸场景，比例误差 < 0.5% 断言）。
- **Tiled Upscale Stitch 低纹理误配准（噪声伪峰被当成有效位移）**
  - **根因**：可靠度只判峰/RMS 对比度；两张独立低幅噪声图相位相关峰比可达 8（阈值 4.0 拦不住），把噪声当位移 → tile 被错误平移 → 更严重的偏移。
  - **修复**：加归一化峰高下限 `_GEM_ALIGN_MIN_PEAK=0.3`（有效平移峰接近 1.0，不相关噪声伪峰仅 0.1~0.3）。同时固定测试 4 项的随机种子，消除断言漂移。
- **Tiled Upscale Stitch 多 tile 时接缝出现重影**
  - **根因**：`_gem_blend_shifted` 为防单 tile 平移露出边缘伪影，在 tile 最外圈 edge px 内把"配准版"与"未配准版"混合；多 tile 时 tile 边缘正是接缝区，混合带里两版内容几何错位 dx px，直接把偏移原样混回接缝——表现为明显重影。而接缝区 overlap 权重本就趋 0，平移的 border 复制会被邻居权重压掉，该保护纯属多余。
  - **修复**：删除边缘混合，配准后直接用纯归位版（`_gem_apply_shift(tile, -dx, -dy)`）；单 tile 场景的最外缘伪影由 border 填充兜底，视觉影响远小于重影。
  - **配套**：Stitch 新增 **diagnostics STRING 输出**——逐 tile 报告估计位移 / 跳过原因（如 `tile@(x,y) WxH: shift=(+1.6,-0.8)`），排查偏移可直接读该输出判断配准是否生效。回归测试 33 项全部通过（含新诊断断言）。

- **Tiled Upscale Stitch 配准门槛过严导致强风格化 / 大位移重绘不配准（表现为"偏移太大"）**
  - **根因**：峰值/RMS 可靠度门槛 `_GEM_ALIGN_PEAK_RATIO=8.0` 在重绘风格化较强（对比度 / 色相变化、细节重绘）时把相关峰压钝，多数 tile 被判"低纹理"直接跳过配准；`max_align_shift=24` 对 zoom / 构图漂移大的工作流（如本包适配的 Qwen zoom 卡通化）也偏小，真实位移超限同样被跳过——两者都导致输出退化为原版"按 box 直接放回"的偏移行为。
  - **修复**：门槛放宽至 4.0（低纹理保护仍有效，纯噪声图虚警率不升）；`max_align_shift` 默认 24 → 64，示例工作流同步更新为 64。
  - **配套**：回归测试在门槛 4.0 下仍 32 项全绿（含低纹理保护 / 位移超限拒绝 / list 包参）。

- **Tiled Upscale Stitch 在真实 ComfyUI 报 `TypeError: int() argument must be ... not 'list'`**
  - **根因**：`GemTiledUpscaleStitch` 声明了 `INPUT_IS_LIST=True`，ComfyUI 执行时会把**所有**输入（包括 widget 标量 `keep_colors` / `align_mode` / `max_align_shift`）包成 list 传入；`stitch()` 里 `int(max_align_shift)` 对 list 调用直接抛 TypeError，且 `str(align_mode)=="translation"` 恒为 False（配准静默失效）。独立单元验证时传的是标量，未模拟 ComfyUI 的 list 包参方式，故 31 项全过却在真实运行环境暴露。
  - **修复**：`stitch()` 开头统一解包标量输入（keep_colors / align_mode / max_align_shift），再进入原有逻辑；配准与颜色保持均按预期生效。
  - **配套**：回归测试新增「5b. INPUT_IS_LIST 全 list 包参」项（用 ComfyUI 真实传参方式跑整链，验证不抛错且配准误差改善保留），现 32 项全部通过。

- **Label 双击编辑框定位（适配前端 1.55）**
  - **根因**：前端 1.55 重写了坐标系统——画布元素上 `ds` / `convertCanvasToOffset` / `convertOffsetToCanvas` 等坐标 API 全部移除，且画布被非等比拉伸显示，任何换算公式都会把编辑框算到屏幕外（实测 top 偏移 1700px+，表现为"双击没反应"）。
  - **修复**：编辑框改为**直接锚定双击点**（用户双击哪里，编辑框就出现在哪里，绝对可见）；坐标矩阵 / 比例换算降级为无双击点场景的兜底，并加 NaN 守卫保证编辑框必然出现。
  - **配套**：三层双击命中（浏览器 `dblclick` 捕获 / 自研 `pointerdown` 双击判定 / `processMouseDown` 拦截），双击后回车或点击节点外区域提交生效、Esc 取消。

- **含 Label 的工作流报 "A node type is missing or unavailable"**
  - **根因**：Label 为纯前端节点，后端（Python）不认识 `Label (ItsGemTools)` 类型；前端 frontend_only 特殊通道在本环境未兜住，加载 / 运行时后端校验 prompt 即报缺失节点。
  - **修复**：后端注册同键空实现类（`GemLabel`，`RETURN_TYPES=()`、`noop()` 无操作）——后端认识类型即不再报错；实际渲染与双击编辑仍完全由前端扩展完成，后端类不参与任何执行逻辑。

- **Label 误伤 Note / Markdown 等基础装饰节点**
  - **根因**：画布命中函数（`findItsGemLabelAt`）带"无输入输出的纯装饰节点"兜底分支——Note / Markdown 同样无输入输出，双击即被劫持弹 Label 编辑框。
  - **修复**：删除全部特征兜底，Label 识别收紧为 **type / comfyClass / 实例三种精确匹配**；`drawNode` 透明拦截、双击 / `pointerdown` / `processMouseDown` / Pin 穿透等所有入口统一走严格判定，与其它装饰节点彻底隔离。
  - **按需激活**：新增画布级 Label 存在性缓存（`gemGraphHasLabel`）——**画布上没有 Label 节点时所有双击 / 交互监听与拦截立即短路**（零开销、零干扰，不影响添加节点面板、Note / Markdown 等交互）；有 Label 时才全量生效，缓存为 false 时每 1s 惰性重算防漏算。

- **Set / Get Image Variable 传值延迟一轮（换图后 Get 仍读到旧图）**
  - **根因**：Set 与 Get 之间无连线时，ComfyUI 执行器优先执行"输出链可达"的节点——Get 处于 Save / 处理链上，被 `ux_friendly_pick_node` 优先挑中执行；而 Set 依赖链长、就绪晚，本轮尚未写入新值，导致 Get 读到上一轮的旧值（"延迟一轮"）。
  - **修复**：新增前端扩展 `itsgemtools_setget.js`，在 `app.graphToPrompt` 层把**同 key 的 Set 的 IMAGE 输出隐形链接到 Get 的 `var_ref` 可选输入**——画布上无任何连线，但执行器因此保证 Set 先执行、Get 后读取，与"直接连线"行为完全一致。`var_ref` 输入口由前端隐藏（nodeCreated + 轮询兜底），Get 忽略该值，纯执行序依赖。
  - **后端**：`GetImageVar` 增加 optional `var_ref`（IMAGE）输入（不参与读取逻辑）。

- **节点折叠（Collapse）后残留未收起的框线（全部节点）**
  - **根因**：外观主题扩展的 `onDrawForeground` 描边按 `node.size` 画完整圆角框；折叠后 size 高度未收缩，框线残留在标题栏下方。
  - **修复**：`onDrawForeground` 增加折叠判断（`collapsed` / `flags.collapsed`）——折叠时跳过自定义描边，与官方节点折叠行为对齐；展开后自动恢复描边。包内所有节点共用同一皮肤逻辑，一处修复全覆盖。

- **Set / Get Image Variable 不连线时取不到图（本次核心修复）**
  - **根因**：ComfyUI 只执行"输出可达节点集"——执行列表从 `OUTPUT_NODE`（如 Preview / SaveImage）出发沿输入依赖反向构建。`Set Image Variable` 的输出若不连线到任何输出节点，会被调度器判定为孤立节点而**完全不执行**，导致全局变量表永远为空，`Get Image Variable` 只能输出 1×1 占位黑图。
  - **修复**：`SetImageVar` 标记为 `OUTPUT_NODE`（执行根）。Set 现在**必然执行**，且在同一批就绪节点中**优先于 Get** 执行（ComfyUI 对输出节点优先调度）。无需连线、无需等待、无依赖，行为与"直接连线"完全一致。
  - **附带**：Set / Get 均实现 `IS_CHANGED`（递增计数器），禁止 ComfyUI 输出缓存——每次运行都重新执行 / 重新读取变量，重启后首次运行即正确。
  - **验证**：真实运行环境实测，`Load → Set(key) → Get(key) → Save` 无连线工作流输出 3840×4608 真图，全链路通过。

### 变更

- README 更新 Set / Get Image Variable 机制说明（OUTPUT_NODE 执行根）。

## [1.0.0] - 2026-10-23

### 新增

- 12 个剪映 / Photoshop 复刻节点（首版发布，纯算法零模型）：
  - **Adjust Color & Effect**：18 滑块一把调完（色彩 4 + 明度 7 + 光感 1 + 效果 5），色温 / 色调 / 饱和度 / 自然饱和度带彩色渐变轨道。
  - **Skin Beauty**：8 项皮肤管理（磨皮 / 美白 / 匀肤 / 丰盈 / 祛斑祛痘 / 祛法令纹 / 祛黑眼圈 / 清晰），内置肤色检测，可选 SAM3 面部 MASK 精准分区 + 边缘羽化。
  - **Layer Composite**：两张 PNG 叠加，6 种混合模式，RGBA 自动识别，等比居中或拉伸。
  - **maskfeather**：按有符号欧氏距离对掩码双向羽化，输出透明 PNG。
  - **Set Image Alpha / Set Masked Alpha**：整图或仅遮罩区域设定 Alpha。
  - **Before/After Preview**：原图与调色结果并排实时对比。
  - **Image Compare A/B**：SLIDE 滑动逐帧对比，A/B 一键切换。
  - **Set / Get Image Variable**：全局图像变量，跨节点传图免拉长线。
- 前端体验：中英双语界面（跟随 ComfyUI 语言自动切换）、淡紫主题、1 秒防抖自动刷新预览。
- 发布：GitHub 公开仓库 + ComfyUI Manager 收录 PR（[Comfy-Org/ComfyUI-Manager#3409](https://github.com/Comfy-Org/ComfyUI-Manager/pull/3409)）。
