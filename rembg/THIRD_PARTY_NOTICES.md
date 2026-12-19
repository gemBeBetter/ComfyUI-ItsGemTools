# 第三方代码来源与许可 · ItsGemTools / rembg

本目录（`custom_nodes/ItsGemTools/rembg/`）内置了三套开源抠图模型代码，仅做去依赖化移植（去掉 ComfyUI 节点层与插件包耦合），未改动算法实现。版权归原作者所有，许可均为 MIT。

| 内置文件/目录 | 上游来源 | 作者 | 许可 |
|---|---|---|---|
| `ben_model.py` | LayerStyle_Advance `py/ben_ultra.py` 的模型架构段（BEN2 / BEN_Base） | chflame163（LayerStyle 项目） | MIT |
| `birefnet_lib/` | ComfyUI_BiRefNet_ll 的 `birefnet/` 模型库 | lldacing / ZhengPeng7（BiRefNet） | MIT |
| `inspyrenet_lib/` | transparent-background 的 `InSPyReNet.py` + modules + backbones | Taehun Kim（plemeri） | MIT |

移植时的改动（均为解耦目的，不改变数值行为）：

1. `ben_model.py`：剥离文件后段的 `LS_LoadBenModel` / `LS_BenUltra` 节点段；`timm.models.layers` → `timm.layers`；`torch.meshgrid` 显式 `indexing='ij'`。
2. `birefnet_lib/models/birefnet.py`：`kornia.filters.laplacian` 改为 try/except（仅训练分支使用，推理不需要）。
3. `inspyrenet_lib/inspyrenet.py`：`transparent_background.*` 绝对导入改相对导入，删除 `sys.path` 注入；`modules/` 与 `backbones/` 保持原样。

节点层（`ben_nodes.py` / `birefnet_nodes.py` / `inspyrenet_nodes.py`）与工具层（`gem_utils.py`）为本项目自写代码，接口签名与原插件节点保持一致以便工作流直接重映射。

版本：`v1`
