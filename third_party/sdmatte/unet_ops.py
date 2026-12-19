# -*- coding: utf-8 -*-
"""SDMatte 的 UNet 改造算子（ItsGemTools vendor 副本）

来源：https://github.com/vivoCameraResearch/SDMatte（官方仓 utils/utils.py 中的三个推理必需函数）
整合层参考：https://github.com/AILab-AI/ComfyUI-RMBG（GPL-3.0）
改动：只保留推理链上真正用到的三个函数；上游同文件里训练用的
      get_unknown_tensor_from_pred / erosion_kernels（依赖 cv2 与随机宽度）已剔除，
      避免把训练代码带进 ComfyUI 运行期。

三个函数的作用（都是给 SD1.5 UNet 加"遮罩/透明度"输入通道）：
  replace_unet_conv_in   ：conv_in 从 4 通道扩成 4×num 通道（RGB latent + aux latent）
  add_aux_conv_in        ：额外挂一个 4→1024 的卷积，把 aux latent 升成 cross-attn 的 key/value
  replace_attention_mask_method：把 diffusers Attention 的 mask 处理换成"把 mask 上采样到当前分辨率"
                                （SD 原生只做 77 token 的文本 mask，这里要让图像 mask 参与注意力）
"""

from torch.nn import Conv2d
from torch.nn.parameter import Parameter
from diffusers.models.attention_processor import Attention, AttnProcessor

from .replace import custom_prepare_attention_mask, custom_get_attention_scores


def replace_unet_conv_in(unet, num):
    """conv_in 从 4 通道扩到 4*num 通道，权重按 num 均分（保持激活量级）。"""
    weight = unet.conv_in.weight.clone()
    bias = unet.conv_in.bias.clone()
    weight = weight.repeat((1, num, 1, 1)) / num
    new_conv_in = Conv2d(4 * num, unet.conv_in.out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    new_conv_in.weight = Parameter(weight)
    new_conv_in.bias = Parameter(bias)
    unet.conv_in = new_conv_in
    unet.config["in_channels"] = 4 * num
    return unet


def add_aux_conv_in(unet):
    """挂 aux_conv_in：前 320 个输出通道复制 conv_in 权重（其余清零），用于 aux latent → cross-attn。"""
    aux = Conv2d(in_channels=4, out_channels=1024, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    aux.weight.data[:320, :, :, :] = unet.conv_in.weight.data.clone()
    aux.weight.data[320:, :, :, :] = 0.0
    aux.bias.data[:320] = unet.conv_in.bias.data.clone()
    aux.bias.data[320:] = 0.0
    unet.aux_conv_in = aux
    return unet


def replace_attention_mask_method(module, residual_connection):
    """递归替换所有 Attention 的 mask 处理与打分函数（图像 mask 才能真正生效）。"""
    if isinstance(module, Attention):
        module.processor = AttnProcessor()
        if hasattr(module, "prepare_attention_mask"):
            module.prepare_attention_mask = custom_prepare_attention_mask.__get__(module)
        if hasattr(module, "cross_attention_dim") and module.cross_attention_dim == 320:
            module.residual_connection = residual_connection
        if hasattr(module, "get_attention_scores"):
            module.get_attention_scores = custom_get_attention_scores.__get__(module)

    for _, child in module.named_children():
        replace_attention_mask_method(child, residual_connection)
