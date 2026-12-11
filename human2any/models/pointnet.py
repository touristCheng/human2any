# PointNetDenseEncoderXYZ is adapted from PointNetEncoderXYZ in 3D Diffusion Policy
# (https://github.com/YanjieZe/3D-Diffusion-Policy), Copyright (c) 2024 Yanjie Ze, MIT License.
# See THIRD_PARTY_NOTICES.md.


import torch
import torch.nn as nn

from termcolor import cprint


class PointNetDenseEncoderXYZ(nn.Module):
    """Encoder for Pointcloud
    """

    def __init__(self,
                 num_split,
                 in_channels: int = 3,
                 out_channels: int = 256,
                 use_layernorm: bool = True,
                 final_norm: str = 'layernorm',
                 use_projection: bool = True,
                 block_channel=[64, 128, 256, 256, 256],
                 **kwargs
                 ):
        """_summary_

        Args:
            in_channels (int): feature size of input (3 or 6)
            input_transform (bool, optional): whether to use transformation for coordinates. Defaults to True.
            feature_transform (bool, optional): whether to use transformation for features. Defaults to True.
            is_seg (bool, optional): for segmentation or classification. Defaults to False.
        """
        super().__init__()
        self.num_split = num_split
        assert out_channels % num_split == 0
        out_channels = out_channels // num_split

        # block_channel = [64, 128, 256]
        cprint("[PointNetEncoderXYZ] use_layernorm: {}".format(use_layernorm), 'cyan')
        cprint("[PointNetEncoderXYZ] use_final_norm: {}".format(final_norm), 'cyan')

        assert in_channels == 3, cprint(f"PointNetEncoderXYZ only supports 3 channels, but got {in_channels}", "red")

        self.mlp = nn.Sequential()
        curr_in_ch = in_channels
        for i in range(len(block_channel)):
            self.mlp.append(nn.Linear(curr_in_ch, block_channel[i]))
            layer_norm = nn.LayerNorm(block_channel[i]) if use_layernorm else nn.Identity()
            self.mlp.append(layer_norm)
            self.mlp.append(nn.ReLU())
            curr_in_ch = block_channel[i]

        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(block_channel[-1], out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == 'none':
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")

        self.use_projection = use_projection
        if not use_projection:
            self.final_projection = nn.Identity()
            cprint("[PointNetEncoderXYZ] not use projection", "yellow")

        VIS_WITH_GRAD_CAM = False
        if VIS_WITH_GRAD_CAM:
            self.gradient = None
            self.feature = None
            self.input_pointcloud = None
            self.mlp[0].register_forward_hook(self.save_input)
            self.mlp[6].register_forward_hook(self.save_feature)
            self.mlp[6].register_backward_hook(self.save_gradient)

    def forward(self, x, f=None):

        n_split = self.num_split
        # cprint(f"check num split: {n_split}", "cyan")

        if n_split == 1:
            x = self._forward(x)
        elif n_split > 1:
            chunks = torch.chunk(x, chunks=n_split, dim=1)
            feats = [self._forward(ith_xyz) for ith_xyz in chunks]
            # [cprint(f"check: {feat.shape}", "yellow") for feat in feats]
            x = torch.cat(feats, dim=-1, )
        else:
            raise NotImplementedError

        return x

    def _forward(self, x):
        x = self.mlp(x)
        dense_feat = x
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x

    def save_gradient(self, module, grad_input, grad_output):
        """
        for grad-cam
        """
        self.gradient = grad_output[0]

    def save_feature(self, module, input, output):
        """
        for grad-cam
        """
        if isinstance(output, tuple):
            self.feature = output[0].detach()
        else:
            self.feature = output.detach()

    def save_input(self, module, input, output):
        """
        for grad-cam
        """
        self.input_pointcloud = input[0].detach()
