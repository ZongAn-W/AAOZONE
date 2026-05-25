import torch
import torch.nn as nn

from phase_warp_frontend import (
    UVST_ORDER,
    UVST_TO_ATTR_SUFFIX,
    UVST_TO_PLOT_LABEL,
    normalize_active_uvst,
)


def _amp_coeff_names(prefix):
    return (
        f"{prefix}_amp_sin1",
        f"{prefix}_amp_cos1",
        f"{prefix}_amp_sin2",
        f"{prefix}_amp_cos2",
    )


class PhaseConditionedAmpFrontEnd(nn.Module):
    """PhaseWarp front-end with phase-conditioned amplitude terms.

    The original PhaseWarp uses a static spatial amplitude w(s). This variant
    keeps that base term but adds a low-order Fourier residual:

        w(s, theta) = w0(s)
            + a1(s) sin(theta) + a2(s) cos(theta)
            + a3(s) sin(2 theta) + a4(s) cos(2 theta)

    All residual coefficients are initialized to zero, so the module starts
    from the same behavior as the original PhaseWarp.
    """

    def __init__(self, spatial_shape=(), active_uvst=()):
        super().__init__()
        self.spatial_shape = tuple(spatial_shape)
        self.active_uvst = normalize_active_uvst(active_uvst)
        self.expected_input_channels = 1 + len(self.active_uvst)
        param_shape = (1, 1, 1, *self.spatial_shape)

        self.w1_o3 = nn.Parameter(torch.zeros(param_shape))
        self.b1_o3 = nn.Parameter(torch.zeros(param_shape))
        self.k1_o3 = nn.Parameter(torch.zeros(param_shape))
        self._add_amp_coefficients("w1_o3", param_shape)

        for uvst_name in self.active_uvst:
            suffix = UVST_TO_ATTR_SUFFIX[uvst_name]
            setattr(self, f"w1_{suffix}", nn.Parameter(torch.ones(param_shape)))
            setattr(self, f"w2_{suffix}", nn.Parameter(torch.ones(param_shape)))
            setattr(self, f"b1_{suffix}", nn.Parameter(torch.zeros(param_shape)))
            setattr(self, f"b2_{suffix}", nn.Parameter(torch.zeros(param_shape)))
            setattr(self, f"k1_{suffix}", nn.Parameter(torch.zeros(param_shape)))
            setattr(self, f"k2_{suffix}", nn.Parameter(torch.zeros(param_shape)))
            self._add_amp_coefficients(f"w1_{suffix}", param_shape)
            self._add_amp_coefficients(f"w2_{suffix}", param_shape)

    def _add_amp_coefficients(self, prefix, param_shape):
        for name in _amp_coeff_names(prefix):
            setattr(self, name, nn.Parameter(torch.zeros(param_shape)))

    def _ls_to_radians(self, ls):
        if ls.dim() != 2:
            raise ValueError(f"Expected ls with shape [B, T], got {tuple(ls.shape)}")

        extra_dims = [1] * len(self.spatial_shape)
        return (ls * (torch.pi / 180.0)).view(ls.size(0), ls.size(1), 1, *extra_dims)

    def _phase_conditioned_amp(self, base, prefix, ls_rad):
        sin1 = getattr(self, f"{prefix}_amp_sin1")
        cos1 = getattr(self, f"{prefix}_amp_cos1")
        sin2 = getattr(self, f"{prefix}_amp_sin2")
        cos2 = getattr(self, f"{prefix}_amp_cos2")
        return (
            base
            + sin1 * torch.sin(ls_rad)
            + cos1 * torch.cos(ls_rad)
            + sin2 * torch.sin(2.0 * ls_rad)
            + cos2 * torch.cos(2.0 * ls_rad)
        )

    def _get_pair_params(self, uvst_name):
        suffix = UVST_TO_ATTR_SUFFIX[uvst_name]
        return (
            getattr(self, f"w1_{suffix}"),
            getattr(self, f"w2_{suffix}"),
            getattr(self, f"b1_{suffix}"),
            getattr(self, f"b2_{suffix}"),
            getattr(self, f"k1_{suffix}"),
            getattr(self, f"k2_{suffix}"),
            f"w1_{suffix}",
            f"w2_{suffix}",
        )

    def _modulate_pair(
        self,
        x_var,
        ls_rad,
        w_sin,
        w_cos,
        b_sin,
        b_cos,
        k_sin,
        k_cos,
        w_sin_prefix,
        w_cos_prefix,
    ):
        k_safe_sin = torch.tanh(k_sin)
        k_safe_cos = torch.tanh(k_cos)
        warp_sin = k_safe_sin * torch.cos(ls_rad)
        warp_cos = k_safe_cos * torch.sin(ls_rad)

        amp_sin = self._phase_conditioned_amp(w_sin, w_sin_prefix, ls_rad)
        amp_cos = self._phase_conditioned_amp(w_cos, w_cos_prefix, ls_rad)
        x_sin = x_var * (amp_sin * torch.sin(ls_rad + warp_sin + b_sin))
        x_cos = x_var * (amp_cos * torch.cos(ls_rad + warp_cos + b_cos))
        return x_sin, x_cos

    def fuse_o3(self, o3, ls):
        ls_rad = self._ls_to_radians(ls) if ls.dim() == 2 else ls
        k_safe_o3 = torch.tanh(self.k1_o3)
        warp_o3 = k_safe_o3 * torch.cos(ls_rad)
        amp_o3 = self._phase_conditioned_amp(self.w1_o3, "w1_o3", ls_rad)
        return o3 + (amp_o3 * torch.sin(ls_rad + warp_o3 + self.b1_o3))

    def forward(self, x, ls):
        if x.size(2) != self.expected_input_channels:
            raise ValueError(
                f"Expected {self.expected_input_channels} raw input channels, got {x.size(2)}"
            )

        ls_rad = self._ls_to_radians(ls)
        o3 = x[:, :, 0:1, ...]
        outputs = [self.fuse_o3(o3, ls_rad)]

        for channel_index, uvst_name in enumerate(self.active_uvst, start=1):
            x_var = x[:, :, channel_index:channel_index + 1, ...]
            outputs.extend(self._modulate_pair(x_var, ls_rad, *self._get_pair_params(uvst_name)))

        return torch.cat(outputs, dim=2)

    def get_plot_configs(self):
        configs = [
            ("O3", self.w1_o3, self.b1_o3, self.k1_o3),
        ]
        for uvst_name in self.active_uvst:
            suffix = UVST_TO_ATTR_SUFFIX[uvst_name]
            plot_label = UVST_TO_PLOT_LABEL[uvst_name]
            configs.append(
                (f"{plot_label}_Sin", getattr(self, f"w1_{suffix}"), getattr(self, f"b1_{suffix}"), getattr(self, f"k1_{suffix}"))
            )
            configs.append(
                (f"{plot_label}_Cos", getattr(self, f"w2_{suffix}"), getattr(self, f"b2_{suffix}"), getattr(self, f"k2_{suffix}"))
            )
        return configs
