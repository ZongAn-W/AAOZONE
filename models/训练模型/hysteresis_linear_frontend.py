import torch
import torch.nn as nn

from phase_warp_frontend import normalize_active_uvst


TREND_NAMES = {
    "T": ("warming", "cooling"),
}


class HysteresisLinearFrontEnd(nn.Module):
    """Fixed feature front-end that turns path-dependent responses into channels.

    Inputs use either the gridded project convention [B, T, C, H, W] or the
    point-series convention [B_like, T, C]. C is ordered as O3 followed by the
    active UVST subset. All features are computed inside the observed input
    window, so no target-window information is used.
    """

    def __init__(
        self,
        input_channels=None,
        active_uvst=(),
        trend_eps=0.0,
        light_threshold=0.0,
        include_o3_delta=True,
        include_env_raw=True,
        include_lag1=True,
        include_delta=True,
        include_accel=True,
        include_trend_splits=True,
        include_light=True,
        include_light_interactions=True,
    ):
        super().__init__()
        self.active_uvst = normalize_active_uvst(active_uvst)
        self.expected_input_channels = 1 + len(self.active_uvst)
        if input_channels is not None and input_channels != self.expected_input_channels:
            raise ValueError(
                f"Expected {self.expected_input_channels} channels for O3+{self.active_uvst}, "
                f"got {input_channels}."
            )

        self.trend_eps = float(trend_eps)
        self.light_threshold = float(light_threshold)
        self.include_o3_delta = bool(include_o3_delta)
        self.include_env_raw = bool(include_env_raw)
        self.include_lag1 = bool(include_lag1)
        self.include_delta = bool(include_delta)
        self.include_accel = bool(include_accel)
        self.include_trend_splits = bool(include_trend_splits)
        self.include_light = bool(include_light)
        self.include_light_interactions = bool(include_light_interactions)

        self.channel_names = self._build_channel_names()
        self.output_channels = len(self.channel_names)

    def _trend_labels(self, channel_name):
        return TREND_NAMES.get(channel_name, ("rising", "falling"))

    def _has_light_driver(self):
        return self.include_light and "S" in self.active_uvst

    def _build_channel_names(self):
        names = ["O3"]
        if self.include_o3_delta:
            names.append("dO3_dt")

        has_light_driver = self._has_light_driver()
        for channel_name in self.active_uvst:
            rising_name, falling_name = self._trend_labels(channel_name)
            if self.include_env_raw:
                names.append(channel_name)
            if self.include_lag1:
                names.append(f"{channel_name}_lag1")
            if self.include_delta:
                names.append(f"d{channel_name}_dt")
            if self.include_accel:
                names.append(f"d2{channel_name}_dt2")
            if self.include_trend_splits:
                names.append(f"{channel_name}_{rising_name}")
                names.append(f"{channel_name}_{falling_name}")
            if has_light_driver and self.include_light_interactions:
                names.append(f"{channel_name}_{rising_name}_light")
                names.append(f"{channel_name}_{falling_name}_light")
            if has_light_driver and channel_name == "S":
                names.append("S_light")
                names.append("S_dark")
                names.append("J_proxy")
        return tuple(names)

    @staticmethod
    def _lag1(x):
        return torch.cat([x[:, :1], x[:, :-1]], dim=1)

    def _light_terms(self, x):
        if not self._has_light_driver():
            return None, None, None
        s_index = 1 + self.active_uvst.index("S")
        solar = x[:, :, s_index:s_index + 1]
        light_mask = (solar > self.light_threshold).to(dtype=x.dtype)
        dark_mask = 1.0 - light_mask
        j_proxy = torch.relu(solar - self.light_threshold)
        return light_mask, dark_mask, j_proxy

    def forward(self, x, ls=None):
        if x.dim() not in (3, 5):
            raise ValueError(
                f"Expected x with shape [B, T, C] or [B, T, C, H, W], got {tuple(x.shape)}"
            )
        if x.size(2) != self.expected_input_channels:
            raise ValueError(
                f"Expected {self.expected_input_channels} raw input channels, got {x.size(2)}"
            )

        outputs = []
        o3 = x[:, :, 0:1]
        outputs.append(o3)
        if self.include_o3_delta:
            outputs.append(o3 - self._lag1(o3))

        light_mask, dark_mask, j_proxy = self._light_terms(x)
        for offset, channel_name in enumerate(self.active_uvst, start=1):
            value = x[:, :, offset:offset + 1]
            lag1 = self._lag1(value)
            delta = value - lag1
            accel = delta - self._lag1(delta)
            rising = (delta > self.trend_eps).to(dtype=x.dtype)
            falling = (delta < -self.trend_eps).to(dtype=x.dtype)

            if self.include_env_raw:
                outputs.append(value)
            if self.include_lag1:
                outputs.append(lag1)
            if self.include_delta:
                outputs.append(delta)
            if self.include_accel:
                outputs.append(accel)
            if self.include_trend_splits:
                outputs.append(value * rising)
                outputs.append(value * falling)
            if light_mask is not None and self.include_light_interactions:
                outputs.append(value * rising * light_mask)
                outputs.append(value * falling * light_mask)
            if light_mask is not None and channel_name == "S":
                outputs.append(value * light_mask)
                outputs.append(value * dark_mask)
                outputs.append(j_proxy)

        features = torch.cat(outputs, dim=2)
        if features.size(2) != self.output_channels:
            raise RuntimeError(
                f"Built {features.size(2)} hysteresis channels, expected {self.output_channels}."
            )
        return features


__all__ = ["HysteresisLinearFrontEnd"]
