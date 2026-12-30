# SPDX-License-Identifier: Apache-2.0
"""Request-local image inputs for LLaDA3 Air prefill."""

from dataclasses import dataclass, field
from uuid import uuid4

import torch

IMAGE = 157157
START = 157158
END = 157159
VIDEO = 156909


@dataclass
class LLaDA3Image:
    offset: int
    height: int
    width: int
    features: torch.Tensor = field(repr=False)
    cache_key: str = field(
        default_factory=lambda: "llada3-image-" + uuid4().hex, init=False
    )

    @staticmethod
    def find_placeholder(ids):
        if any(ids.count(token) != 1 for token in (START, IMAGE, END)) or VIDEO in ids:
            raise ValueError("Expected one Air image placeholder and no video")
        i = ids.index(IMAGE)
        if ids[i - 1 : i + 2] != [START, IMAGE, END]:
            raise ValueError("Invalid Air image placeholder")
        return i

    def packet(self):
        # msgspec transports projected BF16 rows as a compact bytearray.
        return (
            self.offset,
            self.height,
            self.width,
            bytearray(self.features.contiguous().view(torch.uint8).numpy()),
        )

    @classmethod
    def from_packet(cls, packet):
        offset, height, width, data = packet
        if (
            min(offset, height, width) < 1
            or height * width > 1024
            or len(data) != height * width * 2560 * 2
        ):
            raise ValueError("Invalid LLaDA3 Air image packet")
        features = torch.frombuffer(data, dtype=torch.bfloat16).view(-1, 2560)
        return cls(offset, height, width, features)

    def to_device(self, device):
        return ImagePrefill(
            self.offset, self.height, self.width, self.features.to(device)
        )


class ImagePrefill:
    """Use absolute sequence offsets so prefill chunks can split the image."""

    def __init__(self, offset, height, width, features):
        self.offset = offset
        self.width = width
        self.height = height
        self.features = features

    def inject(self, positions, hidden):
        index = positions.long() - self.offset
        n = self.height * self.width
        features = self.features.index_select(0, index.clamp(0, n - 1))
        return torch.where(
            ((index >= 0) & (index < n))[:, None], features.to(hidden.dtype), hidden
        )

    def coordinates(self, positions):
        # Air advances time by one for the entire image. Translate *all* axes
        # by N-1, preserving relative phase and ordinary scalar decode offsets.
        index = positions - self.offset
        n = self.height * self.width
        inside = (index >= 0) & (index < n)
        t = torch.where(inside, self.offset + n - 1, positions + (index < 0) * (n - 1))
        y = t + torch.where(inside, index // self.width - (self.height - 1) // 2, 0)
        x = t + torch.where(inside, index % self.width - (self.width - 1) // 2, 0)
        return t, y, x

    def rotary(self, positions):
        t, y, x = self.coordinates(positions)
        # Air interleaves 12 H/W pairs, then uses 8 temporal frequencies.
        spatial = torch.stack((y, x), dim=-1).repeat(1, 12)
        coords = torch.cat((spatial, t[:, None].expand(-1, 8)), dim=-1)
        inv = 1.0 / (
            6000000.0
            ** (torch.arange(32, device=positions.device, dtype=torch.float32) / 32)
        )
        angle = (coords * inv)[:, None, :]
        return angle.cos(), angle.sin()


def apply_image_rope(x, rotary, *, neox: bool):
    # The upstream MLA loader retains pair-interleaved projections. Also
    # support the equivalent half-split layout when configured explicitly.
    cos, sin = rotary
    rows = x.reshape(len(cos), -1, 64).float()
    if neox:
        a, b = rows.chunk(2, dim=-1)
    else:
        a, b = rows[..., 0::2], rows[..., 1::2]
    real = a * cos - b * sin
    imag = a * sin + b * cos
    out = torch.cat((real, imag), dim=-1) if neox else torch.stack((real, imag), dim=-1)
    return out.to(x.dtype).reshape_as(x)
