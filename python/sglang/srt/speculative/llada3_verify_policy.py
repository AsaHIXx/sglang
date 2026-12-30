# SPDX-License-Identifier: Apache-2.0
"""Adaptive causal verification of sampled LLaDA3 drafts."""

import torch


def raw_confidence(
    top1: torch.Tensor,
    *,
    air_lp: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean native top-1 probabilities for d1..4 and d1..8 after request filters.

    Corrected rows can depend on sampled parents. Choosing a window from those
    rows could condition acceptance on this round's random draws.
    """
    if top1.shape != (1, 8):
        raise ValueError("LLaDA3 verify confidence expects one row of 8 probabilities")
    if air_lp is not None:
        if air_lp.shape != (1, 15, 20):
            raise ValueError("Air TVCE needs a global B16 shortlist")
        if (
            out is not None
            and out.shape == (4,)
            and top1.is_cuda
            and torch.version.cuda is not None
            and top1.device == air_lp.device == out.device
            and top1.dtype == air_lp.dtype == out.dtype == torch.float32
            and air_lp.is_contiguous()
            and out.is_contiguous()
        ):
            from sglang.kernels.ops.speculative.llada3_confidence import (
                air_tvce_confidence,
            )

            air_tvce_confidence(top1, air_lp, out)
            return out

    probs = top1.float()
    head, tail = probs[:, :4].mean(), probs.mean()
    if air_lp is None:
        return torch.stack((head, tail), out=out)
    # d9..15 use raw global log probabilities before filtering and correction.
    later = air_lp[0, 8:, :2].float().exp()
    top, second = later.unbind(-1)
    return torch.stack((head, tail, top.mean(), (top - second).mean()), out=out)


class LLaDA3VerifyPolicy:
    """Feedback for one continuous prefix. Only native proposals may shrink."""

    def __init__(self, *, native=False):
        self.native = native
        self.air_tvce = None
        self.reset()

    def configure_head(self, head, *, tp_size, block_size, sharded_vocab):
        """Configure once from the digest-checked export before graph capture."""
        self.air_tvce = None
        if (
            head.model == "air"
            and head.learned_power
            and tp_size == 4
            and block_size == 16
            and sharded_vocab
        ):
            from sglang.srt.speculative.llada3_air_tvce_width import AirTVCEWidth

            self.air_tvce = AirTVCEWidth()

    def reset(self) -> None:
        if self.air_tvce is not None:
            self.air_tvce.reset()
        self.request_id = None
        self.end = None
        self.early = 0.5
        self.rounds = 0
        self.short_draft = False

    def choose(
        self,
        request_id: str,
        prefix: int,
        head: float,
        tail: float,
        top: float = -1.0,
        gap: float = -1.0,
        *,
        draft_width: int = 16,
    ) -> int:
        if self.request_id != request_id or self.end != prefix:
            self.reset()
        self.request_id = request_id
        self.end = prefix

        if self.air_tvce is not None:
            # Eager or unsharded fallback has no raw global suffix features.
            width = self.air_tvce.choose(head, tail, top, gap)
            if width is not None:
                return width

        # Fixed correction-head priors keep TP ranks on the same collective
        # schedule. Recent early rejections raise the cost of a wider verify.
        pressure = 0.4 * (self.early - 0.5)
        if self.native:
            # The next Preview can start before commit(). A periodic long
            # probe prevents a run of early rejections locking us into B8.
            self.short_draft = (
                self.rounds >= 2
                and (self.rounds + 1) % 12 != 0
                and self.early > 0.55
                and head < (0.82 if draft_width == 8 else 0.74)
            )
            if (head - 0.68) * 4 < 4 * 0.06 + pressure:
                return 4
            if draft_width == 8 or (tail - 0.84) * 10 < 8 * 0.05 + pressure:
                return 8
            return 16
        if (head - 0.57) * 4 < 4 * 0.06 + pressure:
            return 4
        if (tail - 0.75) * 10 < 8 * 0.05 + pressure:
            return 8
        return 16

    def commit(self, length: int) -> None:
        """Record the sequence advance, including the previous pending token."""
        if self.end is None or not 1 <= length <= 16:
            raise ValueError("LLaDA3 verify needs an active prefix and 1 to 16 tokens")
        if self.air_tvce is not None:
            self.air_tvce.commit(length)
        # A full W4 does not reveal an early rejection, even if d4 was replaced.
        self.early += 0.25 * (int(length < 4) - self.early)
        self.end += length
        self.rounds += 1
