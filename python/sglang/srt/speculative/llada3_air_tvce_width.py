# SPDX-License-Identifier: Apache-2.0
"""Calibrated Air TP4 TVCE Verify widths for the fixed B16 proposal."""

from bisect import bisect_right

# For each cell, choose the width (4, 8, or 16) that maximizes the estimated
# E[min(advance, width)] / round_ms over 14,725 nonterminal W16 rounds.
# All TP ranks must use the same table.
# The last score is 60% mean top-1 and 40% mean top-1 minus top-2 on
# d9..15. Smooth the grid with Gaussian bandwidths (.86, .86, .8, .76)
# in bins and 14 pseudo-observations from the head/tail-only estimate.
# Calibration trace SHA-256: 246c19192edb9a27dbf69583b8a2531d7102f07f7bd27bbf9e228fca74ce50f3
_SCORE_EDGES = (
    0.0676583632826805,
    0.10669463127851486,
    0.1666090488433838,
    0.29506880044937134,
    0.6248640418052673,
)

# Rows are consecutive (head, tail) confidence buckets, 20 x 20. Each row
# has six score bins of five reach bins, in ascending order. F denotes W16.
# Store runs of identical rows so the preset ships with the Python module.
_WIDTHS = b"".join(
    (
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 42,
        b"888888888888888888888888888888" * 3,
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 16,
        b"888888888888888888888888888888",
        b"448884888888888888888888888888",
        b"448884888848888888888888888888",
        b"888888888888888888888888888888" * 3,
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 14,
        b"888888888888888888888888888888",
        b"444444444848888488888888888888",
        b"444484888848888488888888888888",
        b"888888888888888888888888888888" * 4,
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 13,
        b"888888888888888888888888888888",
        b"448484888888888888888888888888",
        b"488484884888888888888888888888",
        b"888888888888888888888888888888" * 5,
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 13,
        b"888888888888888888888888888888",
        b"888888884888888888888888888888",
        b"888888888888888888888888888888" * 5,
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 13,
        b"888888888888888888888888888888" * 7,
        b"888888888888FF888FFF88F8888888",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 12,
        b"888888888888888888888888888888" * 7,
        b"888888888888F8888FF888F8888888",
        b"FFFFF8FFFF8FFFFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 12,
        b"888888888888888888888888888888" * 6,
        b"888888888888888888F88888888888",
        b"8888888888888FFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 12,
        b"888888888888888888888888888888" * 6,
        b"888888888888888888F8F888888888",
        b"8888888888888FFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 13,
        b"888888888888888888888888888888" * 5,
        b"88888888888888888888F888888888",
        b"888888888888888FFFFFFFFFFFFFFF",
        b"888FF888FFFFFFFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 12,
        b"888888888888888888888888888888" * 5,
        b"888888888888888888F8F8FF888888",
        b"888888888888888FFFFFFFFFFFFFFF",
        b"8888F8888F88FFFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 13,
        b"888888888888888888888888888888" * 4,
        b"88888888888888888F888FFF888888",
        b"8888888888888888FFFFFFFFFFFFFF",
        b"888888888F88FFFFFFFFFFFFFFFFFF",
        b"88FFF88FFFFFFFFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 13,
        b"888888888888888888888888888888" * 3,
        b"8888888888888888888888F8888888",
        b"88888888888888888FFFFFFFF8FFF8",
        b"8888888888888FFFFFFFFFFFFFFFFF",
        b"8888F888FFFFFFFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 13,
        b"888888888888888888888888888888" * 4,
        b"8888888888888888888888FF888888",
        b"8888888888888888FFFFFFFFFFFFF8",
        b"8888888888FFFFFFFFFFFFFFFFFFFF",
        b"F8FFFFFFFFFFFFFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 13,
        b"888888888888888888888888888888" * 4,
        b"888888888888888888FF8FFFF8FFF8",
        b"8888888888888FFFFFFFFFFFFFFFFF",
        b"8888F8888FFFFFFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 13,
        b"88FFFFFFFFFFFFFFFFFFFFFFFFFFFF",
        b"888888888888888888888888888888" * 3,
        b"888888888888888888888FF8888888",
        b"8888888888888888FFFFFFFFFFFFFF",
        b"88888888888FFFFFFFFFFFFFFFFFFF",
        b"F8FFFF8FFFFFFFFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 13,
        b"888888888888888888888888888888" * 4,
        b"8888888888888888FFF8FFFFFFFFF8",
        b"888888888888FF8FFFFFFFFFFFFFFF",
        b"8888F888888FFFFFFFFFFFFFFFFFFF",
        b"F8FFFF88FFFFFFFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 13,
        b"888888888888888888888888888888" * 3,
        b"88888888888888888F888FFF888888",
        b"8888888888888888FFFFFFFFFFFFFF",
        b"888888888888FFFFFFFFFFFFFFFFFF",
        b"888FF8888FFFFFFFFFFFFFFFFFFFFF",
        b"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF" * 4,
    )
).translate(bytes.maketrans(b"48F", bytes((4, 8, 16))))


class AirTVCEWidth:
    """Predict a window from draw-independent features and past commits."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.reach = 0.38
        self.width = None

    def choose(self, head, tail, top, gap):
        if not (
            0 <= head <= 1.001
            and 0 <= tail <= 1.101
            and 0 <= top <= 1.001
            and -0.001 <= gap <= 1.001
        ):
            self.width = None
            return None
        # The head-aware confidence adjustment can put tail above one.
        cell = min(19, int(head * 20)) * 20 + min(19, int(tail * 20))
        score = bisect_right(_SCORE_EDGES, 0.6 * top + 0.4 * gap)
        index = (cell * 6 + score) * 5 + min(4, int(self.reach * 5))
        self.width = _WIDTHS[index]
        return self.width

    def commit(self, length):
        # A full W4 cannot tell us whether position eight was reachable.
        if self.width is not None and (self.width >= 8 or length < 4):
            self.reach += 0.24 * (int(length >= 8) - self.reach)
        self.width = None
