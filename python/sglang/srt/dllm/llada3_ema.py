"""EMA continuous-prefix policy for llada3.

Create a controller for each B32 response block. EMA tracks confidence and
stability; committed IDs always come from the current proposal, including
sampled proposals. The bundled risk model was calibrated on greedy proposals;
its sampling-mode estimates have not been recalibrated and do not imply
quality parity with AR or ordinary threshold decoding on a new checkpoint.
"""

import math
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class Config:
    mask_id: int
    cap: int = 32
    base_threshold: float = 0.95
    raw_floor: float = 0.90
    ema_floor: float = 0.90
    fast_decay: float = 0.50
    slow_decay: float = 0.85
    min_streak: int = 1
    max_confidence_drop: float = 0.02
    risk_limit: float = 0.03

    def __post_init__(self):
        if not 1 <= self.cap <= 32:
            raise ValueError("cap must be in 1..32")
        if not (0 <= self.raw_floor <= self.ema_floor <= self.base_threshold <= 1):
            raise ValueError("invalid gates")
        if not all(0 <= x < 1 for x in [self.fast_decay, self.slow_decay]):
            raise ValueError("invalid EMA decays")
        if (
            self.min_streak < 1
            or not 0 <= self.risk_limit <= 1
            or self.max_confidence_drop < 0
        ):
            raise ValueError("invalid stability/risk settings")


class EMAPrefix:
    """Track proposal stability within one block, optionally recording decisions."""

    def __init__(
        self,
        config: Config,
        risk_model: Optional[Callable] = None,
        *,
        record_trace=False,
    ):
        self.cfg = config
        self.risk_model = risk_model
        self.record_trace = record_trace
        self.states = {}
        self.version = -1
        self.expected_frontier = None
        self.trace = []

    def step(self, ids, confidence, active_positions, *, context_version):
        """Choose a prefix from the current greedy proposals and probabilities.

        The caller must commit each returned position before the next forward.
        A new context version prevents repeated observations of stale logits.
        """
        cfg = self.cfg
        if len(ids) != 32 or len(confidence) != 32:
            raise ValueError("one native 32-token block required")
        positions = list(active_positions)
        if (
            not positions
            or positions != list(range(positions[0], positions[-1] + 1))
            or not 0 <= positions[0] <= positions[-1] < 32
        ):
            raise ValueError("active positions must form a contiguous frontier")
        if (
            self.expected_frontier is not None
            and positions[0] != self.expected_frontier
        ):
            raise ValueError(
                "previous decision must be committed without holes or remasking"
            )
        if context_version <= self.version:
            raise ValueError("EMA updates require a distinct progressing model forward")
        if any(
            not math.isfinite(confidence[i]) or not 0 <= confidence[i] <= 1
            for i in positions
        ):
            raise ValueError("invalid probabilities")
        if ids[positions[0]] == cfg.mask_id:
            raise ValueError("MASK at the frontier cannot be committed")

        self.version = context_version
        for i in positions:
            c = confidence[i]
            old = self.states.get(i)
            if old is None or old["id"] != ids[i]:
                state = dict(
                    id=ids[i],
                    fast=c,
                    slow=c,
                    streak=1,
                    previous=c,
                    switch=old is not None,
                    drop=0.0,
                )
            else:
                state = dict(
                    id=ids[i],
                    fast=cfg.fast_decay * old["fast"] + (1 - cfg.fast_decay) * c,
                    slow=cfg.slow_decay * old["slow"] + (1 - cfg.slow_decay) * c,
                    streak=old["streak"] + 1,
                    previous=c,
                    switch=False,
                    drop=old["previous"] - c,
                )
            self.states[i] = state

        raw_prefix = 0
        for i in positions[: cfg.cap]:
            if ids[i] == cfg.mask_id or confidence[i] <= cfg.base_threshold:
                break
            raw_prefix += 1
        base_count = max(1, raw_prefix)
        count = base_count
        risks = []

        def eligible(i):
            s = self.states[i]
            return ids[i] != cfg.mask_id and (
                confidence[i] > cfg.base_threshold
                or (
                    confidence[i] >= cfg.raw_floor
                    and s["streak"] >= cfg.min_streak
                    and min(s["fast"], s["slow"]) >= cfg.ema_floor
                    and s["drop"] <= cfg.max_confidence_drop
                )
            )

        # A forced weak frontier cannot be used as permission to skip over it.
        if self.risk_model is not None and all(
            eligible(i) for i in positions[:base_count]
        ):
            for k in range(base_count + 1, min(cfg.cap, len(positions)) + 1):
                if not eligible(positions[k - 1]):
                    break
                prefix = positions[:k]
                states = [self.states[i] for i in prefix]
                features = dict(
                    length=k / 32,
                    extension=(k - base_count) / 32,
                    min_current=min(confidence[i] for i in prefix),
                    mean_current=sum(confidence[i] for i in prefix) / k,
                    min_fast=min(s["fast"] for s in states),
                    min_slow=min(s["slow"] for s in states),
                    max_ema_gap=max(abs(s["fast"] - s["slow"]) for s in states),
                    min_streak=min(s["streak"] for s in states),
                    max_drop=max(s["drop"] for s in states),
                    relaxed_fraction=sum(
                        confidence[i] <= cfg.base_threshold for i in prefix
                    )
                    / k,
                    frontier_confidence=confidence[positions[0]],
                    uncertainty_sum=sum(1 - confidence[i] for i in prefix),
                )
                risk = float(self.risk_model(features))
                if not math.isfinite(risk) or not 0 <= risk <= 1:
                    raise ValueError("risk model must return a finite score in [0,1]")
                if self.record_trace:
                    risks.append(dict(count=k, features=features, risk=risk))
                if risk > cfg.risk_limit:
                    break
                count = k

        chosen = positions[:count]
        assert chosen == list(range(positions[0], positions[0] + count)) and count <= 32
        self.expected_frontier = chosen[-1] + 1
        event = dict(
            context_version=context_version,
            positions=chosen,
            ids=[ids[i] for i in chosen],
            baseline_count=base_count,
            adaptive_added=count - base_count,
            forced_frontier=raw_prefix == 0 and count == 1,
            risk_evaluations=risks,
            observations=(
                [
                    dict(position=i, confidence=confidence[i], **self.states[i])
                    for i in positions
                ]
                if self.record_trace
                else []
            ),
        )
        if self.record_trace:
            self.trace.append(event)
        return event


FEATURES = [
    "length",
    "extension",
    "min_current",
    "mean_current",
    "min_fast",
    "min_slow",
    "max_ema_gap",
    "min_streak",
    "max_drop",
    "relaxed_fraction",
    "frontier_confidence",
    "uncertainty_sum",
]


# Frozen EMA risk parameters (sha256
# 7e253efdc0e290d909ac4dc07b1f78e635b0e8bef5e652073dde04399ca9ec16).
_RISK = {
    "features": [
        "length",
        "extension",
        "min_current",
        "mean_current",
        "min_fast",
        "min_slow",
        "max_ema_gap",
        "min_streak",
        "max_drop",
        "relaxed_fraction",
        "frontier_confidence",
        "uncertainty_sum",
    ],
    "fit": {
        "mean": [
            0.18561991869918698,
            0.12179878048780488,
            0.6995578915728786,
            0.847645328492643,
            0.6474014050169894,
            0.5345258147487189,
            0.18782501336784777,
            2.5056910569105693,
            -0.007762807135174914,
            0.6356474232765478,
            0.912412959676448,
            1.0246955812583125,
        ],
        "scale": [
            0.10446684885526808,
            0.08983656489883043,
            0.24164361949070934,
            0.12713057318969975,
            0.2270286191613406,
            0.22581110356110204,
            0.12113204502301574,
            1.5709404160352638,
            0.07518822359534527,
            0.2950226137378053,
            0.1160086112248497,
            1.1718932713590764,
        ],
        "weights": [
            -6.826849698512552,
            1.0170246240159915,
            0.3598181090289891,
            -2.1244629165325484,
            -3.274537709908427,
            3.5740709755953817,
            -1.5236552708155402,
            -0.12355608052282599,
            -1.6539303523588862,
            0.07051601078522028,
            -0.8670718812364343,
            0.2955749836682378,
            -1.39446946774249,
        ],
        "n": 615,
        "positive": 14,
        "loss": 41.62419906744586,
    },
    "calibration": {
        "mean": [-6.8540013456581415],
        "scale": [3.0750895261993625],
        "weights": [-5.120615222083129, 1.6685413206629107],
        "n": 588,
        "positive": 11,
        "loss": 44.4749862041768,
    },
    "calibration_n": 588,
    "calibration_positive": 11,
    "calibration_degenerate": False,
    "label": "same-state base continuation correct AND expanded continuation wrong",
    "training_questions": 256,
    "calibration_questions": 256,
}


def _logit(model, features):
    standardized = (
        (value - mean) / scale
        for value, mean, scale in zip(
            features, model["mean"], model["scale"], strict=True
        )
    )
    weights = model["weights"]
    return weights[0] + sum(
        value * weight for value, weight in zip(standardized, weights[1:], strict=True)
    )


def load_risk():
    """Load the exact recipe artifact and preserve its frozen feature order."""
    model = _RISK
    if model["features"] != FEATURES:
        raise ValueError("Unexpected llada3 EMA risk feature order")

    def predict(features):
        logit = _logit(model["fit"], [features[name] for name in FEATURES])
        if model.get("calibration"):
            logit = _logit(model["calibration"], [logit])
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))

    return predict
