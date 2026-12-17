# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""GPU budget, wall-time admission and heuristic pruning ledger for the conditional Track S (standard library only).

The numbers mirror ``exploration_space.yaml`` (``resources`` and ``stages.E3``): an 18 GPU-h target, a 22 GPU-h hard
cap, and a 2.5 GPU-h replay reserve that no pre-replay run may consume. A configuration is admitted only if its
90th-percentile cost estimate fits both the remaining pre-replay budget and the remaining wall time scaled by the
GPU share. ``HEURISTIC_PRUNED`` is a resource decision; it does not mean the arm was scientifically disproven.
"""

from __future__ import annotations

import copy
import json
import math
import os

TARGET_GPU_H = 18.0
HARD_GPU_H = 22.0
REPLAY_RESERVE_GPU_H = 2.5
CAP_K_S = 6
MAX_FULL_5FOLD_ARMS = 2
OOM_BATCH_HALVING_RETRIES = 1
DEFAULT_BACKSTOP_ISO = "2026-12-17T02:00:00+09:00"
HEURISTIC_PRUNED = "HEURISTIC_PRUNED"
R1_BF1_DROP = 0.05
R1_STALL_CHECKS = 4
LEDGER_SCHEMA = "tb_1_19_scheduler_ledger_v1"
RUN_KINDS = ("train", "profile")
RUN_STATUSES = ("PASSED", "FAILED", "FUTILITY_PRUNED", HEURISTIC_PRUNED, "SAFETY_PRUNED", "TIMEOUT", "INVALID")


def _finite_nonneg(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return float(value)


def available_pre_replay_budget(spent_gpu_h, *, hard_cap_gpu_h=HARD_GPU_H,
                                reserve_gpu_h=REPLAY_RESERVE_GPU_H) -> float:
    """GPU-h still open to pre-replay runs: ``max(0, hard - spent - reserve)``. The reserve cannot be lowered."""
    spent = _finite_nonneg("spent_gpu_h", spent_gpu_h)
    hard = _finite_nonneg("hard_cap_gpu_h", hard_cap_gpu_h)
    reserve = _finite_nonneg("reserve_gpu_h", reserve_gpu_h)
    if reserve < REPLAY_RESERVE_GPU_H:
        raise ValueError(f"reserve_gpu_h {reserve} is below the unbreachable replay reserve {REPLAY_RESERVE_GPU_H}")
    return max(0.0, hard - spent - reserve)


def time_aware_admission(estimated_gpu_h_90, spent_gpu_h, wall_rem_h, gpu_share=1.0, *,
                         hard_cap_gpu_h=HARD_GPU_H, reserve_gpu_h=REPLAY_RESERVE_GPU_H) -> dict:
    """Admit iff ``t90 <= min(hard - spent - reserve, wall_rem x gpu_share)``. Malformed inputs raise ValueError."""
    estimate = _finite_nonneg("estimated_gpu_h_90", estimated_gpu_h_90)
    wall = _finite_nonneg("wall_rem_h", wall_rem_h)
    share = _finite_nonneg("gpu_share", gpu_share)
    if not 0.0 < share <= 1.0:
        raise ValueError(f"gpu_share must be in (0, 1], got {gpu_share!r}")
    budget_ceiling = available_pre_replay_budget(spent_gpu_h, hard_cap_gpu_h=hard_cap_gpu_h,
                                                 reserve_gpu_h=reserve_gpu_h)
    wall_ceiling = wall * share
    ceiling = min(budget_ceiling, wall_ceiling)
    reasons = []
    if round(estimate - budget_ceiling, 12) > 0:
        reasons.append("estimate_exceeds_pre_replay_budget")
    if round(estimate - wall_ceiling, 12) > 0:
        reasons.append("estimate_exceeds_wall_time_x_gpu_share")
    admitted = not reasons
    # An admitted run leaves at least the reserve; a rejected run spends nothing.
    protected = (not admitted) or round(float(spent_gpu_h) + estimate + float(reserve_gpu_h)
                                        - float(hard_cap_gpu_h), 12) <= 0
    return {"admitted": admitted, "ceiling_gpu_h": ceiling, "budget_ceiling_gpu_h": budget_ceiling,
            "wall_ceiling_gpu_h": wall_ceiling, "reserve_gpu_h": float(reserve_gpu_h),
            "reserve_protected": bool(protected), "reasons": reasons}


def check_r1_heuristic_prune(bf1_r1, bf1_s0, val_bf1_history=()) -> dict:
    """Rung R1 resource pruning: drop if ``BF1 < S0 - 0.05`` or no gain over the last four validation checks.

    "No gain" means none of the last three checks exceeds the first check of the four-check window. A non-finite
    ``bf1_r1`` (diverged run) is pruned; a non-finite ``bf1_s0`` or history value raises ValueError.
    """
    if not isinstance(bf1_s0, (int, float)) or not math.isfinite(bf1_s0):
        raise ValueError(f"bf1_s0 must be finite, got {bf1_s0!r}")
    history = [float(v) for v in val_bf1_history]
    if not all(math.isfinite(v) for v in history):
        raise ValueError("val_bf1_history must contain finite values only")
    reasons = []
    if not isinstance(bf1_r1, (int, float)) or not math.isfinite(bf1_r1):
        reasons.append("bf1_r1_not_finite")
    elif round(float(bf1_r1) - (float(bf1_s0) - R1_BF1_DROP), 12) < 0:
        reasons.append("bf1_below_s0_minus_0.05")
    max_gain = None
    if len(history) >= R1_STALL_CHECKS:
        window = history[-R1_STALL_CHECKS:]
        max_gain = round(max(window[1:]) - window[0], 12)
        if max_gain <= 0:
            reasons.append("zero_gain_over_4_checks")
    pruned = bool(reasons)
    return {"pruned": pruned, "label": HEURISTIC_PRUNED if pruned else None, "reasons": reasons,
            "max_gain_last_4_checks": max_gain,
            "note": "resource heuristic, not a scientific rejection" if pruned else ""}


def reserve_is_breached(pre_replay_spent_gpu_h, total_spent_gpu_h=None) -> bool:
    """True when the pre-replay spend leaves less than the replay reserve under the hard cap, or the total spend
    exceeds the hard cap."""
    pre = float(pre_replay_spent_gpu_h)
    total = pre if total_spent_gpu_h is None else float(total_spent_gpu_h)
    return bool(round(HARD_GPU_H - pre, 12) < REPLAY_RESERVE_GPU_H or round(total - HARD_GPU_H, 12) > 0)


def _validate_state(state: dict, *, allow_breach: bool = False) -> None:
    """Structural checks always; the caps (reserve, hard cap, ``K_S``, full five-fold arms) unless
    ``allow_breach``. A breach is only ever accepted to keep the accounting of GPU-h that were really spent
    (``record_actual_spend``); the stored ``reserve_breached`` flag must then agree with the recorded numbers."""
    pre, replay = float(state["pre_replay_spent_gpu_h"]), float(state["replay_spent_gpu_h"])
    if state.get("schema") != LEDGER_SCHEMA:
        raise ValueError(f"unknown scheduler ledger schema {state.get('schema')!r}")
    if min(pre, replay) < 0 or not (math.isfinite(pre) and math.isfinite(replay)):
        raise ValueError("ledger GPU-h totals must be finite and non-negative")
    if round(sum(float(r["gpu_h"]) for r in state["runs"]) - (pre + replay), 9) != 0:
        raise ValueError("ledger totals do not match the sum of recorded runs")
    if len(state["configs"]) != len(set(state["configs"])):
        raise ValueError("ledger configs contain duplicates")
    if not 0 <= int(state["oom_batch_halving_retries"]) <= OOM_BATCH_HALVING_RETRIES:
        raise ValueError(f"oom_batch_halving_retries exceeds {OOM_BATCH_HALVING_RETRIES}")
    breached = reserve_is_breached(pre, pre + replay)
    if allow_breach:
        if state.get("reserve_breached", False) is not breached:
            raise ValueError("ledger reserve_breached flag does not match the recorded spend")
        return
    if state.get("reserve_breached", False) is not False:
        raise ValueError("the replay reserve is breached: no further run may be recorded as admitted")
    if round(pre - (HARD_GPU_H - REPLAY_RESERVE_GPU_H), 12) > 0:
        raise ValueError(f"pre-replay spend {pre:.4f} GPU-h breaches the replay reserve "
                         f"(limit {HARD_GPU_H - REPLAY_RESERVE_GPU_H} GPU-h)")
    if round(pre + replay - HARD_GPU_H, 12) > 0:
        raise ValueError(f"total spend {pre + replay:.4f} GPU-h exceeds the hard cap {HARD_GPU_H} GPU-h")
    if len(state["configs"]) > CAP_K_S:
        raise ValueError(f"total_configs_run {len(state['configs'])} exceeds K_S = {CAP_K_S}")
    if len(set(state["full_5fold_arms"])) > MAX_FULL_5FOLD_ARMS:
        raise ValueError(f"full_5fold_arms exceeds {MAX_FULL_5FOLD_ARMS}")


class SchedulerLedger:
    """Deterministic JSON ledger of Track S GPU spend. Every update is validated before it is committed."""

    def __init__(self, path=None, state=None):
        self.path = os.fspath(path) if path is not None else None
        self.state = copy.deepcopy(state) if state is not None else {
            "schema": LEDGER_SCHEMA, "pre_replay_spent_gpu_h": 0.0, "replay_spent_gpu_h": 0.0, "configs": [],
            "full_5fold_arms": [], "oom_batch_halving_retries": 0, "runs": [], "oom_events": [],
            "reserve_breached": False}
        # a ledger that honestly recorded a breach still loads; it then refuses every further admitted run
        _validate_state(self.state, allow_breach=(self.state.get("reserve_breached") is True
                                                  or bool(self.state.get("cap_breaches"))))

    @classmethod
    def load(cls, path) -> "SchedulerLedger":
        """Load ``path`` if it exists, else start an empty ledger bound to ``path``."""
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                return cls(path, json.load(handle))
        return cls(path)

    @property
    def spent_gpu_h(self) -> float:
        return float(self.state["pre_replay_spent_gpu_h"]) + float(self.state["replay_spent_gpu_h"])

    @property
    def total_configs_run(self) -> int:
        return len(self.state["configs"])

    @property
    def full_5fold_arms(self) -> int:
        return len(self.state["full_5fold_arms"])

    def remaining_pre_replay_gpu_h(self) -> float:
        return max(0.0, HARD_GPU_H - REPLAY_RESERVE_GPU_H - float(self.state["pre_replay_spent_gpu_h"]))

    def to_json(self) -> str:
        return json.dumps(self.state, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"

    def save(self) -> None:
        if self.path is None:
            return
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(self.to_json())
        os.replace(tmp, self.path)

    @property
    def reserve_breached(self) -> bool:
        return self.state.get("reserve_breached") is True

    @property
    def profiling_gpu_h(self) -> float:
        return float(sum(float(r["gpu_h"]) for r in self.state["runs"] if r.get("kind") == "profile"))

    def _commit(self, new_state: dict, *, allow_breach: bool = False) -> None:
        _validate_state(new_state, allow_breach=allow_breach)
        self.state = new_state
        self.save()

    def _apply_run(self, config_id, gpu_h, kind, status, full_5fold, replay, note) -> tuple:
        if not isinstance(config_id, str) or not config_id:
            raise ValueError("config_id must be a non-empty string")
        if kind not in RUN_KINDS:
            raise ValueError(f"kind must be one of {RUN_KINDS}, got {kind!r}")
        if status not in RUN_STATUSES:
            raise ValueError(f"status must be one of {RUN_STATUSES}, got {status!r}")
        if kind == "profile" and (replay or full_5fold):
            raise ValueError("a profiling run is pre-replay spend and never a full five-fold arm")
        cost = _finite_nonneg("gpu_h", gpu_h)
        new = copy.deepcopy(self.state)
        new.setdefault("reserve_breached", False)
        new["replay_spent_gpu_h" if replay else "pre_replay_spent_gpu_h"] += cost
        if kind == "train" and not replay:
            if config_id not in new["configs"]:
                new["configs"].append(config_id)
            if full_5fold and config_id not in new["full_5fold_arms"]:
                new["full_5fold_arms"].append(config_id)
        run = {"config_id": config_id, "gpu_h": cost, "kind": kind, "status": status,
               "full_5fold": bool(full_5fold), "replay": bool(replay), "note": str(note)}
        new["runs"].append(run)
        return new, run

    def record_run(self, config_id: str, gpu_h, *, kind: str = "train", status: str = "PASSED",
                   full_5fold: bool = False, replay: bool = False, force_persist: bool = False,
                   note: str = "") -> dict:
        """Append one finished run. Raises ValueError (ledger unchanged) if any cap would be breached.

        ``kind="profile"`` books a profiling run: its ``gpu_h`` counts as pre-replay spend and appears in
        ``runs``, but it is not a configuration (``K_S``) and not a full five-fold arm. ``force_persist=True``
        books GPU-h that were really spent even when that breaches a cap (see ``record_actual_spend``).
        """
        new, run = self._apply_run(config_id, gpu_h, kind, status, full_5fold, replay, note)
        if force_persist:
            new["reserve_breached"] = reserve_is_breached(new["pre_replay_spent_gpu_h"],
                                                          new["pre_replay_spent_gpu_h"] + new["replay_spent_gpu_h"])
            caps = []
            if len(new["configs"]) > CAP_K_S:
                caps.append("K_S")
            if len(set(new["full_5fold_arms"])) > MAX_FULL_5FOLD_ARMS:
                caps.append("full_5fold_arms")
            if caps:
                new["cap_breaches"] = sorted(set(new.get("cap_breaches", [])) | set(caps))
            run["forced"] = True
            self._commit(new, allow_breach=True)
        else:
            self._commit(new)
        return run

    def record_actual_spend(self, config_id: str, gpu_h, *, kind: str = "train", status: str = "FAILED",
                            full_5fold: bool = False, note: str = "") -> dict:
        """Persist GPU-h that were really spent (for example by a failed or timed-out run), whatever the caps.

        The spend is always written to the ledger file. If it leaves less than the replay reserve
        (``round(HARD_GPU_H - pre_replay_spent, 12) < REPLAY_RESERVE_GPU_H``) the ledger sets
        ``reserve_breached = True`` and from then on ``record_run`` refuses every further admitted run and the
        freeze refuses to build a bundle. Spend is never dropped to keep the ledger inside its caps.
        """
        return self.record_run(config_id, gpu_h, kind=kind, status=status, full_5fold=full_5fold,
                               force_persist=True, note=note)

    def record_oom(self, config_id: str, batch_size: int) -> dict:
        """One OOM recovery in total: the first OOM halves the batch and retries; any later OOM aborts the run."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        new = copy.deepcopy(self.state)
        can_retry = new["oom_batch_halving_retries"] < OOM_BATCH_HALVING_RETRIES and batch_size >= 2
        if can_retry:
            new["oom_batch_halving_retries"] += 1
            event = {"config_id": config_id, "action": "RETRY_HALVED_BATCH", "batch_size": batch_size // 2,
                     "status": "RUNNING"}
        else:
            event = {"config_id": config_id, "action": "ABORT", "batch_size": batch_size, "status": "FAILED"}
        new.setdefault("oom_events", []).append(event)
        self._commit(new)
        return event
