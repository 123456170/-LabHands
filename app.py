"""LabHands - Failure-aware robotic liquid handling with vision-verified pipetting.

Single-file Streamlit demo. A simulated 2-link arm runs a serial-dilution protocol on a
96-well plate. Every action is verified by a simulated camera (tip presence, aspiration
level, well level). Faults (missing tip, bubble, spill) are injected stochastically or on
demand; the anomaly detector triggers retries; an independent safety watchdog enforces a
force limit with e-stop. A no-vision baseline shows why semantic feedback matters.

Pipeline: Protocol file -> Labware pose estimator -> Step executor -> Vision check
          -> Anomaly detector -> Run reporter.

Run:  streamlit run app.py   (no API keys, fully offline, CPU only)
"""
from __future__ import annotations

import io
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import streamlit as st

REQUIREMENTS_TEXT = "streamlit\nnumpy\npandas\nmatplotlib\n"

# ----------------------------------------------------------------------------------
# Bench geometry (top-down view, arbitrary bench units)
# ----------------------------------------------------------------------------------
PLATE_ROWS, PLATE_COLS = 8, 12
BASE = np.array([52.0, 56.0])
L1, L2 = 40.0, 38.0
RES_XY = (15.0, 15.5)
WASTE_XY = (15.0, 5.0)
ROW_LETTERS = "ABCDEFGH"

STATUS_EDGE = {"unused": "#2a3038", "pending": "#5b6472", "ok": "#2ecc71",
               "fail": "#e74c3c", "ruined": "#e67e22"}
PHASE_LABEL = {
    "start": "Loading protocol", "to_rack": "Moving to tip rack", "pick": "Picking tip",
    "rack_check": "Vision: tip presence check", "to_src": "Moving to source",
    "aspirate": "Aspirating", "asp_check": "Vision: aspiration level check",
    "to_dst": "Moving to destination", "dispense": "Dispensing",
    "disp_check": "Vision: well level check", "to_waste": "Moving to waste",
    "drop": "Dropping tip", "recover_src": "Recovery: returning liquid",
    "recover_disp": "Recovery: re-dispense to source",
    "dispense_fix": "Recovery: dispense retained droplet", "done": "Run complete",
}


def well_xy(r: int, c: int) -> tuple[float, float]:
    return 32.0 + 5.0 * c, 41.0 - 5.0 * r


def rack_xy(slot: int) -> tuple[float, float]:
    return 5.0 + 3.2 * (slot % 8), 44.0 - 3.2 * (slot // 8)


def well_name(r: int, c: int) -> str:
    return f"{ROW_LETTERS[r]}{c + 1}"


def fmt_clock(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m:02d}:{s:02d}"


def fmt_pct(x: float) -> str:
    return "—" if not np.isfinite(x) else f"{x * 100:.0f}%"


# ----------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------
@dataclass
class Config:
    rows: int = 4
    cols: int = 12
    transfer_uL: float = 100.0
    sigma_uL: float = 2.0
    tol_uL: float = 6.0
    p_missing: float = 0.04
    p_bubble: float = 0.05
    p_spill: float = 0.04
    vision: bool = True
    auto_retry: bool = True
    max_retries: int = 3
    scripted_faults: bool = True
    seed: int = 7
    dt: float = 0.2
    vmax: float = 30.0
    force_limit: float = 25.0

    @property
    def diluent_uL(self) -> float:
        return self.transfer_uL

    @property
    def stock_uL(self) -> float:
        return 2.0 * self.transfer_uL


# ----------------------------------------------------------------------------------
# Simulation engine (deterministic, render-free core)
# ----------------------------------------------------------------------------------
class LabHandsSim:
    """Finite-state robot + vision + anomaly + safety simulation of a dilution protocol."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.steps: list[dict[str, Any]] = self._build_steps()
        self.vol = np.zeros((PLATE_ROWS, PLATE_COLS))
        self.status: np.ndarray = np.full((PLATE_ROWS, PLATE_COLS), "unused", dtype=object)
        for r in range(cfg.rows):
            self.vol[r, 0] = cfg.stock_uL
            self.status[r, 0] = "ok"
            for c in range(1, cfg.cols):
                self.status[r, c] = "pending"
        self.step_idx = 0
        self.phase = "start"
        self.timer = 0
        self.arm = np.array([52.0, 50.0])
        self.tip = False
        self.tip_slot = 0
        self.asp = 0.0
        self.retained = 0.0
        self.bubble = False
        self.spill = False
        self.attempts = 0
        self.step_retried = False
        self.step_faults: set[str] = set()
        self.uL_override: Optional[float] = None
        self.dst_expected = 0.0
        self.src_expected = 0.0
        self.after_drop = "advance"
        self.t = 0.0
        self.done_ops = 0
        self.transfer_count = 0
        self.injected = 0
        self.detected = 0
        self.retry_steps = 0
        self.retry_events = 0
        self.recoveries = 0
        self.finished_vols: list[float] = []
        self.errors: list[float] = []
        self.spills: list[tuple[float, float]] = []
        self.events: deque = deque(maxlen=600)
        self.taxonomy = {k: [0, 0, 0] for k in ("missing_tip", "bubble", "spill")}
        self.force = 8.0
        self.estop = False
        self.dropout = 0
        self.forced = {"missing": False, "bubble": False, "spill": False, "spike": False}
        self.completed = False
        self.cam: dict[str, Any] = {"mode": "idle", "label": "Standby", "fill": 0.0,
                                    "bubble": False, "verdict": None, "tip": False}
        self._log("INFO", f"Protocol loaded: serial dilution {cfg.rows}x{cfg.cols}, "
                          f"{len(self.steps)} steps, {cfg.transfer_uL:.0f} uL transfers.")
        self._log("OK", f"Labware pose estimator: plate, tip rack, reservoir, waste localised "
                        f"(seed={cfg.seed}).")

    def _build_steps(self) -> list[dict[str, Any]]:
        steps: list[dict[str, Any]] = []
        for r in range(self.cfg.rows):
            for c in range(1, self.cfg.cols):
                steps.append(dict(kind="diluent", row=r, src="RES", dst=(r, c),
                                  uL=self.cfg.diluent_uL, new_tip=(c == 1)))
            for c in range(self.cfg.cols - 1):
                steps.append(dict(kind="transfer", row=r, src=(r, c), dst=(r, c + 1),
                                  uL=self.cfg.transfer_uL, new_tip=True))
            steps.append(dict(kind="discard", row=r, src=(r, self.cfg.cols - 1),
                              dst="WASTE", uL=self.cfg.transfer_uL, new_tip=False))
        return steps

    def step_desc(self, step: dict[str, Any]) -> str:
        src = "reservoir" if step["src"] == "RES" else well_name(*step["src"])
        dst = "waste" if step["dst"] == "WASTE" else well_name(*step["dst"])
        verb = {"diluent": "Add diluent", "transfer": "Transfer", "discard": "Discard"}[step["kind"]]
        return f"{verb} {step['uL']:.0f} uL: {src} -> {dst}"

    def _log(self, level: str, msg: str) -> None:
        icon = {"INFO": "ℹ️", "OK": "✅", "WARN": "⚠️", "RETRY": "🔁",
                "STOP": "🛑", "DONE": "🏁", "SAFE": "🦺"}[level]
        self.events.append((self.t, icon, msg))

    def _fault(self, kind: str, scripted: bool = False) -> bool:
        forced = self.forced[kind]
        self.forced[kind] = False
        p = {"missing": self.cfg.p_missing, "bubble": self.cfg.p_bubble,
             "spill": self.cfg.p_spill}[kind]
        hit = bool(forced or (scripted and self.cfg.scripted_faults) or self.rng.random() < p)
        if hit:
            self.injected += 1
            key = "missing_tip" if kind == "missing" else kind
            self.taxonomy[key][0] += 1
            self.step_faults.add(key)
        return hit

    def _detect(self, kind: Optional[str]) -> bool:
        if not self.cfg.vision or self.dropout > 0:
            return False
        ok = self.rng.random() < 0.97
        if ok and kind is not None:
            self.detected += 1
            self.taxonomy[kind][1] += 1
        return ok

    def _can_retry(self) -> bool:
        return self.cfg.auto_retry and self.attempts < self.cfg.max_retries

    def _begin_retry(self, msg: str) -> None:
        if not self.step_retried:
            self.retry_steps += 1
        self.step_retried = True
        self.attempts += 1
        self.retry_events += 1
        self._log("RETRY", msg)

    def _move(self, target: tuple[float, float]) -> bool:
        tgt = np.asarray(target, dtype=float)
        d = tgt - self.arm
        dist = float(np.linalg.norm(d))
        step = self.cfg.vmax * self.cfg.dt
        if dist <= step:
            self.arm = tgt
            return True
        self.arm = self.arm + d / dist * step
        return False

    def _src_xy(self, step) -> tuple[float, float]:
        return RES_XY if step["src"] == "RES" else well_xy(*step["src"])

    def _dst_xy(self, step) -> tuple[float, float]:
        return WASTE_XY if step["dst"] == "WASTE" else well_xy(*step["dst"])

    def _target(self, step) -> tuple[float, float]:
        return {"to_rack": rack_xy(self.tip_slot), "to_src": self._src_xy(step),
                "recover_src": self._src_xy(step), "to_dst": self._dst_xy(step),
                "to_waste": WASTE_XY}[self.phase]

    def _set_cam(self, mode: str, label: str, fill: float, bubble: bool = False,
                 verdict: Optional[bool] = None, tip: bool = False) -> None:
        self.cam = dict(mode=mode, label=label, fill=float(fill), bubble=bubble,
                        verdict=verdict, tip=tip)

    def _next_step(self) -> None:
        step = self.steps[self.step_idx]
        self.uL_override = None
        self.attempts = 0
        self.step_retried = False
        self.step_faults = set()
        self.bubble = self.spill = False
        uL = step["uL"]
        if step["dst"] == "WASTE":
            self.src_expected = self.vol[step["src"]] - uL
            self.dst_expected = 0.0
        else:
            self.dst_expected = self.vol[step["dst"]] + uL
            self.src_expected = 0.0
        self._log("INFO", f"Step {self.step_idx + 1}/{len(self.steps)}: {self.step_desc(step)}")
        if step["new_tip"] and self.tip:
            self.phase, self.after_drop = "to_waste", "rack"
        elif step["new_tip"] or not self.tip:
            self.phase = "to_rack"
        else:
            self.phase = "to_src"

    def _advance(self, failed: bool = False) -> None:
        step = self.steps[self.step_idx]
        if failed:
            tgt = step["src"] if step["dst"] == "WASTE" else step["dst"]
            if isinstance(tgt, tuple):
                self.status[tgt] = "ruined"
        self.done_ops += 1
        if step["kind"] == "transfer":
            self.transfer_count += 1
        if step["kind"] == "discard":
            r = step["row"]
            self.finished_vols.extend(float(v) for v in self.vol[r, : self.cfg.cols])
        self.step_idx += 1
        if self.step_idx >= len(self.steps):
            self._finish()
        else:
            self._next_step()

    def _finish(self) -> None:
        self.completed = True
        self.phase = "done"
        m = self.metrics()
        self._log("DONE", f"Run complete in {fmt_clock(self.t)} | CV {m['cv']:.2f}% | "
                          f"recall {fmt_pct(m['recall'])} | retry success "
                          f"{fmt_pct(m['retry_success'])} | {m['throughput']:.1f} ops/min.")
        self._set_cam("done", "Run complete", 0.0, verdict=True)

    def _do_pick(self, step) -> None:
        scripted = (step["kind"] == "transfer" and self.transfer_count == 0 and self.attempts == 0)
        missing = self._fault("missing", scripted)
        self.tip = not missing
        self.tip_slot += 1
        self._set_cam("tip", f"Tip rack cam - slot {self.tip_slot}", 0.0,
                      verdict=None, tip=self.tip)
        self.phase, self.timer = "rack_check", 1

    def _do_rack_check(self, step) -> None:
        if not self.tip:
            if self._detect("missing_tip"):
                self._set_cam("tip", "Tip rack cam", 0.0, verdict=False, tip=False)
                self._log("WARN", "Vision: NO TIP on gripper - pick failed (empty slot).")
                if self._can_retry():
                    self._begin_retry("Anomaly detector: retrying tip pick at next slot.")
                    self.phase = "to_rack"
                else:
                    self._log("STOP", "Retries exhausted - step aborted, well flagged.")
                    self._advance(failed=True)
                return
            self._set_cam("tip", "Tip rack cam (no verify)", 0.0, verdict=None, tip=False)
        else:
            self._set_cam("tip", "Tip rack cam", 0.0, verdict=True, tip=True)
            if self.attempts > 0:
                self._log("OK", f"Recovery verified: tip seated (slot {self.tip_slot}).")
        self.phase = "to_src"

    def _do_aspirate(self, step) -> None:
        uL = self.uL_override if self.uL_override is not None else step["uL"]
        scripted = (step["kind"] == "transfer" and self.transfer_count == 2 and self.attempts == 0)
        self.bubble = self._fault("bubble", scripted)
        want = max(0.0, uL + float(self.rng.normal(0.0, self.cfg.sigma_uL)))
        avail = float("inf") if step["src"] == "RES" else float(self.vol[step["src"]])
        self.asp = min(want, avail)
        if self.bubble:
            self.asp *= 0.72
        if not self.tip:
            self.asp = 0.0
        if step["src"] != "RES":
            self.vol[step["src"]] -= self.asp
        self.errors.append(self.asp - uL)
        self._set_cam("tipcam", f"Tip cam - aspirate {self.asp:.1f} / {uL:.0f} uL",
                      self.asp / max(uL, 1e-6), bubble=self.bubble)
        self.phase, self.timer = "asp_check", 1

    def _do_asp_check(self, step) -> None:
        uL = self.uL_override if self.uL_override is not None else step["uL"]
        fail = self.bubble or abs(self.asp - uL) > self.cfg.tol_uL or not self.tip
        if fail:
            kind = "bubble" if self.bubble else ("missing_tip" if not self.tip else None)
            if self._detect(kind):
                why = ("bubble in tip" if self.bubble else
                       "no tip - 0 uL aspirated" if not self.tip else
                       f"level off: {self.asp:.1f} vs {uL:.0f} uL")
                self._set_cam("tipcam", f"Tip cam - {why}", self.asp / max(uL, 1e-6),
                              bubble=self.bubble, verdict=False)
                self._log("WARN", f"Vision FAIL at aspiration: {why}.")
                if self._can_retry():
                    if not self.tip:
                        self._begin_retry("Anomaly detector: fetch a fresh tip and retry.")
                        self.phase = "to_rack"
                    else:
                        self._begin_retry("Anomaly detector: return liquid, re-aspirate.")
                        self.phase = "recover_src"
                else:
                    if step["src"] != "RES":
                        self.vol[step["src"]] += self.asp
                    self.asp = 0.0
                    self._log("STOP", "Retries exhausted - step aborted, well flagged.")
                    self._advance(failed=True)
                return
            self._set_cam("tipcam", f"Tip cam (no verify) {self.asp:.1f} uL",
                          self.asp / max(uL, 1e-6), bubble=self.bubble, verdict=None)
        else:
            self._set_cam("tipcam", f"Tip cam - aspirate {self.asp:.1f} uL",
                        self.asp / max(uL, 1e-6), verdict=True)
        self.phase = "to_dst"

    def _do_dispense(self, step) -> None:
        scripted = (step["kind"] == "transfer" and self.transfer_count == 5 and self.attempts == 0)
        self.spill = self._fault("spill", scripted)
        if self.spill:
            first = 0.70 * self.asp
            deck = min(2.0, 0.10 * self.asp)
            self.retained = self.asp - first - deck
            x, y = self._dst_xy(step)
            self.spills.append((x + 2.2, y - 2.2))
        else:
            first, self.retained = self.asp, 0.0
        if step["dst"] != "WASTE":
            self.vol[step["dst"]] += first
        self.asp = 0.0
        if step["dst"] == "WASTE":
            r, c = step["src"]
            self._set_cam("wellcam", f"Well cam {well_name(r, c)} - remain {self.vol[r, c]:.1f} uL",
                          self.vol[r, c] / max(self.src_expected, 1e-6), verdict=None)
        else:
            r, c = step["dst"]
            self._set_cam("wellcam", f"Well cam {well_name(r, c)} - {self.vol[r, c]:.1f} uL",
                          self.vol[r, c] / max(self.dst_expected, 1e-6), verdict=None)
        self.phase, self.timer = "disp_check", 2

    def _do_disp_check(self, step) -> None:
        noise = float(self.rng.normal(0.0, 1.2))
        if step["dst"] == "WASTE":
            r, c = step["src"]
            actual, exp = float(self.vol[r, c]), self.src_expected
            name = well_name(r, c)
        else:
            r, c = step["dst"]
            actual, exp = float(self.vol[r, c]), self.dst_expected
            name = well_name(r, c)
        fail = self.spill or abs(actual + noise - exp) > self.cfg.tol_uL
        if fail:
            kind = "spill" if self.spill else None
            if self._detect(kind):
                self._set_cam("wellcam", f"Well cam {name} - {actual:.1f} / {exp:.0f} uL",
                              actual / max(exp, 1e-6), verdict=False)
                self._log("WARN", f"Vision FAIL at {name}: {actual:.1f} uL vs expected "
                                  f"{exp:.0f} uL{' (spill)' if self.spill else ''}.")
                if self._can_retry():
                    if self.retained > 1.0:
                        self._begin_retry("Anomaly detector: spill - dispensing retained droplet from tip.")
                        self.phase, self.timer = "dispense_fix", 1
                    else:
                        deficit = max(5.0, exp - actual) if step["dst"] != "WASTE" else max(5.0, actual - exp)
                        self.uL_override = deficit
                        self._begin_retry(f"Anomaly detector: top-up {deficit:.0f} uL with a fresh tip.")
                        self.tip = False
                        self.phase = "to_rack"
                else:
                    if step["dst"] != "WASTE":
                        self.status[step["dst"]] = "fail"
                    self._log("STOP", f"Retries exhausted - {name} flagged FAIL.")
                    self._advance(failed=True)
                return
            if step["dst"] != "WASTE":
                self.status[step["dst"]] = "ok"
            self._set_cam("wellcam", f"Well cam (no verify) {name}", actual / max(exp, 1e-6),
                          verdict=None)
            self._advance()
            return
        tgt = step["src"] if step["dst"] == "WASTE" else step["dst"]
        self.status[tgt] = "ok"
        self._set_cam("wellcam", f"Well cam {name} - {actual:.1f} uL", actual / max(exp, 1e-6),
                      verdict=True)
        if self.step_retried:
            self.recoveries += 1
            for k in self.step_faults:
                self.taxonomy[k][2] += 1
            self._log("OK", f"Recovery verified at {name}: {actual:.1f} uL (PASS).")
        else:
            self._log("OK", f"Vision PASS {name}: {actual:.1f} uL.")
        if step["kind"] == "discard":
            self.phase, self.after_drop = "to_waste", "advance"
        else:
            self._advance()

    def tick(self) -> None:
        if self.completed or self.estop:
            return
        c = self.cfg
        self.t += c.dt
        self.force = float(np.clip(self.force + 0.15 * (8.0 - self.force)
                                   + self.rng.normal(0.0, 0.9), 3.0, 60.0))
        if self.forced["spike"]:
            self.force = 42.0
            self.forced["spike"] = False
        if self.dropout > 0:
            self.dropout -= 1
        if self.force > c.force_limit:
            self.estop = True
            self._log("STOP", f"SAFETY WATCHDOG: force {self.force:.1f} N > {c.force_limit:.0f} N "
                              f"limit -> E-STOP, safe state (arm holding).")
            return
        if self.phase == "start":
            self._next_step()
            return
        step = self.steps[self.step_idx]
        ph = self.phase
        if ph in ("to_rack", "to_src", "to_dst", "to_waste", "recover_src"):
            if self._move(self._target(step)):
                nxt = {"to_rack": ("pick", 2), "to_src": ("aspirate", 2),
                       "to_dst": ("dispense", 2), "to_waste": ("drop", 1),
                       "recover_src": ("recover_disp", 1)}[ph]
                self.phase, self.timer = nxt
            return
        self.timer -= 1
        if self.timer > 0:
            return
        if ph == "pick":
            self._do_pick(step)
        elif ph == "rack_check":
            self._do_rack_check(step)
        elif ph == "aspirate":
            self._do_aspirate(step)
        elif ph == "asp_check":
            self._do_asp_check(step)
        elif ph == "dispense":
            self._do_dispense(step)
        elif ph == "disp_check":
            self._do_disp_check(step)
        elif ph == "dispense_fix":
            if step["dst"] != "WASTE":
                self.vol[step["dst"]] += self.retained
            self.retained = 0.0
            self.spill = False
            self.phase, self.timer = "disp_check", 1
        elif ph == "recover_disp":
            if step["src"] != "RES":
                self.vol[step["src"]] += self.asp
            self.asp = 0.0
            self.bubble = False
            self.phase, self.timer = "aspirate", 2
        elif ph == "drop":
            self.tip = False
            if self.after_drop == "rack":
                self.phase = "to_rack"
            else:
                self._advance()

    def metrics(self) -> dict[str, Any]:
        vols = np.asarray(self.finished_vols, dtype=float)
        cv = float(np.std(vols) / np.mean(vols) * 100.0) if len(vols) >= 4 and np.mean(vols) > 0 else float("nan")
        recall = self.detected / self.injected if self.injected else float("nan")
        retry = self.recoveries / self.retry_steps if self.retry_steps else float("nan")
        thru = self.done_ops / (self.t / 60.0) if self.t > 0 else 0.0
        return dict(cv=cv, recall=recall, retry_success=retry, throughput=thru,
                    injected=self.injected, detected=self.detected,
                    retry_steps=self.retry_steps, recoveries=self.recoveries,
                    ops=self.done_ops, total=len(self.steps), sim_time=self.t)


# ----------------------------------------------------------------------------------
# Rendering (matplotlib -> RGB frame)
# ----------------------------------------------------------------------------------
def _elbow(target: np.ndarray) -> np.ndarray:
    d = target - BASE
    dist = float(np.clip(np.linalg.norm(d), abs(L1 - L2) + 0.5, L1 + L2 - 0.5))
    ang = math.atan2(d[1], d[0])
    cos_a = (L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist)
    a = ang + math.acos(float(np.clip(cos_a, -1.0, 1.0)))
    return BASE + L1 * np.array([math.cos(a), math.sin(a)])


def render_frame(sim: LabHandsSim, dpi: int = 110,
                 figsize: tuple[float, float] = (10.8, 4.9)) -> np.ndarray:
    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="#0b0e13")
    gs = fig.add_gridspec(1, 2, width_ratios=[2.55, 1.0], wspace=0.06,
                          left=0.01, right=0.99, top=0.90, bottom=0.03)
    ax = fig.add_subplot(gs[0]); axc = fig.add_subplot(gs[1])
    for a in (ax, axc):
        a.set_facecolor("#11151c")
        a.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for s in a.spines.values():
            s.set_color("#2a3038")
    ax.set_xlim(-1, 96); ax.set_ylim(-1, 62); ax.set_aspect("equal")
    axc.set_xlim(0, 10); axc.set_ylim(0, 12.5)

    ax.add_patch(Rectangle((29.5, 3.5), 60, 40, fill=False, ec="#3b4453", lw=1.4))
    ax.text(59.5, 45.6, "96-well plate", color="#8b95a5", fontsize=8, ha="center")
    ax.add_patch(Rectangle((4, 12), 22, 7, fc="#17324d", ec="#2e6da4", lw=1.2))
    ax.text(15, 15.5, "Diluent", color="#7fb3e0", fontsize=7.5, ha="center", va="center")
    ax.add_patch(Rectangle((4, 2), 22, 6, fc="#20242c", ec="#4a5160", lw=1.2))
    ax.text(15, 5, "Waste", color="#8b95a5", fontsize=7.5, ha="center", va="center")
    ax.text(16, 47.2, "Tip rack", color="#8b95a5", fontsize=8, ha="center")
    slots = np.array([rack_xy(i) for i in range(64)])
    used = np.arange(64) < sim.tip_slot
    ax.scatter(slots[~used, 0], slots[~used, 1], s=34, c="#2e8b57", ec="#57c785", lw=0.5, zorder=3)
    ax.scatter(slots[used, 0], slots[used, 1], s=34, facecolors="none", ec="#3b4453", lw=0.7, zorder=3)

    xs, ys, cs, es = [], [], [], []
    cmap = plt.get_cmap("Blues")
    for r in range(PLATE_ROWS):
        for c in range(PLATE_COLS):
            x, y = well_xy(r, c)
            xs.append(x); ys.append(y)
            stt = sim.status[r, c]; v = sim.vol[r, c]
            cs.append(cmap(0.12 + 0.85 * min(v / 220.0, 1.0)) if stt != "unused" else "#1a1f27")
            es.append(STATUS_EDGE[stt])
    ax.scatter(xs, ys, s=300, c=cs, edgecolors=es, linewidths=1.1, alpha=0.95, zorder=2)
    for r in range(sim.cfg.rows):
        for c in range(sim.cfg.cols):
            stt = sim.status[r, c]
            if stt in ("ok", "fail", "ruined"):
                x, y = well_xy(r, c)
                mark = {"ok": r"$\checkmark$", "fail": r"$\times$", "ruined": r"$\times$"}[stt]
                col = {"ok": "#2ecc71", "fail": "#ff6b5e", "ruined": "#f39c12"}[stt]
                ax.text(x, y, mark, color=col, fontsize=8, ha="center", va="center",
                        fontweight="bold", zorder=4)
    for r in range(PLATE_ROWS):
        ax.text(30.1, well_xy(r, 0)[1], ROW_LETTERS[r], color="#6b7482", fontsize=7, va="center")
    for c in range(PLATE_COLS):
        ax.text(well_xy(0, c)[0], 43.4, str(c + 1), color="#6b7482", fontsize=7, ha="center")
    if sim.spills:
        sp = np.array(sim.spills)
        ax.scatter(sp[:, 0], sp[:, 1], marker="x", s=42, c="#c0703a", lw=1.6, zorder=4)

    if not sim.completed and sim.phase in ("to_rack", "to_src", "to_dst", "to_waste", "recover_src"):
        tx, ty = sim._target(sim.steps[sim.step_idx])
        ax.scatter([tx], [ty], s=520, facecolors="none", ec="#f5a623", lw=1.6, zorder=5)
    elbow = _elbow(sim.arm)
    ax.plot([BASE[0], elbow[0]], [BASE[1], elbow[1]], color="#9aa4b2", lw=5,
            solid_capstyle="round", zorder=6)
    ax.plot([elbow[0], sim.arm[0]], [elbow[1], sim.arm[1]], color="#c3ccd8", lw=4,
            solid_capstyle="round", zorder=6)
    ax.scatter([BASE[0], elbow[0]], [BASE[1], elbow[1]], s=[110, 70], c="#5b6472",
               ec="#c3ccd8", lw=1.0, zorder=7)
    if sim.tip:
        ax.scatter([sim.arm[0]], [sim.arm[1]], marker="v", s=95, c="#2ecc71", ec="white",
                   lw=0.7, zorder=8)
    else:
        ax.scatter([sim.arm[0]], [sim.arm[1]], marker="v", s=95, facecolors="none",
                   ec="#e74c3c", lw=1.4, zorder=8)
    ax.text(BASE[0], BASE[1] + 3.4, "LabHands arm", color="#8b95a5", fontsize=7.5, ha="center")

    step_txt = ""
    if not sim.completed and sim.step_idx < len(sim.steps):
        step_txt = f" · step {sim.step_idx + 1}/{len(sim.steps)}"
    title = f"{PHASE_LABEL.get(sim.phase, sim.phase)}{step_txt} · t={fmt_clock(sim.t)}"
    ax.set_title(title, color="#dfe6ee", fontsize=10, loc="left", pad=8)
    mode = "VISION-VERIFIED" if sim.cfg.vision else "BASELINE (no vision)"
    ax.text(95, 59.5, mode, color="#2ecc71" if sim.cfg.vision else "#f39c12",
            fontsize=8, ha="right", fontweight="bold")
    ax.text(95, 56.5, f"force {sim.force:.1f} N / limit {sim.cfg.force_limit:.0f} N",
            color="#8b95a5", fontsize=7.5, ha="right")
    if sim.estop:
        ax.text(48, 25, "E-STOP - SAFE STATE", color="#ff5c5c", fontsize=17,
                ha="center", fontweight="bold", zorder=10,
                bbox=dict(fc="#11151c", ec="#ff5c5c", lw=1.5, pad=6))

    cam = sim.cam
    axc.set_title("Vision check", color="#dfe6ee", fontsize=10, loc="left", pad=8)
    if sim.dropout > 0:
        rs = np.random.default_rng(0)
        for _ in range(90):
            axc.add_patch(Rectangle((rs.uniform(0, 9.4), rs.uniform(0, 10.5)),
                          rs.uniform(0.3, 1.4), rs.uniform(0.2, 0.8),
                          fc=str(rs.uniform(0.15, 0.6)), ec="none"))
        axc.text(5, 11.3, "SENSOR DROPOUT", color="#ff5c5c", fontsize=10, ha="center",
                 fontweight="bold")
    elif cam["mode"] == "tip":
        axc.plot([3.4, 3.4, 4.6], [11, 8.2, 6.6], color="#c3ccd8", lw=2.5)
        axc.plot([6.6, 6.6, 5.4], [11, 8.2, 6.6], color="#c3ccd8", lw=2.5)
        if cam["tip"]:
            axc.add_patch(Rectangle((4.35, 2.6), 1.3, 4.0, fc="#2ecc71", ec="#57c785"))
            axc.text(5, 1.5, "tip present", color="#2ecc71", fontsize=9, ha="center")
        else:
            axc.add_patch(Rectangle((4.35, 2.6), 1.3, 4.0, fill=False, ec="#e74c3c",
                                    ls="--", lw=1.6))
            axc.text(5, 1.5, "NO TIP", color="#ff6b5e", fontsize=10, ha="center",
                     fontweight="bold")
    elif cam["mode"] in ("tipcam", "wellcam"):
        wide = cam["mode"] == "wellcam"
        x0, w = (3.0, 4.0) if wide else (3.9, 2.2)
        axc.add_patch(Rectangle((x0, 2.4), w, 8.0, fill=False, ec="#5b6472", lw=1.6))
        frac = float(np.clip(cam["fill"], 0.0, 1.25))
        axc.add_patch(Rectangle((x0 + 0.12, 2.55), w - 0.24, 7.0 * frac / 1.25,
                                fc="#2e86de", alpha=0.85, ec="none"))
        y_exp = 2.55 + 7.0 * (1.0 / 1.25)
        axc.plot([x0 - 0.4, x0 + w + 0.4], [y_exp, y_exp], color="#f5a623", ls="--", lw=1.3)
        axc.text(x0 + w + 0.55, y_exp, "exp", color="#f5a623", fontsize=7.5, va="center")
        if cam["bubble"]:
            top = 2.55 + 7.0 * frac / 1.25
            axc.add_patch(plt.Circle((5.0, max(top - 0.8, 3.2)), 0.5, fill=False,
                                     ec="white", lw=1.4))
            axc.text(5, 0.9, "bubble!", color="#ff6b5e", fontsize=9, ha="center",
                     fontweight="bold")
    else:
        axc.text(5, 6.5, "RUN COMPLETE" if cam["mode"] == "done" else "STANDBY",
                 color="#8b95a5", fontsize=11, ha="center")
    axc.text(5, 12.0, cam["label"][:44], color="#aeb8c4", fontsize=7.6, ha="center")
    v = cam["verdict"]
    if v is not None and sim.dropout <= 0:
        txt, col = ("PASS", "#2ecc71") if v else ("FAIL", "#ff5c5c")
        axc.text(5, 10.9, txt, color=col, fontsize=13, ha="center", fontweight="bold")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf


# ----------------------------------------------------------------------------------
# Headless runner, benchmark, GIF replay, report
# ----------------------------------------------------------------------------------
def run_headless(cfg: Config, max_ticks: int = 40000) -> LabHandsSim:
    sim = LabHandsSim(cfg)
    n = 0
    while not sim.completed and not sim.estop and n < max_ticks:
        sim.tick(); n += 1
    return sim


def _mean_ci(vals: list[float]) -> tuple[float, float]:
    t_tab = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
             8: 2.365, 9: 2.306, 10: 2.262}
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if len(a) == 0:
        return 0.0, 0.0
    if len(a) == 1:
        return float(a[0]), 0.0
    sd = float(np.std(a, ddof=1))
    return float(np.mean(a)), t_tab.get(len(a), 1.96) * sd / math.sqrt(len(a))


def benchmark(seed: int, rows: int, cols: int, transfer_uL: float,
              n_seeds: int = 3) -> dict[str, Any]:
    out: dict[str, Any] = {"seeds": list(range(seed, seed + n_seeds))}
    for name, vision in (("baseline", False), ("labhands", True)):
        ms = []
        tax = {k: [0, 0, 0] for k in ("missing_tip", "bubble", "spill")}
        for s in range(seed, seed + n_seeds):
            cfg = Config(rows=rows, cols=cols, transfer_uL=transfer_uL, seed=s,
                         vision=vision, auto_retry=vision)
            sim = run_headless(cfg)
            ms.append(sim.metrics())
            for k in tax:
                for j in range(3):
                    tax[k][j] += sim.taxonomy[k][j]
        out[name] = {
            "cv": _mean_ci([m["cv"] for m in ms]),
            "recall": _mean_ci([0.0 if not np.isfinite(m["recall"]) else m["recall"] for m in ms]),
            "retry_success": _mean_ci([0.0 if not np.isfinite(m["retry_success"]) else m["retry_success"] for m in ms]),
            "throughput": _mean_ci([m["throughput"] for m in ms]),
            "taxonomy": tax,
        }
    return out


def benchmark_figure(bm: dict[str, Any]) -> np.ndarray:
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 2.9), dpi=110, facecolor="#0b0e13")
    panels = [("cv", "Pipetting CV %  (lower better)", 1.0),
              ("recall", "Error-detection recall %", 100.0),
              ("retry_success", "Retry success %", 100.0),
              ("throughput", "Throughput ops/min", 1.0)]
    for ax, (key, title, scale) in zip(axes, panels):
        ax.set_facecolor("#11151c")
        means = [bm["baseline"][key][0] * scale, bm["labhands"][key][0] * scale]
        cis = [bm["baseline"][key][1] * scale, bm["labhands"][key][1] * scale]
        bars = ax.bar([0, 1], means, yerr=cis, capsize=5, color=["#5b6472", "#2ecc71"],
                      ecolor="#aeb8c4", width=0.62)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(cis) * 0.15 + 0.4,
                    f"{m:.1f}", color="#dfe6ee", fontsize=9, ha="center")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Baseline", "LabHands"],
                                                  color="#aeb8c4", fontsize=8)
        ax.set_title(title, color="#dfe6ee", fontsize=9)
        ax.tick_params(colors="#6b7482", labelsize=7)
        for s in ax.spines.values():
            s.set_color("#2a3038")
        ax.set_ylim(0, max(means[0] + cis[0], means[1] + cis[1]) * 1.28 + 1)
    fig.suptitle(f"Multi-seed benchmark (seeds {bm['seeds']}, mean +/- 95% CI)",
                 color="#8b95a5", fontsize=9, y=1.02)
    fig.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf


def build_gif(cfg: Config, max_frames: int = 140) -> bytes:
    probe = run_headless(cfg)
    total = max(1, int(probe.t / cfg.dt))
    every = max(2, total // max_frames)
    sim = LabHandsSim(cfg)
    frames: list[Image.Image] = []
    n = 0
    while not sim.completed and not sim.estop and n < 40000:
        sim.tick(); n += 1
        if n % every == 0 or sim.completed:
            arr = render_frame(sim, dpi=70, figsize=(8.8, 4.0))
            frames.append(Image.fromarray(arr).convert("P", palette=Image.ADAPTIVE, colors=128))
    if not frames:
        frames = [Image.fromarray(render_frame(sim, dpi=70, figsize=(8.8, 4.0)))]
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:],
                   duration=110, loop=0, optimize=False)
    return buf.getvalue()


def plate_dataframe(sim: LabHandsSim) -> pd.DataFrame:
    data = np.where(sim.status != "unused", sim.vol, np.nan)
    return pd.DataFrame(data, index=list(ROW_LETTERS),
                        columns=[str(c + 1) for c in range(PLATE_COLS)])


def run_report_json(sim: LabHandsSim) -> bytes:
    report = {
        "project": "LabHands - failure-aware robotic liquid handling",
        "config": asdict(sim.cfg),
        "metrics": {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                    for k, v in sim.metrics().items()},
        "failure_taxonomy": {k: dict(zip(["injected", "detected", "recovered"], v))
                             for k, v in sim.taxonomy.items()},
        "safety": {"estop": sim.estop, "force_N": round(sim.force, 2),
                   "force_limit_N": sim.cfg.force_limit},
        "event_log": [dict(t_s=round(t, 2), level=icon, message=msg)
                      for t, icon, msg in sim.events],
        "plate_volumes_uL": {ROW_LETTERS[r]: [round(float(v), 2) for v in sim.vol[r]]
                             for r in range(PLATE_ROWS)},
        "plate_status": {ROW_LETTERS[r]: list(sim.status[r]) for r in range(PLATE_ROWS)},
    }
    return json.dumps(report, indent=2, default=str).encode("utf-8")


# ----------------------------------------------------------------------------------
# Cached benchmark wrappers
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_benchmark(seed: int, rows: int, cols: int, uL: float) -> dict[str, Any]:
    return benchmark(seed, rows, cols, uL)


@st.cache_data(show_spinner=False)
def cached_benchmark_figure(seed: int, rows: int, cols: int, uL: float) -> np.ndarray:
    return benchmark_figure(cached_benchmark(seed, rows, cols, uL))


# ----------------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------------
def _pill(text: str, color: str) -> str:
    return (f"<span style='background:{color}22;color:{color};border:1px solid {color};"
            f"padding:3px 10px;border-radius:12px;font-size:0.82rem;font-weight:600;"
            f"white-space:nowrap'>{text}</span>")


def _pipeline_strip(sim: LabHandsSim) -> None:
    ph = sim.phase
    active = 2
    if ph.endswith("_check"):
        active = 3
    if sim.attempts > 0 or ph in ("recover_src", "recover_disp", "dispense_fix"):
        active = 4
    if sim.completed:
        active = 5
    names = ["Protocol file", "Pose estimator", "Step executor", "Vision check",
             "Anomaly detector", "Run reporter"]
    cols = st.columns(6)
    for i, (col, name) in enumerate(zip(cols, names)):
        if i < 2 or i < active or sim.completed:
            col.markdown(_pill("✓ " + name, "#2ecc71"), unsafe_allow_html=True)
        elif i == active:
            col.markdown(_pill("▶ " + name, "#f5a623"), unsafe_allow_html=True)
        else:
            col.markdown(_pill(name, "#5b6472"), unsafe_allow_html=True)


def _status_pill(sim: LabHandsSim, running: bool) -> str:
    if sim.estop:
        return _pill("⛔ E-STOP · SAFE STATE", "#e74c3c")
    if sim.completed:
        return _pill("🏁 RUN COMPLETE", "#2e86de")
    if running:
        return _pill("● RUNNING", "#2ecc71")
    return _pill("⏸ PAUSED", "#f5a623")


def _reset_sim() -> None:
    st.session_state["_reset"] = True


def _build_cfg() -> Config:
    preset = st.session_state.get("preset", "Standard dilution (4 rows x 12 cols)")
    rows, cols = (4, 12) if preset.startswith("Standard") else (2, 8)
    return Config(
        rows=rows, cols=cols,
        transfer_uL=float(st.session_state.get("volume", 100)),
        seed=int(st.session_state.get("seed", 7)),
        sigma_uL=float(st.session_state.get("sigma", 2.0)),
        p_missing=float(st.session_state.get("p_missing", 0.04)),
        p_bubble=float(st.session_state.get("p_bubble", 0.05)),
        p_spill=float(st.session_state.get("p_spill", 0.04)),
        vision=bool(st.session_state.get("vision", True)),
        auto_retry=bool(st.session_state.get("auto_retry", True)),
        max_retries=int(st.session_state.get("max_retries", 3)),
        scripted_faults=bool(st.session_state.get("scripted", True)),
    )


# ----------------------------------------------------------------------------------
# Main app
# ----------------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="LabHands", page_icon="🧪", layout="wide")
    st.markdown(
        "<style>div[data-testid='stMetricValue']{font-size:1.35rem}"
        "div[data-testid='stSidebar'] button[kind='primary']{background:#c0392b;border-color:#c0392b}"
        "</style>", unsafe_allow_html=True)

    # ---- sidebar controls ----
    with st.sidebar:
        st.header("🧪 LabHands")
        st.caption("Failure-aware robotic liquid handling · vision-verified pipetting")

        st.subheader("Run controls")
        sim0 = st.session_state.get("sim")
        running = st.session_state.get("running", False)
        if sim0 is not None and sim0.completed:
            if st.button("🔄 Restart run", use_container_width=True):
                _reset_sim()
        elif running:
            if st.button("⏸ Pause", use_container_width=True):
                st.session_state["running"] = False
        else:
            if st.button("▶ Play", use_container_width=True, type="primary"):
                st.session_state["running"] = True
        c1, c2 = st.columns(2)
        if c1.button("↺ Reset", use_container_width=True):
            _reset_sim()
        step_disabled = running or (sim0 is not None and (sim0.estop or sim0.completed))
        if c2.button("⏭ Step", use_container_width=True, disabled=step_disabled):
            if sim0 is not None:
                sim0.tick()
        st.slider("Sim speed (ticks/frame)", 1, 8, 4, key="speed")

        st.subheader("Protocol")
        st.selectbox("Preset", ["Standard dilution (4 rows x 12 cols)",
                                "Quick dilution (2 rows x 8 cols)"],
                     key="preset", on_change=_reset_sim)
        st.slider("Transfer volume (uL)", 50, 200, 100, 10, key="volume", on_change=_reset_sim)
        st.number_input("Random seed", 0, 9999, 7, key="seed", on_change=_reset_sim)

        st.subheader("Verification & recovery")
        st.toggle("Vision verification", value=True, key="vision",
                  help="OFF = classical baseline with no semantic feedback.")
        st.toggle("Auto-retry on anomaly", value=True, key="auto_retry")
        st.slider("Max retries / step", 0, 5, 3, key="max_retries")
        st.toggle("Scripted demo faults", value=True, key="scripted",
                  help="Guarantees a missing-tip, bubble and spill early in the run.")

        st.subheader("Fault rates")
        st.slider("Missing tip / pick", 0.0, 0.20, 0.04, 0.01, key="p_missing")
        st.slider("Bubble / aspiration", 0.0, 0.20, 0.05, 0.01, key="p_bubble")
        st.slider("Spill / dispense", 0.0, 0.20, 0.04, 0.01, key="p_spill")
        st.slider("Pipetting noise σ (uL)", 0.0, 5.0, 2.0, 0.1, key="sigma")

        st.subheader("Inject a fault now")
        sim0 = st.session_state.get("sim")
        dis = sim0 is None or sim0.completed
        b1, b2 = st.columns(2)
        if b1.button("🚫 Drop tip", disabled=dis, use_container_width=True):
            sim0.forced["missing"] = True; sim0._log("INFO", "Operator injected: missing tip at next pick.")
        if b2.button("🫧 Bubble", disabled=dis, use_container_width=True):
            sim0.forced["bubble"] = True; sim0._log("INFO", "Operator injected: bubble at next aspiration.")
        b3, b4 = st.columns(2)
        if b3.button("💧 Spill", disabled=dis, use_container_width=True):
            sim0.forced["spill"] = True; sim0._log("INFO", "Operator injected: spill at next dispense.")
        if b4.button("📵 Dropout", disabled=dis, use_container_width=True):
            sim0.dropout = 40; sim0._log("INFO", "Operator injected: camera dropout (8 sim-seconds).")
        if st.button("⚡ Force spike (collision)", disabled=dis, use_container_width=True):
            sim0.forced["spike"] = True; sim0._log("INFO", "Operator injected: force spike.")

        st.subheader("Safety")
        if st.button("🛑 E-STOP", type="primary", use_container_width=True, disabled=dis):
            sim0.estop = True; st.session_state["running"] = False
            sim0._log("STOP", "Operator E-STOP -> safe state (arm holding).")
        if st.button("🦺 Reset & resume", use_container_width=True,
                     disabled=(sim0 is None or not sim0.estop)):
            sim0.estop = False; sim0.force = 8.0; st.session_state["running"] = True
            sim0._log("SAFE", "Safety reset: watchdog re-armed, resuming run.")

        with st.expander("📋 Project files (copy / download)"):
            st.code(REQUIREMENTS_TEXT, language="text")
            st.download_button("⬇ requirements.txt", REQUIREMENTS_TEXT,
                               file_name="requirements.txt", mime="text/plain")
            try:
                with open(__file__, "r", encoding="utf-8") as f:
                    app_src = f.read()
                st.download_button("⬇ app.py (full source)", app_src,
                                   file_name="app.py", mime="text/x-python")
            except Exception:
                st.caption("app.py source download unavailable in this context.")
        st.caption("No API keys · fully offline · CPU only")

    # ---- build / refresh simulation ----
    cfg = _build_cfg()
    if st.session_state.get("_reset") or "sim" not in st.session_state:
        st.session_state["sim"] = LabHandsSim(cfg)
        st.session_state["running"] = True
        st.session_state["_reset"] = False
    else:
        s = st.session_state["sim"]
        for k in ("sigma_uL", "p_missing", "p_bubble", "p_spill", "vision",
                  "auto_retry", "max_retries", "scripted_faults"):
            setattr(s.cfg, k, getattr(cfg, k))
    sim = st.session_state["sim"]
    running = st.session_state.get("running", False)

    # ---- header ----
    st.title("🧪 LabHands")
    st.caption("Failure-aware robotic liquid handling with vision-verified pipetting · "
               "affordable-hardware lab automation MVP")

    # ---- live fragment ----
    interval = 0.12 if running else None
    has_fragment = hasattr(st, "fragment")

    def _live_body() -> None:
        s = st.session_state["sim"]
        run = st.session_state.get("running", False)
        if run and not s.estop and not s.completed:
            for _ in range(int(st.session_state.get("speed", 4))):
                s.tick()
        if (s.estop or s.completed) and run:
            st.session_state["running"] = False
            if has_fragment:
                st.rerun(scope="app")
            else:
                st.rerun()
        m = s.metrics()
        st.markdown(_status_pill(s, st.session_state.get("running", False)) + " &nbsp; "
                    + _pill("VISION-VERIFIED" if s.cfg.vision else "BASELINE (no vision)",
                            "#2ecc71" if s.cfg.vision else "#f39c12")
                    + f" &nbsp; <span style='color:#8b95a5'>force {s.force:.1f} N "
                      f"/ limit {s.cfg.force_limit:.0f} N</span>", unsafe_allow_html=True)
        k = st.columns(6)
        k[0].metric("Pipetting CV", "—" if not np.isfinite(m["cv"]) else f"{m['cv']:.2f}%",
                    help="Coefficient of variation of final well volumes (lower is better).")
        k[1].metric("Detection recall", fmt_pct(m["recall"]),
                    help=f"{s.detected}/{s.injected} injected faults detected.")
        k[2].metric("Retry success", fmt_pct(m["retry_success"]),
                    help=f"{s.recoveries}/{s.retry_steps} retried steps recovered.")
        k[3].metric("Throughput", f"{m['throughput']:.1f}/min", help="Liquid operations per sim-minute.")
        k[4].metric("Steps", f"{m['ops']}/{m['total']}")
        k[5].metric("Sim clock", fmt_clock(s.t))
        _pipeline_strip(s)
        st.image(render_frame(s), use_container_width=True)

        left, right = st.columns([1.5, 1.0])
        with left:
            st.markdown("**📜 Run report · event log**")
            rows = [(fmt_clock(t), icon, msg) for t, icon, msg in list(s.events)[-14:][::-1]]
            st.dataframe(pd.DataFrame(rows, columns=["t", "", "event"]),
                         hide_index=True, use_container_width=True, height=300)
        with right:
            if not s.completed and s.step_idx < len(s.steps):
                step = s.steps[s.step_idx]
                st.markdown("**🎯 Active step**")
                st.info(f"{s.step_desc(step)}\n\n"
                        f"Phase: {PHASE_LABEL.get(s.phase, s.phase)} · attempt {s.attempts + 1}\n\n"
                        f"Tip: {'seated' if s.tip else 'MISSING'} · in tip: {s.asp:.1f} uL")
            st.markdown("**📈 Aspiration error (uL)**")
            if s.errors:
                st.line_chart(pd.DataFrame({"error (uL)": s.errors[-60:]}), height=170)
            else:
                st.caption("Waiting for first aspiration…")

        with st.expander("🗺️ Plate map — measured volumes (uL)", expanded=True):
            df = plate_dataframe(s)
            styled = (df.style.background_gradient(cmap="Blues", axis=None, vmin=0, vmax=220)
                      .format("{:.0f}", na_rep="·"))
            st.dataframe(styled, use_container_width=True, height=300)

    if has_fragment:
        @st.fragment(run_every=interval)
        def live() -> None:
            _live_body()
        live()
    else:
        _live_body()
        if running:
            time.sleep(0.12)
            st.rerun()

    # ---- benchmark (auto-loaded realistic demo data) ----
    st.divider()
    st.subheader("📊 Multi-seed benchmark — why vision verification matters")
    bm_fig = cached_benchmark_figure(cfg.seed, cfg.rows, cfg.cols, cfg.transfer_uL)
    st.image(bm_fig, use_container_width=True)
    bm = cached_benchmark(cfg.seed, cfg.rows, cfg.cols, cfg.transfer_uL)
    bl, lh = bm["baseline"], bm["labhands"]
    st.markdown(
        f"Over seeds {bm['seeds']}: the **no-vision baseline** finishes with pipetting "
        f"**CV {bl['cv'][0]:.1f}%** and **0% error detection** — missed tips, bubbles and spills "
        f"silently ruin wells. **LabHands** holds **CV {lh['cv'][0]:.1f}%**, detects "
        f"**{lh['recall'][0] * 100:.0f}%** of injected faults and recovers "
        f"**{lh['retry_success'][0] * 100:.0f}%** of retried steps.")
    tax = lh["taxonomy"]
    tdf = pd.DataFrame(
        [[tax[k][0], tax[k][1], tax[k][2]] for k in ("missing_tip", "bubble", "spill")],
        index=["Missing tip", "Bubble", "Spill"],
        columns=["Injected", "Detected", "Recovered"])
    st.dataframe(tdf, use_container_width=True)

    # ---- downloads / replay ----
    st.divider()
    st.subheader("📦 Deliverables")
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Run report (JSON audit trail)", run_report_json(sim),
                       file_name="labhands_run_report.json", mime="application/json")
    d2.download_button("⬇ Plate volumes (CSV)", plate_dataframe(sim).to_csv().encode(),
                       file_name="labhands_plate.csv", mime="text/csv")
    with d3:
        if st.button("🎬 Render demo replay (GIF)"):
            with st.spinner("Rendering deterministic replay…"):
                st.session_state["gif"] = build_gif(_build_cfg())
    if st.session_state.get("gif"):
        st.image(st.session_state["gif"], caption="Deterministic replay of the current seed/config",
                 use_container_width=True)
        st.download_button("⬇ Download replay GIF", st.session_state["gif"],
                           file_name="labhands_demo.gif", mime="image/gif")

    st.caption("Roadmap: natural-language protocol import · learned per-liquid speed calibration · "
               "cross-run reproducibility analytics · hardware-in-the-loop (low-cost arm / Opentrons) · "
               "GxP audit trails & LIMS connectors. Safety: independent watchdog, force/speed limits, "
               "e-stop and safe-state fallback; staged sim → bench → supervised pilots.")


if __name__ == "__main__":
    main()