"""
dashboard.py — Flask web server for the Autonomous FinOps AI Agent.
Runs the agent loop in a background thread and exposes a REST API
that the frontend polls every 2 seconds for live telemetry.
"""

import json
import threading
import time
import datetime
import random
import logging
from collections import deque

import pandas as pd
from flask import Flask, render_template, jsonify

# ── Import agent modules ─────────────────────────────────────────────────────
from forecasting import ForecastingEngine
from optimizer import Optimizer
from orphan_cleaner import OrphanCleaner

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ── Shared state (thread-safe via lock) ──────────────────────────────────────
lock = threading.Lock()

state = {
    "cycle":         0,
    "cpu":           50.0,
    "predicted":     50.0,
    "instances":     2,
    "total_cleaned": 0,
    "ri_held":       0,
    "ri_bought":     0,
    "ri_sold":       0,
    "last_ri_action":"NONE",
    "orphan_live":   0,
    "total_actions": 0,
    "new_logs":      [],          # flushed every poll
}

# ── Logging setup ─────────────────────────────────────────────────────────────
import sys
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("finops_agent.log", encoding="utf-8"),
        logging.StreamHandler(stream=open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1)),
    ],
)
logger = logging.getLogger("FinOpsAgent")

# --- per-log buffer so dashboard can display it ---------------------------
_pending_logs: list[str] = []

def _emit(msg: str, level="info"):
    """Log to file/console and queue for dashboard."""
    getattr(logger, level)(msg)
    with lock:
        _pending_logs.append(msg)


# ── Agent class ───────────────────────────────────────────────────────────────
class FinOpsDaemon:
    def __init__(self, config_path: str = "config.json"):
        try:
            with open(config_path) as f:
                self.cfg = json.load(f)
        except Exception:
            self.cfg = {}

        self.forecasting    = ForecastingEngine()
        self.optimizer      = Optimizer(self.cfg)
        self.orphan_cleaner = OrphanCleaner(self.cfg)

        self.instances      = self.cfg.get("scaling", {}).get("min_instances", 2)
        self.max_instances  = self.cfg.get("scaling", {}).get("max_instances", 50)
        self.history        = deque(maxlen=200)
        self.action_memory  = []
        self.current_time   = datetime.datetime.now()
        self.base_workload  = 50.0
        self.total_cleaned  = 0
        self.ri_bought      = 0
        self.ri_sold        = 0
        self.last_ri_action = "NONE"
        self.sleep_interval = self.cfg.get("agent", {}).get("sleep_interval_seconds", 3)

    # ── Observe ───────────────────────────────────────────────────────────────
    def _observe(self):
        change = random.uniform(-15.0, 15.0)
        self.base_workload = max(5.0, min(95.0, self.base_workload + change))
        self.current_time += datetime.timedelta(seconds=1)
        self.history.append({"ds": self.current_time, "y": self.base_workload})
        _emit(f"[Observe] CPU utilization: {self.base_workload:.2f}%")

    # ── Analyze ───────────────────────────────────────────────────────────────
    def _analyze(self) -> float:
        df = pd.DataFrame(list(self.history))
        pred = self.forecasting.predict_next_workload(df)
        _emit(f"[Analyze] Forecast for next cycle: {pred:.2f}%")
        return pred

    # ── Decide & Act — Scaling ────────────────────────────────────────────────
    def _scale(self, predicted: float):
        sc = self.cfg.get("scaling", {})
        up_t    = sc.get("scale_up_threshold_cpu",   70.0)
        down_t  = sc.get("scale_down_threshold_cpu",  30.0)
        min_i   = sc.get("min_instances", 2)

        if predicted > up_t and self.instances < self.max_instances:
            self.instances += 1
            msg = f"[Scale UP] Instances -> {self.instances}  (predicted {predicted:.1f}% > {up_t}%)"
            _emit(msg)
            self.action_memory.append({"time": self.current_time, "action": msg})
        elif predicted < down_t and self.instances > min_i:
            self.instances -= 1
            msg = f"[Scale DOWN] Instances -> {self.instances}  (predicted {predicted:.1f}% < {down_t}%)"
            _emit(msg)
            self.action_memory.append({"time": self.current_time, "action": msg})
        else:
            _emit(f"[Scale] No change — {self.instances} instances running.")

    # ── Decide & Act — Optimizer ──────────────────────────────────────────────
    def _optimize(self, utilization: float):
        before = self.optimizer.current_ris
        decisions = self.optimizer.evaluate_commitments(utilization, self.instances)
        after = self.optimizer.current_ris
        diff  = after - before

        if diff > 0:
            self.ri_bought      += diff
            self.last_ri_action  = "BUY"
        elif diff < 0:
            self.ri_sold        += abs(diff)
            self.last_ri_action  = "SELL"

        for d in decisions:
            _emit(f"[Optimizer] {d}")
            self.action_memory.append({"time": self.current_time, "action": d})

        if not decisions:
            _emit("[Optimizer] No RI/SP action required.")

    # ── Decide & Act — Orphan Cleaner ─────────────────────────────────────────
    def _clean(self):
        cleaned = self.orphan_cleaner.detect_and_clean()
        if cleaned:
            self.total_cleaned += len(cleaned)
            msg = f"[Cleanup] Removed {len(cleaned)} orphan resource(s): {cleaned}"
            _emit(msg)
            self.action_memory.append({"time": self.current_time, "action": msg})

    # ── Learn ─────────────────────────────────────────────────────────────────
    def _learn(self):
        _emit(f"[Learn] Action memory size: {len(self.action_memory)} decisions recorded.")

    # ── Publish telemetry ─────────────────────────────────────────────────────
    def _publish(self, cycle: int, predicted: float):
        global _pending_logs
        with lock:
            logs_to_send   = list(_pending_logs)
            _pending_logs  = []

            state.update({
                "cycle":          cycle,
                "cpu":            self.base_workload,
                "predicted":      predicted,
                "instances":      self.instances,
                "total_cleaned":  self.total_cleaned,
                "ri_held":        self.optimizer.current_ris,
                "ri_bought":      self.ri_bought,
                "ri_sold":        self.ri_sold,
                "last_ri_action": self.last_ri_action,
                "orphan_live":    len(self.orphan_cleaner.mock_resources),
                "total_actions":  len(self.action_memory),
                "new_logs":       logs_to_send,
            })

    # ── Main loop ─────────────────────────────────────────────────────────────
    def run(self):
        _emit("Autonomous FinOps Agent started — dashboard mode.")
        cycle = 1
        while True:
            _emit(f"{'='*40} Cycle {cycle} {'='*40}")
            self._observe()
            predicted = self._analyze()
            self._scale(predicted)
            self._optimize(predicted)
            self._clean()
            self._learn()
            self._publish(cycle, predicted)
            time.sleep(self.sleep_interval)
            cycle += 1


# ── Flask routes ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/state")
def api_state():
    with lock:
        data = dict(state)
        data["new_logs"] = list(state["new_logs"])
    return jsonify(data)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    agent = FinOpsDaemon()
    t = threading.Thread(target=agent.run, daemon=True)
    t.start()

    print("\n" + "="*55)
    print("  FinOps AI Agent Dashboard")
    print("  Open your browser at:  http://localhost:5000")
    print("  Press Ctrl+C to stop.")
    print("="*55 + "\n")

    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
