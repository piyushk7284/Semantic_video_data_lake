"""
BLUE Video Lakehouse — Evaluation Metric Tracker.
Maintains persistent run histories, benchmark comparisons, and regression analytics.
"""

import json
import time
import subprocess
from pathlib import Path
from datetime import datetime

HISTORY_FILE = Path("evals/metric_history.json")


def get_git_commit() -> str:
    """Retrieves current short git commit hash."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


class MetricTracker:
    def __init__(self, history_file: Path = HISTORY_FILE):
        self.history_file = Path(history_file)
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.history_file.exists():
            self._save_history([])

    def _load_history(self) -> list[dict]:
        try:
            if self.history_file.exists() and self.history_file.stat().st_size > 0:
                with open(self.history_file, "r") as f:
                    return json.load(f)
        except Exception:
            pass
        return []

    def _save_history(self, history: list[dict]):
        with open(self.history_file, "w") as f:
            json.dump(history, f, indent=2)

    def log_run(
        self,
        suite_name: str,
        summary_metrics: dict,
        category_metrics: dict,
        query_results: list[dict],
        config: dict = None,
        notes: str = "",
    ) -> str:
        """Logs a benchmark run into the persistent history."""
        run_id = f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        git_hash = get_git_commit()

        # Extract top failing queries (P@1 == 0.0)
        failure_cases = [
            {
                "video": q.get("video_filename"),
                "category": q.get("category"),
                "query": q.get("query"),
                "ground_truth": q.get("ground_truth_label"),
                "retrieved_top1": q.get("top_prediction"),
                "relevance": q.get("top_relevance", 0.0),
                "reason": q.get("failure_reason", "No matching tracklet"),
            }
            for q in query_results
            if q.get("p_at_1", 0.0) == 0.0
        ]

        run_entry = {
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "git_commit": git_hash,
            "suite_name": suite_name,
            "notes": notes,
            "config": config or {},
            "summary_metrics": summary_metrics,
            "category_metrics": category_metrics,
            "total_queries": len(query_results),
            "failure_count": len(failure_cases),
            "failure_cases": failure_cases[:20],  # store top 20 failures
        }

        history = self._load_history()
        history.append(run_entry)
        self._save_history(history)
        return run_id

    def get_history(self, limit: int = 50) -> list[dict]:
        """Returns chronological history of eval runs (most recent first)."""
        history = self._load_history()
        return list(reversed(history))[:limit]

    def get_latest(self) -> dict | None:
        """Returns the most recent evaluation run."""
        history = self._load_history()
        return history[-1] if history else None

    def get_run(self, run_id: str) -> dict | None:
        history = self._load_history()
        for r in history:
            if r.get("run_id") == run_id:
                return r
        return None

    def compare_latest(self) -> dict | None:
        """Compares the latest evaluation run against the one immediately prior."""
        history = self._load_history()
        if len(history) < 2:
            return None
        return self.compare_runs(history[-2]["run_id"], history[-1]["run_id"])

    def compare_runs(self, run_a_id: str, run_b_id: str) -> dict:
        """Computes deltas (Run B minus Run A) between two evaluation runs."""
        run_a = self.get_run(run_a_id)
        run_b = self.get_run(run_b_id)
        if not run_a or not run_b:
            return {"error": "One or both runs not found."}

        mA = run_a.get("summary_metrics", {})
        mB = run_b.get("summary_metrics", {})

        deltas = {}
        for key in ["mAP", "p_at_1", "p_at_3", "p_at_5", "mrr", "temporal_iou", "pass_rate_pct", "avg_latency_ms"]:
            val_a = float(mA.get(key, 0.0))
            val_b = float(mB.get(key, 0.0))
            deltas[key] = {
                "before": val_a,
                "after": val_b,
                "delta": round(val_b - val_a, 3),
                "improved": (val_b < val_a) if "latency" in key else (val_b > val_a),
            }

        # Compare per-category mAP
        cat_deltas = {}
        cats_a = run_a.get("category_metrics", {})
        cats_b = run_b.get("category_metrics", {})
        all_cats = set(cats_a.keys()) | set(cats_b.keys())
        for cat in sorted(list(all_cats)):
            map_a = float(cats_a.get(cat, {}).get("mAP", 0.0))
            map_b = float(cats_b.get(cat, {}).get("mAP", 0.0))
            cat_deltas[cat] = {
                "before_mAP": map_a,
                "after_mAP": map_b,
                "delta": round(map_b - map_a, 3),
            }

        return {
            "run_a": {
                "id": run_a["run_id"],
                "commit": run_a.get("git_commit", ""),
                "timestamp": run_a.get("timestamp", ""),
            },
            "run_b": {
                "id": run_b["run_id"],
                "commit": run_b.get("git_commit", ""),
                "timestamp": run_b.get("timestamp", ""),
            },
            "metric_deltas": deltas,
            "category_deltas": cat_deltas,
        }

