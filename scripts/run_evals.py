#!/usr/bin/env python3
"""
BLUE Video Lakehouse — Evaluation CLI Runner.
Executes ground-truth benchmark evaluations, tracks metrics, and computes improvement deltas.

Usage:
    python run_evals.py --quick
    python run_evals.py --standard
    python run_evals.py --temporal
    python run_evals.py --compare
    python run_evals.py --history
"""

import argparse
import sys
import time
from pathlib import Path
from blue_lakehouse.evals.metric_tracker import MetricTracker
from blue_lakehouse.evals.eval_engine import run_benchmark


def print_scoreboard(summary: dict, run_id: str, git_commit: str = ""):
    print("\n" + "═" * 70)
    print(f"📊 BLUE VIDEO LAKEHOUSE — BENCHMARK EVALUATION SCOREBOARD")
    print(f"🆔 Run ID: {run_id} | Git Commit: {git_commit}")
    print("═" * 70)
    print(f"  🎯 Mean Average Precision (mAP):  {summary.get('mAP', 0.0) * 100:5.1f}%")
    print(f"  🥇 Top-1 Precision (P@1):         {summary.get('p_at_1', 0.0) * 100:5.1f}%")
    print(f"  🏅 Top-5 Precision (P@5):         {summary.get('p_at_5', 0.0) * 100:5.1f}%")
    print(f"  🎖️  Mean Reciprocal Rank (MRR):    {summary.get('mrr', 0.0):5.3f}")
    print(f"  ⏱️  Temporal IoU (tIoU):          {summary.get('temporal_iou', 0.0):5.3f}")
    print(f"  ✅ Query Pass Rate:               {summary.get('pass_rate_pct', 0.0):5.1f}%")
    print(f"  ⚡ Average Query Latency:         {summary.get('avg_latency_ms', 0.0):5.1f} ms")
    print("═" * 70)


def print_category_breakdown(category_metrics: dict):
    print("\n📁 CATEGORY BENCHMARK PERFORMANCE BREAKDOWN:")
    print("─" * 70)
    print(f"{'Category':<28} {'mAP':<8} {'P@1':<8} {'P@5':<8} {'Pass%':<8} {'Queries'}")
    print("─" * 70)
    for cat, m in sorted(category_metrics.items()):
        clean_name = cat.split("_", 1)[-1].replace("_", " ").title() if "_" in cat else cat.title()
        map_val = f"{m['mAP']*100:.1f}%"
        p1_val = f"{m['p_at_1']*100:.1f}%"
        p5_val = f"{m['p_at_5']*100:.1f}%"
        pass_val = f"{m['pass_rate_pct']:.0f}%"
        q_count = m["queries_tested"]
        print(f"{clean_name:<28} {map_val:<8} {p1_val:<8} {p5_val:<8} {pass_val:<8} {q_count}")
    print("─" * 70)


def print_comparison(comp: dict):
    print("\n" + "═" * 70)
    print("📈 EVALUATION RUN COMPARISON & REGRESSION ANALYSIS")
    print(f"Run A: {comp['run_a']['id']} ({comp['run_a']['commit']})")
    print(f"Run B: {comp['run_b']['id']} ({comp['run_b']['commit']})")
    print("═" * 70)
    print(f"{'Metric':<22} {'Before (A)':<14} {'After (B)':<14} {'Delta':<10} {'Status'}")
    print("─" * 70)
    for metric, d in comp.get("metric_deltas", {}).items():
        delta_str = f"{d['delta']:+.3f}"
        status = "✅ Improved" if d["improved"] else ("⚪ Unchanged" if d["delta"] == 0 else "❌ Regressed")
        print(f"{metric:<22} {d['before']:<14.3f} {d['after']:<14.3f} {delta_str:<10} {status}")
    print("═" * 70)


def print_history():
    tracker = MetricTracker()
    history = tracker.get_history(limit=15)
    if not history:
        print("No evaluation runs recorded yet. Run `python run_evals.py --quick` to create one.")
        return

    print("\n" + "═" * 75)
    print("📜 EVALUATION RUN HISTORY (Last 15 runs)")
    print("═" * 75)
    print(f"{'Run ID':<22} {'Commit':<10} {'Suite':<10} {'mAP':<8} {'P@1':<8} {'Latency':<10} {'Pass%'}")
    print("─" * 75)
    for r in history:
        rid = r["run_id"]
        comm = r.get("git_commit", "")
        suite = r.get("suite_name", "")
        m = r.get("summary_metrics", {})
        map_val = f"{m.get('mAP', 0)*100:.1f}%"
        p1_val = f"{m.get('p_at_1', 0)*100:.1f}%"
        lat_val = f"{m.get('avg_latency_ms', 0):.1f}ms"
        pass_val = f"{m.get('pass_rate_pct', 0):.0f}%"
        print(f"{rid:<22} {comm:<10} {suite:<10} {map_val:<8} {p1_val:<8} {lat_val:<10} {pass_val}")
    print("═" * 75)


def main():
    parser = argparse.ArgumentParser(description="BLUE Video Lakehouse Benchmark Evaluation Runner")
    parser.add_argument("--quick", action="store_true", help="Run 10 benchmark videos (smoke test)")
    parser.add_argument("--standard", action="store_true", help="Run 30 benchmark videos (~3 per category)")
    parser.add_argument("--temporal", action="store_true", help="Run UCF-Crime frame-level temporal benchmark")
    parser.add_argument("--full", action="store_true", help="Run full benchmark across all downloaded test videos")
    parser.add_argument("--category", type=str, default="", help="Evaluate specific category (e.g. fire, road_accidents)")
    parser.add_argument("--compare", action="store_true", help="Compare the latest 2 evaluation runs")
    parser.add_argument("--history", action="store_true", help="Show history of evaluation runs")
    parser.add_argument("--fps", type=int, default=2, help="Sampling FPS for test videos")
    parser.add_argument("--notes", type=str, default="", help="Optional notes for this evaluation run")

    args = parser.parse_args()

    if args.history:
        print_history()
        return

    tracker = MetricTracker()

    if args.compare:
        comp = tracker.compare_latest()
        if comp:
            print_comparison(comp)
        else:
            print("Need at least 2 recorded runs to compare. Run `python run_evals.py --quick` first.")
        return

    suite_name = "quick"
    if args.standard:
        suite_name = "standard"
    elif args.temporal:
        suite_name = "temporal"
    elif args.full:
        suite_name = "full"
    elif args.category:
        suite_name = f"category:{args.category}"

    print(f"🚀 Launching Benchmark Suite: [{suite_name}]...")
    t_start = time.time()

    def progress_cb(cur, total, msg):
        pct = (cur / total) * 100
        print(f"[{cur:2d}/{total:2d} | {pct:4.1f}%] {msg}")

    from blue_lakehouse.lake.data_lake import SemanticVideoDataLake
    lake = SemanticVideoDataLake(db_path="./blue_lancedb")

    res = run_benchmark(
        lake=lake,
        suite_name=suite_name,
        sample_fps=args.fps,
        notes=args.notes,
        progress_callback=progress_cb,
    )

    if "error" in res:
        print(f"❌ Evaluation Error: {res['error']}")
        sys.exit(1)

    elapsed = time.time() - t_start
    summary = res["summary"]
    run_id = res["run_id"]
    git_commit = tracker.get_latest().get("git_commit", "")

    print_scoreboard(summary, run_id, git_commit)
    print_category_breakdown(res["category_metrics"])

    # Highlight any failure cases for developers
    failures = [q for q in res["query_results"] if q["p_at_1"] == 0.0]
    if failures:
        print(f"\n⚠️  {len(failures)} QUERIES FAILED TOP-1 RETRIEVAL (Areas for system improvement):")
        print("─" * 70)
        for f in failures[:8]:
            print(f"  • Video: {f['video_filename']}")
            print(f"    Query: \"{f['query']}\" | Expected: {f['ground_truth_label']}")
            print(f"    Reason: {f['failure_reason']}")
            print("─" * 70)

    print(f"\n⏱️ Total Evaluation Time: {elapsed:.1f}s")
    print(f"💾 Results saved to evals/metric_history.json (Run ID: {run_id})")


if __name__ == "__main__":
    main()

