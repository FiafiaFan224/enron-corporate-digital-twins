#!/usr/bin/env python3
"""
Evaluate Claude Code deliverables using the same LLM evaluator as the ReAct agent.
Produces comparable scores on identical rubrics.
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from tasks import get_tasks_by_type


def main():
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: No API key set")
        sys.exit(1)

    evaluator_model = os.getenv("EVALUATOR_MODEL", "gpt-4o")

    # Import evaluator
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "agent_framework" / "evaluation"))
    from evaluator import LLMEvaluator
    evaluator = LLMEvaluator(model=evaluator_model)

    # Load tasks and deliverables
    tasks = get_tasks_by_type("action")
    deliverable_dir = Path("benchmarks/results/claude_results")

    results = []
    print(f"\n{'='*70}")
    print(f"EVALUATING CLAUDE CODE DELIVERABLES (evaluator: {evaluator_model})")
    print(f"{'='*70}\n")

    for task in tasks:
        tid = task["id"]
        dfile = deliverable_dir / f"task_{tid}_deliverable.txt"

        if not dfile.exists():
            print(f"  [SKIP] Task {tid}: no deliverable found")
            continue

        deliverable = dfile.read_text()
        print(f"  Evaluating Task {tid}: {task['name']} ({len(deliverable)} chars)...", end=" ", flush=True)

        try:
            eval_result = evaluator.evaluate_task(
                task_id=tid,
                task_description=task["description"],
                agent_output=deliverable,
                execution_log=[],  # Claude doesn't have a structured tool log
                metrics={
                    "tool_calls": 0,
                    "iterations": 1,
                    "elapsed_seconds": 60,  # approximate
                },
                ground_truth=task.get("ground_truth"),
                rubric=task.get("rubric"),
            )
            score = eval_result.get("overall_score", 0)
            dims = eval_result.get("dimension_scores", {})
            print(f"Score: {score}/100")

            results.append({
                "task_id": tid,
                "task_name": task["name"],
                "score": score,
                "dimension_scores": dims,
                "strengths": eval_result.get("strengths", []),
                "weaknesses": eval_result.get("weaknesses", []),
            })
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                "task_id": tid,
                "task_name": task["name"],
                "score": None,
                "error": str(e),
            })

    # Summary
    scored = [r for r in results if r.get("score") is not None]
    if scored:
        avg = sum(r["score"] for r in scored) / len(scored)
        print(f"\n{'='*70}")
        print(f"RESULTS: {len(scored)}/{len(results)} evaluated, avg score: {avg:.1f}/100")
        print(f"{'='*70}")
        for r in sorted(scored, key=lambda x: x["task_id"]):
            print(f"  Task {r['task_id']:2d}: {r['score']:5.1f}  {r['task_name']}")
        print(f"{'='*70}\n")

    # Save
    out_dir = Path("benchmarks/results/claude_results")
    summary = {
        "evaluator_model": evaluator_model,
        "timestamp": datetime.now().isoformat(),
        "results": results,
        "average_score": avg if scored else None,
    }
    out_file = out_dir / f"evaluation_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()
