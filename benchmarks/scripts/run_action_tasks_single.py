#!/usr/bin/env python3
"""
Single-Shot Batch Runner for ACTION_TASKS (11-20)

"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent_framework.execution.runner import TaskRunner
from tasks import get_tasks_by_type


def main():
    print("\n" + "=" * 80)
    print("SINGLE-SHOT BATCH RUNNER: ACTION_TASKS (11-20)")
    print("=" * 80)

    # Check API key
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("\nERROR: No API key set (OPENAI_API_KEY or OPENROUTER_API_KEY)")
        sys.exit(1)

    # Configuration
    agent_model = os.getenv("AGENT_MODEL", "gpt-4o-mini")
    evaluator_model = os.getenv("EVALUATOR_MODEL", "gpt-4o")
    output_dir = "benchmarks/results/action_tasks_single_shot"

    print(f"\n  Agent model:     {agent_model}")
    print(f"  Evaluator model: {evaluator_model}")
    print(f"  Output dir:      {output_dir}")
    print("=" * 80 + "\n")

    # Load tasks
    tasks = get_tasks_by_type("action")
    print(f"Loaded {len(tasks)} tasks (IDs: {[t['id'] for t in tasks]})\n")

    # Initialize runner
    runner = TaskRunner(output_dir=output_dir, maildir_path="maildir")

    # Optionally load evaluator
    evaluator = None
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent.parent / "agent_framework" / "evaluation"))
        from evaluator import LLMEvaluator
        evaluator = LLMEvaluator(model=evaluator_model)
        print("Evaluator initialized\n")
    except Exception as e:
        print(f"Warning: Could not initialize evaluator ({e}). Skipping evaluation.\n")

    # Run each task
    results = []
    start_time = time.time()

    for i, task in enumerate(tasks, 1):
        task_id = task["id"]
        print(f"\n{'=' * 80}")
        print(f"TASK {i}/{len(tasks)}: {task['name']} (ID: {task_id})")
        print(f"{'=' * 80}\n")

        task_start = time.time()

        try:
            result = runner.run_task(
                task_id=task_id,
                task_description=task["description"],
                person=task["person"],
                folder=task.get("folder"),
                model=agent_model,
                max_iterations=task.get("max_iterations", 60),
                use_planning=task.get("use_planning", False),
                verbose=True,
            )

            task_time = time.time() - task_start

            # Evaluate if we have an evaluator and a deliverable
            score = None
            eval_result = None
            if evaluator and result.deliverable:
                try:
                    eval_result = evaluator.evaluate_task(
                        task_id=task_id,
                        task_description=task["description"],
                        agent_output=result.deliverable,
                        execution_log=result.execution_log,
                        metrics={
                            "tool_calls": result.tool_calls,
                            "iterations": result.iterations,
                            "elapsed_seconds": result.elapsed_seconds,
                        },
                        ground_truth=task.get("ground_truth"),
                        rubric=task.get("rubric"),
                    )
                    score = eval_result.get("overall_score", 0)
                except Exception as e:
                    print(f"  Evaluation failed: {e}")

            results.append({
                "task_id": task_id,
                "task_name": task["name"],
                "status": "success" if result.success else "failed",
                "score": score,
                "deliverable_length": len(result.deliverable) if result.deliverable else 0,
                "tool_calls": result.tool_calls,
                "iterations": result.iterations,
                "tokens": result.total_tokens,
                "elapsed_time": task_time,
                "error": result.error,
            })

            icon = "OK" if result.success else "FAIL"
            score_str = f"{score}/100" if score is not None else "N/A"
            print(f"\n  [{icon}] Task {task_id}: score={score_str}, "
                  f"tools={result.tool_calls}, iters={result.iterations}, "
                  f"time={task_time / 60:.1f}min\n")

        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Saving progress.")
            break
        except Exception as e:
            task_time = time.time() - task_start
            print(f"\n  [FAIL] Task {task_id}: {e} ({task_time / 60:.1f}min)\n")
            results.append({
                "task_id": task_id,
                "task_name": task["name"],
                "status": "error",
                "score": None,
                "error": str(e),
                "elapsed_time": task_time,
            })

    # Save summary
    total_time = time.time() - start_time
    summary = {
        "config": {
            "agent_model": agent_model,
            "evaluator_model": evaluator_model,
            "mode": "single_shot",
        },
        "execution_time": f"{total_time / 60:.1f} min",
        "results": results,
        "statistics": calc_stats(results),
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    # Print final summary
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"  Total time: {total_time / 60:.1f} min")
    print(f"  Model: {agent_model}")

    successful = [r for r in results if r["status"] == "success"]
    scored = [r for r in successful if r.get("score") is not None]

    print(f"  Completed: {len(successful)}/{len(results)}")
    if scored:
        avg = sum(r["score"] for r in scored) / len(scored)
        print(f"  Avg score: {avg:.1f}/100")

    print(f"\n  Per-task:")
    for r in results:
        score_str = f"{r['score']}/100" if r.get("score") is not None else "N/A"
        status = "OK" if r["status"] == "success" else "FAIL"
        print(f"    [{status}] Task {r['task_id']}: {score_str}  ({r.get('elapsed_time', 0) / 60:.1f}min)")

    print(f"\n  Results saved to: {summary_file}")
    print("=" * 80 + "\n")


def calc_stats(results):
    successful = [r for r in results if r["status"] == "success"]
    scored = [r for r in successful if r.get("score") is not None]
    if not scored:
        return {}
    return {
        "total_tasks": len(results),
        "successful": len(successful),
        "scored": len(scored),
        "average_score": sum(r["score"] for r in scored) / len(scored),
        "max_score": max(r["score"] for r in scored),
        "min_score": min(r["score"] for r in scored),
        "avg_tool_calls": sum(r.get("tool_calls", 0) for r in successful) / len(successful),
        "avg_time_min": sum(r.get("elapsed_time", 0) for r in successful) / len(successful) / 60,
    }


if __name__ == "__main__":
    main()
