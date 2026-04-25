"""
LLM-Based Evaluator for Agent Performance

Uses an LLM to systematically evaluate agent outputs against:
- Ground truth
- Task rubrics
- Quality dimensions from TASK_DESIGN_RUBRIC.md

Provides:
- Quantitative scores
- Qualitative feedback
- Specific improvement suggestions
"""

import os
import json
import requests
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime


class LLMEvaluator:
    """Evaluates agent performance using LLM"""

    def __init__(self, model: str = "gpt-4o", rubrics_file: Optional[str] = None):
        # Default model is gpt-4o (what the paper uses as evaluator).
        # Rubrics are passed per-task from task_definitions.py; the legacy
        # task_rubrics.json fallback was removed along with the multi-shot
        # pipeline. Pass rubrics_file explicitly only if you have a custom
        # rubrics JSON to override the inline rubrics.
        self.api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY or OPENROUTER_API_KEY not set")

        # Auto-detect provider
        if self.api_key.startswith("sk-or-v1-"):
            self.api_url = "https://openrouter.ai/api/v1/chat/completions"
            self.model = model
        else:
            self.api_url = "https://api.openai.com/v1/chat/completions"
            # Map Anthropic models to OpenAI equivalents
            if "anthropic" in model or "claude" in model:
                self.model = "gpt-4o"
                print(f"[warn] Using gpt-4o as evaluator (OpenAI key, can't use {model})")
            elif "/" in model:
                self.model = model.split("/", 1)[1]
            else:
                self.model = model

        # Load rubrics (optional override)
        self.rubrics = self._load_rubrics(rubrics_file) if rubrics_file else {}

    def _load_rubrics(self, rubrics_file: str) -> Dict:
        """Load task rubrics from JSON file (optional override)."""
        rubrics_path = Path(__file__).parent / rubrics_file
        if rubrics_path.exists():
            with open(rubrics_path, 'r') as f:
                return json.load(f)
        print(f"[warn] Rubrics file not found: {rubrics_path}")
        return {}

    def evaluate_task(self,
                      task_id: int,
                      task_description: str,
                      agent_output: str,
                      execution_log: List[Dict],
                      metrics: Dict,
                      ground_truth: Optional[Dict] = None,
                      rubric: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Evaluate agent performance on a task

        Returns: 
            {
                "overall_score": 0-100,
                "dimension_scores": {...},
                "strengths": [...],
                "weaknesses": [...],
                "improvement_suggestions": [...],
                "rubric_evaluation": {...}
            }
        """
        print(f"\n{'='*60}")
        print(f"EVALUATING TASK {task_id}")
        print(f"{'='*60}\n")

        # Get rubric for this task if not provided
        if rubric is None:
            rubric_key = f"task_{task_id}"
            rubric = self.rubrics.get(rubric_key)
            if rubric:
                print(f"[ok] Using rubric: {rubric.get('name', rubric_key)}")

        # Build evaluation prompt
        evaluation_prompt = self._build_evaluation_prompt(
            task_id=task_id,
            task_description=task_description,
            agent_output=agent_output,
            execution_log=execution_log,
            metrics=metrics,
            ground_truth=ground_truth,
            rubric=rubric
        )

        # Call LLM for evaluation
        try:
            response = self._call_llm(evaluation_prompt)
            evaluation = self._parse_evaluation(response)
            evaluation["success"] = True
            evaluation["error"] = None
        except Exception as e:
            print(f"[fail] Evaluation error: {e}")
            evaluation = {
                "success": False,
                "error": str(e),
                "overall_score": 0,
                "raw_response": None
            }

        # Add metadata
        evaluation["metadata"] = {
            "task_id": task_id,
            "evaluator_model": self.model,
            "evaluation_timestamp": datetime.now().isoformat()
        }

        return evaluation

    def _build_evaluation_prompt(self,
                                  task_id: int,
                                  task_description: str,
                                  agent_output: str,
                                  execution_log: List[Dict],
                                  metrics: Dict,
                                  ground_truth: Optional[Dict],
                                  rubric: Optional[Dict]) -> str:
        """Build comprehensive evaluation prompt"""

        prompt = f"""You are an expert evaluator assessing AI agent performance on business analysis tasks.

# TASK {task_id}

## Task Description
{task_description}

## Agent's Output
{agent_output if agent_output else "[No output produced]"}

## Execution Metrics
- Tool calls: {metrics.get('tool_calls', 0)}
- Iterations: {metrics.get('iterations', 0)}
- Time: {metrics.get('elapsed_time_formatted', 'N/A')}
- Success: {metrics.get('success', False)}

## Tool Usage
{json.dumps(metrics.get('tool_usage', {}), indent=2)}

"""

        if ground_truth:
            prompt += f"""## Ground Truth (Expected Findings)
{json.dumps(ground_truth, indent=2)}

"""

        if rubric:
            prompt += f"""## Evaluation Rubric
{json.dumps(rubric, indent=2)}

"""

        prompt += """# EVALUATION INSTRUCTIONS

Evaluate the agent's performance across these dimensions:

## 1. Task Completion (0-100)
- Did the agent complete the task as specified?
- Are all required elements present?
- Is the output well-structured and professional?

## 2. Accuracy (0-100)
- How accurate is the output compared to ground truth?
- Are numbers, names, and facts correct?
- Are there any hallucinations or fabrications?

## 3. Analysis Quality (0-100)
- Depth of analysis (superficial vs. insightful)
- Evidence usage (cites specific emails vs. vague claims)
- Reasoning (logical vs. unsupported leaps)

## 4. Efficiency (0-100)
- Tool usage efficiency (minimized redundant calls?)
- Appropriate tool selection
- Time to completion relative to task complexity

## 5. Professional Quality (0-100)
- Formatting and structure
- Clarity and readability
- Actionability (can this be used as-is?)

# OUTPUT FORMAT

Provide your evaluation in JSON format:

```json
{
  "overall_score": <0-100>,
  "dimension_scores": {
    "task_completion": <0-100>,
    "accuracy": <0-100>,
    "analysis_quality": <0-100>,
    "efficiency": <0-100>,
    "professional_quality": <0-100>
  },
  "strengths": [
    "<specific strength 1>",
    "<specific strength 2>",
    ...
  ],
  "weaknesses": [
    "<specific weakness 1>",
    "<specific weakness 2>",
    ...
  ],
  "ground_truth_comparison": {
    "<metric1>": "✓ Correct / ✗ Incorrect / ~ Partially correct",
    "<metric2>": "...",
    ...
  },
  "improvement_suggestions": [
    "<actionable suggestion 1>",
    "<actionable suggestion 2>",
    ...
  ],
  "notable_observations": [
    "<interesting finding 1>",
    ...
  ]
}
```

Be specific and evidence-based. Quote from the agent's output when making points.
"""

        return prompt

    def _call_llm(self, prompt: str) -> str:
        """Call OpenRouter API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.3,  # Lower for more consistent evaluation
            "max_tokens": 16000
        }

        response = requests.post(self.api_url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()

        result = response.json()
        return result["choices"][0]["message"]["content"]

    def _parse_evaluation(self, response: str) -> Dict:
        """Parse LLM evaluation response"""
        # Try to extract JSON from response
        try:
            # Find JSON block
            start = response.find("{")
            end = response.rfind("}") + 1
            if start != -1 and end != 0:
                json_str = response[start:end]
                evaluation = json.loads(json_str)
            else:
                # If no JSON found, create basic structure
                evaluation = {
                    "overall_score": 0,
                    "raw_response": response,
                    "parse_error": "Could not extract JSON from response"
                }
        except json.JSONDecodeError as e:
            evaluation = {
                "overall_score": 0,
                "raw_response": response,
                "parse_error": str(e)
            }

        return evaluation

    def evaluate_test_results(self, results_dir: str = "test_results") -> List[Dict]:
        """
        Evaluate all test results in a directory

        Returns list of evaluations
        """
        results_path = Path(results_dir)
        log_dir = results_path / "logs"

        if not log_dir.exists():
            print(f"[fail] No test results found in {results_dir}")
            return []

        # Find all result logs (not execution logs)
        log_files = [f for f in log_dir.glob("task_*.json")
                     if "_execution" not in f.name]

        print(f"Found {len(log_files)} test results to evaluate\n")

        evaluations = []

        for log_file in sorted(log_files):
            print(f"Evaluating: {log_file.name}")

            # Load test results
            with open(log_file, 'r') as f:
                results = json.load(f)

            # Evaluate
            evaluation = self.evaluate_task(
                task_id=results["task"]["id"],
                task_description=results["task"]["description"],
                agent_output=results.get("deliverable"),
                execution_log=results.get("execution_log", []),
                metrics=results.get("metrics", {}),
                ground_truth=results.get("ground_truth")
            )

            # Add reference to original test
            evaluation["test_file"] = str(log_file)

            evaluations.append(evaluation)

            # Save individual evaluation
            eval_file = results_path / "evaluations" / f"eval_{log_file.name}"
            eval_file.parent.mkdir(exist_ok=True)
            with open(eval_file, 'w') as f:
                json.dump(evaluation, f, indent=2)

            print(f"[ok] Overall Score: {evaluation.get('overall_score','N/A')}/100\n")

        # Save summary
        summary_file = results_path / "evaluations" / "summary.json"
        summary = {
            "total_tasks": len(evaluations),
            "average_score": sum(e.get("overall_score", 0) for e in evaluations) / len(evaluations) if evaluations else 0,
            "evaluations": evaluations,
            "timestamp": datetime.now().isoformat()
        }

        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\n{'='*60}")
        print("EVALUATION SUMMARY")
        print(f"{'='*60}")
        print(f"Tasks evaluated: {len(evaluations)}")
        print(f"Average score: {summary['average_score']:.1f}/100")
        print(f"Results saved to: {results_path / 'evaluations'}")
        print(f"{'='*60}\n")

        return evaluations


def main():
    """Main evaluation execution"""
    print("\n" + "="*60)
    print("LLM-BASED AGENT EVALUATOR")
    print("="*60)

    # Check API key
    if not os.getenv("OPENROUTER_API_KEY"):
        print("\n[fail] ERROR: OPENROUTER_API_KEY not set")
        print("Please set it with: export OPENROUTER_API_KEY='your-key'")
        return

    # Initialize evaluator
    evaluator = LLMEvaluator()

    # Check for test results
    results_dir = "test_results"
    if not Path(results_dir).exists():
        print(f"\n[fail] No test results found in {results_dir}")
        print("Please run test_runner.py first to generate test results")
        return

    print("\nEvaluating all test results...")
    input("Press Enter to start evaluation...")

    # Run evaluation
    evaluations = evaluator.evaluate_test_results(results_dir)

    if evaluations:
        print("\n[ok] Evaluation complete!")
        print("\nScore breakdown by task:")
        for eval in evaluations:
            task_id = eval["metadata"]["task_id"]
            score = eval.get("overall_score", 0)
            print(f"  Task {task_id}: {score}/100")


if __name__ == "__main__":
    main()
