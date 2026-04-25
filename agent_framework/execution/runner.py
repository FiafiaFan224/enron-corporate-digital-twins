"""
Task Runner for Single-Shot Agent Execution

Refactored from agent_benchmarks/test_runner.py
Cleaner, more modular design.
"""

import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
from dataclasses import dataclass, asdict

# Configure logger
logger = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    """Results from a single agent execution"""
    task_id: int
    task_description: str
    person: str
    folder: Optional[str]
    model: str

    # Execution details
    success: bool
    error: Optional[str]
    deliverable: Optional[str]

    # Timing
    start_time: str
    end_time: str
    elapsed_seconds: float

    # Metrics
    tool_calls: int
    iterations: int
    llm_calls: int
    total_tokens: int

    # Logs
    execution_log: List[Dict]
    tool_usage: Dict[str, int]

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return asdict(self)


class TaskRunner:
    """Executes agent tasks and logs results"""

    def __init__(self, output_dir: str = "results", maildir_path: str = "../maildir"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.maildir_path = maildir_path

        # Create subdirectories
        (self.output_dir / "logs").mkdir(exist_ok=True)
        (self.output_dir / "deliverables").mkdir(exist_ok=True)

    def run_task(self,
                 task_id: int,
                 task_description: str,
                 person: str,
                 folder: Optional[str] = None,
                 model: str = "gpt-4o-mini",
                 max_iterations: int = 100,
                 use_planning: bool = False,
                 previous_feedback: Optional[Dict] = None,
                 verbose: bool = True) -> ExecutionResult:
        """
        Execute a single task

        Args:
            task_id: Task identifier
            task_description: Task description (optionally includes previous feedback)
            person: Email owner (e.g., "allen-p")
            folder: Optional specific folder
            model: LLM model to use
            max_iterations: Max ReAct iterations
            use_planning: Whether to create plan first
            previous_feedback: Optional feedback from previous round
            verbose: Print progress

        Returns:
            ExecutionResult with all details
        """
        # Import here to avoid circular dependencies
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent / "core"))
        from agent import EmailAgent

        if verbose:
            logger.info(f"\n{'='*60}")
            logger.info(f"TASK {task_id}: {task_description[:60]}...")
            logger.info(f"Person: {person}, Folder: {folder or 'all'}")
            logger.info(f"Model: {model}")
            if previous_feedback:
                logger.info(f"Round: {previous_feedback.get('round', 'N/A')}")
                logger.info(f"Previous Score: {previous_feedback.get('score', 'N/A')}")
            logger.info(f"{'='*60}\n")

        start_time = time.time()

        # Initialize agent
        agent = EmailAgent(
            maildir_path=self.maildir_path,
            model=model,
            max_iterations=max_iterations,
            verbose=verbose
        )

        # Capture execution log
        execution_log = []
        original_execute_tool = agent.execute_tool

        def logged_execute_tool(tool_name: str, args: Dict) -> Any:
            """Wrapper to log all tool executions"""
            tool_start = time.time()
            try:
                result = original_execute_tool(tool_name, args)
                tool_time = time.time() - tool_start

                execution_log.append({
                    "type": "tool_call",
                    "tool": tool_name,
                    "args": args,
                    "result": str(result)[:500] if result else None,
                    "success": True,
                    "time_seconds": tool_time,
                    "timestamp": datetime.now().isoformat()
                })
                return result
            except Exception as e:
                tool_time = time.time() - tool_start
                execution_log.append({
                    "type": "tool_call",
                    "tool": tool_name,
                    "args": args,
                    "error": str(e),
                    "success": False,
                    "time_seconds": tool_time,
                    "timestamp": datetime.now().isoformat()
                })
                raise

        agent.execute_tool = logged_execute_tool

        # Modify task description to include feedback if provided
        enhanced_description = task_description
        if previous_feedback:
            feedback_context = self._format_feedback_context(previous_feedback)
            enhanced_description = f"{task_description}\n\n{feedback_context}"

        # Execute task
        try:
            result = agent.execute_task(
                task_description=enhanced_description,
                person=person,
                folder=folder,
                use_planning=use_planning
            )
            success = True
            error = None
        except Exception as e:
            result = None
            success = False
            error = str(e)
            if verbose:
                logger.error(f"\n[fail] ERROR: {error}\n")

        end_time = time.time()

        # Collect metrics
        stats = agent.get_stats() if success else {}

        # Create result object
        execution_result = ExecutionResult(
            task_id=task_id,
            task_description=task_description,
            person=person,
            folder=folder,
            model=model,
            success=success,
            error=error,
            deliverable=result,
            start_time=datetime.fromtimestamp(start_time).isoformat(),
            end_time=datetime.fromtimestamp(end_time).isoformat(),
            elapsed_seconds=end_time - start_time,
            tool_calls=stats.get("memory", {}).get("tool_calls", 0),
            iterations=stats.get("memory", {}).get("iteration", 0),
            llm_calls=stats.get("llm", {}).get("call_count", 0),
            total_tokens=stats.get("llm", {}).get("total_tokens", 0),
            execution_log=execution_log,
            tool_usage=stats.get("memory", {}).get("tool_usage", {})
        )

        # Save results
        self._save_results(execution_result, previous_feedback)

        if verbose:
            self._print_summary(execution_result)

        return execution_result

    def _format_feedback_context(self, feedback: Dict) -> str:
        """Format previous feedback as context for next round"""
        context = f"""
## FEEDBACK FROM PREVIOUS ATTEMPT (Round {feedback.get('round', 'N/A')})

**Previous Score: {feedback.get('score', 0)}/100**

### Strengths:
{self._format_list(feedback.get('strengths', []))}

### Weaknesses:
{self._format_list(feedback.get('weaknesses', []))}

### Improvement Suggestions:
{self._format_list(feedback.get('suggestions', []))}

**Your goal is to address these weaknesses and implement the suggestions to improve your performance.**
"""
        return context

    def _format_list(self, items: List[str]) -> str:
        """Format list as markdown"""
        if not items:
            return "- None specified"
        return "\n".join(f"- {item}" for item in items)

    def _save_results(self, result: ExecutionResult, feedback: Optional[Dict] = None):
        """Save execution results"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        round_suffix = f"_round{feedback['round'] + 1}" if feedback else ""

        # Full JSON log
        log_file = self.output_dir / "logs" / f"task_{result.task_id:02d}{round_suffix}_{timestamp}.json"
        with open(log_file, 'w') as f:
            json.dump(result.to_dict(), f, indent=2)

        # Deliverable (if successful)
        if result.deliverable:
            deliverable_file = self.output_dir / "deliverables" / f"task_{result.task_id:02d}{round_suffix}_{timestamp}.txt"
            with open(deliverable_file, 'w') as f:
                f.write(result.deliverable)

    def _print_summary(self, result: ExecutionResult):
        """Log execution summary"""
        logger.info(f"\n{'='*60}")
        logger.info("EXECUTION SUMMARY")
        logger.info(f"{'='*60}")
        logger.info(f"Status: {'[ok] SUCCESS' if result.success else'[fail] FAILED'}")
        logger.info(f"Time: {result.elapsed_seconds/60:.1f} min" if result.elapsed_seconds > 60 else f"{result.elapsed_seconds:.1f} sec")
        logger.info(f"Tool calls: {result.tool_calls}")
        logger.info(f"Iterations: {result.iterations}")
        logger.info(f"Tokens: {result.total_tokens}")

        if result.deliverable:
            logger.info(f"\nDeliverable: {len(result.deliverable)} chars")
            logger.info(f"Preview:\n{'-'*60}")
            logger.info(result.deliverable[:300])
            if len(result.deliverable) > 300:
                logger.info("...")
        logger.info(f"{'='*60}\n")
