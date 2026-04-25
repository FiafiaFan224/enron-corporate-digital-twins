"""
Memory Management for Email Analysis Agent

Handles working memory, tool history, and checkpoints.
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
import json


@dataclass
class ToolCall:
    """Represents a single tool execution"""
    tool_name: str
    args: Dict[str, Any]
    result: Any
    timestamp: str
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return asdict(self)


@dataclass
class AgentState:
    """Complete agent state during task execution"""
    task_id: Optional[int] = None
    goal: str = ""
    current_step: int = 0
    status: str = "planning"  # planning, executing, synthesizing, complete, error
    memory: Dict[str, Any] = field(default_factory=dict)
    tool_history: List[ToolCall] = field(default_factory=list)
    partial_results: Dict[str, Any] = field(default_factory=dict)
    plan_steps: List[Dict] = field(default_factory=list)
    iteration: int = 0

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "current_step": self.current_step,
            "status": self.status,
            "memory": self.memory,
            "tool_history": [tc.to_dict() for tc in self.tool_history],
            "partial_results": self.partial_results,
            "plan_steps": self.plan_steps,
            "iteration": self.iteration
        }


class AgentMemory:
    """
    Memory manager for agent

    Handles:
    - Working memory (key-value store for current task)
    - Tool call history (all tool executions)
    - Checkpoints (intermediate results for error recovery)
    - State persistence
    """

    def __init__(self):
        self.working_memory: Dict[str, Any] = {}
        self.tool_history: List[ToolCall] = []
        self.checkpoints: Dict[str, Any] = {}
        self.state: AgentState = AgentState()

    # ==================== Working Memory ====================

    def store(self, key: str, value: Any) -> None:
        """
        Store value in working memory

        Args:
            key: Memory key
            value: Value to store
        """
        self.working_memory[key] = value
        self.state.memory[key] = value

    def retrieve(self, key: str, default: Any = None) -> Any:
        """
        Retrieve value from working memory

        Args:
            key: Memory key
            default: Default value if key not found

        Returns:
            Stored value or default
        """
        return self.working_memory.get(key, default)

    def list_keys(self) -> List[str]:
        """
        List all memory keys

        Returns:
            List of keys in working memory
        """
        return list(self.working_memory.keys())

    def has_key(self, key: str) -> bool:
        """
        Check if key exists in memory

        Args:
            key: Memory key

        Returns:
            True if key exists
        """
        return key in self.working_memory

    def delete(self, key: str) -> None:
        """
        Delete key from memory

        Args:
            key: Memory key to delete
        """
        if key in self.working_memory:
            del self.working_memory[key]
        if key in self.state.memory:
            del self.state.memory[key]

    def clear_memory(self) -> None:
        """Clear all working memory"""
        self.working_memory.clear()
        self.state.memory.clear()

    # ==================== Tool History ====================

    def log_tool_call(self, tool_name: str, args: Dict[str, Any],
                      result: Any, success: bool = True,
                      error: Optional[str] = None) -> None:
        """
        Log a tool call to history

        Args:
            tool_name: Name of tool
            args: Tool arguments
            result: Tool result
            success: Whether call succeeded
            error: Error message if failed
        """
        tool_call = ToolCall(
            tool_name=tool_name,
            args=args,
            result=result,
            timestamp=datetime.now().isoformat(),
            success=success,
            error=error
        )

        self.tool_history.append(tool_call)
        self.state.tool_history.append(tool_call)

    def get_tool_history(self, last_n: Optional[int] = None) -> List[ToolCall]:
        """
        Get tool call history

        Args:
            last_n: Return only last N calls (None = all)

        Returns:
            List of ToolCall objects
        """
        if last_n is None:
            return self.tool_history
        return self.tool_history[-last_n:]

    def count_tool_calls(self) -> int:
        """
        Count total tool calls

        Returns:
            Number of tool calls made
        """
        return len(self.tool_history)

    def get_tool_usage_stats(self) -> Dict[str, int]:
        """
        Get statistics on tool usage

        Returns:
            Dict mapping tool name to usage count
        """
        stats = {}
        for tool_call in self.tool_history:
            stats[tool_call.tool_name] = stats.get(tool_call.tool_name, 0) + 1
        return stats

    # ==================== Checkpoints ====================

    def checkpoint(self, step_id: str, result: Any) -> None:
        """
        Save checkpoint for error recovery

        Args:
            step_id: Identifier for this checkpoint
            result: Result to checkpoint
        """
        self.checkpoints[step_id] = {
            "result": result,
            "timestamp": datetime.now().isoformat()
        }
        self.state.partial_results[step_id] = result

    def get_checkpoint(self, step_id: str) -> Optional[Any]:
        """
        Retrieve checkpoint

        Args:
            step_id: Checkpoint identifier

        Returns:
            Checkpointed result or None
        """
        checkpoint = self.checkpoints.get(step_id)
        return checkpoint["result"] if checkpoint else None

    def list_checkpoints(self) -> List[str]:
        """
        List all checkpoint IDs

        Returns:
            List of checkpoint identifiers
        """
        return list(self.checkpoints.keys())

    def clear_checkpoints(self) -> None:
        """Clear all checkpoints"""
        self.checkpoints.clear()
        self.state.partial_results.clear()

    # ==================== State Management ====================

    def update_state(self, **kwargs) -> None:
        """
        Update agent state

        Args:
            **kwargs: State fields to update
        """
        for key, value in kwargs.items():
            if hasattr(self.state, key):
                setattr(self.state, key, value)

    def get_state(self) -> AgentState:
        """
        Get current agent state

        Returns:
            AgentState object
        """
        return self.state

    def set_goal(self, goal: str) -> None:
        """Set task goal"""
        self.state.goal = goal

    def increment_iteration(self) -> None:
        """Increment iteration counter"""
        self.state.iteration += 1

    def next_step(self) -> None:
        """Move to next step"""
        self.state.current_step += 1

    # ==================== Persistence ====================

    def save_state(self, filepath: str) -> None:
        """
        Save state to file

        Args:
            filepath: Path to save state
        """
        state_dict = self.state.to_dict()

        with open(filepath, 'w') as f:
            json.dump(state_dict, f, indent=2, default=str)

    def load_state(self, filepath: str) -> None:
        """
        Load state from file

        Args:
            filepath: Path to load state from
        """
        with open(filepath, 'r') as f:
            state_dict = json.load(f)

        # Reconstruct state
        self.state = AgentState(
            task_id=state_dict.get("task_id"),
            goal=state_dict.get("goal", ""),
            current_step=state_dict.get("current_step", 0),
            status=state_dict.get("status", "planning"),
            memory=state_dict.get("memory", {}),
            partial_results=state_dict.get("partial_results", {}),
            plan_steps=state_dict.get("plan_steps", []),
            iteration=state_dict.get("iteration", 0)
        )

        # Reconstruct tool history
        self.tool_history = []
        for tc_dict in state_dict.get("tool_history", []):
            tool_call = ToolCall(
                tool_name=tc_dict["tool_name"],
                args=tc_dict["args"],
                result=tc_dict["result"],
                timestamp=tc_dict["timestamp"],
                success=tc_dict.get("success", True),
                error=tc_dict.get("error")
            )
            self.tool_history.append(tool_call)

        self.working_memory = self.state.memory.copy()
        self.checkpoints = {k: {"result": v, "timestamp": datetime.now().isoformat()}
                           for k, v in self.state.partial_results.items()}

    # ==================== Utility ====================

    def clear_all(self) -> None:
        """Clear all memory, history, and checkpoints"""
        self.working_memory.clear()
        self.tool_history.clear()
        self.checkpoints.clear()
        self.state = AgentState()

    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary of agent memory state

        Returns:
            Summary dict with key statistics
        """
        return {
            "goal": self.state.goal,
            "status": self.state.status,
            "current_step": self.state.current_step,
            "iteration": self.state.iteration,
            "memory_keys": len(self.working_memory),
            "tool_calls": len(self.tool_history),
            "checkpoints": len(self.checkpoints),
            "tool_usage": self.get_tool_usage_stats()
        }

    def print_summary(self) -> None:
        """Print human-readable summary"""
        summary = self.get_summary()

        print("\n=== Agent Memory Summary ===")
        print(f"Goal: {summary['goal']}")
        print(f"Status: {summary['status']}")
        print(f"Step: {summary['current_step']}")
        print(f"Iteration: {summary['iteration']}")
        print(f"Memory keys: {summary['memory_keys']}")
        print(f"Tool calls: {summary['tool_calls']}")
        print(f"Checkpoints: {summary['checkpoints']}")

        if summary['tool_usage']:
            print("\nTool Usage:")
            for tool, count in sorted(summary['tool_usage'].items(),
                                     key=lambda x: x[1], reverse=True):
                print(f"  {tool}: {count}")

        print("===========================\n")
