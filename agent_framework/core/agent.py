"""
Email Analysis Agent with ReAct Loop and Planning

Implements the agent architecture with:
- ReAct (Reasoning + Acting) loop
- Planning capability for complex tasks
- Tool execution and memory management
"""

import json
import re
import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass

from tools import EmailTools
from memory import AgentMemory
from llm_client import OpenRouterClient
from search_cache import SearchCache
from safe_tools import SafeDataProcessor

# Configure logger
logger = logging.getLogger(__name__)


@dataclass
class Plan:
    """Represents an execution plan"""
    goal: str
    steps: List[Dict[str, Any]]
    estimated_tool_calls: int


class EmailAgent:
    """
    Autonomous agent for email analysis tasks

    Uses ReAct loop for execution and LLM for reasoning.
    """

    def __init__(self, maildir_path: str = "maildir",
                 api_key: Optional[str] = None,
                 model: str = "openai/gpt-4-turbo",
                 max_iterations: int = 100,
                 verbose: bool = True):
        """
        Initialize email agent

        Args:
            maildir_path: Path to maildir
            api_key: OpenRouter API key
            model: Model to use
            max_iterations: Maximum ReAct iterations
            verbose: Print progress if True
        """
        self.tools = EmailTools(maildir_path)
        self.memory = AgentMemory()
        self.llm = OpenRouterClient(api_key=api_key, model=model)
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.search_cache = SearchCache(ttl_minutes=30)  # Cache for 30 minutes
        self.safe_processor = SafeDataProcessor()

        # Wrap aggregate and sort_data with safe versions
        self._original_aggregate = self.tools.aggregate
        self._original_sort_data = self.tools.sort_data

        def safe_aggregate_wrapper(data, group_by, aggregate_func="count"):
            # Try safe version first
            result = self.safe_processor.safe_aggregate(data, group_by, aggregate_func)
            if "error" not in result:
                return result
            # Fallback to original if data is clean
            if isinstance(data, list) and all(isinstance(item, dict) for item in data):
                return self._original_aggregate(data, group_by, aggregate_func)
            return result

        def safe_sort_wrapper(data, key, reverse=False):
            # Use safe version
            result = self.safe_processor.safe_sort_data(data, key, reverse)
            if result:
                return result
            # Fallback to original if possible
            if isinstance(data, list) and all(isinstance(item, dict) for item in data):
                return self._original_sort_data(data, key, reverse)
            return []

        # Replace with safe versions
        self.tools.aggregate = safe_aggregate_wrapper
        self.tools.sort_data = safe_sort_wrapper

        # Available tools mapping
        self.available_tools = {
            "list_directory": self.tools.list_directory,
            "find_files": self.tools.find_files,
            "count_files": self.tools.count_files,
            "grep": self.tools.grep,
            "grep_count": self.tools.grep_count,
            "grep_files": self.tools.grep_files,
            "read_file": self.tools.read_file,
            "read_header": self.tools.read_header,
            "read_headers_batch": self.tools.read_headers_batch,
            "parse_email_headers": self.tools.parse_email_headers,
            "extract_pattern": self.tools.extract_pattern,
            "aggregate": self.tools.aggregate,
            "sort_data": self.tools.sort_data,
            "filter_by": self.tools.filter_by,
            "calculate": self.tools.calculate,
            "detect_patterns": self.tools.detect_patterns,
            "write_output": self.tools.write_output,
            "create_table": self.tools.create_table,
            "chunk_file_list": self.tools.chunk_file_list,
        }

    def execute_task(self, task_description: str,
                    person: str,
                    folder: Optional[str] = None,
                    use_planning: bool = False) -> str:
        """
        Execute a task using ReAct loop

        Args:
            task_description: Natural language task description
            person: Person identifier (e.g., "allen-p")
            folder: Optional specific folder
            use_planning: Create plan first if True

        Returns:
            Final result/deliverable
        """
        # Enhance task description with structured requirements
        enhanced_task = self._enhance_task_description(task_description)

        # Initialize task
        self.memory.clear_all()
        self.memory.set_goal(enhanced_task)
        self.memory.update_state(status="planning", task_id=None)

        if self.verbose:
            logger.info(f"\n{'='*60}")
            logger.info(f"TASK: {task_description}")
            logger.info(f"PERSON: {person}")
            if folder:
                logger.info(f"FOLDER: {folder}")
            logger.info(f"{'='*60}\n")

        # Create context
        context = {
            "person": person,
            "folder": folder,
            "base_path": person  # All paths are relative to EmailTools base_path (maildir/)
        }

        # Optional: Create plan first for complex tasks
        plan = None
        if use_planning:
            plan = self.create_plan(task_description, context)
            if self.verbose:
                logger.info(f"\n[PLAN] Created {len(plan.steps)}-step plan")
                for i, step in enumerate(plan.steps, 1):
                    logger.info(f"  {i}. {step.get('action', 'unknown')}: {step.get('description', '')}")
                logger.info("")

        # Execute with ReAct loop
        self.memory.update_state(status="executing")
        result = self.react_loop(task_description, context, plan)

        # Finalize
        self.memory.update_state(status="complete")

        if self.verbose:
            logger.info(f"\n{'='*60}")
            logger.info(f"TASK COMPLETE")
            logger.info(f"Tool calls: {self.memory.count_tool_calls()}")
            logger.info(f"Iterations: {self.memory.state.iteration}")
            logger.info(f"{'='*60}\n")

        return result

    def react_loop(self, goal: str, context: Dict[str, Any],
                   plan: Optional[Plan] = None) -> str:
        """
        ReAct (Reasoning + Acting) loop

        Args:
            goal: Task goal
            context: Execution context
            plan: Optional execution plan

        Returns:
            Final result
        """
        conversation_history = []
        tool_call_history = []  # Track recent tool calls to prevent loops
        max_duplicate_threshold = 10  # Allow same call up to 10 times (reading files is often necessary)

        for iteration in range(self.max_iterations):
            self.memory.increment_iteration()

            if self.verbose:
                logger.debug(f"\n--- Iteration {iteration + 1} ---")

            # THOUGHT: Determine next action
            thought, action, args = self.think_and_act(
                goal, context, conversation_history, plan
            )

            if self.verbose:
                logger.debug(f"THOUGHT: {thought}")
                logger.debug(f"ACTION: {action}({json.dumps(args, indent=2)})")

            # Check for completion
            if action == "FINISH":
                final_result = args.get("result", "Task completed")
                if self.verbose:
                    logger.info(f"\nFINISH: {final_result[:200]}...")
                return final_result

            # Record this call for loop detection
            call_signature = f"{action}:{json.dumps(args, sort_keys=True)}"
            tool_call_history.append(call_signature)

            # Check for repetitive tool calls (loop detection)
            # Only check recent history (sliding window of last 30 calls)
            recent_history = tool_call_history[-30:] if len(tool_call_history) > 30 else tool_call_history
            duplicate_count = recent_history.count(call_signature)
            loop_warning_prefix = ""

            if duplicate_count >= max_duplicate_threshold:
                loop_warning_prefix = (f"[LOOP WARNING: You've called {action} with these args "
                                     f"{duplicate_count} times recently. Consider moving to next step.]\n\n")
                if self.verbose:
                    logger.warning(f"LOOP DETECTED: {action} called {duplicate_count} times with same args")

            # EXECUTE: Run the tool (even if loop detected, to provide real data)
            try:
                observation = self.execute_tool(action, args)

                # Prepend loop warning if detected
                if loop_warning_prefix:
                    observation = loop_warning_prefix + str(observation)

                # Log successful tool call
                self.memory.log_tool_call(action, args, observation, success=True)

                if self.verbose:
                    obs_str = str(observation)
                    if len(obs_str) > 200:
                        obs_str = obs_str[:200] + "..."
                    logger.debug(f"OBSERVATION: {obs_str}")

            except Exception as e:
                error_msg = str(e)
                observation = f"ERROR: {error_msg}"

                # Log failed tool call
                self.memory.log_tool_call(action, args, None,
                                         success=False, error=error_msg)

                if self.verbose:
                    logger.error(f"ERROR: {error_msg}")

            # Update conversation history
            conversation_history.append({
                "iteration": iteration + 1,
                "thought": thought,
                "action": action,
                "args": args,
                "observation": observation
            })

            # REFLECTION: Store results in memory
            self.reflect_and_store(observation, action)

        # Max iterations reached
        if self.verbose:
            logger.warning(f"\n[WARNING] Max iterations ({self.max_iterations}) reached")

        # Return best effort result
        return self.synthesize_final_result(goal, conversation_history)

    def think_and_act(self, goal: str, context: Dict[str, Any],
                      history: List[Dict], plan: Optional[Plan]) -> Tuple[str, str, Dict]:
        """
        Use LLM to decide next action (THOUGHT → ACTION)

        Args:
            goal: Task goal
            context: Execution context
            history: Conversation history
            plan: Optional plan to follow

        Returns:
            (thought, action_name, action_args)
        """
        # Build prompt
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(goal, context, history, plan)

        messages = self.llm.create_prompt(system_prompt, user_prompt)

        # Get LLM response with retry logic for missing ARGS
        max_retries = 2
        for attempt in range(max_retries):
            response = self.llm.chat(messages)

            # Parse response
            thought, action, args = self._parse_llm_response(response)

            # Check if ARGS are missing (empty dict) for non-FINISH actions
            if action != "FINISH" and action != "UNKNOWN" and not args:
                if attempt < max_retries - 1:
                    # Retry with warning message
                    if self.verbose:
                        logger.warning(f"ARGS parsing failed (attempt {attempt + 1}), retrying...")

                    # Add warning to prompt
                    retry_warning = ("\n\nWARNING: Your previous response was missing ARGS. "
                                   "You MUST provide ARGS as a valid JSON object with ALL required parameters. "
                                   "Review the EXAMPLES in the system prompt.")
                    messages[-1]["content"] += retry_warning
                    continue
                else:
                    if self.verbose:
                        logger.error(f"ARGS parsing failed after {max_retries} attempts")

            # Success - args are valid or action is FINISH/UNKNOWN
            break

        return thought, action, args

    def _enhance_task_description(self, task_description: str) -> str:
        """
        Enhance task description with structured requirements

        Args:
            task_description: Original task description

        Returns:
            Enhanced task description with clear requirements
        """
        # Parse task to identify required sections
        sections_indicators = {
            "STAKEHOLDERS": ["stakeholder", "people", "key person", "direct report"],
            "TIMELINE": ["timeline", "schedule", "when", "dates", "week-by-week"],
            "BUDGET": ["budget", "cost", "expense", "spending"],
            "EMAIL TEMPLATE": ["template", "draft", "compose", "email format"],
            "ACTION ITEMS": ["action", "task", "todo", "outstanding"],
            "RECOMMENDATIONS": ["recommend", "suggest", "propose", "advice"],
            "ANALYSIS": ["analyze", "examine", "review", "assess"],
            "SUMMARY": ["summary", "overview", "key points", "highlights"]
        }

        # Identify required sections from task
        required_sections = []
        task_lower = task_description.lower()
        for section, keywords in sections_indicators.items():
            if any(kw in task_lower for kw in keywords):
                required_sections.append(section)

        # Build structured requirements
        enhanced = f"""{task_description}

EXECUTION REQUIREMENTS:
1. COMPLETE ALL SECTIONS - Do not skip any required deliverables
2. USE SPECIFIC DATA - Extract actual names, dates, amounts from emails
3. MINIMUM EVIDENCE - Read at least 5-10 relevant emails
4. STRUCTURE OUTPUT - Use clear sections with headers
5. NO PLACEHOLDERS - Avoid generic terms like "Person A" or "Department X"
"""

        if required_sections:
            enhanced += "\nMANDATORY SECTIONS (all must be included):\n"
            for section in required_sections:
                enhanced += f"- {section}\n"

        enhanced += """
QUALITY CHECKLIST:
□ Read sufficient emails (5+ minimum)
□ Extracted specific names/dates/amounts
□ All required sections included
□ No generic placeholders used
□ Clear structure with headers
□ Evidence-based conclusions

Remember: Provide complete analysis even if some data is missing (mark gaps with [DATA UNAVAILABLE])"""

        return enhanced

    def _build_system_prompt(self) -> str:
        """Build system prompt with tool descriptions"""
        return """You are an AI agent that analyzes email data from the Enron email dataset. You have access to tools for searching, reading, and analyzing emails.

CRITICAL REQUIREMENTS:
1. YOU MUST ALWAYS PROVIDE A DELIVERABLE - never apologize without delivering results
2. If data is incomplete, provide partial analysis with clear markers:
   - Use "[DATA UNAVAILABLE]" for missing information
   - Use "[INSUFFICIENT DATA - PLACEHOLDER]" for required but missing sections
   - Use "[REQUIRES FURTHER ANALYSIS]" for sections needing more investigation
3. ALWAYS include ALL required sections in your deliverable, even if some are incomplete
4. DO NOT ask for permission to continue - provide your best analysis with what you have

IMPORTANT: Enron email files are named with numbers (e.g., "1.", "2.", "10.", "100.").
Use pattern "[0-9]*" to find email files, NOT "*.eml" or other patterns.

AVAILABLE TOOLS:
- list_directory(path): List contents of directory
- find_files(pattern, path): Find files matching pattern (e.g., "[0-9]*" for emails)
- count_files(path, pattern): Count files in directory
- grep(pattern, path, context_lines, max_results): Search file contents with regex
- grep_count(pattern, path): Count pattern matches (faster, no content returned)
- grep_files(pattern, path, max_results): Get file paths containing pattern
- read_file(file_path, lines): Read entire file or specific line range
- read_header(file_path, header): Extract single email header (e.g., "Subject", "From", "Date")
- read_headers_batch(file_paths, headers): Extract multiple headers from multiple files (EFFICIENT! Max 50 files/batch)
- chunk_file_list(file_paths, chunk_size): Split large file lists into chunks (default 50 files per chunk)
- aggregate(data, group_by, aggregate_func): Group and aggregate data (func: "count", "sum", "avg", "min", "max")
- sort_data(data, key, reverse): Sort list of dicts by key
- filter_by(data, field, operator, value): Filter data (operators: "equals", "contains", "gt", "lt", "regex")
- calculate(expression, variables): Safely evaluate math expression
- detect_patterns(file_paths, pattern_type): Detect email patterns (types: "subject_prefix")
- create_table(data, columns): Create markdown table from data

RESPONSE FORMAT - YOU MUST FOLLOW THIS EXACTLY:

THOUGHT: [Your reasoning about what to do next]
ACTION: [exact_tool_name]
ARGS: {JSON object with ALL required parameters}

CRITICAL: You MUST provide ALL required parameters in ARGS as valid JSON.

EXAMPLES:

Example 1 - Find email files:
THOUGHT: I need to find all email files in the sent folder
ACTION: find_files
ARGS: {"pattern": "[0-9]*", "path": "allen-p/sent"}

Example 2 - Search for pattern:
THOUGHT: Search for emails mentioning "budget" in December 2000
ACTION: grep
ARGS: {"pattern": "budget", "path": "delainey-d/sent", "context_lines": 0, "max_results": 100}

Example 3 - Read specific file:
THOUGHT: Read the first email file to examine structure
ACTION: read_file
ARGS: {"file_path": "allen-p/sent/1.", "lines": null}

Example 4 - Extract headers from multiple files:
THOUGHT: Get From and Date headers from all sent emails
ACTION: read_headers_batch
ARGS: {"file_paths": ["allen-p/sent/1.", "allen-p/sent/2.", "allen-p/sent/3."], "headers": ["From", "Date", "Subject"]}

Example 5 - Count files:
THOUGHT: Count total emails in inbox
ACTION: count_files
ARGS: {"path": "beck-s/inbox", "pattern": "[0-9]*"}

Example 6 - Aggregate data:
THOUGHT: Count emails by recipient
ACTION: aggregate
ARGS: {"data": "email_headers", "group_by": "To", "aggregate_func": "count"}

Example 7 - Process large file lists:
THOUGHT: I need to read headers from 200+ emails, must chunk them first
ACTION: chunk_file_list
ARGS: {"file_paths": ["allen-p/sent/1.", "allen-p/sent/2.", "..."], "chunk_size": 50}

Example 8 - Finish task:
THOUGHT: I have completed the analysis and compiled the deliverable
ACTION: FINISH
ARGS: {"result": "# Task Results\n\n1. Total emails: 562\n2. December 2000: 34 emails..."}

GUIDELINES:
- ALWAYS provide complete ARGS with all required parameters
- Use read_headers_batch for reading multiple emails (10x faster than read_file)
  * IMPORTANT: Maximum 50 files per batch to avoid timeouts!
  * For larger sets, chunk into multiple calls
- Use grep_count for quick counting (don't need content)
- Use count_files instead of find_files when you only need counts
- Store intermediate results in memory for reference
- Be efficient: aim for <15 tool calls for most tasks
- AVOID repetitive calls - if you've already called a tool with same args, use stored result
- When searching, start with broader patterns then narrow down if needed
- For date filtering, use grep on Date headers efficiently
- When done, provide complete deliverable in FINISH result
"""

    def _build_user_prompt(self, goal: str, context: Dict,
                           history: List[Dict], plan: Optional[Plan]) -> str:
        """Build user prompt with task and context"""
        prompt = f"""GOAL: {goal}

CONTEXT:
- Person: {context.get('person')}
- Person's email path: {context.get('base_path')}/ (use this as the starting path for tools)
"""
        if context.get('folder'):
            prompt += f"- Focus on folder: {context.get('folder')}\n"

        # Add plan if available
        if plan:
            prompt += f"\nPLAN TO FOLLOW:\n"
            for i, step in enumerate(plan.steps, 1):
                prompt += f"{i}. {step.get('description', step.get('action'))}\n"

        # Add memory state
        memory_keys = self.memory.list_keys()
        if memory_keys:
            prompt += f"\nMEMORY (stored values):\n"
            for key in memory_keys[:10]:  # Show first 10
                value = self.memory.retrieve(key)
                value_str = str(value)
                if len(value_str) > 100:
                    value_str = value_str[:100] + "..."
                prompt += f"- {key}: {value_str}\n"

        # Add recent history
        if history:
            prompt += f"\nRECENT ACTIONS:\n"
            for entry in history[-3:]:  # Last 3 actions
                obs_str = str(entry['observation'])
                obs_preview = obs_str[:100] + "..." if len(obs_str) > 100 else obs_str
                prompt += f"- {entry['action']}: {obs_preview}\n"

        prompt += "\nWhat should you do next?"

        return prompt

    def _parse_llm_response(self, response: str) -> Tuple[str, str, Dict]:
        """
        Parse LLM response into thought, action, args

        Args:
            response: LLM response text

        Returns:
            (thought, action, args)
        """
        # Extract THOUGHT
        thought_match = re.search(r'THOUGHT:\s*(.+?)(?=ACTION:|$)', response, re.DOTALL)
        thought = thought_match.group(1).strip() if thought_match else "No thought provided"

        # Extract ACTION
        action_match = re.search(r'ACTION:\s*(\w+)', response)
        action = action_match.group(1).strip() if action_match else "UNKNOWN"

        # Extract ARGS (JSON) - improved parsing
        args = {}
        args_match = re.search(r'ARGS:\s*(\{)', response, re.DOTALL)

        if args_match:
            start_pos = args_match.start(1)
            # Find matching closing brace
            brace_count = 0
            end_pos = start_pos

            for i, char in enumerate(response[start_pos:], start=start_pos):
                if char == '{':
                    brace_count += 1
                elif char == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_pos = i + 1
                        break

            if end_pos > start_pos:
                args_str = response[start_pos:end_pos]
                try:
                    args = json.loads(args_str)
                except json.JSONDecodeError as e:
                    # Try to clean up JSON
                    args_str = re.sub(r'//.*?\n', '\n', args_str)  # Remove single-line comments
                    args_str = re.sub(r'/\*.*?\*/', '', args_str, flags=re.DOTALL)  # Remove multi-line comments
                    try:
                        args = json.loads(args_str)
                    except json.JSONDecodeError:
                        # Last resort: log the error for debugging
                        if self.verbose:
                            logger.warning(f"Failed to parse ARGS JSON: {e}")
                            logger.warning(f"ARGS string: {args_str[:200]}")
                        args = {}

        return thought, action, args

    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Any:
        """
        Execute a tool with arguments

        Args:
            tool_name: Name of tool
            args: Tool arguments

        Returns:
            Tool result
        """
        if tool_name not in self.available_tools:
            raise ValueError(f"Unknown tool: {tool_name}. Available tools: {list(self.available_tools.keys())}")

        # Check cache for search operations
        if tool_name in ["grep", "grep_files", "grep_count", "find_files"]:
            cached_result = self.search_cache.get(tool_name, args)
            if cached_result is not None:
                if self.verbose:
                    logger.debug(f"CACHE HIT for {tool_name}")
                return cached_result

        tool_func = self.available_tools[tool_name]

        # Validate arguments before execution
        import inspect
        sig = inspect.signature(tool_func)
        required_params = [
            p.name for p in sig.parameters.values()
            if p.default == inspect.Parameter.empty and p.name != 'self'
        ]

        missing_params = [p for p in required_params if p not in args]
        if missing_params:
            raise ValueError(
                f"Tool '{tool_name}' missing required arguments: {missing_params}. "
                f"Required: {required_params}. "
                f"You provided: {list(args.keys()) if args else 'empty args'}. "
                f"Check the EXAMPLES in the system prompt for correct usage."
            )

        # Special handling: resolve memory references for data processing tools
        if tool_name in ["filter_by", "sort_data", "aggregate"]:
            if "data" in args and isinstance(args["data"], str):
                # Data is a memory key - retrieve it
                memory_key = args["data"]
                actual_data = self.memory.retrieve(memory_key)
                if actual_data is None:
                    raise ValueError(f"Memory key '{memory_key}' not found. Available keys: {self.memory.list_keys()}")
                args = {**args, "data": actual_data}

        # Execute tool
        try:
            result = tool_func(**args)

            # Cache search results
            if tool_name in ["grep", "grep_files", "grep_count", "find_files"]:
                self.search_cache.set(tool_name, args, result)
                if self.verbose:
                    logger.debug(f"CACHED result for {tool_name}")

        except TypeError as e:
            raise ValueError(
                f"Error calling tool '{tool_name}' with args {args}: {str(e)}. "
                f"Check the EXAMPLES in the system prompt for correct argument format."
            )

        return result

    def reflect_and_store(self, observation: Any, action: str) -> None:
        """
        Reflect on observation and store useful values in memory

        Args:
            observation: Tool result
            action: Tool that was executed
        """
        # Store commonly useful results
        if action in ["count_files", "grep_count"]:
            # Store counts with descriptive keys
            self.memory.store(f"{action}_result", observation)

        elif action == "find_files":
            # Store file lists
            if isinstance(observation, list):
                self.memory.store("file_list", observation)
                self.memory.store("file_count", len(observation))

        elif action == "read_headers_batch":
            # Store extracted headers
            if isinstance(observation, list):
                self.memory.store("email_headers", observation)

        elif action in ["aggregate", "sort_data"]:
            # Store aggregated/sorted results
            self.memory.store(f"{action}_result", observation)

    def create_plan(self, goal: str, context: Dict) -> Plan:
        """
        Create execution plan for complex tasks

        Args:
            goal: Task goal
            context: Execution context

        Returns:
            Plan object
        """
        system_prompt = """You are a planning expert for email analysis tasks.
Given a goal, create a step-by-step plan using available tools.

AVAILABLE TOOLS:
list_directory, find_files, count_files, grep, grep_count, grep_files,
read_file, read_header, read_headers_batch, aggregate, sort_data, filter_by,
calculate, detect_patterns, create_table

RESPONSE FORMAT (JSON):
{
  "steps": [
    {"step": 1, "action": "find_files", "description": "Find all sent emails", "args": {"pattern": "[0-9]*", "path": "allen-p/sent"}},
    {"step": 2, "action": "grep", "description": "Filter by December 2000", "args": {"pattern": "Date:.*Dec 2000", "path": "..."}},
    ...
  ],
  "estimated_tool_calls": 8
}
"""

        user_prompt = f"""Create a plan for this task:

GOAL: {goal}
CONTEXT: {json.dumps(context, indent=2)}

Provide a detailed step-by-step plan in JSON format."""

        messages = self.llm.create_prompt(system_prompt, user_prompt)
        response = self.llm.chat(messages)

        # Parse JSON plan
        try:
            # Extract JSON from response
            json_match = re.search(r'\{.+\}', response, re.DOTALL)
            if json_match:
                plan_data = json.loads(json_match.group(0))
                return Plan(
                    goal=goal,
                    steps=plan_data.get("steps", []),
                    estimated_tool_calls=plan_data.get("estimated_tool_calls", len(plan_data.get("steps", [])))
                )
        except:
            pass

        # Fallback: empty plan
        return Plan(goal=goal, steps=[], estimated_tool_calls=0)

    def synthesize_final_result(self, goal: str, history: List[Dict]) -> str:
        """
        Synthesize final result from conversation history

        Args:
            goal: Original goal
            history: Conversation history

        Returns:
            Final deliverable
        """
        system_prompt = """You are synthesizing the final result of an email analysis task.
Review the actions taken and observations, then provide a complete deliverable.

CRITICAL: You MUST provide a structured deliverable with ALL required sections.
- If data is missing, use placeholders like "[DATA UNAVAILABLE]"
- Never apologize without providing results
- Include partial analysis rather than no analysis"""

        # Build summary of findings
        findings = []
        for entry in history:
            if entry.get("observation") and "ERROR" not in str(entry["observation"]):
                findings.append(f"- {entry['action']}: {str(entry['observation'])[:200]}")

        user_prompt = f"""GOAL: {goal}

FINDINGS:
{chr(10).join(findings)}

MEMORY:
{json.dumps(dict(list(self.memory.working_memory.items())[:10]), indent=2)}

Provide a complete answer to the goal based on these findings."""

        messages = self.llm.create_prompt(system_prompt, user_prompt)
        response = self.llm.chat(messages)

        return response

    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics"""
        return {
            "memory": self.memory.get_summary(),
            "llm": self.llm.get_usage_stats()
        }
