"""Core agent components"""

# Import with fallback for different import contexts
try:
    from .agent import EmailAgent
    from .tools import EmailTools
    from .memory import AgentMemory
    from .llm_client import OpenRouterClient
except ImportError:
    # Fallback for direct imports
    from agent import EmailAgent
    from tools import EmailTools
    from memory import AgentMemory
    from llm_client import OpenRouterClient

__all__ = ["EmailAgent", "EmailTools", "AgentMemory", "OpenRouterClient"]
