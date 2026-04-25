"""
LLM Client for OpenRouter API

Supports multiple models through OpenRouter.
"""

import os
import requests
from typing import List, Dict, Optional, Any
import json
import time
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry


class OpenRouterClient:
    """
    Client for OpenRouter API

    Supports various models: GPT-4, Claude, Gemini, etc.
    """

    def __init__(self, api_key: Optional[str] = None,
                 model: str = "openai/gpt-4-turbo",
                 temperature: float = 0.7,
                 max_tokens: int = 16000,
                 timeout: int = 300):
        """
        Initialize OpenRouter client

        Args:
            api_key: OpenRouter API key (or use OPENROUTER_API_KEY env var)
            model: Model identifier (default: Gemini 2.0 Flash - free tier)
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum response tokens
            timeout: Request timeout in seconds (default: 300)
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("API key required (set OPENAI_API_KEY or OPENROUTER_API_KEY env var)")

        # Auto-detect provider from key prefix
        if self.api_key.startswith("sk-or-v1-"):
            self.api_url = "https://openrouter.ai/api/v1/chat/completions"
            self.provider = "openrouter"
        else:
            self.api_url = "https://api.openai.com/v1/chat/completions"
            self.provider = "openai"

        # Strip OpenRouter model prefixes for direct OpenAI calls
        self.model = model
        if self.provider == "openai" and "/" in self.model:
            provider_prefix = self.model.split("/")[0]
            if provider_prefix == "openai":
                self.model = self.model.split("/", 1)[1]
            elif provider_prefix == "anthropic":
                # Can't call Anthropic models via OpenAI API; fall back
                print(f"[warn] Cannot use {self.model} with OpenAI key, falling back to gpt-4o-mini")
                self.model = "gpt-4o-mini"

        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

        # Track usage
        self.total_tokens_used = 0
        self.call_count = 0

        # Setup session with retry logic
        self.session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=2,  # Wait 2, 4, 8 seconds between retries
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=5, pool_maxsize=10)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def chat(self, messages: List[Dict[str, str]],
             temperature: Optional[float] = None,
             max_tokens: Optional[int] = None,
             **kwargs) -> str:
        """
        Send chat completion request

        Args:
            messages: List of message dicts with "role" and "content"
            temperature: Override default temperature
            max_tokens: Override default max_tokens
            **kwargs: Additional API parameters

        Returns:
            Model response text
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/enron-agent",  # Optional
            "X-Title": "Enron Email Agent"  # Optional
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature or self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            **kwargs
        }

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.session.post(self.api_url, headers=headers,
                                            json=payload, timeout=self.timeout)
                response.raise_for_status()

                result = response.json()

                # Extract response
                message = result["choices"][0]["message"]["content"]

                # Track usage
                usage = result.get("usage", {})
                tokens = usage.get("total_tokens", 0)
                self.total_tokens_used += tokens
                self.call_count += 1

                return message

            except requests.exceptions.Timeout as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff
                    print(f"Request timeout (attempt {attempt + 1}/{max_retries}), retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    # Try a faster model as fallback on last attempt
                    if attempt == max_retries - 2:
                        fallback = "gpt-4o-mini" if self.provider == "openai" else "anthropic/claude-3-haiku"
                        payload["model"] = fallback
                        print(f"Switching to faster model: {fallback}")
                else:
                    raise RuntimeError(f"API request timed out after {max_retries} attempts: {e}")
            except requests.exceptions.RequestException as e:
                raise RuntimeError(f"API request failed: {e}")

    def create_prompt(self, system: str, user: str) -> List[Dict[str, str]]:
        """
        Create message list from system and user prompts

        Args:
            system: System prompt
            user: User prompt

        Returns:
            List of message dicts
        """
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]

    def get_usage_stats(self) -> Dict[str, Any]:
        """
        Get API usage statistics

        Returns:
            Dict with usage stats
        """
        return {
            "model": self.model,
            "total_tokens": self.total_tokens_used,
            "call_count": self.call_count,
            "avg_tokens_per_call": (self.total_tokens_used / self.call_count
                                   if self.call_count > 0 else 0)
        }


# Available models on OpenRouter
AVAILABLE_MODELS = {
    # Anthropic Claude
    "claude-3.5-sonnet": "anthropic/claude-3.5-sonnet",
    "claude-3-opus": "anthropic/claude-3-opus",
    "claude-3-sonnet": "anthropic/claude-3-sonnet",
    "claude-3-haiku": "anthropic/claude-3-haiku",

    # OpenAI
    "gpt-4": "openai/gpt-4",
    "gpt-4-turbo": "openai/gpt-4-turbo",
    "gpt-4o": "openai/gpt-4o",
    "gpt-3.5-turbo": "openai/gpt-3.5-turbo",

    # Google
    "gemini-pro": "google/gemini-pro",
    "gemini-pro-1.5": "google/gemini-pro-1.5",

    # Meta
    "llama-3-70b": "meta-llama/llama-3-70b-instruct",
    "llama-3-8b": "meta-llama/llama-3-8b-instruct",

    # Mistral
    "mistral-large": "mistralai/mistral-large",
    "mistral-medium": "mistralai/mistral-medium",

    # Free models (for testing)
    "free-claude": "anthropic/claude-3-haiku:free",
    "free-gpt3.5": "openai/gpt-3.5-turbo:free",
}


def get_model_id(model_name: str) -> str:
    """
    Get full model ID from short name

    Args:
        model_name: Short model name (e.g., "claude-3.5-sonnet")

    Returns:
        Full model ID for OpenRouter
    """
    return AVAILABLE_MODELS.get(model_name, model_name)
