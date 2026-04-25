"""
Search Cache for reducing redundant tool calls

Caches search results to avoid repeated grep/find operations.
"""

import hashlib
import json
from typing import Any, Dict, List, Optional
from datetime import datetime, timedelta


class SearchCache:
    """
    Caches search results with TTL and smart pattern consolidation
    """

    def __init__(self, ttl_minutes: int = 15):
        """
        Initialize search cache

        Args:
            ttl_minutes: Cache time-to-live in minutes
        """
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.ttl = timedelta(minutes=ttl_minutes)
        self.hit_count = 0
        self.miss_count = 0

    def _generate_key(self, tool: str, args: Dict[str, Any]) -> str:
        """Generate cache key from tool and arguments"""
        # Create consistent key from tool and args
        key_data = {
            "tool": tool,
            "args": json.dumps(args, sort_keys=True)
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()

    def get(self, tool: str, args: Dict[str, Any]) -> Optional[Any]:
        """
        Get cached result if available and not expired

        Args:
            tool: Tool name
            args: Tool arguments

        Returns:
            Cached result or None
        """
        key = self._generate_key(tool, args)

        if key in self.cache:
            entry = self.cache[key]
            if datetime.now() - entry["timestamp"] < self.ttl:
                self.hit_count += 1
                return entry["result"]
            else:
                # Expired - remove from cache
                del self.cache[key]

        self.miss_count += 1
        return None

    def set(self, tool: str, args: Dict[str, Any], result: Any) -> None:
        """
        Store result in cache

        Args:
            tool: Tool name
            args: Tool arguments
            result: Result to cache
        """
        key = self._generate_key(tool, args)
        self.cache[key] = {
            "result": result,
            "timestamp": datetime.now(),
            "tool": tool,
            "args": args
        }

    def batch_search(self, patterns: List[str], path: str, tool_func: callable) -> Dict[str, Any]:
        """
        Perform batch search with caching

        Combines multiple patterns into one search and caches individually

        Args:
            patterns: List of search patterns
            path: Search path
            tool_func: Actual search function to call

        Returns:
            Combined search results
        """
        # Check if we have all patterns cached
        cached_results = {}
        uncached_patterns = []

        for pattern in patterns:
            cached = self.get("grep", {"pattern": pattern, "path": path})
            if cached is not None:
                cached_results[pattern] = cached
            else:
                uncached_patterns.append(pattern)

        # If all cached, return combined results
        if not uncached_patterns:
            return self._combine_results(cached_results)

        # Perform single search for all uncached patterns
        if uncached_patterns:
            combined_pattern = "|".join(f"({p})" for p in uncached_patterns)
            results = tool_func(pattern=combined_pattern, path=path, max_results=500)

            # Cache individual patterns
            for pattern in uncached_patterns:
                # Filter results for this specific pattern
                pattern_results = self._filter_results_for_pattern(results, pattern)
                self.set("grep", {"pattern": pattern, "path": path}, pattern_results)
                cached_results[pattern] = pattern_results

        return self._combine_results(cached_results)

    def _filter_results_for_pattern(self, results: Any, pattern: str) -> Any:
        """Filter combined results for specific pattern"""
        # Implementation depends on result format
        # This is a placeholder - adjust based on actual result structure
        if isinstance(results, list):
            return [r for r in results if pattern.lower() in str(r).lower()]
        return results

    def _combine_results(self, results_dict: Dict[str, Any]) -> List[Any]:
        """Combine multiple cached results"""
        combined = []
        seen = set()

        for pattern_results in results_dict.values():
            if isinstance(pattern_results, list):
                for item in pattern_results:
                    # Deduplicate based on string representation
                    item_key = str(item)
                    if item_key not in seen:
                        seen.add(item_key)
                        combined.append(item)

        return combined

    def clear(self) -> None:
        """Clear all cached entries"""
        self.cache.clear()
        self.hit_count = 0
        self.miss_count = 0

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total_requests = self.hit_count + self.miss_count
        hit_rate = (self.hit_count / total_requests * 100) if total_requests > 0 else 0

        return {
            "entries": len(self.cache),
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": f"{hit_rate:.1f}%",
            "memory_usage": sum(len(str(v)) for v in self.cache.values())
        }