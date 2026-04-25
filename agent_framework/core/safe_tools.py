"""
Safe wrapper for tools with error recovery

Provides error recovery for data processing functions.
"""

import json
from typing import List, Dict, Any, Union
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class SafeDataProcessor:
    """Safe data processing with error recovery"""

    @staticmethod
    def safe_aggregate(data: Union[List[Dict], str, Any],
                      group_by: str,
                      aggregate_func: str = "count") -> Dict[str, Any]:
        """
        Safe aggregate with error recovery

        Args:
            data: List of dicts or string representation
            group_by: Field to group by
            aggregate_func: "count", "sum", "avg", "min", "max"

        Returns:
            Dict mapping group values to aggregated results or error info
        """
        try:
            # Handle different input types
            if isinstance(data, str):
                # Try to parse JSON
                try:
                    data = json.loads(data)
                except json.JSONDecodeError:
                    # If not JSON, might be memory key or error
                    return {
                        "error": "Invalid data format",
                        "partial_data": {},
                        "input_type": type(data).__name__
                    }

            if not isinstance(data, list):
                # Convert single item to list
                data = [data] if data else []

            if not data:
                return {}

            # Ensure all items are dicts
            clean_data = []
            for item in data:
                if isinstance(item, dict):
                    clean_data.append(item)
                elif isinstance(item, str):
                    # Try to parse string as dict
                    try:
                        parsed = json.loads(item)
                        if isinstance(parsed, dict):
                            clean_data.append(parsed)
                    except:
                        # Skip invalid items
                        logger.warning(f"Skipping invalid item: {item[:100]}")
                        continue

            # Group data safely
            groups = defaultdict(list)
            skipped = 0

            for item in clean_data:
                try:
                    key = item.get(group_by)
                    if key is not None:
                        groups[str(key)].append(item)  # Convert key to string for safety
                    else:
                        skipped += 1
                except Exception as e:
                    logger.warning(f"Error processing item: {e}")
                    skipped += 1

            # Aggregate safely
            results = {}
            if aggregate_func == "count":
                for key, items in groups.items():
                    results[key] = len(items)
            elif aggregate_func == "sum":
                for key, items in groups.items():
                    total = 0
                    for item in items:
                        # Try to extract numeric value
                        for field in item.values():
                            if isinstance(field, (int, float)):
                                total += field
                                break
                    results[key] = total
            elif aggregate_func == "avg":
                for key, items in groups.items():
                    values = []
                    for item in items:
                        for field in item.values():
                            if isinstance(field, (int, float)):
                                values.append(field)
                                break
                    results[key] = sum(values) / len(values) if values else 0
            elif aggregate_func in ["min", "max"]:
                for key, items in groups.items():
                    values = []
                    for item in items:
                        for field in item.values():
                            if isinstance(field, (int, float)):
                                values.append(field)
                                break
                    if values:
                        results[key] = min(values) if aggregate_func == "min" else max(values)
                    else:
                        results[key] = None

            if skipped > 0:
                results["_skipped_items"] = skipped

            return results

        except Exception as e:
            # Return partial results with error info
            return {
                "error": str(e),
                "partial_data": {},
                "recovery_attempted": True
            }

    @staticmethod
    def safe_sort_data(data: Union[List[Dict], str, Any],
                      key: str,
                      reverse: bool = False) -> List[Dict]:
        """
        Safe sort with error recovery

        Args:
            data: List of dicts or string representation
            key: Field to sort by
            reverse: Sort descending if True

        Returns:
            Sorted list or empty list with error logged
        """
        try:
            # Handle different input types
            if isinstance(data, str):
                try:
                    data = json.loads(data)
                except json.JSONDecodeError:
                    logger.error(f"Cannot parse data as JSON: {data[:100]}")
                    return []

            if not isinstance(data, list):
                data = [data] if data else []

            # Ensure all items are dicts
            clean_data = []
            for item in data:
                if isinstance(item, dict):
                    clean_data.append(item)
                elif hasattr(item, 'get'):  # Duck typing for dict-like objects
                    clean_data.append(dict(item))

            # Safe sort with fallback for missing keys
            def safe_key(item):
                value = item.get(key, '')
                # Handle None values
                if value is None:
                    return '' if not reverse else 'zzz'  # Sort None to end
                return value

            return sorted(clean_data, key=safe_key, reverse=reverse)

        except Exception as e:
            logger.error(f"Sort failed: {e}")
            # Return original data if available, otherwise empty list
            if isinstance(data, list):
                return data
            return []

    @staticmethod
    def safe_extract_recipients(email_data: Union[str, Dict, List]) -> List[str]:
        """
        Safely extract recipient emails from various formats

        Args:
            email_data: Email data in various formats

        Returns:
            List of recipient email addresses
        """
        recipients = []

        try:
            # Handle string format (raw email or To field)
            if isinstance(email_data, str):
                # Look for To: field
                import re
                to_match = re.search(r'To:\s*([^\n\r]+)', email_data, re.IGNORECASE)
                if to_match:
                    to_field = to_match.group(1)
                else:
                    to_field = email_data

                # Extract email addresses
                email_pattern = r'[\w\.-]+@[\w\.-]+\.\w+'
                recipients = re.findall(email_pattern, to_field)

                # Also handle comma-separated format
                if ',' in to_field and not recipients:
                    parts = to_field.split(',')
                    for part in parts:
                        part = part.strip()
                        if '@' in part:
                            recipients.append(part)

            # Handle dict format
            elif isinstance(email_data, dict):
                to_field = email_data.get('To', email_data.get('to', ''))
                if to_field:
                    return SafeDataProcessor.safe_extract_recipients(to_field)

            # Handle list format
            elif isinstance(email_data, list):
                for item in email_data:
                    recipients.extend(SafeDataProcessor.safe_extract_recipients(item))

        except Exception as e:
            logger.error(f"Failed to extract recipients: {e}")

        # Remove duplicates and clean
        clean_recipients = []
        seen = set()
        for r in recipients:
            r = r.strip().lower()
            if r and r not in seen:
                seen.add(r)
                clean_recipients.append(r)

        return clean_recipients