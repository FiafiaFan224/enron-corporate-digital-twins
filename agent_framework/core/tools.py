"""
Core Tools for Email Analysis Agent

Implements the 10 must-have tools plus important efficiency tools.
"""

import os
import re
import subprocess
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from collections import Counter, defaultdict
import email
from email import policy


@dataclass
class Match:
    """Represents a grep match result"""
    file: str
    line_num: int
    line: str
    context: List[str] = None


@dataclass
class FileInfo:
    """File metadata"""
    path: str
    size: int
    exists: bool
    is_file: bool
    line_count: Optional[int] = None


class EmailTools:
    """Core tools for email analysis tasks"""

    def __init__(self, base_path: str = "maildir"):
        """
        Initialize tools with base maildir path

        Args:
            base_path: Root path to maildir (default: "maildir")
        """
        self.base_path = Path(base_path)
        if not self.base_path.exists():
            raise ValueError(f"Maildir path does not exist: {base_path}")

    # ==================== File System Tools ====================

    def list_directory(self, path: str) -> List[str]:
        """
        List contents of a directory

        Args:
            path: Relative path from base_path

        Returns:
            List of directory contents (files and folders)
        """
        full_path = self.base_path / path
        if not full_path.exists():
            raise FileNotFoundError(f"Directory not found: {path}")

        if not full_path.is_dir():
            raise ValueError(f"Path is not a directory: {path}")

        # Filter out hidden files and system files
        contents = [item.name for item in full_path.iterdir()
                   if not item.name.startswith('.')]
        return sorted(contents)

    def find_files(self, pattern: str, path: str) -> List[str]:
        """
        Recursively find files matching pattern

        Args:
            pattern: File pattern (e.g., "[0-9]*" for email files)
            path: Starting directory path

        Returns:
            List of matching file paths (relative to base_path)
        """
        full_path = self.base_path / path
        if not full_path.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        matches = []

        # Convert shell pattern to regex
        regex_pattern = pattern.replace('*', '.*').replace('?', '.')
        regex = re.compile(f"^{regex_pattern}$")

        # Walk directory tree
        for root, dirs, files in os.walk(full_path):
            # Filter out hidden directories
            dirs[:] = [d for d in dirs if not d.startswith('.')]

            for filename in files:
                if regex.match(filename):
                    file_path = Path(root) / filename
                    # Return path relative to base_path
                    rel_path = file_path.relative_to(self.base_path)
                    matches.append(str(rel_path))

        return sorted(matches)

    def count_files(self, path: str, pattern: str = "*") -> int:
        """
        Count files in directory (optimized - doesn't return list)

        Args:
            path: Directory path
            pattern: File pattern (default: "*" for all files)

        Returns:
            Number of matching files
        """
        files = self.find_files(pattern, path)
        return len(files)

    def get_file_info(self, file_path: str) -> FileInfo:
        """
        Get file metadata without reading content

        Args:
            file_path: Path to file

        Returns:
            FileInfo object with metadata
        """
        full_path = self.base_path / file_path

        if not full_path.exists():
            return FileInfo(
                path=file_path,
                size=0,
                exists=False,
                is_file=False,
                line_count=None
            )

        size = full_path.stat().st_size
        is_file = full_path.is_file()

        # Count lines if it's a text file
        line_count = None
        if is_file:
            try:
                with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:
                    line_count = sum(1 for _ in f)
            except:
                pass

        return FileInfo(
            path=file_path,
            size=size,
            exists=True,
            is_file=is_file,
            line_count=line_count
        )

    # ==================== Content Search Tools ====================

    def grep(self, pattern: str, path: str,
             context_lines: int = 0, max_results: int = 1000,
             case_insensitive: bool = False) -> List[Match]:
        """
        Search file contents for pattern (regex supported)

        Args:
            pattern: Regex pattern to search for
            path: File or directory path
            context_lines: Number of context lines to include
            max_results: Maximum number of matches to return
            case_insensitive: Ignore case if True

        Returns:
            List of Match objects
        """
        full_path = self.base_path / path

        if not full_path.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        # Compile regex
        flags = re.IGNORECASE if case_insensitive else 0
        regex = re.compile(pattern, flags)

        matches = []

        # Get list of files to search
        if full_path.is_file():
            files = [full_path]
        else:
            # Find all email files in directory
            file_paths = self.find_files("[0-9]*", path)
            files = [self.base_path / fp for fp in file_paths]

        for file_path in files:
            if len(matches) >= max_results:
                break

            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    lines = f.readlines()

                for i, line in enumerate(lines):
                    if len(matches) >= max_results:
                        break

                    if regex.search(line):
                        # Extract context if requested
                        context = None
                        if context_lines > 0:
                            start = max(0, i - context_lines)
                            end = min(len(lines), i + context_lines + 1)
                            context = [lines[j].rstrip() for j in range(start, end)]

                        rel_path = file_path.relative_to(self.base_path)
                        matches.append(Match(
                            file=str(rel_path),
                            line_num=i + 1,
                            line=line.rstrip(),
                            context=context
                        ))
            except Exception as e:
                # Skip files that can't be read
                continue

        return matches

    def grep_count(self, pattern: str, path: str,
                   case_insensitive: bool = False) -> int:
        """
        Count matches without returning content (optimized)

        Args:
            pattern: Regex pattern
            path: File or directory path
            case_insensitive: Ignore case if True

        Returns:
            Number of matches
        """
        matches = self.grep(pattern, path, max_results=999999,
                           case_insensitive=case_insensitive)
        return len(matches)

    def grep_files(self, pattern: str, path: str,
                   max_results: int = 1000,
                   case_insensitive: bool = False) -> List[str]:
        """
        Return only file paths containing pattern

        Args:
            pattern: Regex pattern
            path: Directory path
            max_results: Maximum files to return
            case_insensitive: Ignore case if True

        Returns:
            List of file paths containing pattern
        """
        full_path = self.base_path / path

        if not full_path.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        flags = re.IGNORECASE if case_insensitive else 0
        regex = re.compile(pattern, flags)

        matching_files = []

        # Find all email files
        file_paths = self.find_files("[0-9]*", path)

        for file_path in file_paths:
            if len(matching_files) >= max_results:
                break

            full_file_path = self.base_path / file_path

            try:
                with open(full_file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()

                if regex.search(content):
                    matching_files.append(file_path)
            except:
                continue

        return matching_files

    # ==================== File Reading Tools ====================

    def read_file(self, file_path: str,
                  lines: Optional[Tuple[int, int]] = None) -> str:
        """
        Read file contents (or specific line range)

        Args:
            file_path: Path to file
            lines: Optional (start, end) line numbers (1-indexed)

        Returns:
            File contents as string
        """
        full_path = self.base_path / file_path

        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:
                if lines is None:
                    return f.read()
                else:
                    start, end = lines
                    all_lines = f.readlines()
                    # Convert to 0-indexed
                    selected_lines = all_lines[start-1:end]
                    return ''.join(selected_lines)
        except Exception as e:
            raise IOError(f"Error reading file {file_path}: {e}")

    def read_header(self, file_path: str, header: str) -> Optional[str]:
        """
        Extract specific email header (optimized)

        Args:
            file_path: Path to email file
            header: Header name (e.g., "Subject", "Date", "From")

        Returns:
            Header value or None if not found
        """
        full_path = self.base_path / file_path

        if not full_path.exists():
            return None

        try:
            with open(full_path, 'r', encoding='utf-8', errors='ignore') as f:
                # Read only header section (stop at first blank line)
                for line in f:
                    line = line.rstrip()
                    if not line:  # Empty line = end of headers
                        break

                    # Check if this line starts with the header we want
                    if line.startswith(f"{header}:"):
                        value = line[len(header)+1:].strip()
                        return value

                    # Handle multi-line headers (continuation lines start with space/tab)
                    if line.startswith((' ', '\t')) and hasattr(self, '_last_header'):
                        if self._last_header == header:
                            return self._last_value + ' ' + line.strip()

                    # Track last header for multi-line handling
                    if ':' in line:
                        self._last_header = line.split(':')[0]
                        if self._last_header == header:
                            self._last_value = line.split(':', 1)[1].strip()
        except Exception as e:
            return None

        return None

    def read_headers_batch(self, file_paths, headers: List[str]) -> List[Dict[str, str]]:
        """
        Extract headers from multiple files efficiently

        Args:
            file_paths: List of email file paths OR glob pattern string (e.g., "person/folder/*")
            headers: List of header names to extract

        Returns:
            List of dicts with file path and header values
        """
        # Handle glob pattern if string provided
        if isinstance(file_paths, str):
            # Extract path and pattern from glob string
            if '*' in file_paths:
                parts = file_paths.rsplit('/', 1)
                if len(parts) == 2:
                    path, pattern = parts
                    file_paths = self.find_files(pattern, path)
                else:
                    file_paths = []
            else:
                file_paths = [file_paths]

        # IMPORTANT: Limit batch size to prevent timeouts
        MAX_BATCH_SIZE = 50
        if len(file_paths) > MAX_BATCH_SIZE:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Batch size {len(file_paths)} exceeds recommended limit {MAX_BATCH_SIZE}. "
                         f"Processing first {MAX_BATCH_SIZE} files only. Consider chunking your requests.")
            file_paths = file_paths[:MAX_BATCH_SIZE]

        results = []

        for file_path in file_paths:
            header_values = {"file": file_path}

            for header in headers:
                value = self.read_header(file_path, header)
                header_values[header] = value

            results.append(header_values)

        return results

    def parse_email_headers(self, file_path: str) -> Dict[str, str]:
        """
        Parse all standard email headers into dict

        Args:
            file_path: Path to email file

        Returns:
            Dict of all email headers
        """
        full_path = self.base_path / file_path

        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            with open(full_path, 'rb') as f:
                msg = email.message_from_binary_file(f, policy=policy.default)

            headers = {}
            for key in msg.keys():
                headers[key] = msg.get(key)

            return headers
        except Exception as e:
            raise IOError(f"Error parsing email {file_path}: {e}")

    # ==================== Data Processing Tools ====================

    def extract_pattern(self, text: str, pattern: str) -> List[str]:
        """
        Extract all matches of regex pattern from text

        Args:
            text: Input text
            pattern: Regex pattern

        Returns:
            List of matched strings
        """
        regex = re.compile(pattern)
        return regex.findall(text)

    def aggregate(self, data: List[Dict], group_by: str,
                  aggregate_func: str = "count") -> Dict[str, Any]:
        """
        Group and aggregate data

        Args:
            data: List of dicts
            group_by: Field to group by
            aggregate_func: "count", "sum", "avg", "min", "max"

        Returns:
            Dict mapping group values to aggregated results
        """
        if not data:
            return {}

        # Group data
        groups = defaultdict(list)
        for item in data:
            key = item.get(group_by)
            if key is not None:
                groups[key].append(item)

        # Aggregate
        results = {}

        if aggregate_func == "count":
            for key, items in groups.items():
                results[key] = len(items)

        elif aggregate_func == "sum":
            for key, items in groups.items():
                # Sum first numeric field found
                for item in items:
                    for k, v in item.items():
                        if k != group_by and isinstance(v, (int, float)):
                            results[key] = results.get(key, 0) + v
                            break

        elif aggregate_func == "avg":
            sums = {}
            counts = {}
            for key, items in groups.items():
                for item in items:
                    for k, v in item.items():
                        if k != group_by and isinstance(v, (int, float)):
                            sums[key] = sums.get(key, 0) + v
                            counts[key] = counts.get(key, 0) + 1
                            break

            for key in sums:
                results[key] = sums[key] / counts[key]

        elif aggregate_func == "min":
            for key, items in groups.items():
                values = []
                for item in items:
                    for k, v in item.items():
                        if k != group_by and isinstance(v, (int, float)):
                            values.append(v)
                            break
                if values:
                    results[key] = min(values)

        elif aggregate_func == "max":
            for key, items in groups.items():
                values = []
                for item in items:
                    for k, v in item.items():
                        if k != group_by and isinstance(v, (int, float)):
                            values.append(v)
                            break
                if values:
                    results[key] = max(values)

        return results

    def sort_data(self, data: List[Dict], key: str,
                  reverse: bool = False) -> List[Dict]:
        """
        Sort list of dicts by key

        Args:
            data: List of dicts
            key: Field to sort by
            reverse: Sort descending if True

        Returns:
            Sorted list
        """
        return sorted(data, key=lambda x: x.get(key, ''), reverse=reverse)

    def filter_by(self, data: List[Dict], field: str,
                  operator: str, value: Any) -> List[Dict]:
        """
        Filter data by condition

        Args:
            data: List of dicts
            field: Field to filter on
            operator: "equals", "contains", "gt", "lt", "gte", "lte", "in", "regex"
            value: Value to compare against

        Returns:
            Filtered list
        """
        results = []

        for item in data:
            item_value = item.get(field)
            if item_value is None:
                continue

            match = False

            if operator == "equals":
                match = item_value == value
            elif operator == "not_equals":
                match = item_value != value
            elif operator == "contains":
                match = value in str(item_value)
            elif operator == "not_contains":
                match = value not in str(item_value)
            elif operator == "gt":
                match = item_value > value
            elif operator == "lt":
                match = item_value < value
            elif operator == "gte":
                match = item_value >= value
            elif operator == "lte":
                match = item_value <= value
            elif operator == "in":
                match = item_value in value
            elif operator == "not_in":
                match = item_value not in value
            elif operator == "regex":
                match = bool(re.search(value, str(item_value)))

            if match:
                results.append(item)

        return results

    def calculate(self, expression: str, variables: Dict[str, Any]) -> float:
        """
        Evaluate mathematical expression safely

        Args:
            expression: Math expression (e.g., "(a / b) * 100")
            variables: Dict of variable values

        Returns:
            Calculated result
        """
        # Create safe evaluation environment
        safe_dict = {
            '__builtins__': {},
            'abs': abs,
            'min': min,
            'max': max,
            'sum': sum,
            'len': len,
            'round': round,
        }

        # Add variables
        safe_dict.update(variables)

        try:
            result = eval(expression, safe_dict)
            return float(result)
        except Exception as e:
            raise ValueError(f"Error calculating expression '{expression}': {e}")

    def detect_patterns(self, file_paths: List[str],
                       pattern_type: str) -> Dict[str, int]:
        """
        Detect common patterns in email collections

        Args:
            file_paths: List of email file paths
            pattern_type: "subject_prefix", "time_clustering", etc.

        Returns:
            Dict mapping pattern to count
        """
        if pattern_type == "subject_prefix":
            prefixes = Counter()

            for file_path in file_paths:
                subject = self.read_header(file_path, "Subject")
                if subject:
                    # Check common prefixes
                    if subject.startswith("Re:"):
                        prefixes["Re:"] += 1
                    elif subject.startswith("RE:"):
                        prefixes["RE:"] += 1
                    elif subject.startswith("FW:") or subject.startswith("Fw:"):
                        prefixes["FW:"] += 1
                    elif subject.startswith("Fwd:"):
                        prefixes["Fwd:"] += 1
                    else:
                        prefixes["Original"] += 1

            return dict(prefixes)

        # Add more pattern types as needed
        return {}

    # ==================== Output Generation Tools ====================

    def chunk_file_list(self, file_paths: List[str], chunk_size: int = 50) -> List[List[str]]:
        """
        Split a large list of files into chunks for batch processing

        Args:
            file_paths: List of file paths to chunk
            chunk_size: Maximum files per chunk (default 50)

        Returns:
            List of file path chunks
        """
        chunks = []
        for i in range(0, len(file_paths), chunk_size):
            chunks.append(file_paths[i:i + chunk_size])
        return chunks

    def write_output(self, content: str, format: str = "text") -> str:
        """
        Format and return output

        Args:
            content: Output content
            format: "text", "markdown", "json"

        Returns:
            Formatted output string
        """
        if format == "text":
            return content
        elif format == "markdown":
            return content  # Already markdown formatted
        elif format == "json":
            import json
            try:
                return json.dumps(content, indent=2)
            except:
                return content
        else:
            return content

    def create_table(self, data: List[Dict], columns: List[str]) -> str:
        """
        Create formatted markdown table

        Args:
            data: List of dicts
            columns: Column names to include

        Returns:
            Markdown table string
        """
        if not data:
            return ""

        # Create header
        header = "| " + " | ".join(columns) + " |"
        separator = "|" + "|".join(["-" * (len(col) + 2) for col in columns]) + "|"

        # Create rows
        rows = []
        for item in data:
            row_values = [str(item.get(col, "")) for col in columns]
            row = "| " + " | ".join(row_values) + " |"
            rows.append(row)

        return "\n".join([header, separator] + rows)
