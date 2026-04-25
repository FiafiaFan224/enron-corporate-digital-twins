#!/usr/bin/env python3
"""
Enron extractor: Weekly project-centric LLM extraction.

Responsibilities:
- Parse + date-filter emails from maildir
- Group by ISO week, call LLM (GPT-4o-mini) per week in sub-batches
- Cache each week's result as llm_outputs/cache/week_YYYY-WXX.json
- After all LLM calls, delegate table building + dedup to build_tables_from_cache.py

Usage:
    python3 extract_schema.py                     # full run (LLM + tables)
    python3 build_tables_from_cache.py            # rebuild tables from cache only
"""

import os, re, json, time, hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from tqdm import tqdm
from openai import OpenAI

# Import registry — single source of truth in build_tables_from_cache.py
from build_tables_from_cache import ProjectRegistry

# -----------------------------
# Client / model config
# -----------------------------
MODEL = os.environ.get("MODEL", "gpt-4o-mini") 
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.environ.get("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError("Please set OPENAI_API_KEY environment variable")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# Date range for valid emails
MIN_YEAR = int(os.environ.get("MIN_YEAR", "2001"))
MAX_YEAR = int(os.environ.get("MAX_YEAR", "2002"))

def count_tokens(text: str) -> int:
    """Approximate token count (4 chars ≈ 1 token)"""
    return len(text) // 4

# -----------------------------
# Email parsing
# -----------------------------
MSG_ID_RE = re.compile(r"(?mi)^Message-ID:\s*<([^>]+)>")
SUBJECT_RE = re.compile(r"(?mi)^Subject:\s*(.*)$")
DATE_RE = re.compile(r"(?mi)^Date:\s*(.*)$")
FROM_RE = re.compile(r"(?mi)^From:\s*(.*)$")
TO_RE = re.compile(r"(?mi)^To:\s*(.*)$")
CC_RE = re.compile(r"(?mi)^Cc:\s*(.*)$")

def parse_date(date_str: str) -> Optional[datetime]:
    """Parse email date string to datetime"""
    if not date_str:
        return None
    try:
        # Remove timezone abbreviation in parentheses
        date_str = re.sub(r'\s*\([A-Z]{3,4}\)\s*$', '', date_str.strip())

        # Try common formats
        for fmt in ["%a, %d %b %Y %H:%M:%S %z", "%d %b %Y %H:%M:%S %z",
                    "%a, %d %b %Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"]:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except:
                continue
        return None
    except:
        return None

def get_week_id(dt: datetime) -> str:
    """Get week identifier (ISO week format: YYYY-WXX)"""
    return f"{dt.isocalendar()[0]}-W{dt.isocalendar()[1]:02d}"

def parse_email_file(file_path: Path) -> Optional[Dict[str, Any]]:
    """Parse single email file"""
    try:
        content = file_path.read_text(encoding='utf-8', errors='ignore')

        # Extract Message-ID
        mid_match = MSG_ID_RE.search(content)
        if not mid_match:
            email_id = hashlib.sha1(content.encode('utf-8', errors='ignore')).hexdigest()[:16]
        else:
            email_id = mid_match.group(1).strip()

        def extract(regex):
            m = regex.search(content)
            return m.group(1).strip() if m else ""

        date_str = extract(DATE_RE)
        dt = parse_date(date_str)

        return {
            "email_id": email_id,
            "subject": extract(SUBJECT_RE),
            "date": date_str,
            "datetime": dt,
            "week_id": get_week_id(dt) if dt else None,
            "from_line": extract(FROM_RE),
            "to_line": extract(TO_RE),
            "cc_line": extract(CC_RE),
            "body": content[:20000],
            "file_path": str(file_path),
        }
    except Exception as e:
        return None

def is_valid_date(dt: Optional[datetime]) -> bool:
    """Check if datetime falls within the valid Enron range"""
    if dt is None:
        return False
    try:
        year = dt.year
        return MIN_YEAR <= year <= MAX_YEAR
    except:
        return False

def extract_all_emails(maildir_base: Path, limit_people: int = 0, max_emails: int = 0) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Extract all emails from maildir, deduplicated, date-filtered.
    Returns (emails, stats_dict)."""
    all_emails = []
    seen_ids: Set[str] = set()
    stats = {"total_parsed": 0, "duplicates": 0, "no_date": 0, "bad_date": 0, "accepted": 0}

    person_dirs = sorted([d for d in maildir_base.iterdir() if d.is_dir() and not d.name.startswith('.')])

    if limit_people > 0:
        person_dirs = person_dirs[:limit_people]

    print(f"Scanning {len(person_dirs)} people's mailboxes...")

    for person_dir in tqdm(person_dirs, desc="Reading emails"):
        person_id = person_dir.name

        for folder_path in person_dir.iterdir():
            if not folder_path.is_dir() or folder_path.name.startswith('.'):
                continue

            for email_file in folder_path.iterdir():
                if not email_file.is_file():
                    continue

                email = parse_email_file(email_file)
                if not email:
                    continue

                stats["total_parsed"] += 1

                # Deduplicate
                if email["email_id"] in seen_ids:
                    stats["duplicates"] += 1
                    continue

                seen_ids.add(email["email_id"])

                # Date filtering
                if email["datetime"] is None:
                    stats["no_date"] += 1
                    continue

                if not is_valid_date(email["datetime"]):
                    stats["bad_date"] += 1
                    continue

                email["person_id"] = person_id
                # Also record which folder it came from
                email["folder"] = folder_path.name
                all_emails.append(email)
                stats["accepted"] += 1

                if max_emails > 0 and stats["accepted"] >= max_emails:
                    break

            if max_emails > 0 and stats["accepted"] >= max_emails:
                break

        if max_emails > 0 and stats["accepted"] >= max_emails:
            break

    # Sort by date (normalize to naive datetime for comparison)
    all_emails.sort(key=lambda x: x["datetime"].replace(tzinfo=None) if x["datetime"] else datetime.min)

    print(f"  Parsed {stats['total_parsed']:,} emails total")
    print(f"  Filtered: {stats['duplicates']:,} duplicates, {stats['no_date']:,} missing date, {stats['bad_date']:,} outside {MIN_YEAR}-{MAX_YEAR}")
    print(f"  Accepted {stats['accepted']:,} unique emails in date range")
    return all_emails, stats

# -----------------------------
# Weekly grouping
# -----------------------------
def group_emails_by_week(emails: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group emails by ISO week"""
    weekly_groups = defaultdict(list)
    for email in emails:
        week_id = email.get("week_id")
        if week_id:
            weekly_groups[week_id].append(email)
    return dict(weekly_groups)

# ProjectRegistry is imported from build_tables_from_cache — single source of truth


# -----------------------------
# LLM extraction
# -----------------------------
WEEKLY_PROJECT_PROMPT = """You are analyzing Enron emails from a single week to extract firm-level PROJECT and PEOPLE information.

CRITICAL: Return ONLY valid JSON. No markdown, no code fences, no explanations.

WHAT COUNTS AS A PROJECT:
Only extract organizational-level work items: business deals, trading initiatives, regulatory/compliance programs, M&A activity, infrastructure/technology projects, risk management programs, cross-team or cross-department initiatives, and formal business processes (e.g. budget cycles, audits, restructurings).

EXCLUDE completely: personal scheduling (lunch, dinner, travel logistics), individual HR matters (performance reviews for one person, personal leave), social/leisure requests, one-off administrative emails with no business initiative, and any topic that involves only a single person with no organizational impact.

A project must involve at least 2 people working on a shared organizational goal.

Schema:
{{
  "projects": [
    {{
      "project_id": "unique_id (e.g. proj_deal_xyz, proj_ops_abc)",
      "project_name": "canonical name at firm/department/team level (e.g. 'West Desk Gas Trading', 'California Regulatory Filing', 'EES Retail Expansion')",
      "project_domain": "trading|regulatory|technology|finance|operations|HR|strategy|business_outreach|other",
      "project_nature": "deal|compliance|process_improvement|build|risk_mitigation|event|restructuring|other",
      "org_level": "firm|division|department|team",
      "people_involved": [
        {{
          "name": "Full Name (ALWAYS use full name, e.g. 'Sally Beck' not 'Sally')",
          "email_address": "person@enron.com if visible in headers",
          "role": "owner|lead|contributor|reviewer|unknown",
          "confidence": 0.0-1.0
        }}
      ],
      "summary": "brief summary of project this week",
      "progress_status": "planning|active|blocked|completed|unknown",
      "key_activities": ["activity1", "activity2"],
      "confidence": 0.0-1.0,
      "evidence_email_ids": ["email_id1", "email_id2", "..."]
    }}
  ]
}}

Rules:
- ONLY extract firm/division/department/team-level projects — skip anything personal, social, or single-person
- Aggregate related emails into ONE project entry rather than creating many fine-grained ones
- project_name should reflect the organizational initiative, not the email subject line
- project_domain = WHAT business area. ALWAYS pick the most specific domain that fits — use "other" ONLY when none of the specific options apply:
    trading = energy/commodity trading, gas/power deals, market positions
    regulatory = government affairs, congressional meetings, FERC/PUC filings, lobbying, policy, legislation
    technology = IT systems, platforms, software, EnronOnline
    finance = accounting, budgets, financial reporting, treasury
    operations = pipeline, scheduling, logistics, physical delivery
    HR = hiring, evaluations, compensation, org structure
    strategy = market analysis, new business planning, competitive intelligence, expansion strategies, strategic reviews
    business_outreach = client relations, industry conferences, external partnerships
    other = ONLY if none of the above fit
- project_nature = WHAT kind of work. ALWAYS pick the most specific nature — use "other" ONLY as last resort:
    deal = revenue-generating transaction or trade
    compliance = regulatory/legal mandate, filing, audit requirement
    process_improvement = optimizing an existing workflow
    build = creating new capability, system, or product
    risk_mitigation = hedging, credit exposure, insurance
    event = conference, meeting series, industry group activity
    restructuring = org change, M&A, department reorganization
    other = ONLY if none of the above fit
- For PEOPLE: ALWAYS use FULL NAMES consistently (e.g. 'Sally Beck' not 'Sally' or 'Beck'). Extract @enron.com email addresses from the From/To/Cc headers.
- For evidence_email_ids: list ALL email IDs from the <EMAIL> tags that relate to each project.
- Generate unique project_id (e.g., 'proj_deal_xyz', 'proj_ops_abc')
- Be conservative: only extract what you can clearly identify from the emails
"""

def repair_truncated_json(text: str) -> Optional[Dict[str, Any]]:
    """Attempt to repair truncated/malformed JSON from LLM output.
    Handles: trailing commas, unclosed arrays/objects, truncated strings."""

    # Strip trailing commas before } or ]
    text = re.sub(r',(\s*[}\]])', r'\1', text)

    # Try parsing as-is first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try closing unclosed brackets/braces (truncated output)
    # Count open vs close
    open_braces = text.count('{') - text.count('}')
    open_brackets = text.count('[') - text.count(']')

    if open_braces > 0 or open_brackets > 0:
        # Find last valid position — truncate at last complete entry
        # Remove any trailing partial string (unclosed quote)
        repair = text.rstrip()

        # If ends mid-string, truncate to last quote
        if repair.count('"') % 2 != 0:
            last_quote = repair.rfind('"')
            repair = repair[:last_quote + 1]

        # Remove trailing comma if present
        repair = repair.rstrip().rstrip(',')

        # Close brackets/braces
        close_brackets = ']' * max(0, open_brackets)
        close_braces = '}' * max(0, open_braces)

        # Try different closing strategies
        for suffix in [
            close_brackets + close_braces,
            ']}' + close_brackets + close_braces,
            '"]' + close_brackets + close_braces,
            '"}]' + close_brackets + close_braces,
        ]:
            candidate = repair + suffix
            # Clean trailing commas again
            candidate = re.sub(r',(\s*[}\]])', r'\1', candidate)
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    print(f" Repaired truncated JSON (added {len(suffix)} closing chars)")
                    return data
            except json.JSONDecodeError:
                continue

    # Last resort: try to extract just the projects array
    proj_match = re.search(r'"projects"\s*:\s*\[', text)
    if proj_match:
        # Find the best closing point for the projects array
        start = proj_match.start()
        depth = 0
        last_good = start
        for i in range(proj_match.end(), len(text)):
            if text[i] == '[':
                depth += 1
            elif text[i] == ']':
                if depth == 0:
                    last_good = i + 1
                    break
                depth -= 1
            elif text[i] == '}' and depth == 0:
                last_good = i
        # Try to build minimal valid JSON
        try:
            minimal = '{"projects": ' + text[proj_match.end()-1:last_good]
            if not minimal.endswith(']'):
                minimal += ']'
            minimal += '}'
            minimal = re.sub(r',(\s*[}\]])', r'\1', minimal)
            data = json.loads(minimal)
            print(f" Recovered partial JSON (projects only)")
            return data
        except:
            pass

    return None


def call_llm_json(prompt: str, max_tokens: int = 16000, temperature: float = 0, max_retries: int = 3) -> Dict[str, Any]:
    """Robust JSON call with retry logic and truncation repair"""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )

            text = response.choices[0].message.content.strip()

            # Check for truncation (finish_reason)
            finish_reason = getattr(response.choices[0], 'finish_reason', None)
            if finish_reason == 'length':
                print(f" [warn] Response truncated (hit max_tokens={max_tokens})")

            # Strip markdown code fences
            if text.startswith("```"):
                text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
                text = re.sub(r"\n?```$", "", text).strip()

            # Try direct parse first
            try:
                data = json.loads(text)
                return data
            except json.JSONDecodeError:
                # Try repair
                data = repair_truncated_json(text)
                if data is not None:
                    return data
                # If repair failed and we have retries left, retry
                raise json.JSONDecodeError("Repair failed", text, 0)

        except json.JSONDecodeError as e:
            print(f"[warn] JSON parse error (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                return {"error": "json_parse_failed", "projects": []}
            time.sleep(2)

        except Exception as e:
            error_str = str(e)
            print(f"[warn] API error (attempt {attempt + 1}/{max_retries}): {e}")

            if "429" in error_str:
                wait = min(30, 5 * (2 ** attempt))
                print(f" Rate limited. Waiting {wait}s...")
                time.sleep(wait)
            else:
                time.sleep(2 * (attempt + 1))

            if attempt == max_retries - 1:
                return {"error": error_str, "projects": []}

    return {"error": "max_retries_exceeded", "projects": []}

def format_emails_for_llm(emails: List[Dict[str, Any]], max_emails: int = 200) -> str:
    """Format emails for LLM processing. Includes person_id (mailbox owner) for context."""
    # Limit number of emails per week
    emails = emails[:max_emails]

    formatted = []
    for email in emails:
        person_id = email.get("person_id", "unknown")
        folder = email.get("folder", "")
        # Truncate body — keep enough for context but avoid bloating the prompt
        body = email['body'][:3000]
        formatted.append(f"""<EMAIL id="{email['email_id']}" mailbox="{person_id}" folder="{folder}">
Date: {email['date']}
From: {email['from_line'][:150]}
To: {email['to_line'][:150]}
Cc: {email['cc_line'][:150]}
Subject: {email['subject'][:200]}

{body}
</EMAIL>
""")

    return "\n".join(formatted)

def merge_batch_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge multiple sub-batch results for the same week into one."""
    merged = {"projects": []}
    seen_project_ids = set()

    for r in results:
        for proj in r.get("projects", []):
            pid = proj.get("project_id", "")
            if pid and pid not in seen_project_ids:
                seen_project_ids.add(pid)
                merged["projects"].append(proj)
            elif pid in seen_project_ids:
                # Merge evidence emails into existing project
                for existing in merged["projects"]:
                    if existing.get("project_id") == pid:
                        for eid in proj.get("evidence_email_ids", []):
                            if eid not in existing.get("evidence_email_ids", []):
                                existing.setdefault("evidence_email_ids", []).append(eid)
                        # Merge people
                        existing_names = {p.get("name", "") for p in existing.get("people_involved", [])}
                        for person in proj.get("people_involved", []):
                            if person.get("name", "") not in existing_names:
                                existing.setdefault("people_involved", []).append(person)
                        break

    return merged


# Maximum emails per LLM call before splitting into sub-batches
# 25 balances output size vs. project fragmentation across chunks
BATCH_SPLIT_THRESHOLD = int(os.environ.get("BATCH_SPLIT", "25"))
# Max output tokens for LLM calls
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "16000"))


def process_weekly_batch(week_id: str, emails: List[Dict[str, Any]],
                         cache_dir: Path, registry: ProjectRegistry) -> Dict[str, Any]:
    """Process one week's emails to extract projects, with cross-week context.
    Splits large weeks into sub-batches to avoid token truncation."""
    cache_file = cache_dir / f"week_{week_id}.json"

    # Check cache
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text())
            # Still update registry from cached results for continuity
            id_mapping = registry.update_from_week(week_id, cached)
            cached["_id_mapping"] = id_mapping
            return cached
        except:
            print(f" [warn] Cache corrupted for {week_id}, re-processing")

    prompt_text = WEEKLY_PROJECT_PROMPT

    # Split large weeks into sub-batches (processed in parallel)
    max_parallel = int(os.environ.get("MAX_PARALLEL_BATCHES", "4"))
    if len(emails) > BATCH_SPLIT_THRESHOLD:
        num_batches = (len(emails) + BATCH_SPLIT_THRESHOLD - 1) // BATCH_SPLIT_THRESHOLD
        print(f" Splitting {len(emails)} emails into {num_batches} sub-batches of ~{BATCH_SPLIT_THRESHOLD} (parallel={min(max_parallel, num_batches)})")

        def _process_sub_batch(i: int) -> Tuple[int, Dict[str, Any]]:
            batch = emails[i:i + BATCH_SPLIT_THRESHOLD]
            batch_num = i // BATCH_SPLIT_THRESHOLD + 1
            email_text = format_emails_for_llm(batch)
            prompt = f"""Week: {week_id} (batch {batch_num}/{num_batches}, emails {i+1}-{i+len(batch)} of {len(emails)})
Number of emails in this batch: {len(batch)}

Emails:
{email_text}

{prompt_text}
"""
            sub_result = call_llm_json(prompt, max_tokens=MAX_OUTPUT_TOKENS, temperature=0)
            n_proj = len(sub_result.get("projects", []))
            print(f"     Batch {batch_num}: {n_proj} projects")
            return batch_num, sub_result

        # Launch all sub-batches in parallel (thread pool — I/O bound)
        ordered_results: Dict[int, Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(max_parallel, num_batches)) as executor:
            futures = {
                executor.submit(_process_sub_batch, i): i
                for i in range(0, len(emails), BATCH_SPLIT_THRESHOLD)
            }
            for future in as_completed(futures):
                batch_num, sub_result = future.result()
                ordered_results[batch_num] = sub_result

        # Merge in original order
        sub_results = [ordered_results[k] for k in sorted(ordered_results)]
        result = merge_batch_results(sub_results)
    else:
        # Single batch — fits comfortably
        email_text = format_emails_for_llm(emails)

        prompt = f"""Week: {week_id}
Number of emails: {len(emails)}

Emails:
{email_text}

{prompt_text}
"""
        result = call_llm_json(prompt, max_tokens=MAX_OUTPUT_TOKENS, temperature=0)

    # Filter out projects with no people identified (likely noise or truncation artifacts)
    before = len(result.get("projects", []))
    result["projects"] = [
        p for p in result.get("projects", [])
        if p.get("people_involved") and len(p["people_involved"]) > 0
    ]
    dropped = before - len(result["projects"])
    if dropped > 0:
        print(f" Dropped {dropped} projects with no people identified")

    # Add week_id to result
    result["week_id"] = week_id
    result["num_emails"] = len(emails)

    # Update registry with new results and get ID mapping
    id_mapping = registry.update_from_week(week_id, result)
    result["_id_mapping"] = id_mapping

    # Save cache (without the transient _id_mapping)
    cache_data = {k: v for k, v in result.items() if not k.startswith("_")}
    cache_file.write_text(json.dumps(cache_data, ensure_ascii=False, indent=2))

    return result


# -----------------------------
# Main runner (LLM extraction only, then delegates to build_tables_from_cache)
# -----------------------------
def main():
    print(f" Enron Weekly Project Extractor v2.1")
    print(f"   Model: {MODEL}")
    print(f"   Date range: {MIN_YEAR}-{MAX_YEAR}")
    print()

    base_dir = Path(__file__).parent.parent
    maildir_base = base_dir / "maildir"
    out_dir = base_dir / "Pre_processing" / "llm_outputs"
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Configuration
    limit_people = int(os.environ.get("LIMIT_PEOPLE", "10"))
    max_emails = int(os.environ.get("MAX_EMAILS", "5000"))
    max_weeks = int(os.environ.get("MAX_WEEKS", "10"))

    print(f" Maildir: {maildir_base}")
    print(f" Cache: {cache_dir}")
    print(f" Output: {out_dir}")
    print(f"   Limits: {limit_people} people, {max_emails} emails, {max_weeks} weeks\n")

    # Step 1: Extract all emails (with date filtering)
    all_emails, email_stats = extract_all_emails(maildir_base, limit_people=limit_people, max_emails=max_emails)

    if not all_emails:
        print("\n[fail] No emails found. Check your maildir structure.")
        return

    # Step 2: Group by week
    print("\n Grouping emails by week...")
    weekly_groups = group_emails_by_week(all_emails)
    print(f" [ok] Found {len(weekly_groups)} weeks with emails")

    # Sort weeks chronologically and limit
    sorted_weeks = sorted(weekly_groups.keys())
    if max_weeks > 0:
        sorted_weeks = sorted_weeks[:max_weeks]
    print(f" [ok] Processing {len(sorted_weeks)} weeks ({sorted_weeks[0]} to {sorted_weeks[-1]})\n")

    # Step 3: Process each week — LLM extraction + caching
    # Registry is used only for cross-week context during extraction;
    # final dedup + table building is done by build_tables_from_cache.py
    registry = ProjectRegistry()

    for week_id in tqdm(sorted_weeks, desc="Processing weeks"):
        emails = weekly_groups[week_id]
        print(f"\n Week {week_id}: {len(emails)} emails | Registry: {len(registry.projects)} known projects")

        result = process_weekly_batch(week_id, emails, cache_dir, registry)

        n_projects = len(result.get("projects", []))
        id_mapping = result.get("_id_mapping", {})
        n_merged = sum(1 for raw, canon in id_mapping.items() if raw != canon)
        merge_info = f" ({n_merged} merged with existing)" if n_merged else ""
        print(f" -> Extracted {n_projects} projects{merge_info}")

        # Rate limiting
        time.sleep(1)

    print(f"\n[ok] LLM extraction complete. Cache saved to: {cache_dir}")
    print(f"  Run build_tables_from_cache.py to dedup + build output CSVs")


if __name__ == "__main__":
    main()
