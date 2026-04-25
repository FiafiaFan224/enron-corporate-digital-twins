#!/usr/bin/env python3
"""
Enron Interesting Findings Extractor

Extracts surprising, humorous, exciting, or interesting discoveries from Enron emails
organized by week (across ALL people's emails). Uses LLM API to identify insights
that would be fascinating even to laypeople (e.g., "They were studying neural networks
in the early 2000s!").

Strategy: Read all people's emails, organize by week, find interesting patterns each week.

Each finding is linked to specific email references (ID, date, text).

Outputs:
- weekly_interesting_findings.csv: Weekly insights with email references
- findings_summary.json: Detailed findings with full context
  (consumed by project_explorer/build_data.py to feed the frontend)
"""

import os
import re
import json
import time
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
from collections import defaultdict
from datetime import datetime
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

# -----------------------------
# Client / model config
# -----------------------------
MODEL = os.environ.get("MODEL", "google/gemini-3-flash-preview")
BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
API_KEY = os.environ.get("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("Please set OPENROUTER_API_KEY environment variable")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

def count_tokens(text: str) -> int:
    """Approximate token count (4 chars ≈ 1 token)"""
    return len(text) // 4

# Sub-batch and token safety config
BATCH_SPLIT_THRESHOLD = int(os.environ.get("BATCH_SPLIT", "25"))  # emails per sub-batch
MAX_EMAILS_PER_WEEK = int(os.environ.get("MAX_EMAILS_PER_WEEK", "500"))  # sample if more
MAX_BODY_CHARS = int(os.environ.get("MAX_BODY_CHARS", "8000"))  # truncate email body
MAX_PROMPT_TOKENS = int(os.environ.get("MAX_PROMPT_TOKENS", "100000"))  # safety cap per LLM call
MAX_PARALLEL_BATCHES = int(os.environ.get("MAX_PARALLEL_BATCHES", "4"))
MAX_FROM_TO_CHARS = int(os.environ.get("MAX_FROM_TO_CHARS", "500"))  # truncate from/to lines
MAX_SUBJECT_CHARS = int(os.environ.get("MAX_SUBJECT_CHARS", "500"))  # truncate subject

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

def parse_email_file(file_path: Path, min_year: int = 1980) -> Optional[Dict[str, Any]]:
    """
    Parse single email file and filter out miscoded dates.

    Args:
        file_path: Path to email file
        min_year: Minimum valid year (default 1980, skip miscoded dates)
    """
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

        # Skip emails with invalid/miscoded dates (e.g., year 1, year 0, very old)
        if dt and dt.year < min_year:
            return None

        return {
            "email_id": email_id,
            "subject": extract(SUBJECT_RE),
            "date": date_str,
            "datetime": dt,
            "week_id": get_week_id(dt) if dt else None,
            "from_line": extract(FROM_RE),
            "to_line": extract(TO_RE),
            "cc_line": extract(CC_RE),
            "body": content[:MAX_BODY_CHARS],  # Truncated for token safety
            "file_path": str(file_path),
        }
    except Exception as e:
        return None

def extract_all_emails(maildir_base: Path, limit_people: int = 0, max_emails: int = 0, min_year: int = 1980) -> List[Dict[str, Any]]:
    """
    Extract all emails from maildir, deduplicated, organized by week.
    Filters out miscoded dates (year < min_year).
    """
    all_emails = []
    seen_ids: Set[str] = set()
    skipped_dates = 0

    person_dirs = sorted([d for d in maildir_base.iterdir() if d.is_dir() and not d.name.startswith('.')])

    total_people = len(person_dirs)
    if limit_people > 0:
        person_dirs = person_dirs[:limit_people]
        print(f"-- Scanning {len(person_dirs)} of {total_people} people's mailboxes (limited)...")
    else:
        print(f"-- Scanning ALL {len(person_dirs)} people's mailboxes...")

    print(f"   Filtering: Skipping emails with year < {min_year}")

    for person_dir in tqdm(person_dirs, desc="Reading emails"):
        person_id = person_dir.name

        for folder_path in person_dir.iterdir():
            if not folder_path.is_dir() or folder_path.name.startswith('.'):
                continue

            for email_file in folder_path.iterdir():
                if not email_file.is_file():
                    continue

                email = parse_email_file(email_file, min_year=min_year)
                if not email:
                    skipped_dates += 1
                    continue

                # Deduplicate
                if email["email_id"] in seen_ids:
                    continue

                seen_ids.add(email["email_id"])
                email["person_id"] = person_id
                all_emails.append(email)

                if max_emails > 0 and len(all_emails) >= max_emails:
                    break

            if max_emails > 0 and len(all_emails) >= max_emails:
                break

        if max_emails > 0 and len(all_emails) >= max_emails:
            break

    # Sort by date (normalize to naive datetime for comparison)
    all_emails.sort(key=lambda x: x["datetime"].replace(tzinfo=None) if x["datetime"] else datetime.min)

    print(f" [ok] Extracted {len(all_emails)} unique emails")
    print(f" Skipped {skipped_dates} emails with miscoded dates (year < {min_year})")
    return all_emails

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

# -----------------------------
# LLM extraction for interesting findings
# -----------------------------
INTERESTING_FINDINGS_PROMPT = """You are analyzing Enron emails from a single week to find INTERESTING, SURPRISING, HUMOROUS, or EXCITING discoveries that would fascinate even a layperson. Only extract those truly interesting ones.

CRITICAL: Return ONLY valid JSON. No markdown, no code fences, no explanations.

Schema:
{
  "findings": [
    {
      "category": "technology|culture|business_practice|personal|innovation|prediction|irony or humor|other",
      "title": "Short catchy title (e.g., 'Neural Networks in 2001!')",
      "description": "Detailed description of what makes this interesting/surprising (2-3 sentences)",
      "why_interesting": "Why this is fascinating, humorous, fun facts or surprising to a layperson",
      "historical_context": "Any relevant context (e.g., 'This was way before deep learning became mainstream')",
      "excitement_level": 5-10,
      "references": [
        {
          "email_id": "the email's Message-ID",
          "date": "email date",
          "from": "sender",
          "subject": "email subject",
          "relevant_excerpt": "Relevant text snippet from the email that supports this finding (as much as possible, but < 200 words)",
          "relevance": "How this email supports the finding"
        }
      ]
    }
  ]
}

Examples of interesting findings:
- "They were researching AI/neural networks in early 2000s - way before it was hot!"
- "Employee organized a 'Dress as your favorite energy source' day"
- "They predicted market trends that actually came true years later"
- "Internal emails show they were skeptical about their own accounting practices"
- "Company-wide debates about whether Star Wars or Star Trek is better"
- "Early adoption of technology that's now commonplace"
- "Hilarious office pranks or cultural moments"
- "Prescient warnings that were ignored"
- "Surprising hobbies or interests of executives"

Rules:
- Look for things that would make someone say "Wow!", "That's hilarious!", "Really?!", or "I had no idea!"
- Focus on human interest, technological innovation, cultural moments, irony, prescience
- Each finding MUST have at least one email reference with a specific excerpt
- Include email_id, date, subject, and the EXACT text snippet that's interesting
- Be specific - vague findings don't count
- Excitement level 7-10 means truly remarkable discoveries
- Extract 3-10 findings per week (quality over quantity)
"""

def call_llm_json(prompt: str, max_tokens: int = 20000, temperature: float = 0.3, max_retries: int = 3) -> Dict[str, Any]:
    """Robust JSON call with retry logic"""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )

            text = response.choices[0].message.content.strip()

            # Strip markdown code fences
            if text.startswith("```"):
                text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
                text = re.sub(r"\n?```$", "", text).strip()

            # Parse JSON
            try:
                data = json.loads(text)
                return data
            except json.JSONDecodeError:
                # Try to fix common issues
                text = re.sub(r',(\s*[}\]])', r'\1', text)
                try:
                    return json.loads(text)
                except:
                    raise

        except json.JSONDecodeError as e:
            print(f"[warn] JSON parse error (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                return {"error": "json_parse_failed", "findings": []}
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
                return {"error": error_str, "findings": []}

    return {"error": "max_retries_exceeded", "findings": []}

def format_emails_for_llm(emails: List[Dict[str, Any]]) -> str:
    """Format emails for LLM processing with token safety."""
    formatted = []
    total_chars = 0

    for email in emails:
        body = email['body'][:MAX_BODY_CHARS]
        entry = f"""<EMAIL id="{email['email_id']}">
Date: {email['date']}
From: {email['from_line'][:MAX_FROM_TO_CHARS]}
To: {email['to_line'][:MAX_FROM_TO_CHARS]}
Subject: {email['subject'][:MAX_SUBJECT_CHARS]}

{body}
</EMAIL>
"""
        # Safety: stop if we'd exceed token budget (leave room for prompt + output)
        if count_tokens(entry) + total_chars // 4 > MAX_PROMPT_TOKENS - 10000:
            print(f"     !Token budget hit after {len(formatted)} emails, stopping")
            break

        formatted.append(entry)
        total_chars += len(entry)

    return "\n".join(formatted)

def _merge_findings_results(sub_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge findings from multiple sub-batches, deduplicating by title similarity."""
    all_findings = []
    seen_titles = set()

    for sr in sub_results:
        for f in sr.get("findings", []):
            title_key = f.get("title", "").lower().strip()
            # Simple dedup: skip if very similar title already seen
            if title_key not in seen_titles:
                seen_titles.add(title_key)
                all_findings.append(f)

    return {"findings": all_findings}


def process_weekly_batch(week_id: str, emails: List[Dict[str, Any]], cache_dir: Path) -> Dict[str, Any]:
    """Process one week's emails to extract interesting findings.
    Sub-batches large weeks and runs LLM calls in parallel."""
    cache_file = cache_dir / f"findings_week_{week_id}.json"

    # Check cache
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text())
        except:
            print(f"  ! Cache corrupted for {week_id}, re-processing")

    # Sample if too many emails
    import random
    if len(emails) > MAX_EMAILS_PER_WEEK:
        print(f"   ! Sampling {MAX_EMAILS_PER_WEEK} of {len(emails)} emails")
        emails = random.sample(emails, MAX_EMAILS_PER_WEEK)

    # Sub-batch large weeks
    if len(emails) > BATCH_SPLIT_THRESHOLD:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        num_batches = (len(emails) + BATCH_SPLIT_THRESHOLD - 1) // BATCH_SPLIT_THRESHOLD
        workers = min(MAX_PARALLEL_BATCHES, num_batches)
        print(f"   ! Splitting {len(emails)} emails into {num_batches} sub-batches (parallel={workers})")

        def _process_sub(i: int):
            batch = emails[i:i + BATCH_SPLIT_THRESHOLD]
            batch_num = i // BATCH_SPLIT_THRESHOLD + 1
            email_text = format_emails_for_llm(batch)
            prompt = f"""{INTERESTING_FINDINGS_PROMPT}
            Now you will see the emails for week: {week_id} (batch {batch_num}/{num_batches}, emails {i+1}-{i+len(batch)} of {len(emails)})
Number of emails in this batch: {len(batch)}

Emails:
{email_text}
"""
            token_est = count_tokens(prompt)
            if token_est > MAX_PROMPT_TOKENS:
                print(f"     ! Batch {batch_num} prompt ~{token_est} tokens exceeds limit, truncating")

            sub_result = call_llm_json(prompt, max_tokens=10000, temperature=0.3)
            n_findings = len(sub_result.get("findings", []))
            print(f"     Batch {batch_num}: {n_findings} findings")
            return batch_num, sub_result

        ordered = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_process_sub, i): i
                for i in range(0, len(emails), BATCH_SPLIT_THRESHOLD)
            }
            for future in as_completed(futures):
                try:
                    batch_num, sub_result = future.result()
                    ordered[batch_num] = sub_result
                except Exception as e:
                    idx = futures[future]
                    batch_num = idx // BATCH_SPLIT_THRESHOLD + 1
                    print(f" [fail] Batch {batch_num} failed: {e}")
                    ordered[batch_num] = {"findings": []}

        sub_results = [ordered[k] for k in sorted(ordered)]
        result = _merge_findings_results(sub_results)
    else:
        # Single batch — fits comfortably
        email_text = format_emails_for_llm(emails)
        prompt = f"""{INTERESTING_FINDINGS_PROMPT}
        Now you will see the emails for week: {week_id}
Number of emails: {len(emails)}

Emails:
{email_text}
"""
        token_est = count_tokens(prompt)
        if token_est > MAX_PROMPT_TOKENS:
            print(f" [warn] Prompt ~{token_est} tokens, may exceed context window")

        result = call_llm_json(prompt, max_tokens=10000, temperature=0.3)

    # Add metadata
    result["week_id"] = week_id
    result["num_emails"] = len(emails)

    # Save cache
    cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2))

    return result

# -----------------------------
# Build output tables
# -----------------------------
VALID_CATEGORIES = {
    "technology", "culture", "business_practice", "personal",
    "innovation", "prediction", "irony or humor", "other"
}

# Category mapping for common hallucinations/variations
CATEGORY_MAPPING = {
    "tech": "technology",
    "technological": "technology",
    "business": "business_practice",
    "business practice": "business_practice",
    "humor": "irony or humor",
    "irony": "irony or humor",
    "funny": "irony or humor",
    "cultural": "culture",
    "innovative": "innovation",
    "prescience": "prediction",
    "predictions": "prediction",
    "scandal": "business_practice",
}

def validate_and_fix_category(category: str) -> Optional[str]:
    """Validate category and attempt to fix common errors. Returns None if invalid."""
    if not category:
        return "other"

    category_lower = category.lower().strip()

    # Check if already valid
    if category_lower in VALID_CATEGORIES:
        return category_lower

    # Try to map from common variations
    if category_lower in CATEGORY_MAPPING:
        return CATEGORY_MAPPING[category_lower]

    # Check for partial matches
    for valid_cat in VALID_CATEGORIES:
        if valid_cat in category_lower or category_lower in valid_cat:
            return valid_cat

    # Can't fix - return None to drop
    return None

def build_output_tables(weekly_results: List[Dict[str, Any]], out_dir: Path) -> None:
    """Build CSV and JSON outputs from weekly results"""
    print("\n Building output tables...")

    findings_rows = []
    all_findings_detailed = []
    seen_emails: Set[tuple] = set()  # Track emails by (email_id, from, subject)
    dedup_count = 0
    invalid_category_count = 0

    for week_result in weekly_results:
        week_id = week_result.get("week_id", "unknown")

        for finding in week_result.get("findings", []):
            # Validate and fix category
            original_category = finding.get("category", "other")
            fixed_category = validate_and_fix_category(original_category)

            if fixed_category is None:
                # Invalid category that can't be fixed - drop this finding
                invalid_category_count += 1
                print(f"  Dropped finding with invalid category: '{original_category}' - {finding.get('title', 'N/A')}")
                continue

            # Filter references to deduplicate emails
            unique_refs = []
            for ref in finding.get("references", []):
                email_key = (
                    ref.get("date", ""),
                    ref.get("subject", ""),
                    ref.get("from", "")
                )

                if email_key not in seen_emails:
                    seen_emails.add(email_key)
                    unique_refs.append(ref)

                    # Create row for CSV (flattened)
                    findings_rows.append({
                        "week_id": week_id,
                        "category": fixed_category,
                        "title": finding.get("title", ""),
                        "description": finding.get("description", ""),
                        "why_interesting": finding.get("why_interesting", ""),
                        "historical_context": finding.get("historical_context", ""),
                        "excitement_level": finding.get("excitement_level", 5),
                        "email_id": ref.get("email_id", ""),
                        "email_date": ref.get("date", ""),
                        "email_from": ref.get("from", ""),
                        "email_subject": ref.get("subject", ""),
                        "relevant_excerpt": ref.get("relevant_excerpt", ""),
                        "relevance": ref.get("relevance", ""),
                    })
                else:
                    dedup_count += 1

            # Store detailed finding with unique references only
            if unique_refs:  # Only add findings that have at least one unique reference
                all_findings_detailed.append({
                    "week_id": week_id,
                    "category": fixed_category,
                    "title": finding.get("title"),
                    "description": finding.get("description"),
                    "why_interesting": finding.get("why_interesting"),
                    "historical_context": finding.get("historical_context"),
                    "excitement_level": finding.get("excitement_level"),
                    "num_references": len(unique_refs),
                    "references": unique_refs
                })

    # Write CSV
    findings_df = pd.DataFrame(findings_rows)
    findings_df.to_csv(out_dir / "weekly_interesting_findings.csv", index=False)
    print(f" [ok] weekly_interesting_findings.csv: {len(findings_rows)} finding-reference pairs")
    if dedup_count > 0:
        print(f"  ! Deduplicated {dedup_count} duplicate email references")
    if invalid_category_count > 0:
        print(f"  !! Dropped {invalid_category_count} findings with invalid categories")

    # Write detailed JSON
    json_output = {
        "metadata": {
            "total_weeks": len(weekly_results),
            "total_findings": len(all_findings_detailed),
            "total_references": len(findings_rows),
            "generated_at": datetime.now().isoformat()
        },
        "findings": all_findings_detailed
    }

    (out_dir / "findings_summary.json").write_text(
        json.dumps(json_output, ensure_ascii=False, indent=2)
    )
    print(f" [ok] findings_summary.json: {len(all_findings_detailed)} unique findings")

    # Summary statistics
    print("\n-- Summary:")
    print(f"  - Total weeks processed: {len(weekly_results)}")
    print(f"  - Total findings: {len(all_findings_detailed)}")
    print(f"  - Total email references: {len(findings_rows)}")

    if len(all_findings_detailed) > 0:
        avg_excitement = sum(f["excitement_level"] for f in all_findings_detailed) / len(all_findings_detailed)
        print(f"  - Average excitement level: {avg_excitement:.1f}/10")

        # Category breakdown
        category_counts = defaultdict(int)
        for f in all_findings_detailed:
            category_counts[f["category"]] += 1

        print(f"\n  Category breakdown:")
        for cat, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"    - {cat}: {count}")


# -----------------------------
# Main runner
# -----------------------------
def main():
    print(f" Enron Interesting Findings Extractor")
    print(f"   Model: {MODEL}")
    print()

    base_dir = Path(__file__).parent.parent
    maildir_base = base_dir / "maildir"
    out_dir = base_dir / "Pre_processing" / "interesting_findings_output"
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Configuration
    limit_people = int(os.environ.get("LIMIT_PEOPLE", "0"))  # 0 = all people
    max_emails = int(os.environ.get("MAX_EMAILS", "0"))  # 0 = no limit
    max_weeks = int(os.environ.get("MAX_WEEKS", "0"))  # 0 = process all weeks
    max_year = int(os.environ.get("MAX_YEAR", "2002"))  # Filter out weeks after this year
    min_excitement = int(os.environ.get("MIN_EXCITEMENT", "6"))  # Only keep findings with excitement > 6
    min_year = int(os.environ.get("MIN_YEAR", "1997"))  # Skip miscoded dates before 1980

    print(f"-- Maildir: {maildir_base}")
    print(f"-- Cache: {cache_dir}")
    print(f"-- Output: {out_dir}")
    print(f"   People: {'all' if limit_people == 0 else limit_people}")
    print(f"   Max emails: {'unlimited' if max_emails == 0 else max_emails}")
    print(f"   Filters: min_year={min_year}, max_year={max_year}, min_excitement={min_excitement}, weeks={'all' if max_weeks == 0 else max_weeks}\n")

    # Step 1: Extract all emails
    all_emails = extract_all_emails(maildir_base, limit_people=limit_people, max_emails=max_emails, min_year=min_year)

    if not all_emails:
        print("\n[fail] No emails found. Check your maildir structure.")
        return

    # Step 2: Group by week
    print("\n-- Grouping emails by week...")
    weekly_groups = group_emails_by_week(all_emails)
    print(f" [ok] Found {len(weekly_groups)} weeks with emails")

    # Sort weeks, filter by year range, and limit
    sorted_weeks = sorted(w for w in weekly_groups.keys() if int(w.split('-')[0]) <= max_year)
    if max_weeks > 0:
        sorted_weeks = sorted_weeks[:max_weeks]
        print(f" [ok] Processing first {len(sorted_weeks)} weeks (up to {max_year})\n")
    else:
        print(f" [ok] Processing ALL {len(sorted_weeks)} weeks (up to {max_year})\n")

    # Show year breakdown
    from collections import Counter
    year_counts = Counter([w.split('-')[0] for w in sorted_weeks])
    print("  -- Weeks by year:")
    for year in sorted(year_counts.keys()):
        print(f"    - {year}: {year_counts[year]} weeks")
    print()

    # Step 3: Process each week
    weekly_results = []

    for week_id in tqdm(sorted_weeks, desc="Processing weeks"):
        emails = weekly_groups[week_id]
        print(f"\n-- Week {week_id}: {len(emails)} emails")

        result = process_weekly_batch(week_id, emails, cache_dir)

        # Filter findings by excitement level
        if "findings" in result:
            original_count = len(result["findings"])
            result["findings"] = [f for f in result["findings"] if f.get("excitement_level", 0) > min_excitement]
            filtered_count = len(result["findings"])

            if original_count > filtered_count:
                print(f" Filtered {original_count - filtered_count} low-excitement findings (kept {filtered_count} with excitement > {min_excitement})")

        weekly_results.append(result)

        # Show preview of findings
        findings = result.get("findings", [])
        if findings:
            print(f" [ok] Found {len(findings)} high-excitement discoveries:")
            for finding in findings[:3]:  # Show first 3
                print(f" - [{finding.get('excitement_level', 0)}/10] {finding.get('title','N/A')}")
        else:
            print(f"  - No high-excitement findings this week")

        # Rate limiting
        time.sleep(1)

    # Step 4: Build output tables
    build_output_tables(weekly_results, out_dir)

    print(f"\nDone! Outputs written to: {out_dir}")
    print(f"\nOutput files:")
    print(f"   - weekly_interesting_findings.csv (CSV with email references)")
    print(f"   - findings_summary.json (Detailed JSON with all context)")
    print(f"\nTo generate HTML visualization, run: findings_visualization/build_html.py")

if __name__ == "__main__":
    main()
