#!/usr/bin/env python3
"""
People profile extraction from concatenated emails.

Two-phase pipeline:
  Phase 1 (LLM): Read concatenated_emails/{person}.txt → extract profile.
    - Identity (name, email) is NOT extracted by the LLM. It's taken from
      anchor_ground_truth.json (top enron.com sender in the mailbox — produced
      by cleanup.py's compute_anchor_ground_truth) and stamped into the output
      profile directly. The LLM is told the identity up front as a fact.
    - The LLM extracts only the professional-profile fields: department,
      title, seniority, location, summary, expertise_areas, key_contacts.
    - Week-stratified sampling: split emails by week, sample proportionally
      across the full timeline so every period of tenure is represented.


  Phase 2 (aggregation): Merge per-mailbox cache JSONs into
    people_profiles.json / people_profiles.csv.
    cleanup.py builds the authoritative person↔project index against the
    canonicalized registry (with nickname-aware, email-alias-aware, shared-
    project-gated fuzzy matching) and writes project_ids/project_count into
    people_clean.json.

Usage:
    OPENAI_API_KEY="sk-..." python3 extract_people_profiles.py
    python3 extract_people_profiles.py --only allen-p,beck-s
    python3 extract_people_profiles.py --merge-only
"""

import os, re, json, time, csv, argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from collections import defaultdict
from openai import OpenAI

# ─── Config ──────────────────────────────────────────
MODEL   = os.environ.get("MODEL", "gpt-4o-mini")
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
API_KEY  = os.environ.get("OPENAI_API_KEY")

BASE_DIR      = Path(__file__).parent
EMAILS_DIR    = BASE_DIR / "concatenated_emails"
OUTPUT_DIR    = BASE_DIR / "llm_outputs"
PROFILE_CACHE = OUTPUT_DIR / "people_cache"

# gpt-4o-mini has 128K context; use ~110K for content, rest for overhead/output
MAX_CONTEXT_TOKENS = int(os.environ.get("MAX_CONTEXT_TOKENS", "110000"))
MAX_OUTPUT_TOKENS  = 2000
PROMPT_OVERHEAD_CHARS = 4000
MAX_EMAIL_CHARS = int((MAX_CONTEXT_TOKENS - MAX_OUTPUT_TOKENS) * 4 - PROMPT_OVERHEAD_CHARS)

# ─── Email parsing ───────────────────────────────────
DATE_RE    = re.compile(r"^Date:\s*(.+)$", re.MULTILINE)
FROM_RE    = re.compile(r"^From:\s*(.+)$", re.MULTILINE)
TO_RE      = re.compile(r"^To:\s*(.+)$", re.MULTILINE)
SUBJ_RE    = re.compile(r"^Subject:\s*(.+)$", re.MULTILINE)
XFROM_RE   = re.compile(r"^X-From:\s*(.+)$", re.MULTILINE)
XFOLDER_RE = re.compile(r"^X-Folder:\s*(.+)$", re.MULTILINE)

DATE_FORMATS = [
    "%a, %d %b %Y %H:%M:%S %z",
    "%a, %d %b %Y %H:%M:%S %z (%Z)",
]

SPAM_RE = re.compile(
    r"unsubscribe|newsletter|noreply|no-reply|mailer-daemon|"
    r"automated|do not reply|mailing list|postmaster|auto-generated",
    re.IGNORECASE,
)


def parse_date(s: str) -> Optional[datetime]:
    s = re.sub(r'\s*\([A-Z]{2,5}\)\s*$', '', s.strip())
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    try:
        from dateutil.parser import parse as dp
        return dp(s)
    except Exception:
        return None


def naive(dt: datetime) -> datetime:
    return dt.replace(tzinfo=None) if dt.tzinfo else dt


def get_week_key(dt: datetime) -> str:
    d = naive(dt)
    return f"{d.isocalendar()[0]}-W{d.isocalendar()[1]:02d}"


def parse_emails(filepath: Path) -> List[Dict]:
    """Parse concatenated email file into list of email dicts."""
    text = filepath.read_text(errors="replace")
    parts = re.split(r"^={60,}\nFILE:\s*(.+)\n={60,}$", text, flags=re.MULTILINE)

    emails = []
    for i in range(1, len(parts) - 1, 2):
        content = parts[i + 1].strip()
        if not content:
            continue

        date_m  = DATE_RE.search(content)
        from_m  = FROM_RE.search(content)
        to_m    = TO_RE.search(content)
        subj_m  = SUBJ_RE.search(content)
        xfrom_m = XFROM_RE.search(content)

        date_str = date_m.group(1).strip() if date_m else ""
        dt = parse_date(date_str) if date_str else None

        header_end = content.find("\n\n")
        body = content[header_end + 2:].strip() if header_end > 0 else ""

        # Skip spam and very short emails
        if len(body) < 50 or SPAM_RE.search(body[:500]):
            continue

        emails.append({
            "dt": dt,
            "from": from_m.group(1).strip() if from_m else "",
            "to": (to_m.group(1).strip() if to_m else "")[:200],
            "subject": subj_m.group(1).strip() if subj_m else "",
            "xfrom": xfrom_m.group(1).strip() if xfrom_m else "",
            "body": body,
        })

    return emails


# ─── Week-stratified sampling ────────────────────────

def week_stratified_sample(emails: List[Dict], budget: int = MAX_EMAIL_CHARS
                           ) -> Tuple[str, int, int, str, str]:
    """
    Sample emails to maximise temporal coverage within a character budget.

    Strategy:
      1. Filter to 1997-2001, group by ISO week.
      2. Sort weeks chronologically.
      3. Try body limits from generous (800) to minimal (80).
      4. At each body limit, round-robin across weeks, filling the budget.
         This ensures every week gets at least 1 email before any week gets 2.
      5. Return formatted text.

    Returns: (formatted_text, n_included, n_total, date_start, date_end)
    """
    # Filter and group by week
    date_lo, date_hi = datetime(1997, 1, 1), datetime(2002, 1, 1)
    dated = [e for e in emails if e["dt"] and date_lo <= naive(e["dt"]) < date_hi]
    if not dated:
        dated = [e for e in emails if e["dt"]]
    if not dated:
        return "", 0, 0, "unknown", "unknown"

    n_total = len(dated)

    # Group by week
    by_week: Dict[str, List[Dict]] = defaultdict(list)
    for e in dated:
        by_week[get_week_key(e["dt"])].append(e)

    # Sort each week's emails by date
    sorted_weeks = sorted(by_week.keys())
    for wk in sorted_weeks:
        by_week[wk].sort(key=lambda e: naive(e["dt"]))

    # Try body limits from generous to tight
    for body_limit in [800, 500, 300, 150, 80]:
        lines = []
        total_chars = 0
        idx = 0

        # Pre-compute max emails per week for round-robin
        # First pass: 1 per week; then 2; etc.
        max_rounds = max(len(v) for v in by_week.values())
        done = False

        for round_num in range(max_rounds):
            if done:
                break
            for wk in sorted_weeks:
                week_emails = by_week[wk]
                if round_num >= len(week_emails):
                    continue

                e = week_emails[round_num]
                date = e["dt"].strftime("%Y-%m-%d") if e["dt"] else "?"
                body = e["body"][:body_limit]
                if len(e["body"]) > body_limit:
                    body += "..."

                block = (f"--- Email {len(lines)+1} [{date}] ---\n"
                         f"From: {e['from']}\n"
                         f"To: {e['to']}\n"
                         f"Subject: {e['subject']}\n"
                         f"{body}\n")

                if total_chars + len(block) > budget:
                    done = True
                    break

                lines.append(block)
                total_chars += len(block)

        # If we got through all emails or covered a good fraction, stop
        if len(lines) >= n_total * 0.8 or len(lines) >= n_total:
            break
        # At minimum body, what we have is the best we can do
        if body_limit == 80:
            break

    dates = [naive(e["dt"]) for e in dated if e["dt"]]
    d0 = min(dates).strftime("%Y-%m-%d") if dates else "unknown"
    d1 = max(dates).strftime("%Y-%m-%d") if dates else "unknown"

    return "\n".join(lines), len(lines), n_total, d0, d1


# ─── LLM ─────────────────────────────────────────────
# NOTE: Identity (name, email) is NOT extracted by the LLM — it's supplied to
# the prompt as ground truth from anchor_ground_truth.json (top sender in the
# mailbox folder). Earlier versions of this script asked the LLM for the name
# and it hallucinated plausible first names that matched the folder initial
# (e.g. folder "allen-p" → LLM guessed "Paul Allen" instead of "Phillip").
# The LLM now only extracts secondary fields (dept, title, seniority, etc.).
PROMPT = """You are analyzing emails from ONE Enron employee's mailbox to extract their professional profile.

This mailbox belongs to: {canonical_name} <{canonical_email}>
Mailbox folder ID: {person_id}

The identity above is ground truth from the mailbox metadata. Do NOT re-guess it.
Extract ONLY the professional profile fields below by analyzing the email content.

Below are {n_emails} emails from {d0} to {d1} (out of {n_total} total in their mailbox).

Return ONLY valid JSON (no markdown fences):
{{
  "department": "department or business unit (e.g. West Gas Trading, ENA, Government Affairs) or unknown",
  "title": "job title (e.g. Vice President, Managing Director, Senior Specialist) or unknown",
  "seniority": "executive|senior|mid|junior|unknown",
  "location": "office city or unknown",
  "expertise_areas": ["area1", "area2", "area3"],
  "key_contacts": ["Name1", "Name2", "Name3"],
  "summary": "3-5 sentences describing {canonical_name}'s role, responsibilities, and typical work patterns. Be specific about what business they were involved in."
}}

RULES:
- Identify {canonical_name}'s role by looking at signature blocks, how they sign off, subject lines of emails they send, and the content they author
- For department: look at signature blocks, X-Folder headers, context of their work
- VP/Director/MD = senior/executive; Analyst/Associate = junior/mid; Manager = mid/senior
- expertise_areas: up to 5 areas of expertise based on email content authored by {canonical_name}
- key_contacts: up to 10 people {canonical_name} communicates with most frequently (extract full names)
- summary: be as specific and detailed as possible — mention deal types, business units, projects
- Put "unknown" for anything not clearly evidenced in the emails

=== EMAILS ===
{emails}
"""


def call_llm(prompt: str) -> Dict:
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=MAX_OUTPUT_TOKENS,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
                text = re.sub(r"\n?```$", "", text).strip()
            return json.loads(text)
        except json.JSONDecodeError as e:
            print(f"    JSON error (attempt {attempt+1}): {e}")
            time.sleep(2)
        except Exception as e:
            print(f"    LLM error (attempt {attempt+1}): {e}")
            wait = min(30, 5 * (2 ** attempt)) if "429" in str(e) else 2
            time.sleep(wait)
    return {}


# ─── Project matching: handled downstream ────────────
# Stage 1 no longer links profiles to projects. The authoritative
# person↔project index is built in cleanup.py (email-alias aware,
# nickname-aware, anchor-wins) and written to people_clean.json.


# ─── Main ────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default="",
                        help="Comma-separated person IDs (e.g. allen-p,beck-s)")
    parser.add_argument("--merge-only", action="store_true",
                        help="Skip LLM, just merge cached profiles with project data")
    parser.add_argument("--force", action="store_true",
                        help="Re-extract even if cached")
    args = parser.parse_args()

    PROFILE_CACHE.mkdir(parents=True, exist_ok=True)

    person_files = sorted(EMAILS_DIR.glob("*.txt"))
    if args.only:
        ids = set(args.only.split(","))
        person_files = [f for f in person_files if f.stem in ids]

    # Load authoritative identity (top sender per mailbox).
    ground_truth_path = OUTPUT_DIR / "anchor_ground_truth.json"
    if ground_truth_path.exists():
        ground_truth = json.loads(ground_truth_path.read_text())
        print(f"Loaded ground-truth identity for {len(ground_truth)} mailboxes "
              f"from {ground_truth_path.name}")
    else:
        ground_truth = {}
        print(f"[warn] {ground_truth_path.name} not found. Run cleanup.py --rescan-mailboxes first"
              f"to generate it. Falling back to folder-id-only identity (may hallucinate).")

    def _derive_name_from_email(em: str) -> str:
        if not em or "@" not in em:
            return ""
        local = em.split("@", 1)[0]
        local = re.sub(r"[._]+", ".", local).strip(".")
        parts = [p for p in local.split(".") if p and not p.isdigit()]
        if not parts:
            return ""
        def tc(t: str) -> str:
            return "-".join(p[:1].upper() + p[1:] for p in t.split("-"))
        return " ".join(tc(p) for p in parts)

    print(f"People profile extraction - {len(person_files)} people, model: {MODEL}")
    print(f"Token budget: {MAX_CONTEXT_TOKENS} (~{MAX_EMAIL_CHARS//1000}K chars for emails)")
    print()

    # ── Phase 1: LLM extraction ──
    if not args.merge_only:
        if not API_KEY:
            raise ValueError("Set OPENAI_API_KEY or use --merge-only")

        for idx, fpath in enumerate(person_files):
            pid = fpath.stem
            cache = PROFILE_CACHE / f"{pid}.json"

            if cache.exists() and not args.force:
                print(f"[{idx+1}/{len(person_files)}] {pid}: cached [ok]")
                continue

            # Resolve authoritative identity
            gt = ground_truth.get(pid, {})
            canonical_email = (gt.get("email") or "").lower()
            canonical_name = _derive_name_from_email(canonical_email) if canonical_email else pid
            if not canonical_email:
                print(f"[{idx+1}/{len(person_files)}] {pid}: [warn] no ground-truth email - using folder id")

            print(f"[{idx+1}/{len(person_files)}] {pid}  [{canonical_name} <{canonical_email or '?'}>]:")

            emails = parse_emails(fpath)
            if len(emails) < 3:
                print(f"  Too few emails ({len(emails)}), skipping")
                cache.write_text(json.dumps({"skipped": True}))
                continue

            text, n_inc, n_total, d0, d1 = week_stratified_sample(emails)
            n_weeks = len(set(get_week_key(e["dt"]) for e in emails
                             if e["dt"] and datetime(1997,1,1) <= naive(e["dt"]) < datetime(2002,1,1)))
            print(f"  {len(emails)} parsed | {n_total} in range | {n_inc} included | "
                  f"{n_weeks} weeks | {d0} to {d1} | ~{len(text)//1000}K chars")

            prompt = PROMPT.format(
                person_id=pid,
                canonical_name=canonical_name,
                canonical_email=canonical_email or "unknown",
                n_emails=n_inc, n_total=n_total, d0=d0, d1=d1, emails=text,
            )
            print(f"  LLM call ({len(prompt)//4}~tokens)...")

            llm_out = call_llm(prompt)
            # Identity is always stamped from ground truth (never from LLM).
            profile = {
                "name": canonical_name,
                "email": canonical_email,
                "department":      (llm_out.get("department") if llm_out else None) or "unknown",
                "title":           (llm_out.get("title") if llm_out else None) or "unknown",
                "seniority":       (llm_out.get("seniority") if llm_out else None) or "unknown",
                "location":        (llm_out.get("location") if llm_out else None) or "unknown",
                "expertise_areas": (llm_out.get("expertise_areas") if llm_out else None) or [],
                "key_contacts":    (llm_out.get("key_contacts") if llm_out else None) or [],
                "summary":         (llm_out.get("summary") if llm_out else None) or "",
            }
            if not llm_out:
                print(f" [warn] Empty LLM response; saving identity-only profile")
                profile["_llm_failed"] = True
            else:
                print(f" -> {profile['name']} | {profile['department']} | {profile['title']}")

            profile["_person_id"]    = pid
            profile["_total_emails"] = len(emails)
            profile["_sampled"]      = n_inc
            profile["_n_weeks"]      = n_weeks
            profile["_date_range"]   = f"{d0} to {d1}"
            cache.write_text(json.dumps(profile, ensure_ascii=False, indent=2))

            time.sleep(0.5)

    # ── Phase 2: aggregate profile cache → people_profiles.{json,csv} ──
    # Pure profile fields only. Project linkage is handled by cleanup.py.
    print("\n--- Aggregating profiles ---")

    profiles = []
    for cf in sorted(PROFILE_CACHE.glob("*.json")):
        try:
            p = json.loads(cf.read_text())
        except Exception:
            continue
        if p.get("skipped"):
            continue
        profiles.append(p)

    print(f"  {len(profiles)} valid profiles")

    final = []
    for p in profiles:
        final.append({
            "person_id":       p.get("_person_id", ""),
            "name":            p.get("name", ""),
            "email":           p.get("email", ""),
            "department":      p.get("department", "unknown"),
            "title":           p.get("title", "unknown"),
            "seniority":       p.get("seniority", "unknown"),
            "location":        p.get("location", "unknown"),
            "expertise_areas": p.get("expertise_areas", []),
            "key_contacts":    p.get("key_contacts", []),
            "summary":         p.get("summary", ""),
            "_total_emails":   p.get("_total_emails", 0),
            "_n_weeks":        p.get("_n_weeks", 0),
            "_date_range":     p.get("_date_range", ""),
            "_llm_failed":     p.get("_llm_failed", False),
        })

    final.sort(key=lambda x: x["person_id"])

    # Write JSON
    out_json = OUTPUT_DIR / "people_profiles.json"
    out_json.write_text(json.dumps(final, ensure_ascii=False, indent=2))

    # Write CSV (flat)
    out_csv = OUTPUT_DIR / "people_profiles.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "person_id", "name", "email", "department", "title", "seniority",
            "location", "expertise_areas", "key_contacts", "summary",
            "llm_failed",
        ])
        w.writeheader()
        for p in final:
            w.writerow({
                "person_id":       p["person_id"],
                "name":            p["name"],
                "email":           p["email"],
                "department":      p["department"],
                "title":           p["title"],
                "seniority":       p["seniority"],
                "location":        p["location"],
                "expertise_areas": "|".join(p.get("expertise_areas", [])),
                "key_contacts":    "|".join(p.get("key_contacts", [])),
                "summary":         p["summary"],
                "llm_failed":      p["_llm_failed"],
            })

    n_dept  = sum(1 for p in final if p["department"] not in ("unknown", "", None))
    n_title = sum(1 for p in final if p["title"] not in ("unknown", "", None))
    n_fail  = sum(1 for p in final if p["_llm_failed"])

    print(f"\n[ok] Wrote {len(final)} profiles:")
    print(f"  {out_json}")
    print(f"  {out_csv}")
    print(f"  {n_dept} with department | {n_title} with title | {n_fail} _llm_failed")
    print(f"  (Project linkage is handled by cleanup.py, not here.)")


if __name__ == "__main__":
    main()
