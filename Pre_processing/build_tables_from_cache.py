#!/usr/bin/env python3
"""
Consolidate cached weekly LLM results into project tables.

Stage: raw per-week cache → deduplicated consolidated registry.
Downstream cleanup (people canonicalization + field validation) lives in cleanup.py.

"""

import json
import sys
from datetime import datetime
from pathlib import Path
from collections import defaultdict, Counter
from difflib import SequenceMatcher
from typing import Dict, Any, Optional, List

import pandas as pd
from tqdm import tqdm

BASE_DIR  = Path(__file__).parent
CACHE_DIR = BASE_DIR / "llm_outputs" / "cache"
OUT_DIR   = BASE_DIR / "llm_outputs"


# ─── ProjectRegistry ──────────────────────────────────────────────────────────

class ProjectRegistry:
    """
    Cross-week project identity tracker with strict dedup safeguards.

    Matching rules (all must pass to merge):
      1. Name similarity >= NAME_FLOOR (hard gate, no bonus can compensate)
      2. Project not already spanning >= MEGA_CAP weeks (stops snowball growth)
      3. Name not in GENERIC_NAMES (generic titles never merged)
      4. Final weighted score >= MERGE_THRESHOLD

    Score formula:
      name_sim * 0.60
      + domain_match * 0.10     (capped at 0.10, not 0.20 to avoid domain-driven merges)
      + people_overlap * 0.20   (overlap of named people)
      + activity_overlap * 0.10 (overlap of activity keywords, capped at 30 keywords)
    """

    NAME_FLOOR       = 0.50   
    MERGE_THRESHOLD  = 0.72  
    MEGA_CAP         = 10    
    KEYWORD_CAP      = 30   

    # Names that are too generic to ever merge across weeks
    GENERIC_NAMES = {
        "meeting", "team meeting", "staff meeting", "department meeting",
        "weekly meeting", "monthly meeting", "all hands", "all-hands",
        "conference call", "call", "status update", "status report",
        "project update", "update", "briefing", "training", "workshop",
        "lunch", "dinner", "travel", "scheduling",
        "filing", "regulatory filing", "compliance", "audit",
        "report", "review", "discussion",
    }

    def __init__(self):
        self.projects: Dict[str, Dict[str, Any]] = {}
        # Name-based index: maps normalised name tokens to sets of project IDs.
        # This avoids O(N) SequenceMatcher scans over every existing project.
        self._name_index: Dict[str, set] = defaultdict(set)  # token -> {pid, ...}

    def _index_name(self, pid: str, name: str) -> None:
        """Add project to the name index using its significant tokens."""
        for tok in self._name_tokens(name):
            self._name_index[tok].add(pid)

    @staticmethod
    def _name_tokens(name: str) -> set:
        """Extract significant tokens from a project name for indexing."""
        words = name.lower().split()
        # Keep words with length > 2 (skip "the", "of", "and", etc.)
        return {w for w in words if len(w) > 2}

    # Tokens that appear in too many projects are useless for filtering
    _STOP_TOKENS = {
        "enron", "energy", "trading", "project", "gas", "power",
        "california", "market", "deal", "operations", "management",
        "north", "south", "east", "west", "america", "new", "services",
        "system", "report", "analysis", "process", "plan", "review",
        "contract", "agreement", "program", "update", "development",
    }

    def _candidate_pids(self, name: str) -> set:
        """Return a small set of project IDs that share at least one
        significant non-stop token with *name*."""
        tokens = self._name_tokens(name) - self._STOP_TOKENS
        if not tokens:
            # All tokens are stop words — fall back to requiring ≥2 shared tokens
            tokens = self._name_tokens(name)
            pid_counts: Counter = Counter()
            for tok in tokens:
                for pid in self._name_index.get(tok, set()):
                    pid_counts[pid] += 1
            return {pid for pid, cnt in pid_counts.items() if cnt >= 2}

        candidates = set()
        for tok in tokens:
            matches = self._name_index.get(tok, set())
            # Skip overly popular tokens (>500 projects)
            if len(matches) > 500:
                continue
            candidates |= matches
        return candidates

    # ── Matching ──────────────────────────────────────────────────────────────

    def _find_existing_match(self, proj: Dict[str, Any]) -> Optional[str]:
        if not self.projects:
            return None

        name = (proj.get("project_name") or "").strip()
        if not name:
            return None

        name_lower = name.lower()

        # Rule 1: generic names never merged
        if name_lower in self.GENERIC_NAMES:
            return None
        # Also block single-word very short names that are likely noise
        if len(name_lower) <= 4:
            return None

        domain  = proj.get("project_domain", "")
        people  = {p.get("name", "").lower().strip()
                   for p in proj.get("people_involved", [])} - {""}
        kw_new  = {w.lower() for act in proj.get("key_activities", [])
                   for w in act.split() if len(w) > 3}

        best_pid, best_score = None, 0.0

        # Only compare against projects sharing at least one name token
        candidate_pids = self._candidate_pids(name)

        for existing_pid in candidate_pids:
            existing = self.projects.get(existing_pid)
            if existing is None:
                continue

            # Rule 2: mega-project cap
            if existing["total_weeks"] >= self.MEGA_CAP:
                continue

            name_sim = SequenceMatcher(
                None, name_lower, existing["project_name"].lower()
            ).ratio()

            # Rule 3: hard name floor — bail early to avoid slow score calc
            if name_sim < self.NAME_FLOOR:
                continue

            domain_bonus = 0.10 if domain and domain == existing.get("project_domain") else 0.0

            existing_people  = {n.lower() for n in existing["people_ever"]}
            people_overlap   = (len(people & existing_people) / len(people)
                                if people else 0.0)

            existing_kw = existing.get("activity_keywords", set())
            if kw_new and existing_kw:
                capped_kw      = set(list(existing_kw)[:self.KEYWORD_CAP])
                activity_overlap = len(kw_new & capped_kw) / len(kw_new)
            else:
                activity_overlap = 0.0

            score = (name_sim        * 0.60
                     + domain_bonus  * 1.00   # already capped at 0.10
                     + people_overlap * 0.20
                     + activity_overlap * 0.10)

            if score > best_score:
                best_score, best_pid = score, existing_pid

        return best_pid if best_score >= self.MERGE_THRESHOLD else None

    # ── Update ────────────────────────────────────────────────────────────────

    def update_from_week(self, week_id: str,
                         week_result: Dict[str, Any]) -> Dict[str, str]:
        """Process one week's projects. Returns {raw_id -> canonical_id}.

        Cross-week continuity is decided ONLY by the content-based similarity
        matcher (_find_existing_match). The LLM's raw project_id carries no
        cross-week signal — each week is an independent LLM call with no
        knowledge of prior project_ids — so a raw_pid that coincidentally
        matches an existing entry from a past week is not treated as "same
        project". Instead, if similarity doesn't merge, we always produce a
        fresh per-week-unique canonical id '{raw_pid}__{week_id}'. This stops
        generic slugs (e.g. 'proj_regulatory_001' reused across dozens of
        unrelated weeks) from coincidentally accumulating into mega-projects.
        """
        id_mapping: Dict[str, str] = {}

        for proj in week_result.get("projects", []):
            raw_pid = proj.get("project_id", "")
            if not raw_pid:
                continue

            matched_pid = self._find_existing_match(proj)
            if matched_pid:
                canonical_pid = matched_pid
            else:
                # Force per-week uniqueness; raw_pid is coincidental across weeks
                canonical_pid = f"{raw_pid}__{week_id}"
            id_mapping[raw_pid] = canonical_pid

            if canonical_pid not in self.projects:
                self.projects[canonical_pid] = {
                    "project_id":     canonical_pid,
                    "project_name":   proj.get("project_name", ""),
                    "project_domain": proj.get("project_domain", "other"),
                    "project_nature": proj.get("project_nature", "other"),
                    "org_level":      proj.get("org_level", "unknown"),
                    "first_seen":     week_id,
                    "last_seen":      week_id,
                    "weeks_active":   [week_id],
                    "total_weeks":    1,
                    "people_ever":    {},          # name -> {roles: set, email: str}
                    "all_evidence_email_ids": [],
                    "activity_keywords": set(),
                    "latest_status":  proj.get("progress_status", "unknown"),
                    "latest_summary": proj.get("summary", ""),
                }
                # Index this new project by name tokens
                self._index_name(canonical_pid, proj.get("project_name", ""))
            else:
                entry = self.projects[canonical_pid]
                entry["last_seen"] = week_id
                if week_id not in entry["weeks_active"]:
                    entry["weeks_active"].append(week_id)
                entry["total_weeks"]    = len(entry["weeks_active"])
                entry["latest_status"]  = proj.get("progress_status", entry["latest_status"])
                entry["latest_summary"] = proj.get("summary", entry["latest_summary"])

            entry = self.projects[canonical_pid]

            # Merge people
            for person in proj.get("people_involved", []):
                pname = (person.get("name") or "").strip()
                if not pname:
                    continue
                if pname not in entry["people_ever"]:
                    entry["people_ever"][pname] = {
                        "roles": set(),
                        "email": person.get("email_address", ""),
                    }
                entry["people_ever"][pname]["roles"].add(person.get("role", "unknown"))
                if person.get("email_address") and not entry["people_ever"][pname]["email"]:
                    entry["people_ever"][pname]["email"] = person["email_address"]

            # Merge evidence IDs
            for eid in proj.get("evidence_email_ids", []):
                if eid and eid not in entry["all_evidence_email_ids"]:
                    entry["all_evidence_email_ids"].append(eid)

            # Accumulate activity keywords (capped at KEYWORD_CAP * 2 to save memory)
            for act in proj.get("key_activities", []):
                for w in act.split():
                    if len(w) > 3 and len(entry["activity_keywords"]) < self.KEYWORD_CAP * 2:
                        entry["activity_keywords"].add(w.lower())

        return id_mapping

    # ── Serialisation ─────────────────────────────────────────────────────────

    def to_json_serializable(self) -> Dict[str, Any]:
        result = {}
        for pid, info in self.projects.items():
            entry = dict(info)
            people = {}
            for name, pdata in entry.get("people_ever", {}).items():
                people[name] = {
                    "roles": sorted(list(pdata["roles"])),
                    "email": pdata.get("email", ""),
                }
            entry["people_ever"]       = people
            entry["activity_keywords"] = sorted(list(entry.get("activity_keywords", set())))
            result[pid] = entry
        return result


# ─── Field sanitisation ───────────────────────────────────────────────────────

VALID_DOMAINS = {
    "trading", "regulatory", "technology", "finance",
    "operations", "HR", "strategy", "business_outreach", "other",
}
VALID_NATURES = {
    "deal", "compliance", "process_improvement", "build",
    "risk_mitigation", "event", "restructuring", "other",
}

# Map common LLM mis-labels to valid values (or None to drop)
DOMAIN_FIXES: Dict[str, Optional[str]] = {
    "legal":            "regulatory",       # legal work at Enron = regulatory/compliance adjacent
    "risk_management":  "finance",          # risk mgmt is finance function
    "risk management":  "finance",
    "risk":             "finance",
    "compliance":       "regulatory",       # compliance is regulatory domain
    "environmental":    "regulatory",
    "education":        "HR",
    "marketing":        "business_outreach",
    "event":            "business_outreach", # "event" is a nature, not a domain
    "risk_mitigation":  "finance",          # nature leaked into domain
}

NATURE_FIXES: Dict[str, Optional[str]] = {
    "strategy":         "process_improvement",
    "research":         "process_improvement",
    "business_outreach": "event",         
    "audit":            "compliance",
}


def sanitize_project_fields(proj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Fix or drop a project with invalid domain/nature.
    Returns the (possibly corrected) project, or None if it should be dropped."""
    domain = (proj.get("project_domain") or "other").strip().lower()
    nature = (proj.get("project_nature") or "other").strip().lower()

    # Try to fix domain
    if domain not in VALID_DOMAINS:
        fixed = DOMAIN_FIXES.get(domain)
        if fixed is not None:
            proj["project_domain"] = fixed
        else:
            proj["project_domain"] = "other"
    else:
        proj["project_domain"] = domain  # normalise case

    # Try to fix nature
    if nature not in VALID_NATURES:
        fixed = NATURE_FIXES.get(nature)
        if fixed is not None:
            proj["project_nature"] = fixed
        else:
            proj["project_nature"] = "other"
    else:
        proj["project_nature"] = nature  # normalise case

    return proj


def sanitize_week_data(data: Dict[str, Any]) -> int:
    """Sanitize all projects in a week's data in-place. Returns count of fixes."""
    fixes = 0
    clean_projects = []
    for proj in data.get("projects", []):
        original_d = proj.get("project_domain", "")
        original_n = proj.get("project_nature", "")
        cleaned = sanitize_project_fields(proj)
        if cleaned is None:
            fixes += 1
            continue
        if cleaned.get("project_domain") != original_d or cleaned.get("project_nature") != original_n:
            fixes += 1
        clean_projects.append(cleaned)
    data["projects"] = clean_projects
    return fixes


# ─── Table builders ───────────────────────────────────────────────────────────

def build_weekly_rows(weekly_results: List[Dict[str, Any]]):
    """Yield (weekly_row, [people_rows]) for every project-week."""
    for week_result in weekly_results:
        week_id    = week_result.get("week_id", "unknown")
        id_mapping = week_result.get("_id_mapping", {})

        for proj in week_result.get("projects", []):
            raw_pid       = proj.get("project_id", "unknown")
            canonical_pid = id_mapping.get(raw_pid, raw_pid)
            evidence_ids  = proj.get("evidence_email_ids", [])

            row = {
                "week_id":            week_id,
                "project_id":         canonical_pid,
                "project_id_raw":     raw_pid,
                "project_name":       proj.get("project_name", ""),
                "project_domain":     proj.get("project_domain", "other"),
                "project_nature":     proj.get("project_nature", "other"),
                "org_level":          proj.get("org_level", "unknown"),
                "summary":            proj.get("summary", ""),
                "progress_status":    proj.get("progress_status", "unknown"),
                "num_people":         len(proj.get("people_involved", [])),
                "key_activities":     json.dumps(proj.get("key_activities", []),
                                                 ensure_ascii=False),
                "people_involved":    json.dumps(proj.get("people_involved", []),
                                                 ensure_ascii=False),
                "confidence":         proj.get("confidence", 0.5),
                "evidence_email_ids": json.dumps(evidence_ids, ensure_ascii=False),
                "num_evidence_emails": len(evidence_ids),
            }
            yield row


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 64)
    print("  Build tables from cache  (strict dedup)")
    print(f"  NAME_FLOOR={ProjectRegistry.NAME_FLOOR}  "
          f"THRESHOLD={ProjectRegistry.MERGE_THRESHOLD}  "
          f"MEGA_CAP={ProjectRegistry.MEGA_CAP}")
    print("=" * 64)

    cache_files = sorted(CACHE_DIR.glob("week_*.json"))
    print(f"\n {len(cache_files)} cached week files in {CACHE_DIR}")
    if not cache_files:
        print("[fail] No cache files found.")
        sys.exit(1)

    # ── Step 1: replay through registry ──────────────────────────────────────
    registry      = ProjectRegistry()
    weekly_results: List[Dict[str, Any]] = []
    total_merges  = 0
    total_field_fixes = 0

    for f in tqdm(cache_files, desc="Replaying cache"):
        try:
            data = json.loads(f.read_text())
        except Exception as e:
            print(f" [warn] Skipping {f.name}: {e}")
            continue

        week_id = data.get("week_id", f.stem.replace("week_", ""))

        # Sanitize domain/nature fields before registry processing
        n_fixes = sanitize_week_data(data)
        total_field_fixes += n_fixes

        id_mapping = registry.update_from_week(week_id, data)
        n_merged   = sum(1 for raw, canon in id_mapping.items() if raw != canon)
        total_merges += n_merged

        data["_id_mapping"] = id_mapping
        weekly_results.append(data)

    print(f"\n[ok] Replayed {len(weekly_results)} weeks |"
          f"{len(registry.projects)} unique projects | "
          f"{total_merges} cross-week merges | "
          f"{total_field_fixes} field fixes")

    mega_pids = {pid for pid, p in registry.projects.items()
                 if p["total_weeks"] >= ProjectRegistry.MEGA_CAP}
    if mega_pids:
        n_reverted = 0
        for week_result in weekly_results:
            week_id = week_result.get("week_id", "")
            id_mapping = week_result.get("_id_mapping", {})
            new_mapping = {}
            for raw, canon in id_mapping.items():
                if canon in mega_pids:
                    # Revert to the per-week unique form we would have used
                    # if similarity hadn't merged (mirrors update_from_week).
                    new_mapping[raw] = f"{raw}__{week_id}"
                    n_reverted += 1
                else:
                    new_mapping[raw] = canon
            week_result["_id_mapping"] = new_mapping

        for pid in mega_pids:
            del registry.projects[pid]

        print(f" Split {len(mega_pids)} mega-projects"
              f"({n_reverted} rows reverted to per-week ids)")

    # ── Step 2: write weekly_projects.csv ────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    weekly_rows = list(build_weekly_rows(weekly_results))
    pd.DataFrame(weekly_rows).to_csv(OUT_DIR / "weekly_projects.csv", index=False)
    print(f" [ok] weekly_projects.csv {len(weekly_rows):>6,} rows")

    # ── Step 3: write project_registry.json ──────────────────────────────────
    registry_data = registry.to_json_serializable()
    (OUT_DIR / "project_registry.json").write_text(
        json.dumps(registry_data, ensure_ascii=False, indent=2)
    )
    print(f" [ok] project_registry.json {len(registry_data):>6,} projects")

    # ── Step 4: mega-project report (stdout only) ─────────────────────────────
    mega = [(pid, p) for pid, p in registry.projects.items()
            if p["total_weeks"] >= ProjectRegistry.MEGA_CAP]
    if mega:
        print(f"\n[warn] Mega-projects (>={ProjectRegistry.MEGA_CAP} weeks): {len(mega)}")
        for pid, p in sorted(mega, key=lambda x: -x[1]["total_weeks"])[:20]:
            print(f"    {p['total_weeks']:>3d} wks | "
                  f"{len(p['people_ever']):>4d} people | "
                  f"{p['project_name'][:55]}")
    else:
        print(f"\n[ok] No mega-projects (all under {ProjectRegistry.MEGA_CAP} weeks)")

    # ── Step 5: domain / nature breakdown (stdout only) ───────────────────────
    domain_counts:  Dict[str, int] = defaultdict(int)
    nature_counts:  Dict[str, int] = defaultdict(int)
    for p in registry.projects.values():
        domain_counts[p.get("project_domain", "other")] += 1
        nature_counts[p.get("project_nature", "other")] += 1

    print(f"\n By domain:")
    for d, c in sorted(domain_counts.items(), key=lambda x: -x[1]):
        print(f" {d:<22s} {c:>4d} {'#' * min(c, 40)}")
    print(f"\n By nature:")
    for n, c in sorted(nature_counts.items(), key=lambda x: -x[1]):
        print(f" {n:<22s} {c:>4d} {'#' * min(c, 40)}")

    print(f"\n Done - outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
