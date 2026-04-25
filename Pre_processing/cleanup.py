#!/usr/bin/env python3
"""
Consolidated cleanup pipeline for people × projects.

Anchors on the 150 mailbox owners (ground-truth identity from maildir folder
names), deduplicates project-mention people against those anchors plus among
themselves, validates project_domain / project_nature, and writes *_clean outputs.

Inputs (under llm_outputs/):
    people_profiles.json, people_cache/*.json     (Stage 1 anchor profiles)
    project_registry.json, weekly_projects.csv    (Stage 2 raw tables)

Outputs (under llm_outputs/):
    people_clean.json
    project_registry_clean.json
    weekly_projects_clean.csv
    people_projects_weekly_clean.csv
    canonical_name_map.json
    cleanup_stats.json

Design:
    Phase 0   load anchors (150 mailbox owners)
    Phase 1   build anchor indexes (email → id, name → id)
    Phase 2   scan every person mention across projects
    Phase 3   deterministic resolve: mention → anchor OR new non-anchor key
    Phase 4   non-anchor dedup (union-find)
    Phase 5   optional LLM tiebreak for ambiguous clusters
    Phase 6   build people_clean.json
    Phase 7   validate domain/nature, identify projects to drop
    Phase 8   rewrite project registry (apply name map, drop projects)
    Phase 9   rewrite weekly_projects.csv + explode people_projects_weekly_clean.csv
    Phase 10  write canonical_name_map.json + cleanup_stats.json
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "llm_outputs"
CONCAT_DIR = BASE_DIR / "concatenated_emails"
PROFILES_JSON = DATA_DIR / "people_profiles.json"
PEOPLE_CACHE_DIR = DATA_DIR / "people_cache"
REGISTRY_JSON = DATA_DIR / "project_registry.json"
WEEKLY_CSV = DATA_DIR / "weekly_projects.csv"
ANCHOR_GROUND_TRUTH = DATA_DIR / "anchor_ground_truth.json"

# Outputs
OUT_PEOPLE = DATA_DIR / "people_clean.json"
OUT_REGISTRY = DATA_DIR / "project_registry_clean.json"
OUT_WEEKLY = DATA_DIR / "weekly_projects_clean.csv"
OUT_PPW = DATA_DIR / "people_projects_weekly_clean.csv"
OUT_NAMEMAP = DATA_DIR / "canonical_name_map.json"
OUT_STATS = DATA_DIR / "cleanup_stats.json"

# ─── Inlined from sanitize_project_fields.py ──────────────────────────────────
VALID_DOMAINS = {
    "trading", "regulatory", "technology", "finance",
    "operations", "HR", "strategy", "business_outreach", "other",
}
VALID_NATURES = {
    "deal", "compliance", "process_improvement", "build",
    "risk_mitigation", "event", "restructuring", "other",
}
DOMAIN_REMAP = {
    "legal":           "regulatory",
    "compliance":      "regulatory",
    "risk_management": "finance",
    "risk management": "finance",
    "risk":            "finance",
    "risk_mitigation": "finance",
    "environmental":   "regulatory",
    "education":       "HR",
}
NATURE_REMAP = {
    "strategy": "other",
}

# ─── Inlined from deduplicate_people.py ───────────────────────────────────────
NICKNAMES = {
    "jim": "james", "jimmy": "james", "bob": "robert", "rob": "robert",
    "bill": "william", "will": "william", "mike": "michael", "mick": "michael",
    "dick": "richard", "rick": "richard", "rich": "richard",
    "tom": "thomas", "joe": "joseph", "dan": "daniel", "danny": "daniel",
    "dave": "david", "steve": "steven", "chris": "christopher",
    "matt": "matthew", "jeff": "jeffrey", "greg": "gregory",
    "tony": "anthony", "ed": "edward", "ted": "edward",
    "larry": "lawrence", "jerry": "gerald", "al": "albert",
    "pat": "patrick", "sue": "susan", "liz": "elizabeth",
    "beth": "elizabeth", "kate": "katherine", "kathy": "katherine",
    "jenny": "jennifer", "jen": "jennifer", "phil": "phillip",
}

JUNK_NAME_TOKENS = {"", "unknown", "n/a", "none", "tbd", "?", "-"}


def _norm_email(email: str) -> str:
    """Lowercase + strip + drop trailing periods/commas."""
    if not email:
        return ""
    e = email.strip().lower().rstrip(".,;")
    if e in JUNK_NAME_TOKENS:
        return ""
    # Basic validity: must have exactly one @ and a dot after it
    if e.count("@") != 1:
        return ""
    local, _, domain = e.partition("@")
    if not local or "." not in domain:
        return ""
    return e


def _norm_name(name: str) -> str:
    """Lowercase + collapse whitespace + strip punctuation."""
    if not name:
        return ""
    n = re.sub(r"[^\w\s\-']", " ", name.lower())
    n = re.sub(r"\s+", " ", n).strip()
    if n in JUNK_NAME_TOKENS:
        return ""
    return n


def _last_name(name_norm: str) -> str:
    parts = name_norm.split()
    return parts[-1] if parts else ""


def _first_name(name_norm: str) -> str:
    parts = name_norm.split()
    return parts[0] if parts else ""


def _canonical_first(first: str) -> str:
    """Map nicknames to canonical form."""
    return NICKNAMES.get(first, first)


def _names_match(ni: str, nj: str, threshold: float = 0.85) -> bool:
    """Check if two normalized names likely refer to same person."""
    if not ni or not nj:
        return False
    if ni == nj:
        return True
    if SequenceMatcher(None, ni, nj).ratio() >= threshold:
        return True
    li, lj = _last_name(ni), _last_name(nj)
    if li and lj and li == lj:
        fi = _canonical_first(_first_name(ni))
        fj = _canonical_first(_first_name(nj))
        if not fi or not fj:
            return False
        if fi == fj:
            return True
        # Initial or prefix match (e.g. "p" vs "phillip", "phil" vs "phillip")
        if len(fi) <= 2 and fj.startswith(fi):
            return True
        if len(fj) <= 2 and fi.startswith(fj):
            return True
        if fi.startswith(fj) or fj.startswith(fi):
            # Require at least 3-char prefix for non-initial prefix matches
            if min(len(fi), len(fj)) >= 3:
                return True
    return False


def _derive_name_from_email(email: str) -> str:
    """
    Turn 'sally.beck@enron.com' → 'Sally Beck'.
    Handles common patterns: dotted ('first.last'), initial-dotted ('s.beck',
    'k..allen'), and underscore ('first_last'). Strips numeric/extra tokens.
    """
    if not email or "@" not in email:
        return ""
    local = email.split("@", 1)[0]
    # Collapse repeated punctuation: "k..allen" → "k.allen"
    local = re.sub(r"[._]+", ".", local).strip(".")
    parts = [p for p in local.split(".") if p and not p.isdigit()]
    if not parts:
        return ""
    # Title-case each part, preserving inner hyphens
    def titlecase(token: str) -> str:
        return "-".join(p[:1].upper() + p[1:] for p in token.split("-"))
    return " ".join(titlecase(p) for p in parts)


# Bulk / distribution-list senders that dominate some inboxes but aren't the owner.
BULK_SENDER_BLOCKLIST = {
    "enron.announcements@enron.com",
    "announcements.enron@enron.com",
    "announcements@enron.com",
    "40enron@enron.com",
    "no.address@enron.com",
    "no-reply@enron.com",
    "noreply@enron.com",
    "postmaster@enron.com",
    "outlook.migration.team@enron.com",
    "ecthelp@enron.com",
    "enronxgate.enron@enron.com",
}


def _folder_to_lastname(pid: str) -> str:
    """Extract the lastname from a maildir folder id.

    Convention is '<lastname>-<firstinitial>', so 'lay-k' → 'lay',
    'allen-p' → 'allen'. Multi-hyphen folders (e.g. 'van-hooser-c') fall
    back to the last segment before the final one-char token, or the
    full slug if the pattern doesn't match.
    """
    if "-" not in pid:
        return pid.lower()
    parts = pid.lower().split("-")
    # Typical case: last segment is a 1-2 char initial
    if len(parts[-1]) <= 2:
        return "-".join(parts[:-1])  # lastname may itself be hyphenated
    return pid.lower()


def compute_anchor_ground_truth(
    force: bool = False, verbose: bool = True
) -> Dict[str, Dict[str, str]]:
    """
    For each mailbox folder, scan the concatenated .txt file and return
    {pid: {"email": top_enron_sender_matching_folder, "count": N}}.

    Strategy:
      1. Count all enron.com senders in the mailbox.
      2. Filter out the bulk-sender blocklist.
      3. Among remaining, prefer senders whose local-part CONTAINS the
         folder's lastname token (so `lay-k` mailbox picks `ken.lay@enron.com`,
         not `rosalee.fleming@enron.com`).
      4. If no sender matches the lastname, fall back to the top non-bulk sender.

    Cached to anchor_ground_truth.json; pass --rescan-mailboxes to force.
    """
    if ANCHOR_GROUND_TRUTH.exists() and not force:
        try:
            cached = json.loads(ANCHOR_GROUND_TRUTH.read_text())
            if verbose:
                print(f"    using cached ground truth ({len(cached)} mailboxes)")
            return cached
        except Exception:
            pass

    if not CONCAT_DIR.is_dir():
        if verbose:
            print(f" [warn] {CONCAT_DIR} not found; ground truth will be empty")
        return {}

    from_line_re = re.compile(r"^From:\s*(.+?)\s*$", re.IGNORECASE)
    email_re = re.compile(r"([A-Za-z0-9._%+\-]+@enron\.com)", re.IGNORECASE)

    result: Dict[str, Dict[str, str]] = {}
    txt_files = sorted(CONCAT_DIR.glob("*.txt"))
    if verbose:
        print(f"    scanning {len(txt_files)} mailbox concat files for top senders...")

    for i, fpath in enumerate(txt_files):
        pid = fpath.stem
        lastname = _folder_to_lastname(pid)
        counts: Counter = Counter()
        try:
            with fpath.open(encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.startswith("From:") and not line.startswith("from:"):
                        continue
                    m = from_line_re.match(line)
                    if not m:
                        continue
                    em = email_re.search(m.group(1))
                    if em:
                        addr = em.group(1).lower()
                        if addr in BULK_SENDER_BLOCKLIST:
                            continue
                        counts[addr] += 1
        except Exception:
            continue

        if not counts:
            continue

        # Step 1: prefer senders whose local-part contains the lastname token
        lastname_local = lastname.replace("-", "")
        matching = {addr: c for addr, c in counts.items()
                    if lastname_local and lastname_local in addr.split("@", 1)[0].replace("-", "").replace(".", "")}
        if matching:
            top_email, top_count = max(matching.items(), key=lambda kv: kv[1])
            result[pid] = {"email": top_email, "count": top_count, "match": "lastname"}
        else:
            # Step 2: fall back to top non-bulk sender
            top_email, top_count = counts.most_common(1)[0]
            result[pid] = {"email": top_email, "count": top_count, "match": "topfreq"}

        if verbose and (i + 1) % 30 == 0:
            print(f"      {i+1}/{len(txt_files)} scanned")

    ANCHOR_GROUND_TRUTH.write_text(json.dumps(result, indent=2))
    if verbose:
        n_lastname = sum(1 for v in result.values() if v.get("match") == "lastname")
        n_topfreq = sum(1 for v in result.values() if v.get("match") == "topfreq")
        print(f"    wrote {ANCHOR_GROUND_TRUTH.name} "
              f"({len(result)} entries: {n_lastname} via lastname, {n_topfreq} via top-freq fallback)")
    return result


# ─── Phase 0: load anchors ────────────────────────────────────────────────────
def load_anchors(force_ground_truth: bool = False) -> Dict[str, Dict[str, Any]]:
    """
    Return {person_id: anchor_dict}. person_id is the mailbox folder name
    (e.g. "allen-p").

    Identity (name + primary email) comes from the AUTHORITATIVE top-sender
    email in each mailbox concat file — never from people_profiles.json or
    people_cache/*.json, both of which can contain LLM hallucinations.

    Secondary fields (department, title, seniority, location, summary,
    expertise_areas, key_contacts) come from people_profiles.json if present,
    else from people_cache/*.json. These are advisory and may still be noisy,
    but downstream matching keys only on the authoritative identity.
    """
    anchors: Dict[str, Dict[str, Any]] = {}

    # Step 1: ground-truth identity from mailbox top senders.
    ground_truth = compute_anchor_ground_truth(force=force_ground_truth)

    # Step 2: start an anchor per mailbox cache file (covers all 150 folders).
    for f in sorted(PEOPLE_CACHE_DIR.glob("*.json")):
        pid = f.stem
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            d = {}

        # Ground-truth identity (authoritative)
        gt = ground_truth.get(pid, {})
        gt_email = _norm_email(gt.get("email", ""))
        if gt_email:
            canonical_name = _derive_name_from_email(gt_email)
            primary_email = gt_email
        else:
            # No concat file / no enron sender — fall back to cache or folder ID
            primary_email = _norm_email(d.get("email") or "")
            canonical_name = d.get("name") or pid

        anchors[pid] = {
            "person_id": pid,
            "mailbox_folder": pid,
            "canonical_name": canonical_name,
            "email": primary_email,
            "all_emails": {primary_email} if primary_email else set(),
            # Secondary fields — noisy but better than nothing
            "department": d.get("department") or "unknown",
            "title": d.get("title") or "unknown",
            "seniority": d.get("seniority") or "unknown",
            "location": d.get("location") or "unknown",
            "summary": d.get("summary") or "",
            "expertise_areas": list(d.get("expertise_areas") or []),
            "key_contacts": list(d.get("key_contacts") or []),
            "_total_emails": d.get("_total_emails") or 0,
            "_date_range": d.get("_date_range") or "",
            "projects": [],
            "num_projects": 0,
            "is_anchor": True,
            "name_variants": set(),
            "_ground_truth_sender_count": gt.get("count", 0),
        }
        if canonical_name:
            anchors[pid]["name_variants"].add(_norm_name(canonical_name))

    # Step 3: overlay SECONDARY fields from people_profiles.json when available.
    # Never override canonical_name or primary email — those are ground truth.
    try:
        profiles = json.loads(PROFILES_JSON.read_text(encoding="utf-8"))
    except Exception as e:
        print(f" [warn] Could not parse {PROFILES_JSON.name}: {e}; secondary fields from cache only.")
        profiles = []

    for p in profiles:
        pid = p.get("person_id")
        if not pid or pid not in anchors:
            continue
        a = anchors[pid]
        for field in ("department", "title", "seniority", "location", "summary"):
            v = p.get(field, "")
            if v and v.lower() not in ("unknown", "n/a", "none", ""):
                a[field] = v
        a["expertise_areas"] = list(p.get("expertise_areas", a["expertise_areas"]))
        a["key_contacts"] = list(p.get("key_contacts", a["key_contacts"]))
        a["projects"] = list(p.get("projects", []))
        a["num_projects"] = int(p.get("num_projects", len(a["projects"])))
        # Also treat the profile's email as an ALIAS (adds to all_emails set)
        pe = _norm_email(p.get("email", ""))
        if pe and pe != a["email"]:
            a["all_emails"].add(pe)
        # Add profile's name spelling as a name variant for matching
        profile_name = p.get("name", "")
        if profile_name:
            nv = _norm_name(profile_name)
            if nv:
                a["name_variants"].add(nv)

    return anchors


# ─── Phase 1: build anchor indexes ────────────────────────────────────────────
def build_anchor_indexes(
    anchors: Dict[str, Dict[str, Any]]
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Set[str]]]:
    """
    Returns:
      email_to_anchor     — normalized email → person_id
      name_to_anchor      — normalized full name → person_id (exact)
      lastname_to_anchors — last name → set of person_ids (for fuzzy matching)
    """
    email_idx: Dict[str, str] = {}
    name_idx: Dict[str, str] = {}
    lastname_idx: Dict[str, Set[str]] = defaultdict(set)

    for pid, a in anchors.items():
        for e in a["all_emails"]:
            if e:
                email_idx[e] = pid
        for nv in a["name_variants"]:
            if nv:
                name_idx[nv] = pid
                ln = _last_name(nv)
                if ln:
                    lastname_idx[ln].add(pid)

    return email_idx, name_idx, lastname_idx


# ─── Phase 2a: synthesize missing projects from weekly rows ──────────────────
MEGA_CAP_SYNTH = 10   # must match ProjectRegistry.MEGA_CAP in build_tables_from_cache.py


def _aggregate_weekly_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate a group of per-week rows into a single registry-shaped entry.
    Shared helper for both the sub-threshold synthesis path and the per-week
    split path."""
    weeks_active = sorted({r.get("week_id", "") for r in rows if r.get("week_id")})
    domains = Counter(r.get("project_domain", "other") for r in rows)
    natures = Counter(r.get("project_nature", "other") for r in rows)
    names = Counter(r.get("project_name", "") for r in rows if r.get("project_name"))
    people_ever: Dict[str, Dict[str, Any]] = {}
    activity_kw: Set[str] = set()
    evidence_ids: Set[str] = set()

    for r in rows:
        try:
            pi = json.loads(r.get("people_involved", "[]"))
        except Exception:
            pi = []
        for pdict in pi:
            nm = pdict.get("name", "")
            em = pdict.get("email_address", "")
            if not nm and not em:
                continue
            entry = people_ever.setdefault(nm, {"roles": set(), "email": em})
            role = pdict.get("role", "")
            if role:
                entry["roles"].add(role)
            if em and not entry.get("email"):
                entry["email"] = em
        try:
            ka = json.loads(r.get("key_activities", "[]"))
            activity_kw.update(ka)
        except Exception:
            pass
        try:
            ee = json.loads(r.get("evidence_email_ids", "[]"))
            evidence_ids.update(ee)
        except Exception:
            pass

    for nm in people_ever:
        people_ever[nm]["roles"] = sorted(people_ever[nm]["roles"])

    return {
        "project_name":          names.most_common(1)[0][0] if names else "",
        "project_domain":        domains.most_common(1)[0][0],
        "project_nature":        natures.most_common(1)[0][0],
        "org_level":             rows[0].get("org_level", "unknown"),
        "first_seen":            weeks_active[0] if weeks_active else "",
        "last_seen":             weeks_active[-1] if weeks_active else "",
        "weeks_active":          weeks_active,
        "total_weeks":           len(weeks_active),
        "people_ever":           people_ever,
        "all_evidence_email_ids": sorted(evidence_ids),
        "activity_keywords":     sorted(activity_kw),
        "latest_status":         rows[-1].get("progress_status", "unknown"),
        "latest_summary":        rows[-1].get("summary", ""),
    }


def synthesize_missing_projects(
    registry: Dict[str, Dict[str, Any]],
    weekly_df: pd.DataFrame,
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame, int, int, int]:
    
    reg = dict(registry)  # shallow copy
    known_ids = set(reg.keys())

    # Group weekly rows by project_id for missing ids
    by_pid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for _, row in weekly_df.iterrows():
        pid = row.get("project_id", "")
        if pid and pid not in known_ids:
            by_pid[pid].append(row.to_dict())

    n_aggregated = 0
    n_split_weeks = 0
    n_mega_split = 0

    # pids that were split — we need to rewrite the weekly_df rows for these
    split_source_pids: Set[str] = set()

    for pid, rows in by_pid.items():
        unique_weeks = {r.get("week_id", "") for r in rows if r.get("week_id")}

        if len(unique_weeks) < MEGA_CAP_SYNTH:
            # Sub-threshold: synthesize as one aggregate entry (original behavior)
            agg = _aggregate_weekly_rows(rows)
            agg["project_id"] = pid
            if not agg["project_name"]:
                agg["project_name"] = pid
            agg["_synthesized_from_weekly"] = True
            reg[pid] = agg
            n_aggregated += 1
        else:
            # Mega-cap tripped: split into per-week synthetic entries.
            by_week: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for r in rows:
                wid = r.get("week_id", "")
                if wid:
                    by_week[wid].append(r)
            for wid, wrows in by_week.items():
                synthetic_pid = f"{pid}__{wid}"
                agg = _aggregate_weekly_rows(wrows)
                agg["project_id"] = synthetic_pid
                if not agg["project_name"]:
                    agg["project_name"] = f"{pid} ({wid})"
                agg["_synthesized_from_weekly"] = True
                agg["_mega_split"] = True
                agg["_mega_split_source_pid"] = pid
                reg[synthetic_pid] = agg
                n_split_weeks += 1
            n_mega_split += 1
            split_source_pids.add(pid)

    # Re-key weekly_df rows whose project_id was split. This makes the downstream
    # rewrite_weekly_csvs step find them in the registry under the synthetic pid.
    if split_source_pids:
        new_weekly = weekly_df.copy()
        mask = new_weekly["project_id"].isin(split_source_pids)
        new_weekly.loc[mask, "project_id"] = (
            new_weekly.loc[mask, "project_id"] + "__" + new_weekly.loc[mask, "week_id"]
        )
    else:
        new_weekly = weekly_df

    return reg, new_weekly, n_aggregated, n_split_weeks, n_mega_split


# ─── Phase 2: scan project mentions ───────────────────────────────────────────
def scan_project_mentions(
    registry: Dict[str, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Every (project_id, raw_name, raw_email, roles) tuple from registry.people_ever.
    Returns a flat list; duplicates across projects are preserved (needed for
    shared-project gate in Phase 4).
    """
    mentions = []
    for pid, proj in registry.items():
        for raw_name, pdata in proj.get("people_ever", {}).items():
            mentions.append({
                "project_id": pid,
                "raw_name": raw_name,
                "raw_email": pdata.get("email", "") if isinstance(pdata, dict) else "",
                "roles": list(pdata.get("roles", [])) if isinstance(pdata, dict) else [],
            })
    return mentions


# ─── Phase 3: deterministic resolve ───────────────────────────────────────────
def deterministic_resolve(
    mentions: List[Dict[str, Any]],
    anchors: Dict[str, Dict[str, Any]],
    email_idx: Dict[str, str],
    name_idx: Dict[str, str],
    lastname_idx: Dict[str, Set[str]],
) -> Tuple[Dict[Tuple[str, str], str], Dict[Tuple[str, str], Dict[str, Any]]]:
    """
    For each (raw_name, raw_email) mention, try to assign it to an anchor
    (person_id). If no anchor match, assign a non-anchor provisional key.

    Iterates 2 passes so that newly-discovered emails associated with an
    anchor via name-match in pass 1 can short-circuit email matches in pass 2.

    Returns:
      resolution[(raw_name, raw_email)] = person_id_or_provisional_key
      nonanchor_provisional[(raw_name, raw_email)] = {
        "canonical_name": ..., "emails": {...}, "projects": {...}
      }
    """
    # Make working copy of anchor email sets so we can extend them
    anchor_emails: Dict[str, Set[str]] = {pid: set(a["all_emails"]) for pid, a in anchors.items()}
    email_idx = dict(email_idx)  # mutable copy

    resolution: Dict[Tuple[str, str], str] = {}
    # Provisional non-anchor buckets keyed by (raw_name_norm, raw_email)
    nonanchor: Dict[Tuple[str, str], Dict[str, Any]] = {}

    # Unique mention keys for efficiency
    unique_mentions: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for m in mentions:
        key = (m["raw_name"], m["raw_email"])
        unique_mentions[key].add(m["project_id"])

    def _try_match_anchor(raw_name: str, raw_email: str) -> Optional[str]:
        ne = _norm_email(raw_email)
        if ne and ne in email_idx:
            return email_idx[ne]
        nn = _norm_name(raw_name)
        if not nn:
            return None
        # Exact normalized name
        if nn in name_idx:
            return name_idx[nn]
        # Fuzzy: last-name + compatible first-name against anchors sharing last name
        ln = _last_name(nn)
        if ln and ln in lastname_idx:
            for cand_pid in lastname_idx[ln]:
                for anchor_nv in anchors[cand_pid]["name_variants"]:
                    if _names_match(nn, anchor_nv, threshold=0.80):
                        return cand_pid
        return None

    # Pass 1
    for (raw_name, raw_email), _ in unique_mentions.items():
        pid = _try_match_anchor(raw_name, raw_email)
        if pid:
            resolution[(raw_name, raw_email)] = pid
            ne = _norm_email(raw_email)
            if ne:
                anchor_emails[pid].add(ne)
                email_idx[ne] = pid
                anchors[pid]["all_emails"].add(ne)

    # Pass 2 — retry unresolved mentions against the now-expanded email index
    for key in list(unique_mentions.keys()):
        if key in resolution:
            continue
        raw_name, raw_email = key
        pid = _try_match_anchor(raw_name, raw_email)
        if pid:
            resolution[key] = pid
            ne = _norm_email(raw_email)
            if ne:
                anchor_emails[pid].add(ne)
                email_idx[ne] = pid
                anchors[pid]["all_emails"].add(ne)

    # Build provisional non-anchor buckets for the rest
    for (raw_name, raw_email), proj_set in unique_mentions.items():
        if (raw_name, raw_email) in resolution:
            continue
        nn = _norm_name(raw_name)
        ne = _norm_email(raw_email)
        # Drop if both are junk
        if not nn and not ne:
            resolution[(raw_name, raw_email)] = "__drop__"
            continue
        # Key a non-anchor bucket by normalized email if available; else by name
        bucket_key = ("", ne) if ne else (nn, "")
        nonanchor.setdefault(bucket_key, {
            "canonical_name": raw_name,
            "name_variants": set(),
            "emails": set(),
            "projects": set(),
            "roles": set(),
        })
        bucket = nonanchor[bucket_key]
        if raw_name:
            bucket["name_variants"].add(nn)
            # Prefer the longest raw spelling as canonical for now
            if len(raw_name) > len(bucket["canonical_name"]):
                bucket["canonical_name"] = raw_name
        if ne:
            bucket["emails"].add(ne)
        bucket["projects"].update(proj_set)
        resolution[(raw_name, raw_email)] = f"__bucket__::{bucket_key[0]}::{bucket_key[1]}"

    return resolution, nonanchor


# ─── Phase 4: non-anchor dedup (union-find) ───────────────────────────────────
def dedup_nonanchors(
    nonanchor: Dict[Tuple[str, str], Dict[str, Any]]
) -> Dict[Tuple[str, str], str]:
    """
    Cluster non-anchor buckets that likely refer to the same person.
    """
    keys = list(nonanchor.keys())
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Email-based: group all buckets sharing any email
    email_to_keys: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for k in keys:
        for e in nonanchor[k]["emails"]:
            email_to_keys[e].append(k)
    for kk in email_to_keys.values():
        if len(kk) > 1:
            first = kk[0]
            for other in kk[1:]:
                union(first, other)

    # Lastname-indexed fuzzy match with shared-project gate
    lastname_to_keys: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for k in keys:
        for nv in nonanchor[k]["name_variants"]:
            ln = _last_name(nv)
            if ln:
                lastname_to_keys[ln].append(k)

    for ln, bucket_keys in lastname_to_keys.items():
        if len(bucket_keys) < 2:
            continue
        seen_pairs = set()
        for i, ki in enumerate(bucket_keys):
            for kj in bucket_keys[i+1:]:
                if (ki, kj) in seen_pairs:
                    continue
                seen_pairs.add((ki, kj))
                if find(ki) == find(kj):
                    continue
                # Require at least one shared project to merge by name alone
                if not (nonanchor[ki]["projects"] & nonanchor[kj]["projects"]):
                    continue
                # Check if any name-pair matches
                matched = False
                for ni in nonanchor[ki]["name_variants"]:
                    for nj in nonanchor[kj]["name_variants"]:
                        if _names_match(ni, nj, threshold=0.85):
                            matched = True
                            break
                    if matched:
                        break
                if matched:
                    union(ki, kj)

    # Assign cluster IDs in deterministic order
    roots = sorted(set(find(k) for k in keys))
    root_to_id: Dict[Tuple[str, str], str] = {
        r: f"nonanchor_{i:06d}" for i, r in enumerate(roots)
    }
    return {k: root_to_id[find(k)] for k in keys}


# ─── Phase 5: optional LLM tiebreak ───────────────────────────────────────────
def llm_tiebreak(
    nonanchor: Dict[Tuple[str, str], Dict[str, Any]],
    bucket_to_cluster: Dict[Tuple[str, str], str],
) -> Dict[Tuple[str, str], str]:
    """
    For clusters with multiple name-variant spellings but no email, ask an LLM
    to pick a canonical spelling. Does NOT merge clusters across the LLM gate;
    only refines the canonical_name. Returns updated bucket→cluster map
    (identical to input; this phase only updates canonical names in-place).
    """
    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print(" [warn] --use-llm requested but no OPENROUTER_API_KEY/OPENAI_API_KEY set; skipping.")
        return bucket_to_cluster
    try:
        from openai import OpenAI
    except ImportError:
        print(" [warn] openai package not available; skipping LLM tiebreak.")
        return bucket_to_cluster

    base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    model = os.environ.get("MODEL", "gpt-4o-mini")
    client = OpenAI(api_key=api_key, base_url=base_url)

    # Group buckets by cluster id
    cluster_to_buckets: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for k, cid in bucket_to_cluster.items():
        cluster_to_buckets[cid].append(k)

    # Only tiebreak clusters with ≥2 distinct name variants AND no email
    ambiguous_clusters = []
    for cid, bks in cluster_to_buckets.items():
        all_variants = set()
        all_emails = set()
        for bk in bks:
            all_variants.update(nonanchor[bk]["name_variants"])
            all_emails.update(nonanchor[bk]["emails"])
        if len(all_variants) >= 2 and not all_emails:
            ambiguous_clusters.append((cid, sorted(all_variants)))

    if not ambiguous_clusters:
        print("  (no ambiguous clusters need LLM tiebreak)")
        return bucket_to_cluster

    print(f"  LLM tiebreak: {len(ambiguous_clusters)} ambiguous clusters")

    CHUNK = 40
    resolved: Dict[str, str] = {}
    for start in range(0, len(ambiguous_clusters), CHUNK):
        chunk = ambiguous_clusters[start:start + CHUNK]
        desc = []
        for i, (cid, variants) in enumerate(chunk):
            desc.append(f"Cluster {i}:\n  Name variants: {variants}")
        prompt = (
            "For each cluster, pick the single canonical full name spelling from the variants. "
            "If variants look like the same person with different spellings (nicknames, initials, "
            "misspellings), pick the fullest formal form. If variants clearly refer to different "
            "people, pick the first variant (we'll keep the cluster as-is).\n\n"
            f"{chr(10).join(desc)}\n\n"
            "Return JSON: {\"canonical\": [\"FullName0\", \"FullName1\", ...]} with exactly "
            f"{len(chunk)} entries in cluster order."
        )
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=2000,
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
                text = re.sub(r"\n?```$", "", text).strip()
            parsed = json.loads(text)
            names = parsed.get("canonical", [])
            for (cid, _), canon in zip(chunk, names):
                if isinstance(canon, str) and canon.strip():
                    resolved[cid] = canon.strip()
        except Exception as e:
            print(f" [warn] LLM error on chunk {start}: {e}")
            continue
        time.sleep(1)

    # Apply canonical names to buckets in resolved clusters
    for cid, canon in resolved.items():
        for bk in cluster_to_buckets[cid]:
            nonanchor[bk]["canonical_name"] = canon

    print(f"  LLM resolved {len(resolved)} / {len(ambiguous_clusters)} clusters")
    return bucket_to_cluster


# ─── Phase 6: build people_clean.json ─────────────────────────────────────────
def build_people_clean(
    anchors: Dict[str, Dict[str, Any]],
    nonanchor: Dict[Tuple[str, str], Dict[str, Any]],
    bucket_to_cluster: Dict[Tuple[str, str], str],
    mention_to_pid: Dict[Tuple[str, str], str],
) -> List[Dict[str, Any]]:
    """
    Emit canonical people list. Anchors first (150), then non-anchor clusters.
    """
    people_list: List[Dict[str, Any]] = []

    # Compute anchor project sets from mentions that resolved to anchors
    anchor_projects: Dict[str, Set[str]] = defaultdict(set)
    nonanchor_projects: Dict[str, Set[str]] = defaultdict(set)

    # (Project coverage is filled in Phase 8 via project rewrite; keep empty here.)

    for pid, a in sorted(anchors.items()):
        people_list.append({
            "person_id": pid,
            "canonical_name": a["canonical_name"],
            "primary_email": a["email"],
            "all_emails": sorted(a["all_emails"]),
            "is_anchor": True,
            "mailbox_folder": a["mailbox_folder"],
            "department": a["department"],
            "title": a["title"],
            "seniority": a["seniority"],
            "location": a["location"],
            "summary": a["summary"],
            "expertise_areas": a["expertise_areas"],
            "key_contacts": a["key_contacts"],
            "stage1_projects": a["projects"],          # from people_profiles.json
            "stage1_num_projects": a["num_projects"],
            "_total_emails": a["_total_emails"],
            "_date_range": a["_date_range"],
        })

    # Non-anchors: one entry per cluster
    cluster_to_buckets: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for bk, cid in bucket_to_cluster.items():
        cluster_to_buckets[cid].append(bk)

    for cid in sorted(cluster_to_buckets):
        bks = cluster_to_buckets[cid]
        all_variants = set()
        all_emails = set()
        all_projects = set()
        canonical_name = ""
        for bk in bks:
            b = nonanchor[bk]
            all_variants.update(b["name_variants"])
            all_emails.update(b["emails"])
            all_projects.update(b["projects"])
            # Keep the longest spelling as canonical
            if len(b["canonical_name"]) > len(canonical_name):
                canonical_name = b["canonical_name"]
        people_list.append({
            "person_id": cid,
            "canonical_name": canonical_name,
            "primary_email": next(iter(all_emails), ""),
            "all_emails": sorted(all_emails),
            "is_anchor": False,
            "mailbox_folder": None,
            "department": "unknown",
            "title": "unknown",
            "seniority": "unknown",
            "location": "unknown",
            "summary": "",
            "expertise_areas": [],
            "key_contacts": [],
            "stage1_projects": [],
            "stage1_num_projects": 0,
            "_name_variants": sorted(all_variants),
            "_num_projects_mentioned": len(all_projects),
        })

    return people_list


# ─── Phase 7: validate domain/nature ──────────────────────────────────────────
def apply_field_remap(domain: str, nature: str) -> Tuple[str, str, bool, bool]:
    """Apply remap; return (new_domain, new_nature, domain_fixed, nature_fixed)."""
    dfix = nfix = False
    if domain in DOMAIN_REMAP:
        domain = DOMAIN_REMAP[domain]
        dfix = True
    if nature in NATURE_REMAP:
        nature = NATURE_REMAP[nature]
        nfix = True
    return domain, nature, dfix, nfix


# ─── Phase 8: rewrite registry ────────────────────────────────────────────────
def build_pid_lookup(
    mention_to_pid: Dict[Tuple[str, str], str],
    bucket_to_cluster: Dict[Tuple[str, str], str],
) -> Dict[Tuple[str, str], str]:
    """
    Collapse mention_to_pid + bucket_to_cluster into a single
    (raw_name, raw_email) → final_person_id (or "__drop__").
    """
    final: Dict[Tuple[str, str], str] = {}
    for mk, tgt in mention_to_pid.items():
        if tgt == "__drop__":
            final[mk] = "__drop__"
        elif tgt.startswith("__bucket__::"):
            _, _, rest = tgt.partition("__bucket__::")
            name_part, _, email_part = rest.partition("::")
            bk = (name_part, email_part)
            cid = bucket_to_cluster.get(bk)
            final[mk] = cid if cid else "__drop__"
        else:
            final[mk] = tgt  # anchor person_id
    return final


def rewrite_registry(
    registry: Dict[str, Dict[str, Any]],
    final_pid: Dict[Tuple[str, str], str],
    people_by_id: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Set[str]], Dict[str, int]]:
    """
    Produce cleaned registry. Drops:
      - projects whose domain/nature can't be mapped to VALID_* sets
      - projects that end up with zero identifiable people
    Returns (clean_registry, person_projects_index, stats_counters).
    """
    clean: Dict[str, Dict[str, Any]] = {}
    person_projects: Dict[str, Set[str]] = defaultdict(set)
    stats = Counter()

    for pid, proj in registry.items():
        domain = proj.get("project_domain", "other")
        nature = proj.get("project_nature", "other")
        domain, nature, dfix, nfix = apply_field_remap(domain, nature)
        if dfix:
            stats["domain_remaps"] += 1
        if nfix:
            stats["nature_remaps"] += 1
        if domain not in VALID_DOMAINS or nature not in VALID_NATURES:
            stats["projects_dropped_invalid_field"] += 1
            continue

        # Rewrite people_ever
        new_people: Dict[str, Dict[str, Any]] = {}
        for raw_name, pdata in proj.get("people_ever", {}).items():
            raw_email = pdata.get("email", "") if isinstance(pdata, dict) else ""
            target = final_pid.get((raw_name, raw_email), "__drop__")
            if target == "__drop__":
                stats["mentions_dropped"] += 1
                continue
            person = people_by_id.get(target)
            if not person:
                stats["mentions_dropped"] += 1
                continue
            canon = person["canonical_name"]
            if canon not in new_people:
                new_people[canon] = {
                    "person_id": target,
                    "roles": set(pdata.get("roles", [])) if isinstance(pdata, dict) else set(),
                    "email": person["primary_email"],
                    "is_anchor": person["is_anchor"],
                }
            else:
                new_people[canon]["roles"].update(pdata.get("roles", []) if isinstance(pdata, dict) else [])
            person_projects[target].add(pid)

        if not new_people:
            stats["projects_dropped_no_people"] += 1
            continue

        # Serialize roles back to list
        serial_people = {
            name: {
                "person_id": d["person_id"],
                "roles": sorted(d["roles"]),
                "email": d["email"],
                "is_anchor": d["is_anchor"],
            }
            for name, d in new_people.items()
        }

        new_proj = dict(proj)
        new_proj["project_domain"] = domain
        new_proj["project_nature"] = nature
        new_proj["people_ever"] = serial_people
        clean[pid] = new_proj

    return clean, person_projects, stats


# ─── Phase 9: rewrite weekly CSV + explode people-projects-weekly ─────────────
def rewrite_weekly_csvs(
    weekly_df: pd.DataFrame,
    clean_registry: Dict[str, Dict[str, Any]],
    final_pid: Dict[Tuple[str, str], str],
    people_by_id: Dict[str, Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame, Counter]:
    """
    - weekly_clean: drops rows whose project_id isn't in clean_registry;
      rewrites people_involved JSON to canonical names; fixes domain/nature.
    - ppw: one row per (week, project, person) after canonicalization.
    """
    keep_pids = set(clean_registry.keys())
    stats = Counter()

    weekly_clean_rows = []
    ppw_rows = []

    for _, row in weekly_df.iterrows():
        pid = row.get("project_id", "")
        if pid not in keep_pids:
            stats["weekly_rows_dropped"] += 1
            continue

        proj = clean_registry[pid]
        domain = proj["project_domain"]
        nature = proj["project_nature"]

        # Rewrite people_involved JSON
        try:
            raw_people = json.loads(row.get("people_involved", "[]"))
        except Exception:
            raw_people = []

        new_people = []
        for rp in raw_people:
            raw_name = rp.get("name", "")
            raw_email = rp.get("email_address", "")
            target = final_pid.get((raw_name, raw_email), "__drop__")
            if target == "__drop__":
                continue
            person = people_by_id.get(target)
            if not person:
                continue
            canon_name = person["canonical_name"]
            new_people.append({
                "person_id": target,
                "name": canon_name,
                "email_address": person["primary_email"],
                "role": rp.get("role", "unknown"),
                "confidence": rp.get("confidence", 0.5),
                "is_anchor": person["is_anchor"],
            })
            ppw_rows.append({
                "week_id": row.get("week_id", ""),
                "project_id": pid,
                "project_name": row.get("project_name", proj.get("project_name", "")),
                "person_id": target,
                "canonical_name": canon_name,
                "email": person["primary_email"],
                "role_in_project": rp.get("role", "unknown"),
                "confidence": rp.get("confidence", 0.5),
                "is_anchor": person["is_anchor"],
            })

        if not new_people:
            stats["weekly_rows_dropped_no_people"] += 1
            continue

        new_row = dict(row)
        new_row["project_domain"] = domain
        new_row["project_nature"] = nature
        new_row["num_people"] = len(new_people)
        new_row["people_involved"] = json.dumps(new_people, ensure_ascii=False)
        weekly_clean_rows.append(new_row)

    weekly_clean = pd.DataFrame(weekly_clean_rows, columns=weekly_df.columns.tolist())
    ppw_clean = pd.DataFrame(ppw_rows)
    return weekly_clean, ppw_clean, stats


# ─── Phase 10: audit + stats ──────────────────────────────────────────────────
def write_audit(
    final_pid: Dict[Tuple[str, str], str],
    out_path: Path,
):
    """Persist raw mention → person_id map for reversibility."""
    serializable = {
        f"{k[0]}|{k[1]}": v for k, v in final_pid.items()
    }
    out_path.write_text(json.dumps(serializable, ensure_ascii=False, indent=1))


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Consolidated cleanup pipeline")
    parser.add_argument("--apply", action="store_true",
                        help="Write *_clean outputs (default: dry-run)")
    parser.add_argument("--use-llm", action="store_true",
                        help="Use LLM tiebreak for ambiguous clusters (needs API key)")
    parser.add_argument("--rescan-mailboxes", action="store_true",
                        help="Re-scan concatenated_emails/*.txt for top-sender ground truth "
                             "(otherwise reads cached anchor_ground_truth.json)")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 70)
    print(f" Cleanup pipeline - {'APPLY' if args.apply else'DRY-RUN'}"
          f"{' + LLM' if args.use_llm else ''}")
    print("=" * 70)

    # Phase 0
    print("\n[0] Loading anchors (identity from mailbox top-sender, secondary fields from profile)...")
    anchors = load_anchors(force_ground_truth=args.rescan_mailboxes)
    print(f"    {len(anchors)} anchors loaded "
          f"({sum(1 for a in anchors.values() if a['email'])} with primary email)")

    # Phase 1
    print("\n[1] Building anchor indexes...")
    email_idx, name_idx, lastname_idx = build_anchor_indexes(anchors)
    print(f"    {len(email_idx)} emails indexed, {len(name_idx)} exact names, "
          f"{len(lastname_idx)} lastnames")

    # Phase 2a: load registry + weekly, synthesize any missing projects
    print("\n[2a] Loading registry + weekly; synthesizing missing (mega-split) projects...")
    registry = json.loads(REGISTRY_JSON.read_text(encoding="utf-8"))
    print(f"    {len(registry)} raw registry projects")
    weekly_df = pd.read_csv(WEEKLY_CSV, dtype=str, keep_default_na=False)
    print(f"    {len(weekly_df)} raw weekly rows")
    registry, weekly_df, n_agg, n_split_weeks, n_mega_split = synthesize_missing_projects(registry, weekly_df)
    print(f"    aggregated {n_agg} sub-threshold orphan projects from weekly data")
    print(f"    split {n_mega_split} mega-cap orphan projects into {n_split_weeks} per-week synthetic entries")
    print(f" -> {len(registry)} total projects")

    # Phase 2
    print("\n[2] Scanning project mentions...")
    mentions = scan_project_mentions(registry)
    print(f"    {len(mentions)} raw mentions")
    unique_keys = len(set((m["raw_name"], m["raw_email"]) for m in mentions))
    print(f"    {unique_keys} unique (raw_name, raw_email) pairs")

    # Phase 3
    print("\n[3] Deterministic resolve (mention -> anchor or non-anchor bucket)...")
    resolution, nonanchor = deterministic_resolve(
        mentions, anchors, email_idx, name_idx, lastname_idx
    )
    n_anchor_hits = sum(1 for v in resolution.values()
                        if v != "__drop__" and not v.startswith("__bucket__"))
    n_bucket = sum(1 for v in resolution.values() if v.startswith("__bucket__"))
    n_drop = sum(1 for v in resolution.values() if v == "__drop__")
    print(f" -> anchor: {n_anchor_hits} -> non-anchor bucket: {n_bucket} -> dropped: {n_drop}")
    print(f"    non-anchor buckets: {len(nonanchor)}")

    # Phase 4
    print("\n[4] Non-anchor dedup (union-find)...")
    bucket_to_cluster = dedup_nonanchors(nonanchor)
    n_clusters = len(set(bucket_to_cluster.values()))
    print(f" {len(nonanchor)} buckets -> {n_clusters} clusters")

    # Phase 5
    if args.use_llm:
        print("\n[5] LLM tiebreak...")
        bucket_to_cluster = llm_tiebreak(nonanchor, bucket_to_cluster)
    else:
        print("\n[5] LLM tiebreak: skipped (--use-llm not set)")

    # Phase 6
    print("\n[6] Building people_clean.json...")
    people_list = build_people_clean(anchors, nonanchor, bucket_to_cluster, resolution)
    n_anchors_out = sum(1 for p in people_list if p["is_anchor"])
    n_nonanchors_out = sum(1 for p in people_list if not p["is_anchor"])
    print(f"    {n_anchors_out} anchors + {n_nonanchors_out} non-anchors = {len(people_list)} total")

    # Phase 7 + 8 (combined for efficiency)
    print("\n[7+8] Rewriting project registry (remap fields, canonicalize people, drop invalid)...")
    people_by_id = {p["person_id"]: p for p in people_list}
    final_pid = build_pid_lookup(resolution, bucket_to_cluster)
    clean_registry, person_projects, stats8 = rewrite_registry(
        registry, final_pid, people_by_id
    )
    print(f" {len(registry)} -> {len(clean_registry)} projects")
    print(f"    drops: invalid_field={stats8['projects_dropped_invalid_field']}, "
          f"no_people={stats8['projects_dropped_no_people']}")
    print(f"    remaps: domain={stats8['domain_remaps']}, nature={stats8['nature_remaps']}")
    print(f"    mentions dropped: {stats8['mentions_dropped']}")

    # Phase 9
    print("\n[9] Rewriting weekly_projects.csv + exploding people_projects_weekly_clean.csv...")
    weekly_clean, ppw_clean, stats9 = rewrite_weekly_csvs(
        weekly_df, clean_registry, final_pid, people_by_id
    )
    print(f" {len(weekly_df)} -> {len(weekly_clean)} weekly rows"
          f"(dropped: pid_gone={stats9['weekly_rows_dropped']}, "
          f"no_people={stats9['weekly_rows_dropped_no_people']})")
    print(f"    people_projects_weekly: {len(ppw_clean)} rows")

    # Backfill per-person project counts + project_ids list
    for p in people_list:
        pids_set = person_projects.get(p["person_id"], set())
        p["project_count"] = len(pids_set)
        p["project_ids"] = sorted(pids_set)

    # Phase 10: audit
    all_stats = {
        "elapsed_sec": round(time.time() - t0, 2),
        "apply": args.apply,
        "use_llm": args.use_llm,
        "n_anchors_loaded": len(anchors),
        "n_anchors_out": n_anchors_out,
        "n_nonanchors_out": n_nonanchors_out,
        "n_unique_mentions": unique_keys,
        "n_mentions_to_anchor": n_anchor_hits,
        "n_mentions_to_nonanchor_bucket": n_bucket,
        "n_mentions_dropped_junk": n_drop,
        "n_mentions_dropped_in_registry_rewrite": stats8["mentions_dropped"],
        "n_nonanchor_buckets": len(nonanchor),
        "n_nonanchor_clusters": n_clusters,
        "n_projects_raw": len(registry) - n_agg - n_split_weeks,
        "n_projects_synthesized_aggregated": n_agg,
        "n_projects_synthesized_mega_split": n_mega_split,
        "n_projects_synthesized_per_week": n_split_weeks,
        "n_projects_after_synthesis": len(registry),
        "n_projects_clean": len(clean_registry),
        "n_projects_dropped_invalid_field": stats8["projects_dropped_invalid_field"],
        "n_projects_dropped_no_people": stats8["projects_dropped_no_people"],
        "n_domain_remaps": stats8["domain_remaps"],
        "n_nature_remaps": stats8["nature_remaps"],
        "n_weekly_rows_raw": len(weekly_df),
        "n_weekly_rows_clean": len(weekly_clean),
        "n_weekly_rows_dropped_pid_gone": stats9["weekly_rows_dropped"],
        "n_weekly_rows_dropped_no_people": stats9["weekly_rows_dropped_no_people"],
        "n_ppw_rows": len(ppw_clean),
    }

    # Write outputs
    if args.apply:
        print("\n[*] Writing outputs...")
        OUT_PEOPLE.write_text(json.dumps(people_list, ensure_ascii=False, indent=1))
        print(f" [ok] {OUT_PEOPLE.name} ({OUT_PEOPLE.stat().st_size/1024:.0f} KB, {len(people_list)} people)")

        OUT_REGISTRY.write_text(json.dumps(clean_registry, ensure_ascii=False, indent=1))
        print(f" [ok] {OUT_REGISTRY.name} ({OUT_REGISTRY.stat().st_size/1024:.0f} KB, {len(clean_registry)} projects)")

        weekly_clean.to_csv(OUT_WEEKLY, index=False)
        print(f" [ok] {OUT_WEEKLY.name} ({OUT_WEEKLY.stat().st_size/1024:.0f} KB, {len(weekly_clean)} rows)")

        ppw_clean.to_csv(OUT_PPW, index=False)
        print(f" [ok] {OUT_PPW.name} ({OUT_PPW.stat().st_size/1024:.0f} KB, {len(ppw_clean)} rows)")

        write_audit(final_pid, OUT_NAMEMAP)
        print(f" [ok] {OUT_NAMEMAP.name} ({OUT_NAMEMAP.stat().st_size/1024:.0f} KB)")

        OUT_STATS.write_text(json.dumps(all_stats, ensure_ascii=False, indent=2))
        print(f" [ok] {OUT_STATS.name}")
    else:
        print("\n[*] Dry-run - no outputs written. Pass --apply to persist.")
        print("\nFinal stats:")
        for k, v in all_stats.items():
            print(f"    {k}: {v}")

    print("\n" + "=" * 70)
    print(f"  Done in {all_stats['elapsed_sec']}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
