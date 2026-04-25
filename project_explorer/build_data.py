#!/usr/bin/env python3
"""Export the cleaned digital-twin data into JSON files for the frontend hub.

Reads the *_clean outputs produced by cleanup.py:
  - project_registry_clean.json   (one entry per project, with canonical people)
  - weekly_projects_clean.csv     (one row per project-week, canonicalized)
  - people_clean.json             (150 anchors + non-anchor clusters)
  - findings_summary.json         (interesting findings — unchanged)

Run cleanup.py first to generate the *_clean files.
"""

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO_ROOT     = Path(__file__).parent.parent
PREP_DIR      = REPO_ROOT / "Pre_processing"
REGISTRY_JSON = PREP_DIR / "llm_outputs" / "project_registry_clean.json"
WEEKLY_CSV    = PREP_DIR / "llm_outputs" / "weekly_projects_clean.csv"
PEOPLE_JSON   = PREP_DIR / "llm_outputs" / "people_clean.json"
FINDINGS_FILE = PREP_DIR / "interesting_findings_output" / "findings_summary.json"
OUT_FILE      = Path(__file__).parent / "data.json"
DETAIL_FILE   = Path(__file__).parent / "data_detail.json"


def week_to_date(week_id: str) -> str:
    try:
        year, week = week_id.split("-W")
        d = datetime.strptime(f"{year} {int(week)} 1", "%G %V %u")
        return d.strftime("%Y-%m-%d")
    except Exception:
        return "2000-01-01"


def _safe_json(val, default):
    try:
        return json.loads(val)
    except Exception:
        return default


def _safe_int(val):
    try:
        return int(val)
    except Exception:
        return 0


def _safe_float(val):
    try:
        return float(val)
    except Exception:
        return 0.0


def build_projects(registry_json_path, weekly_csv_path):
    """Build projects list + timeline + per-project weekly snapshots.

    Project data comes from the cleaned registry JSON (the richer source).
    Weekly snapshots come from the cleaned weekly CSV.
    """

    # --- Read weekly-level data: weekly snapshots + activity keywords ---
    weekly_by_project = defaultdict(list)
    weeks_active_by_project = defaultdict(set)
    activity_keywords_by_project = defaultdict(set)

    print("  Reading weekly_projects_clean.csv ...")
    with open(weekly_csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = row["project_id"]
            wid = row["week_id"]
            weeks_active_by_project[pid].add(wid)

            try:
                acts = json.loads(row.get("key_activities", "[]"))
                for a in acts:
                    activity_keywords_by_project[pid].add(a)
            except Exception:
                pass

            weekly_by_project[pid].append({
                "week_id": wid,
                "summary": row.get("summary", ""),
                "progress_status": row.get("progress_status", ""),
                "people_involved": _safe_json(row.get("people_involved", "[]"), []),
                "key_activities": _safe_json(row.get("key_activities", "[]"), []),
                "confidence": _safe_float(row.get("confidence", "0")),
                "num_evidence_emails": _safe_int(row.get("num_evidence_emails", "0")),
            })

    # --- Read the cleaned registry ---
    print("  Reading project_registry_clean.json ...")
    raw_registry = json.loads(Path(registry_json_path).read_text(encoding="utf-8"))

    projects = []
    for pid, p in raw_registry.items():
        first_seen = p.get("first_seen", "")
        last_seen = p.get("last_seen", "")

        # people_ever is a dict {canonical_name: {person_id, roles, email, is_anchor}}
        people_list = []
        for name, pdata in p.get("people_ever", {}).items():
            if not isinstance(pdata, dict):
                continue
            people_list.append({
                "person_id": pdata.get("person_id", ""),
                "name": name,
                "roles": pdata.get("roles", []),
                "email": pdata.get("email", ""),
                "is_anchor": pdata.get("is_anchor", False),
            })

        # Registry weeks_active is authoritative; fall back to derived if absent
        weeks_active = p.get("weeks_active")
        if not weeks_active:
            weeks_active = sorted(weeks_active_by_project.get(pid, set()))

        kw = p.get("activity_keywords") or []
        if not kw:
            kw = sorted(activity_keywords_by_project.get(pid, set()))
        kw = list(kw)[:15]

        projects.append({
            "id": pid,
            "name": p.get("project_name", pid),
            "domain": p.get("project_domain", "other"),
            "nature": p.get("project_nature", "other"),
            "first_seen": first_seen,
            "last_seen": last_seen,
            "first_date": week_to_date(first_seen),
            "last_date": week_to_date(last_seen),
            "weeks_active": weeks_active,
            "total_weeks": p.get("total_weeks", len(weeks_active)),
            "people": people_list,
            "num_people": len(people_list),
            "latest_status": p.get("latest_status", "unknown"),
            "latest_summary": p.get("latest_summary", ""),
            "activity_keywords": kw,
            "num_evidence_emails": len(p.get("all_evidence_email_ids", [])),
            "weekly_snapshots": weekly_by_project.get(pid, []),
        })

    projects.sort(key=lambda p: p["first_seen"])

    # --- Timeline: project-count per week, bucketed by domain ---
    all_weeks = sorted({w for p in projects for w in p["weeks_active"]})
    week_counts = defaultdict(lambda: defaultdict(int))
    for p in projects:
        for w in p["weeks_active"]:
            week_counts[w]["total"] += 1
            week_counts[w][p["domain"]] += 1
    timeline = [{"week": w, "date": week_to_date(w), **dict(week_counts[w])} for w in all_weeks]

    # Split weekly snapshots into detail file (keeps main data.json smaller)
    detail = {}
    for p in projects:
        if p["weekly_snapshots"]:
            detail[p["id"]] = p["weekly_snapshots"]
        del p["weekly_snapshots"]

    return projects, timeline, all_weeks, detail


def _derive_person_weeks_from_projects(project_ids, project_index):
    """Collect union of weeks_active across a person's projects (from registry)."""
    weeks = set()
    for pid in project_ids:
        p = project_index.get(pid)
        if p:
            weeks.update(p.get("weeks_active", []))
    return sorted(weeks)


def build_people(people_json_path, projects_list):
    """Build frontend-shaped people records from people_clean.json.

    The frontend only renders the 150 mailbox anchors (is_anchor=True). Non-anchor
    clusters (external counterparties, non-mailbox employees) are retained in the
    raw people_clean.json for downstream analysis but are filtered out here to
    keep the People Directory focused on verified mailbox owners and to keep
    data.json lean.
    """
    raw = json.loads(Path(people_json_path).read_text(encoding="utf-8"))
    project_index = {p["id"]: p for p in projects_list}

    people = []
    for p in raw:
        if not p.get("is_anchor"):
            continue  # skip non-anchor mentions — frontend shows only mailbox owners
        person_id = p.get("person_id", "")
        project_ids = p.get("project_ids", [])
        weeks_active = _derive_person_weeks_from_projects(project_ids, project_index)

        dept = p.get("department", "unknown")
        title = p.get("title", "unknown")
        departments = [dept] if dept and dept != "unknown" else []
        titles = [title] if title and title != "unknown" else []

        # top_projects: up to 30, sorted by total_weeks desc
        top = []
        for pid in project_ids:
            proj = project_index.get(pid)
            if not proj:
                continue
            # Find this person's roles in the project
            roles = []
            for ppl in proj.get("people", []):
                if ppl.get("person_id") == person_id:
                    roles = ppl.get("roles", [])
                    break
            top.append({
                "project_id": pid,
                "project_name": proj.get("name", pid),
                "roles": roles,
                "num_weeks": proj.get("total_weeks", 0),
            })
        top.sort(key=lambda x: -x["num_weeks"])
        top = top[:30]

        people.append({
            "name": p.get("canonical_name", ""),
            "email": p.get("primary_email", ""),
            "person_id": person_id,
            "is_anchor": p.get("is_anchor", False),
            "all_emails": p.get("all_emails", []),
            "departments": departments,
            "titles": titles,
            "seniority": p.get("seniority", "unknown"),
            "location": p.get("location", "unknown"),
            "summary": p.get("summary", ""),
            "expertise_areas": p.get("expertise_areas", []),
            "key_contacts": p.get("key_contacts", []),
            "total_emails": p.get("_total_emails", 0),
            "num_projects": p.get("project_count", len(project_ids)),
            "project_ids": project_ids,
            "num_weeks_active": len(weeks_active),
            "weeks_active": weeks_active,
            "top_projects": top,
            # Non-anchor extras
            "name_variants": p.get("_name_variants", []),
        })
    # Anchors first, then non-anchors by project count
    people.sort(key=lambda p: (not p["is_anchor"], -p["num_projects"]))
    return people


def build_findings(findings_file_path):
    if not findings_file_path.exists():
        return [], {}
    raw = json.loads(findings_file_path.read_text(encoding="utf-8"))
    findings = []
    categories = set()
    for idx, f in enumerate(raw.get("findings", [])):
        categories.add(f.get("category", "other"))
        findings.append({
            "id": f"finding_{idx}",
            "week_id": f.get("week_id", ""),
            "date": week_to_date(f.get("week_id", "")),
            "category": f.get("category", "other"),
            "title": f.get("title", ""),
            "description": f.get("description", ""),
            "why_interesting": f.get("why_interesting", ""),
            "historical_context": f.get("historical_context", ""),
            "excitement": f.get("excitement_level", 5),
            "references": f.get("references", []),
        })
    findings.sort(key=lambda f: (-f["excitement"], f["week_id"]))
    meta = raw.get("metadata", {})
    return findings, {"categories": sorted(categories), **meta}


def main():
    print("Building data for project explorer ...")

    for path in (REGISTRY_JSON, WEEKLY_CSV, PEOPLE_JSON):
        if not path.exists():
            print(f" [warn] Missing input: {path}")
            print(f" -> Run cleanup.py --apply first to produce the *_clean files.")
            return

    projects, timeline, all_weeks, detail = build_projects(REGISTRY_JSON, WEEKLY_CSV)
    people = build_people(PEOPLE_JSON, projects)
    findings, findings_meta = build_findings(FINDINGS_FILE)

    data = {
        "projects": projects,
        "timeline": timeline,
        "all_weeks": all_weeks,
        "domains": sorted(set(p["domain"] for p in projects)),
        "natures": sorted(set(p["nature"] for p in projects)),
        "people_profiles": people,
        "findings": findings,
        "findings_meta": findings_meta,
        "stats": {
            "total_projects": len(projects),
            "total_people": len(people),
            "total_anchors": sum(1 for p in people if p.get("is_anchor")),
            "total_findings": len(findings),
            "total_weeks": len(all_weeks),
            "week_range": f"{all_weeks[0]} to {all_weeks[-1]}" if all_weeks else "",
        }
    }

    DETAIL_FILE.write_text(json.dumps(detail, ensure_ascii=False))
    OUT_FILE.write_text(json.dumps(data, ensure_ascii=False))

    print(f"Wrote {OUT_FILE}")
    print(f"  Projects: {len(projects)}, People: {len(people)} "
          f"({data['stats']['total_anchors']} anchors), Findings: {len(findings)}")
    print(f"  Weeks: {len(all_weeks)}, Domains: {len(data['domains'])}, Natures: {len(data['natures'])}")
    print(f"  Main:   {OUT_FILE.stat().st_size / 1024:.0f} KB")
    print(f"  Detail: {DETAIL_FILE.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
