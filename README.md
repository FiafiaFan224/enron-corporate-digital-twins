# Corporate Digital Twins from Email

Code and data release for *"Corporate Digital Twins from Email: Using Language Models to Mirror Organizational Life"* (Fan, Tang, Park, Zhang, Peng — 2026).

This repository contains:

1. **Extraction pipeline** — three-stage LLM pipeline (people profiles, weekly projects, cultural findings) over the Enron email corpus.
2. **The Enron Digital Twin** — structured outputs: 150 mailbox-owner profiles, 42,013 distinct projects across 230 weeks, 7,000+ cultural findings, and an interactive web explorer.
3. **EnronBench** — a 10-task agent evaluation benchmark built on top of the digital twin, with runners for a ReAct agent (GPT-4o-mini) and comparative evaluation against Claude Code.

## Repository layout

```
enron-digital-twins/
├── Pre_processing/               # extraction + cleanup pipeline
│   ├── concat_email.py           #   builds per-person concatenated_emails/ from maildir/
│   ├── extract_schema.py         #   Stage 2 — LLM weekly project extraction (cached)
│   ├── extract_people_profiles.py#   Stage 1 — LLM per-mailbox profile extraction
│   ├── extract_interesting_findings.py # Stage 3 — LLM cultural findings extraction
│   ├── build_tables_from_cache.py#   cache replay → registry + weekly CSV
│   ├── cleanup.py                #   consolidated post-processing
│   │
│   ├── llm_outputs/              # structured outputs (project side)
│   │   ├── cache/                #     raw Stage 2 per-week LLM outputs
│   │   ├── people_cache/         #     raw Stage 1 per-mailbox LLM outputs
│   │   ├── anchor_ground_truth.json        # mailbox-owner identities
│   │   ├── people_profiles.json/.csv       # Stage 1 aggregated
│   │   ├── people_clean.json               # canonicalized person directory
│   │   ├── project_registry.json           # raw Stage 2 consolidated registry
│   │   ├── project_registry_clean.json     # cleaned registry (primary artifact)
│   │   ├── weekly_projects.csv             # raw weekly rows
│   │   ├── weekly_projects_clean.csv       # cleaned weekly rows (primary artifact)
│   │   ├── people_projects_weekly_clean.csv # exploded person × project × week
│   │   ├── canonical_name_map.json         # audit trail of dedup
│   │   └── cleanup_stats.json              # run metadata
│   │
│   └── interesting_findings_output/  # cultural findings (Stage 3)
│       ├── cache/                    #   raw per-week LLM outputs
│       └── findings_summary.json     #   consolidated findings
│
├── project_explorer/             # frontend web explorer
│   ├── index.html                #   single-page app
│   ├── data.json                 #   main bundle (projects, people, findings)
│   ├── data_detail.json          #   per-project weekly snapshots
│   └── build_data.py             #   export script
│
├── agent_framework/              # ReAct agent for EnronBench
│   ├── core/                     #   agent loop + 19 email-analysis tools
│   ├── execution/                #   TaskRunner
│   └── evaluation/               #   LLMEvaluator
│
└── benchmarks/                   # EnronBench
    ├── tasks/task_definitions.py # 10 action tasks with rubrics
    ├── scripts/
    │   ├── run_action_tasks_single.py       # runs ReAct agent end-to-end
    │   └── evaluate_claude_deliverables.py  # scores Claude Code outputs
    └── results/
        ├── action_tasks_single_shot/ # ReAct per-task deliverables + scores
        └── claude_results/           # Claude Code per-task deliverables + scores
```

## Data not included here

Two large, reproducible directories are **excluded** from this repo (see `.gitignore`):

- **`maildir/`** (~2.5 GB) — the raw Enron email corpus. Public dataset available from
  <https://www.cs.cmu.edu/~enron/>. Download and place at the repo root.
- **`Pre_processing/concatenated_emails/`** (~1.4 GB) — per-person concatenated email text. Regenerable by running `python3 Pre_processing/concat_email.py` after placing `maildir/` at the repo root.

## Setup

```bash
# 1. Clone
git clone https://github.com/FiafiaFan224/enron-digital-twins.git
cd enron-digital-twins

# 2. (Optional) fetch the Enron maildir if you want to re-run Stage 1 or Stage 2
#    Place it at ./maildir/ so folder paths like maildir/allen-p/sent work.

# 3. Install dependencies
pip install openai pandas tqdm requests

# 4. Set your API key (only needed if re-running LLM extraction or evaluation)
cp .env.example .env  # if provided; otherwise create .env manually
# Add: OPENAI_API_KEY=sk-...
```

## Reproducing the pipeline

The extraction pipeline is cached at every stage, so re-running from scratch is only needed if you change prompts or parameters. Typical usage:

```bash
# Stage 2 — weekly project extraction (slow + costly; cached in Pre_processing/llm_outputs/cache/)
python3 Pre_processing/extract_schema.py

# Consolidate cache into registry + weekly CSV
python3 Pre_processing/build_tables_from_cache.py

# Stage 1 — per-mailbox profile extraction (cached in Pre_processing/llm_outputs/people_cache/)
python3 Pre_processing/extract_people_profiles.py

# Stage 3 — cultural findings (cached in Pre_processing/interesting_findings_output/cache/)
python3 Pre_processing/extract_interesting_findings.py

# Consolidated cleanup (deterministic, ~10s)
python3 Pre_processing/cleanup.py --apply

# Frontend bundle
python3 project_explorer/build_data.py
```

Open `project_explorer/index.html` in a browser to explore the digital twin.

## Running EnronBench

```bash
# ReAct agent on the 10 action tasks (~50 min, ~$5 in gpt-4o-mini + gpt-4o tokens)
python3 benchmarks/scripts/run_action_tasks_single.py

# Evaluate Claude Code deliverables (expects deliverables in benchmarks/results/claude_results/)
python3 benchmarks/scripts/evaluate_claude_deliverables.py
```


## Ethics

This work uses the Enron email corpus, a publicly available dataset released by FERC in 2003. We treat the data with appropriate respect for the individuals involved. For prospective deployment in active organizations, see the Ethics Statement in the paper.
