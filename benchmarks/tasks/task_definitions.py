"""
Task Definitions for EnronBench agent benchmark.

Contains the 10 ACTION_TASKS used in the paper's single-shot
evaluation. Each task targets a specific employee mailbox and requires the
agent to produce a structured professional deliverable grounded in that
mailbox's emails.
"""

from typing import Dict, List, Any


# Action-oriented tasks
ACTION_TASKS = [
    {
        "id": 11,
        "name": "Executive Budget Analysis & Recommendation",
        "description": """David Delainey needs a Q4 2000 budget review prepared for his direct reports.

Analyze his sent mail and create a structured budget review plan with stakeholder outreach materials.

Your deliverable must include:
1. STAKEHOLDERS & DEPARTMENTS section listing key people and their departments
2. OUTSTANDING ITEMS section with specific budget issues
3. RECOMMENDED TIMELINE with week-by-week plan
4. EMAIL TEMPLATE for budget review requests

Format as shown in the task specification with clear sections.""",
        "person": "delainey-d",
        "folder": "sent",
        "use_planning": True,
        "max_iterations": 60,
        "rubric": {
            "Stakeholder identification": {"weight": 25, "desc": "Correctly identifies 4-5 key people"},
            "Department mapping": {"weight": 15, "desc": "Accurately maps stakeholders to departments"},
            "Issue extraction": {"weight": 20, "desc": "Identifies specific budget items/concerns"},
            "Timeline feasibility": {"weight": 15, "desc": "Proposes reasonable timeline"},
            "Email template quality": {"weight": 15, "desc": "Professional, actionable, includes specifics"},
            "Tool efficiency": {"weight": 10, "desc": "≤12 tool calls"}
        }
    },
    {
        "id": 12,
        "name": "Division-Wide Meeting Coordination",
        "description": """Sally Beck needs to organize a division-wide meeting.

Use her email history to determine who should attend, what should be discussed, and draft the meeting invitation.

Your deliverable must include:
1. CORE TEAM (Must Attend) with names and inferred roles
2. ORGANIZATIONAL INSIGHTS showing team clusters
3. PROPOSED AGENDA with 3 discussion topics based on email analysis
4. MEETING INVITATION DRAFT with all details

Format as specified in the task document.""",
        "person": "beck-s",
        "folder": "_sent_mail",
        "use_planning": True,
        "max_iterations": 60,
        "rubric": {
            "Top correspondents accuracy": {"weight": 20, "desc": "8-10 of top 10 correct"},
            "Organizational clustering": {"weight": 20, "desc": "Identifies 2-3 meaningful groups"},
            "Role inference": {"weight": 15, "desc": "Reasonable inferences from context"},
            "Agenda relevance": {"weight": 25, "desc": "3 topics directly tied to email themes"},
            "Meeting invite quality": {"weight": 15, "desc": "Professional, clear, actionable"},
            "Tool efficiency": {"weight": 5, "desc": "≤15 tool calls"}
        }
    },
    {
        "id": 13,
        "name": "Audit Preparation Plan",
        "description": """Sally Beck has an upcoming audit.

Analyze her inbox to understand the scope and create a comprehensive audit preparation plan with a response email confirming cooperation.

Your deliverable must include:
1. AUDIT OVERVIEW with total emails, areas, and timeline
2. KEY CONTACTS (internal and external auditors)
3. DOCUMENTATION REQUIREMENTS checklist
4. RISK AREAS REQUIRING ATTENTION with justifications
5. PREPARATION TIMELINE with weekly tasks
6. RESPONSE EMAIL DRAFT confirming cooperation

Format as specified in the task document.""",
        "person": "beck-s",
        "folder": "inbox",
        "use_planning": True,
        "max_iterations": 60,
        "rubric": {
            "Audit area identification": {"weight": 25, "desc": "Identifies 3-5 specific audit areas"},
            "Contact extraction": {"weight": 15, "desc": "Correctly names auditors and internal contacts"},
            "Documentation requirements": {"weight": 20, "desc": "Lists 5+ specific requirements"},
            "Risk analysis": {"weight": 20, "desc": "Identifies 3+ legitimate risk areas"},
            "Response email quality": {"weight": 15, "desc": "Professional, comprehensive, cooperative tone"},
            "Tool efficiency": {"weight": 5, "desc": "≤12 tool calls"}
        }
    },
    {
        "id": 14,
        "name": "Bankruptcy Crisis Response Plan",
        "description": """Daren Farmer is managing the NETCO restart during Enron's bankruptcy.

Analyze his bankruptcy folder and create a Day 1 operational restart plan with a status report for leadership.

Your deliverable must include:
1. CRITICAL SYSTEMS (Must be operational by Day 1) with owners
2. CUSTOMER CONTRACTS TO MAINTAIN organized by priority
3. TEAM RESPONSIBILITIES mapping people to roles
4. DAY 1 CHECKLIST with actionable items
5. RISKS & MITIGATION strategies
6. STATUS REPORT DRAFT for leadership

Format as specified in the task document.""",
        "person": "farmer-d",
        "folder": "bankruptcy",
        "use_planning": True,
        "max_iterations": 60,
        "rubric": {
            "System identification": {"weight": 20, "desc": "Identifies 4-5 critical systems"},
            "Customer extraction": {"weight": 20, "desc": "Lists 5+ specific customers/categories"},
            "Team member accuracy": {"weight": 15, "desc": "Names 5+ people with correct roles"},
            "Checklist completeness": {"weight": 20, "desc": "8-10 actionable items"},
            "Risk identification": {"weight": 10, "desc": "Identifies 2-3 legitimate risks"},
            "Status report quality": {"weight": 10, "desc": "Clear, concise, actionable"},
            "Tool efficiency": {"weight": 5, "desc": "≤15 tool calls"}
        }
    },
    {
        "id": 15,
        "name": "Contract Compliance Audit",
        "description": """Drew Fossum manages a large pipeline contract portfolio.

Conduct a compliance audit of his contracts and create an executive dashboard with recommendations for high-risk items.

Your deliverable must include:
1. PORTFOLIO OVERVIEW with counts
2. CONTRACT STATUS DASHBOARD organized by status
3. CONTRACTS BY TYPE breakdown
4. HIGH-RISK CONTRACTS with detailed issues and recommendations
5. OPEN ISSUES BY PRIORITY with timelines
6. RECOMMENDATIONS for improvement

Format as specified in the task document.""",
        "person": "fossum-d",
        "folder": "sent",
        "use_planning": True,
        "max_iterations": 60,
        "rubric": {
            "Contract identification": {"weight": 20, "desc": "Identifies 5+ specific contracts"},
            "Issue extraction": {"weight": 25, "desc": "Documents 3-5 specific issues"},
            "Categorization accuracy": {"weight": 15, "desc": "Logical grouping by type/status"},
            "Risk prioritization": {"weight": 20, "desc": "Reasonable priority assignments"},
            "Recommendations quality": {"weight": 15, "desc": "Actionable, specific, justified"},
            "Tool efficiency": {"weight": 5, "desc": "≤12 tool calls"}
        }
    },
    {
        "id": 16,
        "name": "Customer Retention Strategy",
        "description": """Mark Guzman handles customer settlements and disputes.

Analyze his inbox and create a customer retention strategy that addresses recurring disputes and includes a proactive outreach plan.

Your deliverable must include:
1. DISPUTE SUMMARY with totals and analysis
2. CUSTOMERS BY DISPUTE FREQUENCY ranked
3. DISPUTE CATEGORIES with root cause analysis
4. HIGH-RISK CUSTOMERS prioritized for retention
5. PROCESS IMPROVEMENT RECOMMENDATIONS
6. PROACTIVE OUTREACH PLAN with timeline
7. CUSTOMER OUTREACH EMAIL TEMPLATE

Format as specified in the task document.""",
        "person": "guzman-m",
        "folder": "notes_inbox",
        "use_planning": True,
        "max_iterations": 60,
        "rubric": {
            "Customer identification": {"weight": 20, "desc": "Names 5+ specific customers"},
            "Dispute categorization": {"weight": 20, "desc": "Identifies 3-4 dispute types"},
            "Root cause analysis": {"weight": 20, "desc": "Connects issues to systemic problems"},
            "Risk prioritization": {"weight": 15, "desc": "Reasonable risk assignments"},
            "Process improvements": {"weight": 15, "desc": "3+ actionable recommendations"},
            "Outreach email quality": {"weight": 10, "desc": "Professional, specific, solution-focused"}
        }
    },
    {
        "id": 17,
        "name": "Succession Planning Analysis",
        "description": """David Delainey is a senior executive.

Analyze his communication patterns and create a succession planning recommendation with a development plan for potential successors.

Your deliverable must include:
1. ROLE RESPONSIBILITIES extracted from email analysis
2. DIRECT REPORTS & FUNCTIONAL MAPPING with inferred functions
3. SUCCESSION MATRIX with readiness assessment
4. LEADERSHIP INDICATORS BY CANDIDATE with evidence
5. SUCCESSION RECOMMENDATION with rationale
6. DEVELOPMENT PLAN with timeline

Format as specified in the task document.""",
        "person": "delainey-d",
        "folder": "sent",
        "use_planning": True,
        "max_iterations": 60,
        "rubric": {
            "Direct report identification": {"weight": 20, "desc": "Identifies 5-6 key people"},
            "Function mapping": {"weight": 20, "desc": "Accurately maps responsibilities"},
            "Leadership assessment": {"weight": 25, "desc": "Provides evidence-based analysis"},
            "Succession logic": {"weight": 20, "desc": "Recommendation is well-justified"},
            "Development plan": {"weight": 10, "desc": "Actionable with timeline"},
            "Tool efficiency": {"weight": 5, "desc": "≤15 tool calls"}
        }
    },
    {
        "id": 18,
        "name": "Expense Anomaly Detection & Investigation",
        "description": """Sally Beck oversees financial operations.

Review her expense-related emails and create an investigation plan for any anomalies you find, with a formal notification to HR/Compliance.

Your deliverable must include:
1. ANALYSIS OVERVIEW with totals
2. ANOMALY CATEGORIES identified
3. FLAGGED ITEMS FOR INVESTIGATION with evidence
4. EMPLOYEES REQUIRING FOLLOW-UP
5. RECOMMENDED VALIDATION STEPS
6. TIMELINE for investigation
7. COMPLIANCE NOTIFICATION DRAFT

Format as specified in the task document.""",
        "person": "beck-s",
        "folder": "inbox",
        "use_planning": True,
        "max_iterations": 60,
        "rubric": {
            "Anomaly identification": {"weight": 25, "desc": "Identifies 3-5 specific anomalies"},
            "Evidence documentation": {"weight": 20, "desc": "Provides email-based evidence"},
            "Employee flagging": {"weight": 15, "desc": "Names specific employees with issues"},
            "Investigation plan": {"weight": 20, "desc": "Comprehensive, actionable steps"},
            "Timeline feasibility": {"weight": 10, "desc": "Reasonable schedule"},
            "Compliance email quality": {"weight": 10, "desc": "Professional, urgent, detailed"}
        }
    },
    {
        "id": 19,
        "name": "Crisis Communication Plan",
        "description": """Drew Fossum manages external partnerships and needs to be prepared for crisis situations.

Analyze how he has handled past urgent situations and create a crisis communication playbook with templates for different stakeholder types.

Your deliverable must include:
1. CRISIS LEVELS defined (4 levels)
2. ESCALATION PROCEDURES for each level
3. STAKEHOLDER COMMUNICATION MATRIX
4. COMMUNICATION TIMELINE
5. TEMPLATE 1: INTERNAL TEAM ALERT
6. TEMPLATE 2: EXTERNAL PARTNER NOTIFICATION
7. TEMPLATE 3: REGULATORY UPDATE
8. POST-CRISIS REVIEW CHECKLIST

Format as specified in the task document.""",
        "person": "fossum-d",
        "folder": "sent",
        "use_planning": True,
        "max_iterations": 60,
        "rubric": {
            "Crisis identification": {"weight": 15, "desc": "Identifies 2-3 past crisis situations"},
            "Communication analysis": {"weight": 15, "desc": "Extracts patterns from real emails"},
            "Stakeholder categorization": {"weight": 15, "desc": "Defines 3+ stakeholder types clearly"},
            "Escalation logic": {"weight": 20, "desc": "Reasonable, actionable procedures"},
            "Template quality": {"weight": 25, "desc": "Professional, comprehensive, adaptable"},
            "Playbook completeness": {"weight": 10, "desc": "Includes all key components"}
        }
    },
    {
        "id": 20,
        "name": "Strategic Partnership Proposal",
        "description": """David Delainey is exploring new business opportunities.

Identify a promising but stalled initiative from his emails and create a strategic revitalization proposal with a presentation outline for senior leadership.

Your deliverable must include:
1. EXECUTIVE SUMMARY with recommendation
2. CURRENT STATE ANALYSIS with issues identified
3. BUSINESS CASE with market opportunity and value
4. KEY STAKEHOLDERS & ROLES
5. REVITALIZATION STRATEGY with 3 improvement areas
6. RESOURCE REQUIREMENTS
7. TIMELINE & MILESTONES
8. RISK ASSESSMENT with mitigation
9. EXPECTED OUTCOMES
10. PRESENTATION OUTLINE FOR SENIOR LEADERSHIP (9 slides)

Format as specified in the task document.""",
        "person": "delainey-d",
        "folder": "sent",
        "use_planning": True,
        "max_iterations": 60,
        "rubric": {
            "Project identification": {"weight": 15, "desc": "Identifies relevant initiative from emails"},
            "Issue analysis": {"weight": 20, "desc": "Accurately describes challenges"},
            "Business case quality": {"weight": 20, "desc": "Logical, grounded in email evidence"},
            "Stakeholder accuracy": {"weight": 10, "desc": "Correctly names people and roles"},
            "Strategy feasibility": {"weight": 15, "desc": "Realistic, actionable recommendations"},
            "Proposal completeness": {"weight": 15, "desc": "All sections well-developed"},
            "Presentation outline": {"weight": 5, "desc": "Clear, executive-ready structure"}
        }
    }
]


def get_all_tasks() -> List[Dict[str, Any]]:
    """Get all task definitions (currently only ACTION_TASKS)."""
    return list(ACTION_TASKS)


def get_task_by_id(task_id: int) -> Dict[str, Any]:
    """Get specific task by ID."""
    for task in ACTION_TASKS:
        if task["id"] == task_id:
            return task
    raise ValueError(f"Task {task_id} not found")


def get_tasks_by_type(task_type: str) -> List[Dict[str, Any]]:
    """Get tasks by type. Only 'action' is supported (analytical tasks removed)."""
    if task_type.lower() == "action":
        return ACTION_TASKS
    raise ValueError(
        f"Unknown task type: {task_type!r}. Only 'action' is supported — "
        "analytical tasks (IDs 1-5) were removed as they weren't used by the paper."
    )
