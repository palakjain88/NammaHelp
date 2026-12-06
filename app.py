"""Streamlit UI for NammaHelp — Citizen Complaint & Police Triage Portal."""

from __future__ import annotations

import html
from datetime import date, datetime
from typing import Any

import pandas as pd
import streamlit as st

import database as db
import ml_engine as ml

POLICE_STATUS_OPTIONS = ["Submitted", "Under Investigation", "Action Taken", "Closed"]

st.set_page_config(
    page_title="NammaHelp — Citizen & Police Triage Portal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Inject modern law-enforcement dashboard CSS styling."""
    st.markdown(
        """
        <style>
        /* Hide default Streamlit menu, deploy button, and footer clutter */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        [data-testid="stDeployButton"] {display: none;}
        header[data-testid="stHeader"] {background: transparent;}

        div.block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }

        /* Top styled law-enforcement banner */
        .nh-banner {
            background: linear-gradient(135deg, #0b1324 0%, #16243d 58%, #1d3557 100%);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 14px;
            padding: 1.15rem 1.45rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.22);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .nh-banner-title {
            color: #f8fafc;
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            margin: 0;
        }
        .nh-banner-sub {
            color: #cbd5e1;
            font-size: 0.9rem;
            margin: 0.22rem 0 0 0;
        }
        .nh-banner-pill {
            background: rgba(56, 189, 248, 0.16);
            color: #7dd3fc;
            border: 1px solid rgba(125, 211, 252, 0.35);
            border-radius: 999px;
            padding: 0.35rem 0.85rem;
            font-size: 0.8rem;
            font-weight: 600;
            white-space: nowrap;
        }

        /* Elevated dark/slate metric cards */
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, #0f172a, #1e293b);
            border: 1px solid rgba(148, 163, 184, 0.26);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.16);
        }
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
            color: #94a3b8;
            font-weight: 600;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #f8fafc;
        }

        /* Polished form and bordered container cards */
        div[data-testid="stForm"],
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 12px;
            border-color: rgba(148, 163, 184, 0.28);
        }

        /* Color-coded priority & status badges */
        .nh-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
            margin: 0.35rem 0 0.85rem 0;
        }
        .nh-badge {
            display: inline-block;
            padding: 0.26rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            border: 1px solid transparent;
        }
        .nh-prio-critical {
            background: rgba(220, 38, 38, 0.16);
            color: #fca5a5;
            border-color: rgba(248, 113, 113, 0.45);
        }
        .nh-prio-high {
            background: rgba(217, 119, 6, 0.18);
            color: #fcd34d;
            border-color: rgba(251, 191, 36, 0.45);
        }
        .nh-prio-normal {
            background: rgba(16, 185, 129, 0.16);
            color: #6ee7b7;
            border-color: rgba(52, 211, 153, 0.45);
        }
        .nh-status-pill {
            background: rgba(59, 130, 246, 0.16);
            color: #93c5fd;
            border-color: rgba(96, 165, 250, 0.4);
        }
        .nh-officer-pill {
            background: rgba(148, 163, 184, 0.16);
            color: #e2e8f0;
            border-color: rgba(148, 163, 184, 0.35);
        }

        /* Segmented horizontal radio navigation bar */
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.26);
            border-radius: 10px;
            padding: 0.4rem 0.65rem;
            gap: 0.75rem;
            margin-bottom: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_banner(title: str, subtitle: str, badge_text: str) -> None:
    """Render a styled top header banner."""
    st.markdown(
        f"""
        <div class="nh-banner">
            <div>
                <div class="nh-banner-title">{html.escape(title)}</div>
                <div class="nh-banner-sub">{html.escape(subtitle)}</div>
            </div>
            <div class="nh-banner-pill">{html.escape(badge_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _priority_css_class(priority: str) -> str:
    """Return CSS badge class for a priority tier."""
    upper = (priority or "NORMAL").strip().upper()
    if upper == "CRITICAL":
        return "nh-prio-critical"
    if upper == "HIGH":
        return "nh-prio-high"
    return "nh-prio-normal"


def _render_case_badges(priority: str, status: str, assigned_officer: str) -> None:
    """Render color-coded priority, status, and officer badges."""
    prio_upper = (priority or "NORMAL").strip().upper()
    prio_cls = _priority_css_class(prio_upper)
    st.markdown(
        f"""
        <div class="nh-badge-row">
            <span class="nh-badge {prio_cls}">PRIORITY: {html.escape(prio_upper)}</span>
            <span class="nh-badge nh-status-pill">STATUS: {html.escape(status)}</span>
            <span class="nh-badge nh-officer-pill">OFFICER: {html.escape(assigned_officer or 'Unassigned')}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Training & loading NammaHelp NLP triage model...")
def load_cached_model() -> tuple[Any, float]:
    """Load and cache the TF-IDF + LogisticRegression classifier and validation accuracy."""
    return ml.train_and_load_model()


def _format_timedelta_short(delta_seconds: float) -> str:
    """Format a positive duration in seconds into a concise hours/days string."""
    total_hours = int(abs(delta_seconds) // 3600)
    days, hours = divmod(total_hours, 24)
    if days > 0:
        return f"{days}d {hours}h"
    if total_hours > 0:
        return f"{total_hours}h"
    minutes = max(1, int(abs(delta_seconds) // 60))
    return f"{minutes}m"


def _compute_sla_state(complaint: dict[str, Any], now: datetime) -> tuple[bool, str]:
    """Return (is_overdue, human_readable_sla_label) for a complaint."""
    status = str(complaint.get("status", "")).strip()
    if status in db.CLOSED_STATUSES:
        return False, "Closed"

    try:
        deadline = datetime.strptime(str(complaint["sla_deadline"]), db.TIMESTAMP_FORMAT)
    except (KeyError, ValueError):
        return False, "Unknown"

    diff_seconds = (deadline - now).total_seconds()
    if diff_seconds < 0:
        return True, f"OVERDUE ({_format_timedelta_short(diff_seconds)})"
    return False, f"Due in {_format_timedelta_short(diff_seconds)}"


def _init_session_state() -> None:
    """Ensure required session state keys exist."""
    defaults: dict[str, Any] = {
        "auth_user": None,
        "login_email": "",
        "login_password": "",
        "draft_analysis": None,
        "draft_inputs": None,
        "last_submitted_id": None,
        "track_query": "",
        "police_nav": "Priority Cases Queue",
        "selected_case_id": None,
        "queue_table_version": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _fill_demo_citizen() -> None:
    """Populate demo citizen credentials in the login form."""
    st.session_state["login_email"] = "rahul.k@gmail.com"
    st.session_state["login_password"] = "Citizen@123"


def _fill_demo_police() -> None:
    """Populate demo police credentials in the login form."""
    st.session_state["login_email"] = "inspector.rao@ksp.gov.in"
    st.session_state["login_password"] = "Police@123"


def _logout() -> None:
    """Clear active user session and transient draft data."""
    st.session_state["auth_user"] = None
    st.session_state["login_password"] = ""
    st.session_state["draft_analysis"] = None
    st.session_state["draft_inputs"] = None
    st.session_state["last_submitted_id"] = None
    st.session_state.pop("pending_police_nav", None)
    st.session_state["police_nav"] = "Priority Cases Queue"
    st.session_state["selected_case_id"] = None


def _render_sidebar(val_accuracy: float) -> None:
    """Render sidebar with ML Model Accuracy badge and active user session details."""
    with st.sidebar:
        st.title("🛡️ NammaHelp")
        st.caption("Bengaluru AI Complaint & Triage System")
        st.success(f"ML Model Accuracy: **{val_accuracy:.1f}%**")
        st.divider()

        user = st.session_state.get("auth_user")
        if user:
            role_label = (
                "Police Triage Portal" if user["role"] == "police" else "Citizen Portal"
            )
            st.markdown(f"**Signed in as:** {user['name']}")
            st.caption(user["email"])
            st.info(f"Active Portal: **{role_label}**")
            st.button("Logout", on_click=_logout, use_container_width=True)
        else:
            st.caption(
                "Role routing is automatic based on your email domain "
                "(`@ksp.gov.in` / `@police.gov.in` → Police Triage; "
                "other emails → Citizen Portal)."
            )


def _render_login_screen() -> None:
    """Render the password-authenticated Login & Register screen with domain-based role routing."""
    _render_banner(
        "NammaHelp — Bengaluru Citizen & Police Triage",
        "AI-assisted complaint formalization, BNS/IPC legal mapping, and immutable audit tracking.",
        "SECURE ACCESS",
    )
    _, col_center, _ = st.columns([1, 2, 1])
    with col_center:
        st.write(
            "Sign in with your registered email and password, or register a new account. "
            "Accounts with `@ksp.gov.in` or `@police.gov.in` emails are automatically assigned "
            "the **Police Triage** role; all other emails receive the **Citizen** role."
        )

        tab_login, tab_register = st.tabs(["Login", "Register"])

        with tab_login:
            demo_c1, demo_c2 = st.columns(2)
            with demo_c1:
                st.button(
                    "Fill Demo Citizen",
                    on_click=_fill_demo_citizen,
                    use_container_width=True,
                )
            with demo_c2:
                st.button(
                    "Fill Demo Police",
                    on_click=_fill_demo_police,
                    use_container_width=True,
                )

            with st.form("login_form"):
                email = st.text_input(
                    "Email Address *",
                    key="login_email",
                    placeholder="e.g., rahul.k@gmail.com or inspector.rao@ksp.gov.in",
                )
                password = st.text_input(
                    "Password *",
                    type="password",
                    key="login_password",
                    placeholder="Enter your password",
                )
                submitted = st.form_submit_button("Login", type="primary", use_container_width=True)

            if submitted:
                clean_email = email.strip()
                if not clean_email or not password:
                    st.error("Please enter both your email address and password.")
                else:
                    auth_user = db.authenticate_user(clean_email, password)
                    if not auth_user:
                        st.error("Invalid email or password. Please verify your credentials or register a new account.")
                    else:
                        st.session_state["auth_user"] = {
                            "email": auth_user["email"],
                            "name": auth_user["full_name"],
                            "role": auth_user["role"],
                        }
                        st.rerun()

        with tab_register:
            st.caption("Minimum password length: 6 characters. Role is assigned automatically from email domain.")
            with st.form("register_form", clear_on_submit=True):
                reg_name = st.text_input(
                    "Full Name *",
                    placeholder="e.g., Priya Sharma or SI Vikram",
                )
                reg_email = st.text_input(
                    "Email Address *",
                    placeholder="e.g., priya@gmail.com or vikram@ksp.gov.in",
                )
                reg_password = st.text_input(
                    "Password *",
                    type="password",
                    placeholder="Create a password (min 6 characters)",
                )
                reg_submitted = st.form_submit_button("Create Account", type="primary", use_container_width=True)

            if reg_submitted:
                try:
                    created = db.register_user(
                        full_name=reg_name,
                        email=reg_email,
                        password=reg_password,
                    )
                    role_label = "Police Triage" if created["role"] == "police" else "Citizen"
                    st.success(
                        f"Account created for `{created['email']}` with **{role_label}** role. "
                        "Switch to the **Login** tab to sign in."
                    )
                except ValueError as exc:
                    st.error(str(exc))


def _priority_badge(priority: str) -> str:
    """Return a color-coded emoji priority label."""
    upper = (priority or "NORMAL").upper()
    if upper == "CRITICAL":
        return "🔴 CRITICAL"
    if upper == "HIGH":
        return "🟡 HIGH"
    return "🟢 NORMAL"


def _render_audit_timeline(updates: list[dict[str, Any]]) -> None:
    """Render read-only chronological police findings & audit log entries."""
    st.subheader("Chronological Audit Log & Police Updates")
    if not updates:
        st.info("No audit entries recorded yet.")
        return

    for entry in updates:
        with st.container(border=True):
            top_col1, top_col2 = st.columns([3, 1])
            with top_col1:
                st.markdown(f"**{entry['updated_by']}**")
            with top_col2:
                st.caption(entry["timestamp"])
            st.write(entry["update_text"])


def _render_citizen_portal(user: dict[str, str]) -> None:
    """Render the Citizen Portal (File a Complaint + Track Case)."""
    _render_banner(
        "NammaHelp Citizen Portal",
        f"Welcome, {user['name']} ({user['email']}) — Draft formal complaints and track live police updates.",
        "CITIZEN PORTAL",
    )

    tab_file, tab_track = st.tabs(["File a Complaint", "Track Case"])

    with tab_file:
        st.subheader("Submit a New Complaint")
        st.write(
            "Describe the incident in everyday words. Our AI assistant will draft formal police "
            "complaint language, classify the offense, and map relevant BNS & IPC sections for your review."
        )

        if st.session_state.get("last_submitted_id"):
            locked_id = st.session_state["last_submitted_id"]
            st.success(
                f"Complaint permanently locked and submitted! Your Tracking ID is **{locked_id}**."
            )
            st.code(locked_id, language=None)
            st.caption(
                "Keep this Tracking ID safe. Per NammaHelp's strict immutability policy, "
                "your original text and timestamps cannot be altered or deleted."
            )

        with st.form("citizen_complaint_form"):
            info_c1, info_c2 = st.columns(2)
            with info_c1:
                st.text_input("Complainant Name", value=user["name"], disabled=True)
            with info_c2:
                st.text_input("Registered Email", value=user["email"], disabled=True)

            in_c1, in_c2, in_c3 = st.columns(3)
            with in_c1:
                phone = st.text_input("Phone Number *", placeholder="+91-98450XXXXX")
            with in_c2:
                location = st.text_input(
                    "Incident Location *",
                    placeholder="e.g., Indiranagar 100 Ft Road, Bengaluru",
                )
            with in_c3:
                incident_dt = st.date_input("Incident Date *", value=date.today())

            raw_text = st.text_area(
                "Describe What Happened (Casual Words) *",
                height=140,
                placeholder=(
                    "Example: Someone called saying my bank KYC expired and sent a link on WhatsApp. "
                    "After clicking it, Rs 40,000 was debited from my account."
                ),
            )

            analyze_clicked = st.form_submit_button(
                "Analyze with AI",
                type="primary",
                use_container_width=True,
            )

        if analyze_clicked:
            if not phone.strip() or not location.strip() or not raw_text.strip():
                st.error("Please fill in Phone Number, Incident Location, and Description before analyzing.")
            else:
                analysis = ml.analyze_complaint(
                    raw_text=raw_text.strip(),
                    citizen_name=user["name"],
                    location=location.strip(),
                    incident_date=incident_dt.strftime("%Y-%m-%d"),
                )
                st.session_state["draft_analysis"] = analysis
                st.session_state["draft_inputs"] = {
                    "citizen_name": f"{user['name']} ({user['email']})",
                    "phone": phone.strip(),
                    "location": location.strip(),
                    "incident_date": incident_dt.strftime("%Y-%m-%d"),
                    "raw_text": raw_text.strip(),
                }
                st.session_state["last_submitted_id"] = None
                st.rerun()

        draft = st.session_state.get("draft_analysis")
        draft_inputs = st.session_state.get("draft_inputs")
        if draft and draft_inputs:
            st.divider()
            st.subheader("AI Triage Preview & Formal Complaint Draft")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Category", draft["ai_category"])
            m2.metric("Confidence", f"{draft['confidence']:.1f}%")
            m3.metric("Predicted BNS / IPC", draft["bns_ipc_code"])
            m4.metric("Assigned Priority", _priority_badge(draft["priority"]))

            if draft["triggers"]:
                st.warning(
                    f"Danger Keywords Detected: **{', '.join(draft['triggers'])}** — "
                    "Escalated to CRITICAL priority (24-hour SLA)."
                )

            st.text_area(
                "AI-Generated Formal Police Complaint Draft (Review Before Locking)",
                value=draft["formal_text"],
                height=260,
                disabled=True,
            )

            st.info(
                "Once you click **Confirm & Lock Complaint**, your original complaint text, "
                "formalized draft, and timestamps become permanently immutable."
            )

            confirm_c1, confirm_c2 = st.columns([2, 1])
            with confirm_c1:
                if st.button(
                    "Confirm & Lock Complaint",
                    type="primary",
                    use_container_width=True,
                ):
                    tracking_id = db.add_complaint(
                        citizen_name=draft_inputs["citizen_name"],
                        phone=draft_inputs["phone"],
                        location=draft_inputs["location"],
                        incident_date=draft_inputs["incident_date"],
                        raw_text=draft_inputs["raw_text"],
                        formal_text=draft["formal_text"],
                        ai_summary=draft["ai_summary"],
                        ai_category=draft["ai_category"],
                        bns_ipc_code=draft["bns_ipc_code"],
                        priority=draft["priority"],
                    )
                    st.session_state["last_submitted_id"] = tracking_id
                    st.session_state["track_query"] = tracking_id
                    st.session_state["draft_analysis"] = None
                    st.session_state["draft_inputs"] = None
                    st.rerun()
            with confirm_c2:
                if st.button("Discard Draft", use_container_width=True):
                    st.session_state["draft_analysis"] = None
                    st.session_state["draft_inputs"] = None
                    st.rerun()

    with tab_track:
        st.subheader("Track Complaint Status & Police Updates")
        with st.form("track_case_form"):
            q_col, btn_col = st.columns([3, 1])
            with q_col:
                tracking_input = st.text_input(
                    "Enter Tracking ID",
                    value=st.session_state.get("track_query", ""),
                    placeholder="e.g., NH-2026-1001",
                )
            with btn_col:
                st.write("")
                st.write("")
                track_clicked = st.form_submit_button("Track Case", type="primary", use_container_width=True)

        if track_clicked:
            st.session_state["track_query"] = tracking_input.strip().upper()

        active_query = st.session_state.get("track_query", "").strip()
        if active_query:
            record = db.get_complaint_by_id(active_query)
            if not record:
                st.error(f"No complaint found with Tracking ID `{active_query}`.")
            else:
                now = datetime.now()
                is_overdue, sla_label = _compute_sla_state(record, now)

                st.markdown(f"### Case `{record['tracking_id']}`")
                _render_case_badges(
                    record["priority"],
                    record["status"],
                    record.get("assigned_officer") or "Unassigned",
                )
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Case Status", record["status"])
                k2.metric("Priority", _priority_badge(record["priority"]))
                k3.metric("BNS Verification", record["verified_bns"])
                k4.metric("SLA Status", sla_label)

                if is_overdue:
                    st.error(f"SLA Deadline Passed: `{record['sla_deadline']}` ({sla_label})")
                else:
                    st.caption(
                        f"Filed: `{record['created_at']}` | Incident Date: `{record['incident_date']}` | "
                        f"SLA Deadline: `{record['sla_deadline']}` | "
                        f"Assigned Officer: `{record.get('assigned_officer') or 'Unassigned'}`"
                    )

                meta_c1, meta_c2 = st.columns(2)
                with meta_c1:
                    st.markdown(f"**Complainant:** {record['citizen_name']}")
                    st.markdown(f"**Location:** {record['location']}")
                with meta_c2:
                    st.markdown(f"**AI Predicted Category:** {record['ai_category']}")
                    st.markdown(f"**AI Suggested BNS / IPC:** {record['bns_ipc_code']}")

                st.text_area(
                    "Locked Original Citizen Statement (Immutable)",
                    value=record["raw_text"],
                    height=100,
                    disabled=True,
                )
                st.text_area(
                    "Locked Formal Complaint Draft (Immutable)",
                    value=record["formal_text"],
                    height=220,
                    disabled=True,
                )

                _render_audit_timeline(record.get("case_updates", []))


def _highlight_priority_rows(row: pd.Series) -> list[str]:
    """Style CRITICAL and OVERDUE rows in the Police Priority Queue table."""
    priority_val = str(row.get("Priority", ""))
    sla_val = str(row.get("SLA Status", ""))
    if "CRITICAL" in priority_val:
        return ["background-color: rgba(220, 38, 38, 0.18); font-weight: 600;"] * len(row)
    if "OVERDUE" in sla_val:
        return ["background-color: rgba(217, 119, 6, 0.18); font-weight: 600;"] * len(row)
    return [""] * len(row)


def _render_police_queue_tab(complaints: list[dict[str, Any]], now: datetime) -> None:
    """Render Tab 1: Top KPI metrics and filterable Priority Cases Queue."""
    enriched_rows: list[dict[str, Any]] = []
    critical_count = 0
    overdue_count = 0
    pending_bns_count = 0

    for item in complaints:
        is_overdue, sla_label = _compute_sla_state(item, now)
        is_open = item["status"] not in db.CLOSED_STATUSES
        if item["priority"].upper() == "CRITICAL" and is_open:
            critical_count += 1
        if is_overdue:
            overdue_count += 1
        if item["verified_bns"] == "Pending Verification":
            pending_bns_count += 1

        enriched_rows.append(
            {
                "Tracking ID": item["tracking_id"],
                "Priority": _priority_badge(item["priority"]),
                "SLA Status": f"🔴 {sla_label}" if is_overdue else sla_label,
                "Category": item["ai_category"],
                "Assigned Officer": item.get("assigned_officer") or "Unassigned",
                "Verified BNS": item["verified_bns"],
                "Status": item["status"],
                "SLA Deadline": item["sla_deadline"],
                "Created At": item["created_at"],
                "_raw_priority": item["priority"].upper(),
                "_is_overdue": is_overdue,
                "_location": item["location"],
            }
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Cases", len(complaints))
    m2.metric("Critical / Urgent (Open)", critical_count)
    m3.metric("Overdue SLA Cases", overdue_count)
    m4.metric("Pending BNS Verification", pending_bns_count)

    st.markdown("#### Priority Triage Queue")
    if not enriched_rows:
        st.info("No complaints found in the system.")
        return

    f1, f2, f3, f4 = st.columns([1, 1, 1, 1.4])
    with f1:
        prio_filter = st.selectbox(
            "Filter Priority",
            options=["All", "CRITICAL", "HIGH", "NORMAL", "OVERDUE ONLY"],
            key="queue_prio_filter",
        )
    with f2:
        unique_statuses = ["All"] + sorted({row["Status"] for row in enriched_rows})
        status_filter = st.selectbox(
            "Filter Status",
            options=unique_statuses,
            key="queue_status_filter",
        )
    with f3:
        unique_officers = ["All"] + sorted({row["Assigned Officer"] for row in enriched_rows})
        officer_filter = st.selectbox(
            "Filter Officer",
            options=unique_officers,
            key="queue_officer_filter",
        )
    with f4:
        search_text = st.text_input(
            "Search Tracking ID / Category / Location",
            placeholder="e.g., NH-2026-1001 or Koramangala",
            key="queue_search_text",
        ).strip().lower()

    filtered = enriched_rows
    if prio_filter == "OVERDUE ONLY":
        filtered = [r for r in filtered if r["_is_overdue"]]
    elif prio_filter != "All":
        filtered = [r for r in filtered if r["_raw_priority"] == prio_filter]

    if status_filter != "All":
        filtered = [r for r in filtered if r["Status"] == status_filter]
    if officer_filter != "All":
        filtered = [r for r in filtered if r["Assigned Officer"] == officer_filter]
    if search_text:
        filtered = [
            r
            for r in filtered
            if search_text in r["Tracking ID"].lower()
            or search_text in r["Category"].lower()
            or search_text in r["_location"].lower()
        ]

    display_cols = [
        "Tracking ID",
        "Priority",
        "SLA Status",
        "Category",
        "Assigned Officer",
        "Verified BNS",
        "Status",
        "SLA Deadline",
        "Created At",
    ]
    if not filtered:
        st.info("No cases match the selected filters.")
        return

    queue_df = pd.DataFrame(filtered)[display_cols]
    styled_df = queue_df.style.apply(_highlight_priority_rows, axis=1)
    st.caption("Tip: Click any row in the queue below to open that case directly in **Case Review & Action**.")
    selection_event = st.dataframe(
        styled_df,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"police_queue_table_{st.session_state['queue_table_version']}",
    )

    if selection_event and selection_event.selection.rows:
        row_idx = selection_event.selection.rows[0]
        clicked_tracking_id = str(queue_df.iloc[row_idx]["Tracking ID"])
        st.session_state["selected_case_id"] = clicked_tracking_id
        st.session_state["pending_police_nav"] = "Case Review & Action"
        st.session_state["queue_table_version"] += 1
        st.rerun()


def _render_police_review_tab(
    complaints: list[dict[str, Any]],
    user: dict[str, str],
    now: datetime,
) -> None:
    """Render View 2: Dedicated Case Review & Append-Only Action workspace."""
    if not complaints:
        st.info("No complaints available for review.")
        return

    label_by_id = {
        row["tracking_id"]: (
            f"{row['tracking_id']} — [{row['priority']}] {row['ai_category']} "
            f"({row['status']} | {row.get('assigned_officer') or 'Unassigned'})"
        )
        for row in complaints
    }
    tracking_ids = list(label_by_id.keys())
    if st.session_state.get("selected_case_id") not in tracking_ids:
        st.session_state["selected_case_id"] = tracking_ids[0]

    selected_id = st.selectbox(
        "Select Complaint by Tracking ID",
        options=tracking_ids,
        format_func=lambda tid: label_by_id[tid],
        key="selected_case_id",
    )

    case = db.get_complaint_by_id(selected_id)
    if not case:
        st.error("Unable to load selected complaint.")
        return

    is_overdue, sla_label = _compute_sla_state(case, now)
    triggers = ml._detect_danger_triggers(case["raw_text"])
    current_officer = case.get("assigned_officer") or "Unassigned"

    _render_case_badges(case["priority"], case["status"], current_officer)

    if triggers or case["priority"].upper() == "CRITICAL":
        trigger_text = ", ".join(triggers) if triggers else "CRITICAL priority escalated"
        st.error(f"🚨 **Danger Keyword Alert:** {trigger_text}")
    if is_overdue:
        st.warning(f"⏰ **SLA Overdue:** Deadline `{case['sla_deadline']}` — {sla_label}")

    left_col, right_col = st.columns([1.15, 1])

    with left_col:
        st.markdown("**AI Triage Summary (Immutable)**")
        st.info(case["ai_summary"])

        with st.container(border=True):
            _render_audit_timeline(case.get("case_updates", []))

        with st.container(border=True):
            d1, d2 = st.columns(2)
            with d1:
                st.markdown(f"**Citizen:** {case['citizen_name']}")
                st.markdown(f"**Phone:** {case['phone']}")
                st.markdown(f"**Location:** {case['location']}")
                st.markdown(f"**Filed At:** `{case['created_at']}`")
            with d2:
                st.markdown(f"**AI Category:** {case['ai_category']}")
                st.markdown(f"**AI Predicted BNS/IPC:** `{case['bns_ipc_code']}`")
                st.markdown(f"**Verified BNS/IPC:** `{case['verified_bns']}`")
                st.markdown(f"**SLA Deadline:** `{case['sla_deadline']}`")

        st.text_area(
            "Original Raw Citizen Complaint (Immutable)",
            value=case["raw_text"],
            height=105,
            disabled=True,
            key=f"raw_{case['tracking_id']}",
        )
        st.text_area(
            "AI Formalized Complaint Draft (Immutable)",
            value=case["formal_text"],
            height=210,
            disabled=True,
            key=f"formal_{case['tracking_id']}",
        )

    with right_col:
        st.markdown("**Assign Officer, Verify BNS/IPC & Append Finding**")
        st.caption(
            "Strict Immutability: Original complaint text, draft, and timestamps are locked. "
            "Officers can only assign an investigating officer, verify BNS/IPC, update status, "
            "and append new findings."
        )

        officer_roster = db.get_police_officers()
        if current_officer not in officer_roster:
            officer_roster.append(current_officer)

        standard_bns_options = list(dict.fromkeys(ml.CATEGORY_TO_BNS_IPC.values()))
        suggested_bns = (
            case["verified_bns"]
            if case["verified_bns"] != "Pending Verification"
            else case["bns_ipc_code"]
        )
        bns_choices = [suggested_bns] + [
            code for code in standard_bns_options if code != suggested_bns
        ] + ["Custom / Manual Entry"]

        status_options = list(POLICE_STATUS_OPTIONS)
        if case["status"] not in status_options:
            status_options.insert(0, case["status"])

        with st.form(f"police_update_form_{case['tracking_id']}"):
            selected_officer = st.selectbox(
                "Assign / Reassign Investigating Officer",
                options=officer_roster,
                index=officer_roster.index(current_officer),
            )
            selected_bns_choice = st.selectbox(
                "Verify / Confirm BNS / IPC Section",
                options=bns_choices,
                index=0,
            )
            custom_bns = st.text_input(
                "Custom BNS / IPC Override (used only if 'Custom / Manual Entry' is selected)",
                placeholder="e.g., BNS 309(6) | IPC 394",
            )
            new_status = st.selectbox(
                "Case Status",
                options=status_options,
                index=status_options.index(case["status"]),
            )
            finding_text = st.text_area(
                "Append New Investigation Finding / Action Taken *",
                height=130,
                placeholder="Enter spot inspection notes, FIR number, CCTV request, or action taken...",
            )

            submit_update = st.form_submit_button(
                "Verify, Assign & Append Update",
                type="primary",
                use_container_width=True,
            )

        if submit_update:
            if selected_bns_choice == "Custom / Manual Entry":
                final_bns = custom_bns.strip()
                if not final_bns:
                    st.error("Please enter a custom BNS / IPC section or pick one from the list.")
                    st.stop()
            else:
                final_bns = selected_bns_choice

            if not finding_text.strip():
                st.error("Please enter investigation findings or update notes before appending.")
            else:
                db.police_verify_and_update(
                    tracking_id=case["tracking_id"],
                    verified_bns=final_bns,
                    new_status=new_status,
                    finding_text=finding_text.strip(),
                    officer_name=user["name"],
                    assigned_officer=selected_officer,
                )
                st.success(
                    f"Updated `{case['tracking_id']}` (Assigned: {selected_officer}) "
                    "and appended audit log entry."
                )
                st.rerun()


def _render_police_analytics_tab(now: datetime) -> None:
    """Render Tab 3: Monthly Crime Analytics & Officer Workload Roster."""
    stats = db.get_monthly_and_officer_stats()
    current_month = stats["current_month"]
    monthly_total = stats["monthly_total"]
    monthly_by_cat = stats["monthly_by_category"]
    officer_summary = stats["officer_summary"]
    officer_workload = stats["officer_workload"]

    assigned_officers = [
        o for o in officer_summary if o["assigned_officer"] != "Unassigned"
    ]
    unassigned_count = next(
        (o["total_cases"] for o in officer_summary if o["assigned_officer"] == "Unassigned"),
        0,
    )

    k1, k2, k3 = st.columns(3)
    k1.metric(f"Cases Registered ({current_month})", monthly_total)
    k2.metric("Active Officers Assigned", len(assigned_officers))
    k3.metric("Unassigned Cases", unassigned_count)

    st.divider()
    col_chart, col_summary = st.columns([1.15, 1])

    with col_chart:
        st.subheader(f"Cases This Month by Crime Type ({current_month})")
        if monthly_by_cat:
            cat_df = pd.DataFrame(monthly_by_cat).rename(
                columns={"ai_category": "Crime Category", "case_count": "Cases"}
            )
            st.bar_chart(cat_df.set_index("Crime Category")["Cases"], use_container_width=True)
            st.dataframe(cat_df, use_container_width=True, hide_index=True)
        else:
            st.info(f"No cases registered in {current_month} yet.")

    with col_summary:
        st.subheader("Officer Caseload Summary")
        if officer_summary:
            summary_rows = [
                {
                    "Officer": row["assigned_officer"],
                    "Total Cases": row["total_cases"],
                    "Open Cases": row["open_cases"],
                    "Tracking IDs": ", ".join(row["tracking_ids"]),
                }
                for row in officer_summary
            ]
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No officer assignments recorded yet.")

    st.divider()
    st.subheader("Officer Assignment Roster (Case-by-Case Mapping)")
    if not officer_workload:
        st.info("No cases available to display.")
        return

    officer_filter_opts = ["All Officers"] + sorted(
        {row["assigned_officer"] for row in officer_workload}
    )
    selected_roster_officer = st.selectbox(
        "Filter Roster by Officer",
        options=officer_filter_opts,
        key="analytics_roster_officer",
    )

    roster_rows: list[dict[str, Any]] = []
    for row in officer_workload:
        if (
            selected_roster_officer != "All Officers"
            and row["assigned_officer"] != selected_roster_officer
        ):
            continue
        is_overdue, sla_label = _compute_sla_state(row, now)
        roster_rows.append(
            {
                "Assigned Officer": row["assigned_officer"],
                "Tracking ID": row["tracking_id"],
                "Category": row["ai_category"],
                "Priority": _priority_badge(row["priority"]),
                "Status": row["status"],
                "SLA Status": f"🔴 {sla_label}" if is_overdue else sla_label,
                "Filed At": row["created_at"],
            }
        )

    roster_df = pd.DataFrame(roster_rows)
    styled_roster = roster_df.style.apply(_highlight_priority_rows, axis=1)
    st.dataframe(styled_roster, use_container_width=True, hide_index=True)


def _render_police_portal(user: dict[str, str]) -> None:
    """Render the stateful multi-view Police Triage Portal."""
    _render_banner(
        "NammaHelp Police Triage & Command Portal",
        f"Officer on Duty: {user['name']} ({user['email']}) — Prioritized triage, BNS verification & audit trail.",
        "POLICE COMMAND",
    )

    complaints = db.get_all_complaints()
    now = datetime.now()

    if "pending_police_nav" in st.session_state:
        st.session_state["police_nav"] = st.session_state.pop("pending_police_nav")

    active_view = st.radio(
        "Police Portal Navigation",
        options=[
            "Priority Cases Queue",
            "Case Review & Action",
            "Monthly & Officer Analytics",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="police_nav",
    )

    if active_view == "Priority Cases Queue":
        _render_police_queue_tab(complaints, now)
    elif active_view == "Case Review & Action":
        _render_police_review_tab(complaints, user, now)
    else:
        _render_police_analytics_tab(now)


def main() -> None:
    """Initialize DB, load cached ML model, and route user based on email domain."""
    _inject_custom_css()
    db.init_db()
    _, val_accuracy = load_cached_model()
    _init_session_state()
    _render_sidebar(val_accuracy)

    user = st.session_state.get("auth_user")
    if not user:
        _render_login_screen()
        return

    if user["role"] == "police":
        _render_police_portal(user)
    else:
        _render_citizen_portal(user)


if __name__ == "__main__":
    main()
