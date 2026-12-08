"""Streamlit UI for NammaHelp — Citizen Complaint & Police Triage Portal."""

from __future__ import annotations

import html
import re
import secrets
from datetime import date, datetime
from typing import Any

import pandas as pd
import streamlit as st

import database as db
import ml_engine as ml

POLICE_STATUS_OPTIONS = ["Open", "In Progress", "Resolved"]

st.set_page_config(
    page_title="NammaHelp — Citizen & Police Triage Portal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Inject calm, realistic civic public-service CSS styling."""
    st.markdown(
        """
        <style>
        /* Hide default Streamlit menu, deploy button, and footer clutter */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        [data-testid="stDeployButton"] {display: none;}
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 2.75rem;
        }

        html, body, [data-testid="stAppViewContainer"], .main {
            background-color: #F7F7F5;
            color: #1F2937;
        }

        [data-testid="stSidebar"] {
            background-color: #EFECE6;
            border-right: 1px solid #E5E7EB;
        }
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] div {
            color: #1F2937;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #6B7280;
        }

        div.block-container {
            padding-top: 3.5rem !important;
            padding-bottom: 1.5rem !important;
            max-width: 1380px;
        }

        h1, h2, h3, h4 {
            color: #2B4C7E;
        }
        [data-testid="stCaptionContainer"] p {
            color: #6B7280;
        }

        /* Primary & secondary buttons */
        button[kind="primary"],
        button[data-testid="baseButton-primary"],
        [data-testid="stFormSubmitButton"] button[kind="primary"] {
            background-color: #2B4C7E !important;
            border: 1px solid #2B4C7E !important;
            color: #FFFFFF !important;
            border-radius: 6px !important;
            box-shadow: none !important;
            font-weight: 600 !important;
        }
        button[kind="primary"]:hover,
        button[data-testid="baseButton-primary"]:hover,
        [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
            background-color: #1E3A5F !important;
            border-color: #1E3A5F !important;
            color: #FFFFFF !important;
        }
        button[kind="secondary"],
        button[data-testid="baseButton-secondary"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E5E7EB !important;
            color: #1F2937 !important;
            border-radius: 6px !important;
            box-shadow: none !important;
            font-weight: 600 !important;
        }
        button[kind="secondary"]:hover,
        button[data-testid="baseButton-secondary"]:hover {
            background-color: #EFECE6 !important;
            border-color: #2B4C7E !important;
            color: #2B4C7E !important;
        }

        /* Inputs, textareas, and selectboxes */
        input, textarea, [data-baseweb="select"] > div {
            border-radius: 6px !important;
            border-color: #E5E7EB !important;
            background-color: #FFFFFF !important;
            color: #1F2937 !important;
        }
        input:focus, textarea:focus {
            border-color: #2B4C7E !important;
            box-shadow: 0 0 0 1px #2B4C7E !important;
        }

        /* Top civic header banner (flat, calm administrative style) */
        .nh-banner {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-left: 5px solid #2B4C7E;
            border-radius: 6px;
            padding: 0.75rem 1.2rem;
            margin-bottom: 0.7rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.85rem;
            flex-wrap: wrap;
        }
        .nh-banner-title {
            color: #2B4C7E;
            font-size: 1.24rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            line-height: 1.2;
            margin: 0;
        }
        .nh-banner-sub {
            color: #6B7280;
            font-size: 0.84rem;
            margin: 0.16rem 0 0 0;
        }
        .nh-banner-pill {
            background-color: #EFECE6;
            color: #2B4C7E;
            border: 1px solid #E5E7EB;
            border-radius: 6px;
            padding: 0.3rem 0.8rem;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            white-space: nowrap;
        }

        /* Responsive KPI summary card grid */
        .nh-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.7rem;
            margin: 0.25rem 0 0.75rem 0;
        }
        .nh-kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-top: 3px solid #2B4C7E;
            border-radius: 6px;
            padding: 0.68rem 0.9rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-height: 76px;
        }
        .nh-kpi-card.accent-critical { border-top-color: #991B1B; }
        .nh-kpi-card.accent-amber { border-top-color: #92400E; }
        .nh-kpi-card.accent-emerald { border-top-color: #166534; }
        .nh-kpi-card.accent-sky { border-top-color: #2B4C7E; }
        .nh-kpi-card.accent-slate { border-top-color: #6B7280; }

        .nh-kpi-label {
            color: #6B7280;
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.3rem;
        }
        .nh-kpi-value {
            color: #1F2937;
            font-size: 1.32rem;
            font-weight: 700;
            line-height: 1.25;
            word-break: break-word;
        }
        .nh-kpi-sub {
            color: #6B7280;
            font-size: 0.78rem;
            margin-top: 0.25rem;
        }

        /* Section headers */
        .nh-section-header {
            margin: 0.25rem 0 0.6rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid #E5E7EB;
        }
        .nh-section-title {
            color: #2B4C7E;
            font-size: 1.04rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            margin: 0;
        }
        .nh-section-sub {
            color: #6B7280;
            font-size: 0.83rem;
            margin: 0.16rem 0 0 0;
        }

        /* Clean flat cards, forms, and tables */
        div[data-testid="stForm"],
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stDataFrame"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 6px;
            box-shadow: none;
        }

        /* Soft pastel priority, status, urgency & officer pills */
        .nh-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
            margin: 0.3rem 0 0.8rem 0;
        }
        .nh-badge {
            display: inline-flex;
            align-items: center;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            border: 1px solid transparent;
        }
        .nh-prio-critical,
        .nh-sla-overdue {
            background-color: #FEE2E2;
            color: #991B1B;
            border-color: #FECACA;
        }
        .nh-prio-high,
        .nh-status-investigating,
        .nh-status-action,
        .nh-status-submitted {
            background-color: #FEF3C7;
            color: #92400E;
            border-color: #FDE68A;
        }
        .nh-prio-normal,
        .nh-status-closed,
        .nh-sla-ontrack {
            background-color: #DCFCE7;
            color: #166534;
            border-color: #BBF7D0;
        }
        .nh-officer-pill {
            background-color: #EFECE6;
            color: #1F2937;
            border-color: #E5E7EB;
        }

        /* Calm segmented horizontal radio navigation bar */
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            background-color: #EFECE6;
            border: 1px solid #E5E7EB;
            border-radius: 6px;
            padding: 0.4rem 0.75rem;
            gap: 0.9rem;
            margin-bottom: 0.85rem;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] label,
        div[data-testid="stRadio"] > div[role="radiogroup"] p {
            color: #1F2937 !important;
            font-weight: 600 !important;
        }

        /* Clean Streamlit tabs spacing & civic indigo active state */
        div[data-baseweb="tab-list"] {
            gap: 0.5rem;
            margin-bottom: 0.7rem;
            border-bottom: 1px solid #E5E7EB;
        }
        button[data-baseweb="tab"] {
            padding: 0.45rem 1rem;
            font-weight: 600;
            color: #6B7280;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #2B4C7E;
            border-bottom-color: #2B4C7E;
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


def _render_section_header(title: str, subtitle: str | None = None) -> None:
    """Render a consistent section header with optional subtitle."""
    sub_html = (
        f'<div class="nh-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    )
    st.markdown(
        f"""
        <div class="nh-section-header">
            <div class="nh-section-title">{html.escape(title)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_row(cards: list[dict[str, str]]) -> None:
    """Render a responsive row of elevated KPI summary cards."""
    card_blocks: list[str] = []
    for card in cards:
        accent = card.get("accent", "sky")
        label = html.escape(card["label"])
        value = html.escape(str(card["value"]))
        sub = card.get("sub", "")
        sub_html = f'<div class="nh-kpi-sub">{html.escape(sub)}</div>' if sub else ""
        card_blocks.append(
            f'<div class="nh-kpi-card accent-{html.escape(accent)}">'
            f'<div class="nh-kpi-label">{label}</div>'
            f'<div class="nh-kpi-value">{value}</div>'
            f"{sub_html}"
            f"</div>"
        )
    st.markdown(
        f'<div class="nh-kpi-grid">{"".join(card_blocks)}</div>',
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


def _priority_accent(priority: str) -> str:
    """Return KPI accent color key for a priority tier."""
    upper = (priority or "NORMAL").strip().upper()
    if upper == "CRITICAL":
        return "critical"
    if upper == "HIGH":
        return "amber"
    return "emerald"


def _status_css_class(status: str) -> str:
    """Return CSS badge class for a complaint status."""
    clean = (status or "").strip().lower()
    if clean in {"resolved", "closed"}:
        return "nh-status-closed"
    if clean in {"under investigation", "fir registered"}:
        return "nh-status-investigating"
    if clean == "action taken":
        return "nh-status-action"
    return "nh-status-submitted"


def _render_case_badges(
    priority: str,
    status: str,
    assigned_officer: str,
    sla_label: str | None = None,
    is_overdue: bool = False,
) -> None:
    """Render color-coded priority, status, officer, and SLA urgency badges."""
    prio_upper = (priority or "NORMAL").strip().upper()
    prio_cls = _priority_css_class(prio_upper)
    status_cls = _status_css_class(status)

    sla_html = ""
    if sla_label:
        sla_cls = "nh-sla-overdue" if is_overdue else "nh-sla-ontrack"
        sla_prefix = "⏰ " if is_overdue else "SLA: "
        sla_html = (
            f'<span class="nh-badge {sla_cls}">'
            f"{sla_prefix}{html.escape(sla_label)}"
            f"</span>"
        )

    st.markdown(
        f"""
        <div class="nh-badge-row">
            <span class="nh-badge {prio_cls}">PRIORITY: {html.escape(prio_upper)}</span>
            <span class="nh-badge {status_cls}">STATUS: {html.escape(status)}</span>
            <span class="nh-badge nh-officer-pill">OFFICER: {html.escape(assigned_officer or 'Unassigned')}</span>
            {sla_html}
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
        "auth_token": None,
        "auth_verified_email": "",
        "login_email": "",
        "login_password": "",
        "draft_analysis": None,
        "draft_inputs": None,
        "last_submitted_id": None,
        "track_query": "",
        "citizen_nav": "File a Complaint",
        "cit_phone": "",
        "cit_location": "",
        "cit_raw_text": "",
        "police_nav": "Priority Cases Queue",
        "selected_case_id": None,
        "police_review_open": False,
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
    """Clear active user session, auth token, query params, and transient draft data."""
    st.session_state["auth_user"] = None
    st.session_state["auth_token"] = None
    st.session_state["auth_verified_email"] = ""
    st.session_state["login_password"] = ""
    st.session_state["draft_analysis"] = None
    st.session_state["draft_inputs"] = None
    st.session_state["last_submitted_id"] = None
    st.session_state["track_query"] = ""
    st.session_state.pop("pending_citizen_nav", None)
    st.session_state["citizen_nav"] = "File a Complaint"
    st.session_state.pop("pending_police_nav", None)
    st.session_state["police_nav"] = "Priority Cases Queue"
    st.session_state["selected_case_id"] = None
    st.session_state["police_review_open"] = False
    st.session_state.pop("police_flash_msg", None)
    st.query_params.pop("user", None)


def _render_sidebar(val_accuracy: float) -> None:
    """Render sidebar with ML Model Accuracy badge and Switch Account / Logout button."""
    with st.sidebar:
        st.title("🛡️ NammaHelp")
        st.caption("Bengaluru AI Complaint & Triage System")
        st.success(f"ML Model Accuracy: **{val_accuracy:.1f}%**")
        st.divider()

        user = st.session_state.get("auth_user")
        if user:
            verified_role = db.determine_role_from_email(user["email"])
            role_label = (
                "Police Triage Portal" if verified_role == "police" else "Citizen Portal"
            )
            st.markdown(f"**Signed in as**\n\n{user['name']}")
            st.caption(user["email"])
            st.info(f"Active Portal: **{role_label}**")
            st.button(
                "Switch Account / Logout",
                on_click=_logout,
                use_container_width=True,
                key="sidebar_logout",
            )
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
    _, col_center, _ = st.columns([1, 2.2, 1])
    with col_center:
        st.caption(
            "Sign in with your registered email and password, or create a new account. "
            "`@ksp.gov.in` / `@police.gov.in` emails receive **Police Triage** access; "
            "other email domains receive **Citizen** access."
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
                        verified_role = db.determine_role_from_email(auth_user["email"])
                        st.session_state["auth_user"] = {
                            "email": auth_user["email"],
                            "name": auth_user["full_name"],
                            "role": verified_role,
                        }
                        st.session_state["auth_token"] = secrets.token_hex(16)
                        st.session_state["auth_verified_email"] = auth_user["email"]
                        st.query_params["user"] = auth_user["email"]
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
    """Return a clean uppercase priority label."""
    upper = (priority or "NORMAL").upper()
    if upper in {"CRITICAL", "HIGH", "NORMAL"}:
        return upper
    return "NORMAL"


def _render_audit_timeline(updates: list[dict[str, Any]]) -> None:
    """Render read-only chronological police findings & audit log entries."""
    _render_section_header(
        "Chronological Audit Log & Police Updates",
        f"{len(updates)} recorded immutable timeline {'entry' if len(updates) == 1 else 'entries'}",
    )
    if not updates:
        st.info("No audit entries recorded yet.")
        return

    for entry in updates:
        with st.container(border=True):
            top_col1, top_col2 = st.columns([3, 1.2])
            with top_col1:
                st.markdown(f"**{entry['updated_by']}**")
            with top_col2:
                st.caption(entry["timestamp"])
            st.write(entry["update_text"])


def _normalize_tracking_id(raw_query: str) -> str:
    """Normalize Tracking ID input, auto-prefixing NH-2026- when only digits are typed."""
    clean = (raw_query or "").strip().upper()
    if not clean:
        return ""
    if clean.isdigit():
        return f"NH-2026-{clean}"
    if re.fullmatch(r"2026-\d+", clean):
        return f"NH-{clean}"
    return clean


def _on_select_my_case() -> None:
    """Sync dropdown selection from My Filed Complaints into track_query."""
    chosen = (st.session_state.get("my_cases_dropdown") or "").strip()
    if chosen:
        st.session_state["track_query"] = chosen


def _render_citizen_portal(user: dict[str, str]) -> None:
    """Render the Citizen Portal (compact side-by-side File a Complaint + Track Case)."""
    _render_banner(
        "NammaHelp — Civic Complaint & Legal Triage",
        f"Welcome, {user['name']} — File complaints or track case updates.",
        "CITIZEN PORTAL",
    )

    if "pending_citizen_nav" in st.session_state:
        st.session_state["citizen_nav"] = st.session_state.pop("pending_citizen_nav")

    if st.session_state.pop("pending_clear_citizen_form", False):
        st.session_state["cit_phone"] = ""
        st.session_state["cit_location"] = ""
        st.session_state["cit_raw_text"] = ""

    active_tab = st.radio(
        "Citizen Portal Navigation",
        options=["File a Complaint", "Track Case"],
        horizontal=True,
        label_visibility="collapsed",
        key="citizen_nav",
    )

    if active_tab == "File a Complaint":
        form_col, preview_col = st.columns(2, gap="medium")

        with form_col:
            with st.container(border=True):
                _render_section_header(
                    "1. Describe the Incident",
                    "Write in everyday words — AI drafts formal police language and maps BNS/IPC.",
                )
                with st.form("citizen_complaint_form", border=False):
                    info_c1, info_c2 = st.columns(2)
                    with info_c1:
                        st.text_input("Complainant Name", value=user["name"], disabled=True)
                    with info_c2:
                        st.text_input("Registered Email", value=user["email"], disabled=True)

                    in_c1, in_c2 = st.columns(2)
                    with in_c1:
                        phone = st.text_input(
                            "Phone Number *",
                            key="cit_phone",
                            placeholder="+91-98450XXXXX",
                        )
                    with in_c2:
                        incident_dt = st.date_input("Incident Date *", value=date.today())

                    location = st.text_input(
                        "Incident Location *",
                        key="cit_location",
                        placeholder="e.g., Indiranagar 100 Ft Road, Bengaluru",
                    )

                    raw_text = st.text_area(
                        "Describe What Happened (Casual Words) *",
                        key="cit_raw_text",
                        height=110,
                        placeholder=(
                            "Example: Someone called saying my bank KYC expired and sent a WhatsApp link. "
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
                        st.error("Please fill in Phone Number, Incident Location, and Description.")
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
                            "citizen_email": user["email"],
                            "phone": phone.strip(),
                            "location": location.strip(),
                            "incident_date": incident_dt.strftime("%Y-%m-%d"),
                            "raw_text": raw_text.strip(),
                        }
                        st.session_state["last_submitted_id"] = None
                        st.rerun()

        with preview_col:
            draft = st.session_state.get("draft_analysis")
            draft_inputs = st.session_state.get("draft_inputs")
            locked_id = st.session_state.get("last_submitted_id")

            if draft and draft_inputs:
                with st.container(border=True):
                    _render_section_header(
                        "2. AI Triage Preview & Formal Complaint Draft",
                        "Review the draft and click Confirm & Lock Complaint to submit.",
                    )
                    _render_kpi_row(
                        [
                            {
                                "label": "Predicted Category",
                                "value": draft["ai_category"],
                                "sub": f"Confidence: {draft['confidence']:.1f}%",
                                "accent": "sky",
                            },
                            {
                                "label": "Mapped BNS / IPC",
                                "value": draft["bns_ipc_code"],
                                "sub": "For officer verification",
                                "accent": "slate",
                            },
                            {
                                "label": "Assigned Priority",
                                "value": _priority_badge(draft["priority"]),
                                "sub": (
                                    "24h SLA"
                                    if draft["priority"] == "CRITICAL"
                                    else ("72h SLA" if draft["priority"] == "HIGH" else "7d SLA")
                                ),
                                "accent": _priority_accent(draft["priority"]),
                            },
                        ]
                    )

                    if draft["triggers"]:
                        st.warning(
                            f"Danger Keywords Detected: **{', '.join(draft['triggers'])}** — "
                            "Escalated to CRITICAL priority (24h SLA)."
                        )

                    st.text_area(
                        "AI-Generated Formal Police Complaint Draft (Review Before Locking)",
                        value=draft["formal_text"],
                        height=165,
                        disabled=True,
                    )

                    confirm_c1, confirm_c2 = st.columns([2, 1])
                    with confirm_c1:
                        if st.button(
                            "Confirm & Lock Complaint",
                            type="primary",
                            use_container_width=True,
                            key="confirm_lock_complaint_btn",
                        ):
                            tracking_id = db.add_complaint(
                                citizen_name=draft_inputs["citizen_name"],
                                citizen_email=draft_inputs["citizen_email"],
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
                            st.session_state["pending_clear_citizen_form"] = True
                            st.rerun()
                    with confirm_c2:
                        if st.button(
                            "Discard Draft",
                            use_container_width=True,
                            key="discard_draft_btn",
                        ):
                            st.session_state["draft_analysis"] = None
                            st.session_state["draft_inputs"] = None
                            st.rerun()

            elif locked_id:
                with st.container(border=True):
                    _render_section_header(
                        "Complaint Locked & Submitted",
                        "Saved permanently to the NammaHelp registry.",
                    )
                    st.success(
                        f"Your complaint has been saved and locked! Tracking ID: **{locked_id}**"
                    )
                    st.code(locked_id, language=None)
                    st.caption(
                        "Original text, formal draft, and timestamps are strictly immutable. "
                        "Use the copy button above or jump straight to Track Case below."
                    )
                    if st.button(
                        "Copy / Track This ID",
                        type="primary",
                        use_container_width=True,
                        key="copy_track_id_btn",
                    ):
                        st.session_state["track_query"] = locked_id
                        st.session_state["pending_citizen_nav"] = "Track Case"
                        st.rerun()

            else:
                with st.container(border=True):
                    _render_section_header(
                        "2. AI Triage Preview & Formal Complaint Draft",
                        "Your live AI legal analysis and formal complaint draft will appear here.",
                    )
                    st.info(
                        "**How it works:**\n"
                        "1. Enter your phone, location, date, and incident description on the left.\n"
                        "2. Click **Analyze with AI** to generate the formal draft, BNS/IPC section, and urgency tier.\n"
                        "3. Review the preview here and click **Confirm & Lock Complaint** to receive your `NH-2026-XXXX` Tracking ID."
                    )

    else:
        my_cases = db.get_complaints_by_citizen(user["email"])
        my_case_labels = {
            c["tracking_id"]: f"{c['tracking_id']} — {c['ai_category']} ({c['status']})"
            for c in my_cases
        }

        with st.container(border=True):
            mine_col, search_col = st.columns([1.1, 1.4], gap="medium", vertical_alignment="bottom")
            with mine_col:
                if my_cases:
                    dropdown_opts = [""] + list(my_case_labels.keys())
                    st.selectbox(
                        f"My Filed Complaints ({len(my_cases)})",
                        options=dropdown_opts,
                        format_func=lambda tid: (
                            "— Select one of your complaints —"
                            if tid == ""
                            else my_case_labels[tid]
                        ),
                        key="my_cases_dropdown",
                        on_change=_on_select_my_case,
                    )
                else:
                    st.text_input(
                        "My Filed Complaints (0)",
                        value="No complaints filed under this email yet.",
                        disabled=True,
                    )

            with search_col:
                with st.form("track_case_form", border=False):
                    q_col, btn_col = st.columns([2.6, 1], vertical_alignment="bottom")
                    with q_col:
                        tracking_input = st.text_input(
                            "Search Tracking ID (e.g. 1001 or NH-2026-1001)",
                            value=st.session_state.get("track_query", ""),
                            placeholder="Type 1001 or NH-2026-1001",
                        )
                    with btn_col:
                        track_clicked = st.form_submit_button(
                            "Track Case",
                            type="primary",
                            use_container_width=True,
                        )

        if track_clicked:
            st.session_state["track_query"] = _normalize_tracking_id(tracking_input)

        active_query = _normalize_tracking_id(st.session_state.get("track_query", ""))
        if active_query:
            record = db.get_complaint_by_id(active_query)
            if not record:
                st.error(f"No complaint found with Tracking ID `{active_query}`.")
            else:
                now = datetime.now()
                is_overdue, sla_label = _compute_sla_state(record, now)
                assigned_officer = record.get("assigned_officer") or "Unassigned"

                st.markdown(f"#### Case `{record['tracking_id']}`")
                _render_case_badges(
                    record["priority"],
                    record["status"],
                    assigned_officer,
                    sla_label=sla_label,
                    is_overdue=is_overdue,
                )

                _render_kpi_row(
                    [
                        {
                            "label": "Case Status",
                            "value": record["status"],
                            "sub": f"Officer: {assigned_officer}",
                            "accent": "sky",
                        },
                        {
                            "label": "Priority Tier",
                            "value": _priority_badge(record["priority"]),
                            "sub": f"Incident: {record['incident_date']}",
                            "accent": _priority_accent(record["priority"]),
                        },
                        {
                            "label": "Verified BNS / IPC",
                            "value": record["verified_bns"],
                            "sub": f"AI: {record['bns_ipc_code']}",
                            "accent": (
                                "amber"
                                if record["verified_bns"] == "Pending Verification"
                                else "emerald"
                            ),
                        },
                        {
                            "label": "SLA Status",
                            "value": sla_label,
                            "sub": f"Deadline: {record['sla_deadline']}",
                            "accent": "critical" if is_overdue else "emerald",
                        },
                    ]
                )

                left_track, right_track = st.columns([1.1, 1], gap="medium")
                with left_track:
                    with st.container(border=True):
                        _render_section_header("Locked Citizen Record (Immutable)")
                        meta_c1, meta_c2 = st.columns(2)
                        with meta_c1:
                            st.markdown(f"**Complainant:** {record['citizen_name']}")
                            st.markdown(f"**Location:** {record['location']}")
                        with meta_c2:
                            st.markdown(f"**AI Category:** {record['ai_category']}")
                            st.markdown(f"**Filed At:** `{record['created_at']}`")

                        st.text_area(
                            "Original Citizen Statement",
                            value=record["raw_text"],
                            height=85,
                            disabled=True,
                        )
                        st.text_area(
                            "Formalized Police Complaint Draft",
                            value=record["formal_text"],
                            height=155,
                            disabled=True,
                        )

                with right_track:
                    with st.container(border=True):
                        _render_audit_timeline(record.get("case_updates", []))


def _highlight_priority_rows(row: pd.Series) -> list[str]:
    """Style CRITICAL, OVERDUE, and HIGH rows with calm pastel pills."""
    priority_val = str(row.get("Priority", ""))
    sla_val = str(row.get("SLA Status", ""))
    if "CRITICAL" in priority_val or "OVERDUE" in sla_val:
        return ["background-color: #FEE2E2; color: #991B1B; font-weight: 600;"] * len(row)
    if "HIGH" in priority_val:
        return ["background-color: #FEF3C7; color: #92400E; font-weight: 600;"] * len(row)
    return [""] * len(row)


def _render_police_analytics_tab(now: datetime) -> None:
    """Render Monthly Crime Analytics & Officer Workload Roster."""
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

    _render_kpi_row(
        [
            {
                "label": f"Cases Registered ({current_month})",
                "value": str(monthly_total),
                "sub": "Current month intake",
                "accent": "sky",
            },
            {
                "label": "Active Officers Assigned",
                "value": str(len(assigned_officers)),
                "sub": "Officers handling cases",
                "accent": "emerald",
            },
            {
                "label": "Unassigned Cases",
                "value": str(unassigned_count),
                "sub": "Pending officer allocation",
                "accent": "amber" if unassigned_count > 0 else "emerald",
            },
        ]
    )

    col_chart, col_summary = st.columns([1.1, 1])

    with col_chart:
        with st.container(border=True):
            _render_section_header(
                f"Cases This Month by Crime Type ({current_month})",
                "Distribution across predicted BNS/IPC crime categories",
            )
            if monthly_by_cat:
                cat_df = pd.DataFrame(monthly_by_cat).rename(
                    columns={"ai_category": "Crime Category", "case_count": "Cases"}
                )
                st.bar_chart(
                    cat_df.set_index("Crime Category")["Cases"],
                    color="#2B4C7E",
                    use_container_width=True,
                )
                st.dataframe(
                    cat_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Crime Category": st.column_config.TextColumn("Crime Category", width="medium"),
                        "Cases": st.column_config.NumberColumn("Cases", width="small"),
                    },
                )
            else:
                st.info(f"No cases registered in {current_month} yet.")

    with col_summary:
        with st.container(border=True):
            _render_section_header(
                "Officer Caseload Summary",
                "Total & open case counts per investigating officer",
            )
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
                st.dataframe(
                    pd.DataFrame(summary_rows),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Officer": st.column_config.TextColumn("Officer", width="medium"),
                        "Total Cases": st.column_config.NumberColumn("Total Cases", width="small"),
                        "Open Cases": st.column_config.NumberColumn("Open Cases", width="small"),
                        "Tracking IDs": st.column_config.TextColumn("Tracking IDs", width="medium"),
                    },
                )
            else:
                st.info("No officer assignments recorded yet.")

    st.write("")
    with st.container(border=True):
        header_col, filter_col = st.columns([2, 1], vertical_alignment="bottom")
        with header_col:
            _render_section_header(
                "Officer Assignment Roster",
                "Case-by-case mapping of each officer to Tracking IDs, categories, and SLA status",
            )
        if not officer_workload:
            st.info("No cases available to display.")
            return

        officer_filter_opts = ["All Officers"] + sorted(
            {row["assigned_officer"] for row in officer_workload}
        )
        with filter_col:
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
                    "SLA Status": sla_label,
                    "Filed At": row["created_at"],
                }
            )

        roster_df = pd.DataFrame(roster_rows)
        styled_roster = roster_df.style.apply(_highlight_priority_rows, axis=1)
        st.dataframe(
            styled_roster,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Assigned Officer": st.column_config.TextColumn("Assigned Officer", width="medium"),
                "Tracking ID": st.column_config.TextColumn("Tracking ID", width="medium"),
                "Category": st.column_config.TextColumn("Category", width="medium"),
                "Priority": st.column_config.TextColumn("Priority", width="small"),
                "Status": st.column_config.TextColumn("Status", width="small"),
                "SLA Status": st.column_config.TextColumn("SLA Status", width="medium"),
                "Filed At": st.column_config.TextColumn("Filed At", width="medium"),
            },
        )


def _default_police_status_index(current_status: str) -> int:
    """Map any stored status cleanly onto Open / In Progress / Resolved."""
    clean = (current_status or "").strip().lower()
    if clean in {"resolved", "closed"}:
        return 2
    if clean in {"in progress", "under investigation", "action taken", "fir registered"}:
        return 1
    return 0


def _open_case_review(tracking_id: str) -> None:
    """Open the Case Action Panel at the top of the Police Portal for tracking_id."""
    st.session_state["selected_case_id"] = tracking_id
    st.session_state["police_review_open"] = True


def _close_case_review() -> None:
    """Return from Case Action Panel back to the Priority Triage Queue."""
    st.session_state["police_review_open"] = False
    st.session_state.pop("police_flash_msg", None)


def _inline_pill_html(label: str, css_class: str) -> str:
    """Return a compact inline pastel pill span."""
    return f'<span class="nh-badge {css_class}">{html.escape(label)}</span>'


def _render_police_case_action_panel(
    complaints: list[dict[str, Any]],
    enriched_rows: list[dict[str, Any]],
    user: dict[str, str],
    now: datetime,
) -> None:
    """Render the full-width 2-column Case Action Panel at the top with Back to Queue."""
    top_back_col, top_select_col = st.columns([1.2, 3.2], vertical_alignment="bottom")
    with top_back_col:
        st.button(
            "← Back to Queue",
            on_click=_close_case_review,
            use_container_width=True,
            key="back_to_queue_btn",
        )

    ordered_ids = [r["Tracking ID"] for r in enriched_rows]
    row_lookup = {r["Tracking ID"]: r for r in enriched_rows}
    if st.session_state.get("selected_case_id") not in ordered_ids:
        st.session_state["selected_case_id"] = ordered_ids[0]

    with top_select_col:
        selected_id = st.selectbox(
            "Active Case",
            options=ordered_ids,
            format_func=lambda tid: (
                f"{tid} — [{row_lookup[tid]['Priority']}] {row_lookup[tid]['Category']} "
                f"({row_lookup[tid]['Status']} | {row_lookup[tid]['Assigned Officer']})"
            ),
            key="selected_case_id",
            label_visibility="collapsed",
        )

    if st.session_state.get("police_flash_msg"):
        st.success(st.session_state.pop("police_flash_msg"))

    case = db.get_complaint_by_id(selected_id)
    if not case:
        st.error("Unable to load selected complaint.")
        return

    is_overdue, sla_label = _compute_sla_state(case, now)
    triggers = ml._detect_danger_triggers(case["raw_text"])
    current_officer = case.get("assigned_officer") or "Unassigned"

    _render_case_badges(
        case["priority"],
        case["status"],
        current_officer,
        sla_label=sla_label,
        is_overdue=is_overdue,
    )

    left_col, right_col = st.columns([1.05, 1], gap="medium")

    with left_col:
        with st.container(border=True):
            _render_section_header(
                f"Case {case['tracking_id']} — Details & History",
                f"Filed: {case['created_at']} · SLA Deadline: {case['sla_deadline']}",
            )
            if triggers or case["priority"].upper() == "CRITICAL":
                trigger_text = ", ".join(triggers) if triggers else "CRITICAL priority"
                st.error(f"Danger Alert: {trigger_text}")
            elif is_overdue:
                st.warning(f"SLA Overdue: `{case['sla_deadline']}` ({sla_label})")

            m1, m2 = st.columns(2)
            with m1:
                st.markdown(f"**Citizen:** {case['citizen_name']}")
                st.markdown(f"**Phone:** {case['phone']}")
                st.markdown(f"**Location:** {case['location']}")
            with m2:
                st.markdown(f"**ML Category:** {case['ai_category']}")
                st.markdown(f"**ML BNS / IPC:** `{case['bns_ipc_code']}`")
                st.markdown(f"**Verified BNS / IPC:** `{case['verified_bns']}`")

            st.info(f"**AI Summary:** {case['ai_summary']}")

            updates = case.get("case_updates", [])
            t_formal, t_raw, t_audit = st.tabs(
                ["Formal Draft", "Raw Statement", f"Audit Log ({len(updates)})"]
            )
            with t_formal:
                st.text_area(
                    "AI Formalized Draft (Immutable)",
                    value=case["formal_text"],
                    height=135,
                    disabled=True,
                    key=f"formal_{case['tracking_id']}",
                    label_visibility="collapsed",
                )
            with t_raw:
                st.text_area(
                    "Original Raw Statement (Immutable)",
                    value=case["raw_text"],
                    height=135,
                    disabled=True,
                    key=f"raw_{case['tracking_id']}",
                    label_visibility="collapsed",
                )
            with t_audit:
                if not updates:
                    st.info("No audit entries recorded yet.")
                else:
                    for entry in updates:
                        st.markdown(
                            f"**{entry['updated_by']}** · `{entry['timestamp']}`  \n"
                            f"{entry['update_text']}"
                        )

    with right_col:
        with st.container(border=True):
            _render_section_header(
                "Case Action Panel",
                "Verify BNS/IPC, assign a KSP duty officer, and save updates to nammahelp.db.",
            )

            officer_roster = db.get_police_officers()
            if user["name"] not in officer_roster:
                officer_roster.append(user["name"])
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

            category_override_opts = [
                f"Keep ML ({case['ai_category']})"
            ] + list(ml.CATEGORY_TO_BNS_IPC.keys())
            priority_override_opts = [
                f"Keep ({case['priority'].upper()})",
                "CRITICAL",
                "HIGH",
                "NORMAL",
            ]

            with st.form(f"police_update_form_{case['tracking_id']}", border=False):
                r1_c1, r1_c2 = st.columns(2)
                with r1_c1:
                    selected_bns_choice = st.selectbox(
                        "Verified BNS / IPC Section",
                        options=bns_choices,
                        index=0,
                    )
                with r1_c2:
                    selected_officer = st.selectbox(
                        "Assign Officer",
                        options=officer_roster,
                        index=officer_roster.index(current_officer),
                    )

                r2_c1, r2_c2 = st.columns(2)
                with r2_c1:
                    override_category = st.selectbox(
                        "Override Category / Priority",
                        options=category_override_opts,
                        index=0,
                    )
                with r2_c2:
                    override_priority = st.selectbox(
                        "Priority Override",
                        options=priority_override_opts,
                        index=0,
                    )

                r3_c1, r3_c2 = st.columns(2)
                with r3_c1:
                    new_status = st.selectbox(
                        "Case Status",
                        options=POLICE_STATUS_OPTIONS,
                        index=_default_police_status_index(case["status"]),
                    )
                with r3_c2:
                    custom_bns = st.text_input(
                        "Custom BNS / IPC (Optional)",
                        placeholder="Used if Custom selected",
                    )

                finding_text = st.text_area(
                    "Action Notes",
                    height=75,
                    placeholder="Enter inspection notes, FIR reference, or action taken...",
                )

                submit_update = st.form_submit_button(
                    "Save Verification & Update",
                    type="primary",
                    use_container_width=True,
                )

            if submit_update:
                if selected_bns_choice == "Custom / Manual Entry":
                    final_bns = custom_bns.strip()
                    if not final_bns:
                        st.error("Please enter a custom BNS / IPC section.")
                        st.stop()
                elif custom_bns.strip():
                    final_bns = custom_bns.strip()
                elif not override_category.startswith("Keep ML"):
                    mapped_bns = ml.CATEGORY_TO_BNS_IPC.get(
                        override_category, selected_bns_choice
                    )
                    final_bns = (
                        mapped_bns
                        if selected_bns_choice == suggested_bns
                        else selected_bns_choice
                    )
                else:
                    final_bns = selected_bns_choice

                override_notes: list[str] = []
                if selected_officer != current_officer:
                    override_notes.append(f"Assigned Officer: {selected_officer}")
                if not override_category.startswith("Keep ML"):
                    override_notes.append(f"Category Override: {override_category}")
                if not override_priority.startswith("Keep ("):
                    override_notes.append(f"Priority Override: {override_priority}")

                clean_note = finding_text.strip()
                if override_notes and clean_note:
                    combined_finding = f"[{'; '.join(override_notes)}] {clean_note}"
                elif override_notes:
                    combined_finding = (
                        f"[{'; '.join(override_notes)}] Status set to '{new_status}'; "
                        f"Verified BNS/IPC: '{final_bns}'."
                    )
                else:
                    combined_finding = clean_note

                db.police_verify_and_update(
                    tracking_id=case["tracking_id"],
                    verified_bns=final_bns,
                    new_status=new_status,
                    finding_text=combined_finding,
                    officer_name=f"{user['name']} ({user['email']})",
                    assigned_officer=selected_officer,
                )
                st.session_state["police_flash_msg"] = (
                    f"Saved update for `{case['tracking_id']}` "
                    f"(Status: {new_status} | Assigned: {selected_officer})."
                )
                st.rerun()


def _render_police_portal(user: dict[str, str]) -> None:
    """Render the zero-scroll tabbed Police Triage Portal."""
    _render_banner(
        "NammaHelp Police Triage & Command Portal",
        f"Officer on Duty: {user['name']} ({user['email']}) — Prioritized triage, BNS verification & audit trail.",
        "POLICE COMMAND",
    )

    complaints = db.get_all_complaints()
    now = datetime.now()

    tab_queue, tab_analytics = st.tabs(["Active Triage Queue", "Monthly & Officer Analytics"])

    with tab_queue:
        enriched_rows: list[dict[str, Any]] = []
        open_count = 0
        overdue_count = 0
        resolved_count = 0

        for item in complaints:
            is_overdue, sla_label = _compute_sla_state(item, now)
            is_open = item["status"] not in db.CLOSED_STATUSES
            if is_open:
                open_count += 1
            else:
                resolved_count += 1
            if is_overdue:
                overdue_count += 1

            searchable_blob = " ".join(
                [
                    str(item.get("tracking_id", "")),
                    str(item.get("citizen_name", "")),
                    str(item.get("citizen_email", "")),
                    str(item.get("ai_category", "")),
                    str(item.get("raw_text", "")),
                    str(item.get("ai_summary", "")),
                    str(item.get("location", "")),
                    str(item.get("bns_ipc_code", "")),
                    str(item.get("verified_bns", "")),
                ]
            ).lower()

            enriched_rows.append(
                {
                    "Tracking ID": item["tracking_id"],
                    "Priority": _priority_badge(item["priority"]),
                    "SLA Status": sla_label,
                    "Category": item["ai_category"],
                    "Assigned Officer": item.get("assigned_officer") or "Unassigned",
                    "Verified BNS": item["verified_bns"],
                    "Status": item["status"],
                    "SLA Deadline": item["sla_deadline"],
                    "_raw_priority": item["priority"].upper(),
                    "_is_overdue": is_overdue,
                    "_is_open": is_open,
                    "_search_blob": searchable_blob,
                }
            )

        prio_rank = {"CRITICAL": 0, "HIGH": 1, "NORMAL": 2}
        enriched_rows.sort(
            key=lambda r: (
                0 if r["_is_overdue"] else 1,
                0 if r["_is_open"] else 1,
                prio_rank.get(r["_raw_priority"], 3),
                r["SLA Deadline"],
            )
        )

        # If officer clicked "Review" on a case, open Case Action Panel at the top (zero scrolling)
        if st.session_state.get("police_review_open") and enriched_rows:
            _render_police_case_action_panel(complaints, enriched_rows, user, now)
        else:
            # Top KPI Row (4 compact cards)
            _render_kpi_row(
                [
                    {
                        "label": "Total Complaints",
                        "value": str(len(complaints)),
                        "sub": "All registered cases",
                        "accent": "sky",
                    },
                    {
                        "label": "Open / Pending",
                        "value": str(open_count),
                        "sub": "Active triage caseload",
                        "accent": "amber",
                    },
                    {
                        "label": "Overdue SLA",
                        "value": str(overdue_count),
                        "sub": "Past SLA deadline",
                        "accent": "critical",
                    },
                    {
                        "label": "Resolved",
                        "value": str(resolved_count),
                        "sub": "Closed / completed",
                        "accent": "emerald",
                    },
                ]
            )

            if not enriched_rows:
                st.info(
                    "No complaints have been submitted yet. File a complaint from the Citizen Portal to begin triage."
                )
            else:
                # Top Search & Filter Bar
                with st.container(border=True):
                    s_col, f1, f2, f3 = st.columns([1.8, 1, 1, 1], vertical_alignment="bottom")
                    with s_col:
                        search_query = st.text_input(
                            "Search by Tracking ID, Citizen, Keyword, or Category",
                            placeholder="e.g., NH-2026-, Rahul, knife, Indiranagar...",
                            key="queue_search_text",
                        ).strip().lower()
                    with f1:
                        unique_statuses = ["All"] + sorted({row["Status"] for row in enriched_rows})
                        status_filter = st.selectbox(
                            "Status",
                            options=unique_statuses,
                            key="queue_status_filter",
                        )
                    with f2:
                        prio_filter = st.selectbox(
                            "Priority",
                            options=["All", "CRITICAL", "HIGH", "NORMAL", "OVERDUE ONLY"],
                            key="queue_prio_filter",
                        )
                    with f3:
                        unique_categories = ["All"] + sorted({row["Category"] for row in enriched_rows})
                        category_filter = st.selectbox(
                            "Category",
                            options=unique_categories,
                            key="queue_category_filter",
                        )

                filtered = enriched_rows
                if search_query:
                    filtered = [
                        r
                        for r in filtered
                        if all(tok in r["_search_blob"] for tok in search_query.split())
                    ]
                if status_filter != "All":
                    filtered = [r for r in filtered if r["Status"] == status_filter]
                if prio_filter == "OVERDUE ONLY":
                    filtered = [r for r in filtered if r["_is_overdue"]]
                elif prio_filter != "All":
                    filtered = [r for r in filtered if r["_raw_priority"] == prio_filter]
                if category_filter != "All":
                    filtered = [r for r in filtered if r["Category"] == category_filter]

                with st.container(border=True):
                    _render_section_header(
                        "Priority Triage Queue",
                        f"Showing {len(filtered)} of {len(enriched_rows)} complaints · Overdue SLA cases appear first.",
                    )
                    if not filtered:
                        st.info("No complaints match the current search or filters.")
                    else:
                        col_widths = [1.1, 0.85, 1.15, 1.55, 1.25, 0.95, 0.75]
                        h_cols = st.columns(col_widths, vertical_alignment="center")
                        headers = [
                            "Tracking ID",
                            "Priority",
                            "SLA Status",
                            "Category",
                            "Assigned Officer",
                            "Status",
                            "Action",
                        ]
                        for col_obj, label in zip(h_cols, headers):
                            col_obj.markdown(f"**{label}**")
                        st.divider()

                        for row in filtered:
                            r_cols = st.columns(col_widths, vertical_alignment="center")
                            prio_cls = _priority_css_class(row["_raw_priority"])
                            sla_cls = "nh-sla-overdue" if row["_is_overdue"] else "nh-sla-ontrack"
                            status_cls = _status_css_class(row["Status"])

                            r_cols[0].markdown(f"`{row['Tracking ID']}`")
                            r_cols[1].markdown(
                                _inline_pill_html(row["Priority"], prio_cls),
                                unsafe_allow_html=True,
                            )
                            r_cols[2].markdown(
                                _inline_pill_html(row["SLA Status"], sla_cls),
                                unsafe_allow_html=True,
                            )
                            r_cols[3].write(row["Category"])
                            r_cols[4].write(row["Assigned Officer"])
                            r_cols[5].markdown(
                                _inline_pill_html(row["Status"], status_cls),
                                unsafe_allow_html=True,
                            )
                            r_cols[6].button(
                                "Review",
                                key=f"review_btn_{row['Tracking ID']}",
                                on_click=_open_case_review,
                                args=(row["Tracking ID"],),
                                use_container_width=True,
                            )

    with tab_analytics:
        _render_police_analytics_tab(now)


def _restore_session_from_query_params() -> None:
    """Restore session from ?user= only if a valid authenticated token exists in session_state."""
    if st.session_state.get("auth_user") is not None:
        return
    saved_email = str(st.query_params.get("user", "")).strip().lower()
    if not saved_email:
        return
    has_valid_token = bool(st.session_state.get("auth_token")) and (
        st.session_state.get("auth_verified_email") == saved_email
    )
    if not has_valid_token:
        st.query_params.pop("user", None)
        return
    restored = db.get_user_by_email(saved_email)
    if restored:
        verified_role = db.determine_role_from_email(restored["email"])
        st.session_state["auth_user"] = {
            "email": restored["email"],
            "name": restored["full_name"],
            "role": verified_role,
        }
    else:
        st.query_params.pop("user", None)


def main() -> None:
    """Initialize DB, load cached ML model, and route user based on verified email domain."""
    _inject_custom_css()
    db.init_db()
    _, val_accuracy = load_cached_model()
    _init_session_state()
    _restore_session_from_query_params()
    _render_sidebar(val_accuracy)

    user = st.session_state.get("auth_user")
    if not user:
        _render_login_screen()
        return

    verified_role = db.determine_role_from_email(user["email"])
    if verified_role == "police" and user.get("role") == "police":
        _render_police_portal(user)
    else:
        _render_citizen_portal({**user, "role": "citizen"})


if __name__ == "__main__":
    main()
