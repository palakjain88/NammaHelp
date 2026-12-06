# NammaHelp — Citizen Complaint & Police Triage Portal

NammaHelp is a Windows-compatible Python web application built with **Streamlit**, **SQLite (`sqlite3`)**, **scikit-learn**, and **pandas** for AI-assisted citizen complaint filing and prioritized police triage in Bengaluru.

---

## Project Overview

- **Citizen Portal:**
  - Describe incidents in everyday casual language.
  - AI assistant (`ml_engine.py`) uses `TfidfVectorizer` + `LogisticRegression` to predict the crime category, map applicable **BNS & legacy IPC** sections, detect danger keywords (`CRITICAL` / `HIGH` / `NORMAL` priority), and generate a formal police complaint draft.
  - Citizens review and confirm before locking the complaint (`NH-2026-XXXX` Tracking ID), and can track case status, BNS verification, SLA deadlines, and police updates anytime.
- **Police Triage Portal:**
  - **Priority Cases Queue:** KPI metrics and filterable triage table sorted with `CRITICAL` and overdue SLA cases at the top; clicking any row opens it directly in **Case Review & Action**.
  - **Case Review & Action:** Inspect AI summary, danger keyword alerts, immutable raw/formal complaint text, and chronological audit log; assign/reassign an investigating officer, verify BNS/IPC sections, update status, and append timestamped findings.
  - **Monthly & Officer Analytics:** View monthly case totals broken down by crime category and an officer caseload/assignment roster.
- **Strict Database-Level Immutability:**
  - SQLite `BEFORE UPDATE` and `BEFORE DELETE` triggers in `database.py` prevent editing or deleting original complaint text, formalized drafts, or timestamps, and block modification or deletion of `case_updates` audit log entries.
- **Authentication & Role Routing:**
  - Password authentication backed by SQLite (`users` table with `hashlib.sha256` digests).
  - Accounts ending with `@ksp.gov.in` or `@police.gov.in` are automatically assigned the `police` role; all other email domains are assigned the `citizen` role.

---

## Folder Structure

```text
NammaHelp/
├── app.py              # Streamlit UI (Auth, Citizen Portal, 3-view Police Triage Portal)
├── database.py         # SQLite schema, immutability triggers, user auth, analytics & seed data
├── ml_engine.py        # TF-IDF + LogisticRegression classifier, danger-keyword triage & formalizer
├── requirements.txt    # Python dependencies (streamlit, scikit-learn, pandas)
├── README.md           # Project documentation
├── nammahelp.db        # Auto-generated SQLite database on first run
└── model.pkl           # Auto-cached trained NLP model on first run
```

---

## Local Setup Instructions (Windows)

1. Open PowerShell or Command Prompt and navigate to the project directory:
   ```powershell
   cd "c:\Users\Palak\OneDrive\Desktop\NammaHelp"
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Launch the Streamlit application:
   ```powershell
   python -m streamlit run app.py
   ```

---

## Demo Login Credentials

`database.py` seeds two default demo accounts on initialization (and provides one-click **Fill Demo Citizen** / **Fill Demo Police** buttons on the Login tab):

| Role | Name | Email | Password |
| :--- | :--- | :--- | :--- |
| **Citizen** | Rahul K. | `rahul.k@gmail.com` | `Citizen@123` |
| **Police** | Inspector Rao | `inspector.rao@ksp.gov.in` | `Police@123` |

> **Tip:** You can also register new accounts on the **Register** tab—emails ending in `@ksp.gov.in` or `@police.gov.in` automatically receive Police Triage access, while other emails receive Citizen Portal access. Six sample Bengaluru complaints (`NH-2026-1001` to `NH-2026-1006`) are also pre-seeded for testing **Track Case** and the **Police Triage Portal**.
