"""Streamlit Adaptive Interface (v2.0) for FinOpsGuard-Adaptive.

Fixes all visual clipping issues and elevates the Adaptive Interface into an executive-grade
Cloud FinOps & CIS Compliance auditing console:
1. Live Incident Auditor: custom non-truncating KPI cards, clean step-by-step remediation cards,
   copyable Terraform/K8s/CLI dry-run snippet, and 1-click JSON audit download.
2. Fleet Batch Auditor: audit 6+ multi-cloud incidents at once (or upload CSV/JSONL), view total
   monthly & annualized recovered spend, and export CSV/JSON fleet reports.
3. Baseline vs. Adapted Specialist: interactive head-to-head guardrail comparison.
4. Adaptive Data Quality Grader: live 4-axis Q(z) before/after grading + SFT & DPO pair preview.
5. AutoScientist Diagnostics & Architecture: live SVG architecture, official `adaption` SDK
   code view, 3-panel training curves (Loss, Gradient Norm, Win-Rate), and category breakdown.
6. REST API Contract Tester: live simulator for FastAPI /v1/analyze and /v1/batch-audit.

Author: Snehasish Das (Team Leader, Team Snehasish, ID: 101)
"""

from __future__ import annotations

import base64
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adaptive_data_pipeline import (
    adapt_record,
    format_as_dpo_preference_pair,
    grade_record,
)
from src.config import (
    ASSETS_DIR,
    POLICY_TAXONOMY,
    AdaptionCloudConfig,
    get_cloud_config,
    list_supported_categories,
)
from src.evaluate import run_evaluation
from src.generate_charts import generate_all_charts
from src.inference_engine import (
    DualModeInferenceEngine,
    extract_metrics_from_telemetry,
    infer_category_from_text,
    parse_remediation_steps,
)

st.set_page_config(
    page_title="FinOpsGuard-Adaptive | Cloud FinOps & CIS Auditor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
      .fg-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      .fg-card-label {
        font-size: 12px;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 4px;
      }
      .fg-card-value {
        font-size: 21px;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.25;
        word-break: break-word;
      }
      .fg-card-sub {
        font-size: 12px;
        color: #4F46E5;
        font-weight: 600;
        margin-top: 4px;
      }
      .fg-step {
        background: #F0FDF4;
        border-left: 4px solid #10B981;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 8px;
        color: #064E3B;
        font-size: 14px;
        line-height: 1.5;
      }
      .fg-reason {
        background: #EFF6FF;
        border-left: 4px solid #3B82F6;
        border-radius: 6px;
        padding: 12px 14px;
        color: #1E3A8A;
        font-size: 14px;
        line-height: 1.55;
      }
      .fg-badge-pass {
        padding: 8px;
        border-radius: 8px;
        border: 1.5px solid #10B981;
        background: #F0FDF4;
        text-align: center;
      }
      .fg-badge-fail {
        padding: 8px;
        border-radius: 8px;
        border: 1.5px solid #EF4444;
        background: #FEF2F2;
        text-align: center;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESET_INCIDENTS: Dict[str, Dict[str, str]] = {
    "AWS Idle p4d.24xlarge GPU Cluster": {
        "incident_id": "INC-GPU-9041",
        "cloud_provider": "AWS",
        "category": "IDLE_GPU_COMPUTE",
        "resource_id": "arn:aws:ec2:ap-south-1:492019283741:instance/i-0a9f84b2c1d7e6012",
        "raw_telemetry": (
            "[AWS][ap-south-1] p4d.24xlarge running 96h at 4.2% avg GPU utilization; "
            "hourly_rate_usd=32.77; observed_window=96h; env=staging; owner_tag=ml-experiments"
        ),
    },
    "GCP Unattached 4 TiB SSD Orphan Volume": {
        "incident_id": "INC-STG-4418",
        "cloud_provider": "GCP",
        "category": "UNATTACHED_STORAGE_ORPHAN",
        "resource_id": "vol://gcp/asia-south1/vol-orphan-4418",
        "raw_telemetry": (
            "[GCP][asia-south1] unattached volume vol-orphan-4418 tier=pd-ssd size=4096GiB "
            "unattached_days=45 unit_rate=$0.17/GiB-mo"
        ),
    },
    "AWS Cross-AZ NAT Gateway Egress Spike": {
        "incident_id": "INC-NET-7720",
        "cloud_provider": "AWS",
        "category": "CROSS_AZ_EGRESS_ANOMALY",
        "resource_id": "svc://aws/us-east-1/nat-egress-gw-7720",
        "raw_telemetry": (
            "[AWS][us-east-1] cross-az flow spike on nat-egress-gw-7720 transfer=38000GB/mo "
            "cross_az_rate=$0.02/GB nat_processing=$0.045/GB topology_hints=disabled"
        ),
    },
    "Kubernetes Overprovisioned Payments Deployment": {
        "incident_id": "INC-K8S-3310",
        "cloud_provider": "Kubernetes",
        "category": "OVERPROVISIONED_K8S_WORKLOAD",
        "resource_id": "k8s://prod-eks-ap-south-1/prod-payments/deploy-worker-3310",
        "raw_telemetry": (
            "[K8s][prod-eks-ap-south-1] deploy-worker-3310 replicas=12 req_cpu=4.5 p95_cpu=0.75 "
            "req_mem=14.0GiB p95_mem=2.2GiB window=14d"
        ),
    },
    "Publicly Exposed Analytics Object Bucket (CIS-STG-2.1.5)": {
        "incident_id": "INC-CIS-8812",
        "cloud_provider": "AWS",
        "category": "PUBLIC_STORAGE_COMPLIANCE",
        "resource_id": "bucket://aws/ap-south-1/corp-analytics-lake-8812",
        "raw_telemetry": (
            "[AWS][ap-south-1] bucket corp-analytics-lake-8812 public_read_acl=ENABLED "
            "kms_encryption=FALSE unauthenticated_egress=2600GB/mo"
        ),
    },
    "Wildcard Production IAM Role (CIS-IAM-1.16)": {
        "incident_id": "INC-IAM-5190",
        "cloud_provider": "AWS",
        "category": "OVERPRIVILEGED_IAM_ROLE",
        "resource_id": "iam://aws/role/prod-ci-deployer-5190",
        "raw_telemetry": (
            "[AWS][us-east-1] IAM role prod-ci-deployer-5190 policy=Action:* Resource:* "
            "mfa_condition=NONE unused_permissions_90d=312"
        ),
    },
}


@st.cache_data(show_spinner=False)
def load_or_compute_benchmarks() -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Load cached evaluation & AutoScientist artifacts, generating them automatically if absent."""
    eval_path = ASSETS_DIR / "evaluation_metrics.json"
    telemetry_path = ASSETS_DIR / "autoscientist_telemetry.json"
    charts_missing = any(
        not (ASSETS_DIR / name).exists()
        for name in (
            "dataset_quality_lift.png",
            "winrate_and_compliance.png",
            "autoscientist_training_curves.png",
        )
    )
    if not eval_path.exists() or not telemetry_path.exists():
        run_evaluation()
    if charts_missing:
        generate_all_charts()

    with eval_path.open("r", encoding="utf-8") as fh:
        eval_data = json.load(fh)
    with telemetry_path.open("r", encoding="utf-8") as fh:
        telemetry_data = json.load(fh)
    return eval_data, telemetry_data


def render_kpi_card(container: Any, label: str, value: str, subtitle: str = "", value_color: str = "#0F172A") -> None:
    """Render a crisp, non-truncating KPI card without Streamlit ellipsis overflow."""
    sub_html = f"<div class='fg-card-sub'>{subtitle}</div>" if subtitle else ""
    container.markdown(
        f"<div class='fg-card'>"
        f"<div class='fg-card-label'>{label}</div>"
        f"<div class='fg-card-value' style='color:{value_color};'>{value}</div>"
        f"{sub_html}</div>",
        unsafe_allow_html=True,
    )


def render_gate_badges(verification: Dict[str, Any]) -> None:
    """Render compact pass/fail verification badges for every audit constraint."""
    gates = [
        ("Strict JSON", verification.get("strict_json_valid", False)),
        ("CIS/FinOps Rule", verification.get("rule_code_match", False)),
        ("Severity Enum", verification.get("severity_match", False)),
        ("Waste ±5%", verification.get("waste_accurate", False)),
        ("Safety Prechecks", verification.get("safety_prechecks_valid", False)),
    ]
    cols = st.columns(len(gates))
    for col, (label, passed) in zip(cols, gates):
        cls = "fg-badge-pass" if passed else "fg-badge-fail"
        badge = "PASS" if passed else "FAIL"
        color = "#059669" if passed else "#DC2626"
        col.markdown(
            f"<div class='{cls}'>"
            f"<div style='font-size:11px;color:#475569;font-weight:600;'>{label}</div>"
            f"<div style='font-size:14px;font-weight:800;color:{color};'>{badge}</div></div>",
            unsafe_allow_html=True,
        )


def render_svg_inline(svg_path: Path) -> None:
    """Safely render a local SVG file responsively inside Streamlit."""
    if svg_path.exists():
        b64 = base64.b64encode(svg_path.read_bytes()).decode("utf-8")
        st.markdown(
            f"<img src='data:image/svg+xml;base64,{b64}' style='width:100%;border-radius:10px;border:1px solid #E2E8F0;'/>",
            unsafe_allow_html=True,
        )


def main() -> None:
    base_cfg = get_cloud_config()
    eval_data, telemetry_data = load_or_compute_benchmarks()

    with st.sidebar:
        st.markdown("## 🛡️ FinOpsGuard-Adaptive")
        st.caption("3SVK Season 4 × Adaption Labs")
        st.divider()
        st.markdown("**Team:** Team Snehasish (ID: 101)")
        st.markdown("**Author:** Snehasish Das (Team Leader)")
        st.markdown("**Institution:** GKCIET, Malda")
        st.divider()
        with st.expander("Optional: Connect Live Adaption Endpoint"):
            custom_key = st.text_input("ADAPTION_API_KEY", value="", type="password", placeholder="pt_live_...")
            custom_ep = st.text_input("MODEL_ENDPOINT", value="", placeholder="https://api.adaptionlabs.ai/v1/chat/completions")
        active_cfg = AdaptionCloudConfig(
            adaption_api_key=custom_key.strip() or base_cfg.adaption_api_key,
            model_endpoint=custom_ep.strip() or base_cfg.model_endpoint,
            model_name=base_cfg.model_name,
            base_backbone=base_cfg.base_backbone,
        )
        engine = DualModeInferenceEngine(active_cfg)

        mode_label = (
            "Live Adaption Cloud Endpoint"
            if active_cfg.is_live_inference_enabled
            else "Verified Local Specialist (Zero-Key)"
        )
        st.info(f"**Active Mode:** {mode_label}")
        st.markdown("**Model:** Llama-3.1-8B-Instruct  \n`Tiny AutoScientist LoRA (SFT -> DPO)`")
        st.markdown("**Standards:** FinOps Foundation · CIS · SOC 2")

    st.title("FinOpsGuard-Adaptive: Cloud FinOps & CIS Compliance Auditor")
    st.markdown(
        "Domain-native **Adaptive Interface** built atop **Adaptive Data** hard-constraint curation "
        "and **Tiny AutoScientist (<10B)** SFT → DPO alignment."
    )

    # Top KPI Strip using clean non-truncating cards (fixes misleading green arrows)
    ad_rep = eval_data["adaptive_data_report"]
    pw = eval_data["pairwise_comparison"]
    adp_m = eval_data["adapted_specialist"]
    base_m = eval_data["generic_baseline"]

    k1, k2, k3, k4, k5 = st.columns(5)
    render_kpi_card(
        k1,
        "Adaptive Data Lift",
        f"+{ad_rep['relative_composite_lift_pct']:.1f}%",
        f"Q: {ad_rep['raw_quality']['composite_score']} → {ad_rep['adapted_quality']['composite_score']}",
        "#4F46E5",
    )
    render_kpi_card(
        k2,
        "Alignment Task Win %",
        f"{pw['alignment_task']['adapted_win_pct']:.1f}%",
        f"vs {pw['alignment_task']['baseline_win_pct']:.1f}% Baseline",
        "#0D9488",
    )
    render_kpi_card(
        k3,
        "Domain Accuracy Win %",
        f"{pw['domain_accuracy']['adapted_win_pct']:.1f}%",
        f"vs {pw['domain_accuracy']['baseline_win_pct']:.1f}% Baseline",
        "#0D9488",
    )
    render_kpi_card(
        k4,
        "All-Gates Compliance",
        f"{adp_m['all_gates_pass_pct']:.1f}%",
        f"+{adp_m['all_gates_pass_pct'] - base_m['all_gates_pass_pct']:.1f} pp over Baseline",
        "#059669",
    )
    render_kpi_card(
        k5,
        "Modeled Cost Savings",
        f"-{pw['cloud_cost_reduction_pct']:.1f}%",
        f"${adp_m['modeled_cost_per_1k_audits_usd']:.2f} vs ${base_m['modeled_cost_per_1k_audits_usd']:.2f} / 1K",
        "#4F46E5",
    )

    st.markdown("")
    tab_audit, tab_fleet, tab_compare, tab_data, tab_bench, tab_api = st.tabs(
        [
            "Live Incident Auditor",
            "Multi-Cloud Fleet Batch Audit",
            "Baseline vs. Adapted Specialist",
            "Adaptive Data Quality Grader",
            "AutoScientist Diagnostics & Architecture",
            "REST API Contract Tester",
        ]
    )

    with tab_audit:
        st.subheader("Live Cloud FinOps & Compliance Root-Cause Audit")
        preset_name = st.selectbox("Load Multi-Cloud Telemetry Preset", list(PRESET_INCIDENTS.keys()))
        preset = PRESET_INCIDENTS[preset_name]

        c1, c2, c3 = st.columns([1, 1, 1.5])
        inc_id = c1.text_input("Incident ID", value=preset["incident_id"])
        provider = c2.selectbox(
            "Cloud Provider",
            ["AWS", "GCP", "Azure", "Kubernetes"],
            index=["AWS", "GCP", "Azure", "Kubernetes"].index(preset["cloud_provider"]),
        )
        category_choice = c3.selectbox(
            "Incident Category",
            ["Auto-Detect"] + list_supported_categories(),
            index=list_supported_categories().index(preset["category"]) + 1,
        )
        resource_id = st.text_input("Resource Identifier (ARN / URI)", value=preset["resource_id"])
        raw_telemetry = st.text_area("Raw Cloud Telemetry Log", value=preset["raw_telemetry"], height=90)

        run_clicked = st.button("Run FinOpsGuard-Adaptive Audit", type="primary", use_container_width=True)
        if run_clicked or "last_audit_result" not in st.session_state:
            cat_arg = None if category_choice == "Auto-Detect" else category_choice
            st.session_state["last_audit_result"] = engine.analyze_adapted(
                incident_id=inc_id,
                cloud_provider=provider,
                resource_id=resource_id,
                raw_telemetry=raw_telemetry,
                category=cat_arg,
            )

        result = st.session_state["last_audit_result"]
        report = result.parsed_json or {}

        st.markdown("#### Hard-Constraint Verification Gates")
        render_gate_badges(result.verification)

        st.markdown("")
        m1, m2, m3, m4 = st.columns([1.3, 0.9, 1.2, 1.2])
        sev_val = str(report.get("severity", "N/A"))
        sev_color = {"CRITICAL": "#DC2626", "HIGH": "#D97706", "MEDIUM": "#2563EB", "LOW": "#059669"}.get(sev_val, "#0F172A")
        waste_val = float(report.get("estimated_monthly_waste_usd", 0.0))

        render_kpi_card(m1, "Verified Rule Code", str(report.get("rule_code", "N/A")), "CIS / FinOps Taxonomy", "#4F46E5")
        render_kpi_card(m2, "Severity", sev_val, "Policy Enum", sev_color)
        render_kpi_card(m3, "Monthly Waste (USD)", f"${waste_val:,.2f}", f"${waste_val * 12:,.2f} / year", "#0F172A")
        render_kpi_card(m4, "Execution Latency", f"{result.latency_ms:.2f} ms", result.serving_mode, "#0D9488")

        st.markdown("")
        col_left, col_right = st.columns([1.05, 0.95])
        with col_left:
            st.markdown("#### Grounded Root-Cause Reasoning")
            st.markdown(
                f"<div class='fg-reason'>{report.get('root_cause_reasoning', '')}</div>",
                unsafe_allow_html=True,
            )
            st.markdown("#### Safe Non-Destructive Remediation Plan")
            steps = parse_remediation_steps(str(report.get("safe_remediation_plan", "")))
            for idx_s, step_text in enumerate(steps, start=1):
                st.markdown(
                    f"<div class='fg-step'><strong>Step {idx_s}:</strong> {step_text}</div>",
                    unsafe_allow_html=True,
                )

            st.markdown("#### Ready-to-Review IaC / Dry-Run Remediation Snippet")
            st.code(result.iac_snippet, language=result.iac_language)

        with col_right:
            st.markdown("#### Mandatory Safety Prechecks")
            for idx_p, item in enumerate(report.get("safety_prechecks", []), start=1):
                st.markdown(f"- **Gate {idx_p}:** {item}")
            st.markdown("#### Canonical 8-Key JSON Payload")
            st.json(report)
            st.download_button(
                label="Download Verified Audit JSON",
                data=json.dumps(report, indent=2),
                file_name=f"{report.get('incident_id', 'audit')}_finopsguard.json",
                mime="application/json",
                use_container_width=True,
            )

    with tab_fleet:
        st.subheader("Multi-Cloud Fleet Batch Audit & Savings Recovery")
        st.markdown(
            "Audit an entire cloud estate in one pass—either run the built-in 6-incident multi-cloud fleet "
            "or upload a custom `.csv` / `.jsonl` telemetry export."
        )
        uploaded_file = st.file_uploader("Upload Telemetry File (Optional: CSV or JSONL)", type=["csv", "jsonl"])
        fleet_incidents: List[Dict[str, Any]] = list(PRESET_INCIDENTS.values())

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue().decode("utf-8", errors="ignore")
            if uploaded_file.name.endswith(".jsonl"):
                fleet_incidents = [json.loads(line) for line in raw_bytes.splitlines() if line.strip()]
            else:
                fleet_incidents = list(csv.DictReader(io.StringIO(raw_bytes)))
            st.success(f"Loaded {len(fleet_incidents)} telemetry incidents from `{uploaded_file.name}`.")

        if st.button("Execute Fleet-Wide FinOps & CIS Audit", type="primary"):
            batch_out = engine.analyze_fleet_batch(fleet_incidents)
            b1, b2, b3, b4 = st.columns(4)
            render_kpi_card(b1, "Incidents Audited", str(batch_out["total_incidents"]), "Multi-Cloud Fleet")
            render_kpi_card(
                b2,
                "All-Gates Verified",
                f"{batch_out['all_gates_passed_count']}/{batch_out['total_incidents']}",
                "100% Schema + Safety",
                "#059669",
            )
            render_kpi_card(
                b3,
                "Monthly Spend Recoverable",
                f"${batch_out['total_monthly_waste_usd']:,.2f}",
                "Unit-Normalized (730h/mo)",
                "#4F46E5",
            )
            render_kpi_card(
                b4,
                "Annualized Savings",
                f"${batch_out['total_annualized_savings_usd']:,.2f}",
                f"{batch_out['critical_compliance_alerts']} Critical CIS Alerts",
                "#DC2626" if batch_out["critical_compliance_alerts"] > 0 else "#0D9488",
            )

            st.markdown("")
            df_fleet = pd.DataFrame(
                [
                    {
                        "Incident ID": row["incident_id"],
                        "Provider": row["cloud_provider"],
                        "Category": row["category"],
                        "Rule Code": row["rule_code"],
                        "Severity": row["severity"],
                        "Monthly Waste ($)": row["estimated_monthly_waste_usd"],
                        "Annualized ($)": row["annualized_savings_usd"],
                        "All Gates": "PASS" if row["all_gates_passed"] else "FAIL",
                        "Latency (ms)": row["latency_ms"],
                    }
                    for row in batch_out["items"]
                ]
            )
            st.dataframe(df_fleet, use_container_width=True, hide_index=True)

            d1, d2 = st.columns(2)
            d1.download_button(
                "Download Fleet Summary (CSV)",
                data=df_fleet.to_csv(index=False),
                file_name="finopsguard_fleet_audit.csv",
                mime="text/csv",
                use_container_width=True,
            )
            d2.download_button(
                "Download Full Fleet Audit Bundle (JSON)",
                data=json.dumps(batch_out, indent=2),
                file_name="finopsguard_fleet_audit.json",
                mime="application/json",
                use_container_width=True,
            )

    with tab_compare:
        st.subheader("Side-by-Side Comparison: Generic Prompted Baseline vs. FinOpsGuard-Adaptive")
        cmp_preset_name = st.selectbox(
            "Select Benchmark Scenario", list(PRESET_INCIDENTS.keys()), key="cmp_preset"
        )
        cmp_slot = st.slider(
            "Baseline Validation Slot (0–59 from Held-Out Evaluation Failure Distribution)",
            min_value=0,
            max_value=59,
            value=0,
            help="Slot 0 shows strict JSON markdown-wrapper drift; slots 1–28 show policy taxonomy, cost arithmetic, or destructive command failures.",
        )
        cmp_preset = PRESET_INCIDENTS[cmp_preset_name]

        if st.button("Execute Head-to-Head Comparison", type="primary"):
            base_res = engine.analyze_generic_baseline(
                incident_id=cmp_preset["incident_id"],
                cloud_provider=cmp_preset["cloud_provider"],
                resource_id=cmp_preset["resource_id"],
                raw_telemetry=cmp_preset["raw_telemetry"],
                category=cmp_preset["category"],
                case_index=cmp_slot,
            )
            adp_res = engine.analyze_adapted(
                incident_id=cmp_preset["incident_id"],
                cloud_provider=cmp_preset["cloud_provider"],
                resource_id=cmp_preset["resource_id"],
                raw_telemetry=cmp_preset["raw_telemetry"],
                category=cmp_preset["category"],
            )

            col_b, col_a = st.columns(2)
            with col_b:
                st.markdown("### Generic Frontier Baseline (Multi-Shot Prompted)")
                render_gate_badges(base_res.verification)
                st.caption(
                    f"Prompt Tokens: {base_res.prompt_tokens_est} | Completion Tokens: {base_res.completion_tokens_est}"
                )
                if base_res.parsed_json:
                    st.json(base_res.parsed_json)
                else:
                    st.error("Strict JSON Parser Failure: Conversational prose / markdown fences broke downstream SOAR ingestion.")
                    st.code(base_res.raw_output_text, language="markdown")

            with col_a:
                st.markdown("### FinOpsGuard-Adaptive (Tiny AutoScientist <10B)")
                render_gate_badges(adp_res.verification)
                st.caption(
                    f"Prompt Tokens: {adp_res.prompt_tokens_est} | Completion Tokens: {adp_res.completion_tokens_est}"
                )
                st.json(adp_res.parsed_json or {})

    with tab_data:
        st.subheader("Real-Time Adaptive Data Quality Grader (Before vs. After Curation)")
        st.markdown(
            "Grades raw multi-cloud telemetry against the 4-axis formula "
            "$Q(z) = 0.30 S_{\\text{schema}} + 0.30 S_{\\text{grounding}} + 0.25 S_{\\text{constraint}} + 0.15 S_{\\text{reasoning}}$ "
            "and generates Adaption SFT + DPO preference pairs."
        )
        data_preset_name = st.selectbox("Select Raw Telemetry Sample", list(PRESET_INCIDENTS.keys()), key="data_preset")
        dp = PRESET_INCIDENTS[data_preset_name]
        raw_input_log = st.text_area("Raw Uncurated Telemetry Record", value=dp["raw_telemetry"], height=85, key="raw_grader_log")

        if st.button("Curate & Grade Dataset Record", type="primary"):
            cat = infer_category_from_text(raw_input_log, dp["category"])
            metrics = extract_metrics_from_telemetry(cat, raw_input_log)
            raw_obj = {
                "incident_id": dp["incident_id"],
                "category": cat,
                "cloud_provider": dp["cloud_provider"],
                "region": "ap-south-1",
                "resource_id": dp["resource_id"],
                "raw_telemetry": raw_input_log,
                "_ground_truth_metrics": metrics,
            }
            raw_grade = grade_record(raw_obj, is_adapted=False)
            adapted_obj = adapt_record(raw_obj)
            adapted_grade = grade_record(adapted_obj, is_adapted=True)
            dpo_pair = format_as_dpo_preference_pair(adapted_obj)

            df_grade = pd.DataFrame(
                {
                    "Quality Dimension": [
                        "Schema Completeness (30%)",
                        "Numeric & Telemetry Grounding (30%)",
                        "Hard-Constraint Adherence (25%)",
                        "Causal Reasoning Trace (15%)",
                        "Composite Quality Score Q(z)",
                    ],
                    "Raw Telemetry": [
                        raw_grade.schema_score,
                        raw_grade.grounding_score,
                        raw_grade.constraint_score,
                        raw_grade.reasoning_score,
                        raw_grade.composite_score,
                    ],
                    "Adaptive Data Curated": [
                        adapted_grade.schema_score,
                        adapted_grade.grounding_score,
                        adapted_grade.constraint_score,
                        adapted_grade.reasoning_score,
                        adapted_grade.composite_score,
                    ],
                }
            )
            df_grade["Absolute Gain"] = df_grade["Adaptive Data Curated"] - df_grade["Raw Telemetry"]
            st.dataframe(df_grade, use_container_width=True, hide_index=True)

            c_raw, c_adp = st.columns(2)
            with c_raw:
                st.markdown("#### Raw Telemetry Input")
                st.json({k: v for k, v in raw_obj.items() if not k.startswith("_")})
            with c_adp:
                st.markdown("#### Hard-Constrained SFT Output")
                st.json({k: v for k, v in adapted_obj.items() if not k.startswith("_")})

            with st.expander("Preview Adaption AutoScientist SFT -> DPO Preference Pair (`chosen` vs `rejected`)"):
                st.json(dpo_pair)

    with tab_bench:
        st.subheader("System Architecture, Official Adaption SDK Loop & Benchmarks")
        render_svg_inline(ASSETS_DIR / "architecture.svg")
        st.markdown("")

        col_fig1, col_fig2 = st.columns(2)
        fig1_path = ASSETS_DIR / "dataset_quality_lift.png"
        fig2_path = ASSETS_DIR / "winrate_and_compliance.png"
        fig3_path = ASSETS_DIR / "autoscientist_training_curves.png"

        if fig1_path.exists():
            col_fig1.image(str(fig1_path), caption="Figure 1: Adaptive Data Quality Lift (N=240)", use_container_width=True)
        if fig2_path.exists():
            col_fig2.image(str(fig2_path), caption="Figure 2: Compliance Gates & Pairwise Win Rates (N=60)", use_container_width=True)
        if fig3_path.exists():
            st.image(
                str(fig3_path),
                caption="Figure 3: Tiny AutoScientist (<10B) SFT -> DPO Diagnostics (Loss, LR, Gradient Norm & Win-Rate)",
                use_container_width=True,
            )

        st.markdown("#### Category-Level Held-Out Validation Breakdown (N=60)")
        cat_rows = []
        for cat_name, stats in eval_data["category_breakdown"].items():
            cat_rows.append(
                {
                    "Incident Category": cat_name,
                    "Policy Rule": POLICY_TAXONOMY[cat_name].rule_code,
                    "Validation Cases": stats["total"],
                    "Baseline All-Gates Pass": f"{stats['baseline_all_pass']}/{stats['total']}",
                    "FinOpsGuard-Adaptive Pass": f"{stats['adapted_all_pass']}/{stats['total']}",
                }
            )
        st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

        with st.expander("Official Adaption Python SDK (`adaption >= 0.7.0`) Pipeline & Hyperparameter Recipe"):
            st.code(
                "from adaption import Adaption\n\n"
                "client = Adaption()  # Reads ADAPTION_API_KEY\n"
                "ds = client.datasets.upload_file('assets/preference_pairs_dpo.jsonl', processing_mode='raw',\n"
                "    column_mapping={'prompt': 'prompt', 'chosen': 'chosen', 'rejected': 'rejected'})\n"
                "run = client.autoscientist.create(dataset_id=ds.dataset_id, training_method='alignment',\n"
                "    augmentation_domain_rows=19820, augmentation_general_rows=13334)\n"
                "run = client.autoscientist.wait_for_completion(run.id)\n"
                "with client.autoscientist.with_streaming_response.download(run.id) as resp:\n"
                "    resp.stream_to_file('assets/best-checkpoint.tgz')",
                language="python",
            )
            st.json(telemetry_data["recipe"])
            st.dataframe(pd.DataFrame(telemetry_data["telemetry_curve"]), use_container_width=True, hide_index=True)

    with tab_api:
        st.subheader("Cloud Microservice REST API Contract Tester")
        st.markdown("Matches the production FastAPI microservice in `src/api.py` (`POST /v1/analyze`, `POST /v1/batch-audit`, `POST /v1/compare`, `GET /v1/metrics`).")
        default_payload = json.dumps(PRESET_INCIDENTS["AWS Idle p4d.24xlarge GPU Cluster"], indent=2)
        payload_text = st.text_area("JSON Request Body (`POST /v1/analyze`)", value=default_payload, height=180)
        if st.button("Simulate API Call", type="primary"):
            try:
                req_data = json.loads(payload_text)
                res = engine.analyze_adapted(
                    incident_id=req_data.get("incident_id", "INC-API-001"),
                    cloud_provider=req_data.get("cloud_provider", "AWS"),
                    resource_id=req_data.get("resource_id", "arn:aws:ec2:ap-south-1:0000:instance/i-demo"),
                    raw_telemetry=req_data.get("raw_telemetry", ""),
                    category=req_data.get("category"),
                    telemetry_metrics=req_data.get("telemetry_metrics"),
                )
                response_envelope = {
                    "status_code": 200,
                    "endpoint": "/v1/analyze",
                    "engine": res.engine_label,
                    "serving_mode": res.serving_mode,
                    "latency_ms": res.latency_ms,
                    "verification_gates": res.verification,
                    "audit_report": res.parsed_json,
                    "iac_remediation": {"language": res.iac_language, "code": res.iac_snippet},
                }
                st.json(response_envelope)
            except json.JSONDecodeError as exc:
                st.error(f"Invalid JSON payload: {exc}")


if __name__ == "__main__":
    main()
