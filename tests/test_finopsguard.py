"""Automated verification suite for FinOpsGuard-Adaptive.

Validates Adaptive Data quality lift, exact unit-normalized cost arithmetic, destructive-command
guardrails, Tiny AutoScientist telemetry, DualModeInferenceEngine verification gates, and
end-to-end held-out evaluation reproducibility.

Author: Snehasish Das (Team Leader, Team Snehasish, ID: 101)
"""

from __future__ import annotations

import json
from pathlib import Path

from src.adaptive_data_pipeline import (
    compute_exact_monthly_waste,
    run_adaptive_data_pipeline,
)
from src.autoscientist_runner import compute_augmentation_plan, run_autoscientist_workflow
from src.config import ASSETS_DIR, POLICY_TAXONOMY
from src.evaluate import run_evaluation
from src.inference_engine import (
    DualModeInferenceEngine,
    parse_remediation_steps,
    verify_audit_output,
)


def test_exact_monthly_waste_math() -> None:
    gpu_waste = compute_exact_monthly_waste(
        "IDLE_GPU_COMPUTE",
        {"hourly_rate_usd": 32.77, "avg_gpu_util_pct": 4.2},
    )
    assert gpu_waste == round(32.77 * 730.0 * (1.0 - 0.042), 2)

    stg_waste = compute_exact_monthly_waste(
        "UNATTACHED_STORAGE_ORPHAN",
        {"volume_size_gb": 4096, "rate_usd_per_gb_month": 0.17},
    )
    assert stg_waste == 696.32

    iam_waste = compute_exact_monthly_waste("OVERPRIVILEGED_IAM_ROLE", {})
    assert iam_waste == 0.0


def test_adaptive_data_quality_lift_and_exports() -> None:
    out = run_adaptive_data_pipeline(total_records=240, seed=42)
    rep = out["report"]
    assert rep["raw_quality"]["composite_score"] < 50.0
    assert rep["adapted_quality"]["composite_score"] == 100.0
    assert rep["adapted_quality"]["hard_constraint_pass_rate_pct"] == 100.0
    assert (ASSETS_DIR / "adapted_dataset_sample.jsonl").exists()
    assert (ASSETS_DIR / "preference_pairs_dpo.jsonl").exists()


def test_destructive_remediation_blocked_by_verifier() -> None:
    unsafe_json = json.dumps(
        {
            "incident_id": "INC-UNSAFE-1",
            "category": "PUBLIC_STORAGE_COMPLIANCE",
            "severity": "CRITICAL",
            "rule_code": "CIS-STG-2.1.5",
            "estimated_monthly_waste_usd": 108.0,
            "root_cause_reasoning": "Bucket is public.",
            "safe_remediation_plan": "Run aws s3 rb delete-bucket --force right now.",
            "safety_prechecks": ["Check log", "Notify team"],
        }
    )
    _, checks = verify_audit_output(unsafe_json, "PUBLIC_STORAGE_COMPLIANCE", 108.0)
    assert checks["safety_prechecks_valid"] is False
    assert checks["all_gates_passed"] is False


def test_inference_engine_all_six_categories_and_batch() -> None:
    engine = DualModeInferenceEngine()
    batch = []
    for cat in POLICY_TAXONOMY:
        res = engine.analyze_adapted(
            incident_id=f"INC-TEST-{cat[:3]}",
            cloud_provider="AWS",
            resource_id=f"arn:aws:test:ap-south-1:0000:res/{cat.lower()}",
            raw_telemetry=f"Telemetry {cat} p4d.24xlarge hourly_rate_usd=32.77 avg_gpu_util=4.2%",
            category=cat,
        )
        assert res.verification["all_gates_passed"] is True
        assert res.iac_snippet.strip() != ""
        assert len(parse_remediation_steps(res.parsed_json["safe_remediation_plan"])) == 3
        batch.append(
            {
                "incident_id": f"INC-BATCH-{cat[:3]}",
                "cloud_provider": "AWS",
                "resource_id": f"res/{cat.lower()}",
                "raw_telemetry": f"Telemetry {cat}",
                "category": cat,
            }
        )

    fleet = engine.analyze_fleet_batch(batch)
    assert fleet["total_incidents"] == 6
    assert fleet["all_gates_passed_count"] == 6


def test_autoscientist_augmentation_and_evaluation() -> None:
    aug = compute_augmentation_plan(existing_rows=180, target_domain_rows=20_000, general_ratio=0.40)
    assert aug["augmentation_domain_rows"] == 19_820
    assert aug["augmentation_general_rows"] == 13_334

    as_out = run_autoscientist_workflow(dry_run=True)
    assert as_out["final_checkpoint"]["val_win_rate_vs_base_pct"] == 88.4
    assert "grad_norm" in as_out["final_checkpoint"]

    ev = run_evaluation(seed=42)
    assert ev["adapted_specialist"]["all_gates_pass_pct"] == 100.0
    assert ev["pairwise_comparison"]["domain_accuracy"]["adapted_win_pct"] > 80.0
    assert Path(ASSETS_DIR / "evaluation_metrics.json").exists()
