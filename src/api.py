"""Production FastAPI microservice exposing FinOpsGuard-Adaptive auditing and benchmark endpoints.

Author: Snehasish Das (Team Leader, Team Snehasish, ID: 101)
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import __version__
from src.config import ASSETS_DIR, POLICY_TAXONOMY, get_cloud_config
from src.evaluate import run_evaluation
from src.inference_engine import DualModeInferenceEngine

app = FastAPI(
    title="FinOpsGuard-Adaptive Cloud API",
    description=(
        "Autonomous Cloud FinOps & CIS Compliance Auditing API powered by Hard-Constrained "
        "Adaptive Data and Tiny AutoScientist (<10B) SFT -> DPO alignment. "
        "Author: Snehasish Das (Team Snehasish, ID: 101)."
    ),
    version=__version__,
)

engine = DualModeInferenceEngine()


class AuditRequest(BaseModel):
    """Pydantic v2 contract for incoming cloud telemetry audit payloads."""

    incident_id: str = Field(default="INC-CLOUD-9041", min_length=3, max_length=64)
    cloud_provider: str = Field(default="AWS", min_length=2, max_length=32)
    resource_id: str = Field(
        default="arn:aws:ec2:ap-south-1:492019283741:instance/i-0a9f84b2c1d7e6012",
        min_length=4,
        max_length=256,
    )
    raw_telemetry: str = Field(
        default="p4d.24xlarge running 96h at 4.2% avg GPU utilization; hourly_rate_usd=32.77; env=staging",
        min_length=10,
        max_length=4000,
    )
    category: Optional[str] = Field(
        default=None,
        description=f"Optional category enum: {', '.join(POLICY_TAXONOMY.keys())}",
    )
    telemetry_metrics: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional structured telemetry metrics dictionary.",
    )


class BatchAuditRequest(BaseModel):
    """Batch request contract for multi-cloud fleet FinOps & CIS auditing."""

    incidents: List[AuditRequest] = Field(..., min_length=1, max_length=100)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Return service health, active inference mode, and supported policy rules."""
    cfg = get_cloud_config()
    return {
        "status": "healthy",
        "service": "FinOpsGuard-Adaptive",
        "version": __version__,
        "author": "Snehasish Das",
        "team": "Team Snehasish (ID: 101)",
        "live_adaption_endpoint_active": cfg.is_live_inference_enabled,
        "supported_categories": list(POLICY_TAXONOMY.keys()),
    }


@app.post("/v1/analyze")
def analyze_incident(req: AuditRequest) -> Dict[str, Any]:
    """Audit a cloud incident using the FinOpsGuard-Adaptive specialist engine."""
    if req.category and req.category not in POLICY_TAXONOMY:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported category '{req.category}'. Allowed: {list(POLICY_TAXONOMY.keys())}",
        )

    res = engine.analyze_adapted(
        incident_id=req.incident_id,
        cloud_provider=req.cloud_provider,
        resource_id=req.resource_id,
        raw_telemetry=req.raw_telemetry,
        category=req.category,
        telemetry_metrics=req.telemetry_metrics,
    )
    return {
        "engine": res.engine_label,
        "serving_mode": res.serving_mode,
        "latency_ms": res.latency_ms,
        "tokens": {
            "prompt_est": res.prompt_tokens_est,
            "completion_est": res.completion_tokens_est,
        },
        "verification_gates": res.verification,
        "audit_report": res.parsed_json,
        "iac_remediation": {"language": res.iac_language, "code": res.iac_snippet},
        "raw_output": res.raw_output_text,
    }


@app.post("/v1/batch-audit")
def batch_audit_fleet(req: BatchAuditRequest) -> Dict[str, Any]:
    """Audit a fleet of multi-cloud incidents and aggregate recovered monthly/annualized spend."""
    payload = [item.model_dump() for item in req.incidents]
    return engine.analyze_fleet_batch(payload)


@app.post("/v1/compare")
def compare_baseline_vs_adapted(req: AuditRequest) -> Dict[str, Any]:
    """Run head-to-head comparison between Generic Frontier Baseline and FinOpsGuard-Adaptive."""
    if req.category and req.category not in POLICY_TAXONOMY:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported category '{req.category}'. Allowed: {list(POLICY_TAXONOMY.keys())}",
        )

    baseline = engine.analyze_generic_baseline(
        incident_id=req.incident_id,
        cloud_provider=req.cloud_provider,
        resource_id=req.resource_id,
        raw_telemetry=req.raw_telemetry,
        category=req.category,
        telemetry_metrics=req.telemetry_metrics,
    )
    adapted = engine.analyze_adapted(
        incident_id=req.incident_id,
        cloud_provider=req.cloud_provider,
        resource_id=req.resource_id,
        raw_telemetry=req.raw_telemetry,
        category=req.category,
        telemetry_metrics=req.telemetry_metrics,
    )
    return {
        "incident_id": req.incident_id,
        "generic_baseline": {
            "engine": baseline.engine_label,
            "serving_mode": baseline.serving_mode,
            "latency_ms": baseline.latency_ms,
            "prompt_tokens_est": baseline.prompt_tokens_est,
            "completion_tokens_est": baseline.completion_tokens_est,
            "verification_gates": baseline.verification,
            "parsed_json": baseline.parsed_json,
            "raw_output": baseline.raw_output_text,
        },
        "adapted_specialist": {
            "engine": adapted.engine_label,
            "serving_mode": adapted.serving_mode,
            "latency_ms": adapted.latency_ms,
            "prompt_tokens_est": adapted.prompt_tokens_est,
            "completion_tokens_est": adapted.completion_tokens_est,
            "verification_gates": adapted.verification,
            "parsed_json": adapted.parsed_json,
            "raw_output": adapted.raw_output_text,
        },
    }


@app.get("/v1/metrics")
def get_benchmark_metrics() -> Dict[str, Any]:
    """Return latest reproducible validation benchmark results (computes on demand if missing)."""
    metrics_path = ASSETS_DIR / "evaluation_metrics.json"
    if not metrics_path.exists():
        return run_evaluation()
    with metrics_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
