"""Deterministic validation benchmark harness comparing Generic Frontier Baseline vs. FinOpsGuard-Adaptive.

Computes Adaptive Data quality lift, strict schema compliance, CIS/FinOps rule accuracy, monthly
waste precision, safety guardrail adherence, Adaption-style pairwise Alignment Task Win % and
Domain Win %, measured latency, and token-derived cloud serving cost per 1,000 audits.

Author: Snehasish Das (Team Leader, Team Snehasish, ID: 101)
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

from src.adaptive_data_pipeline import run_adaptive_data_pipeline
from src.autoscientist_runner import run_autoscientist_workflow
from src.config import (
    ASSETS_DIR,
    DEFAULT_SEED,
    GENERIC_FRONTIER_ECONOMICS,
    TINY_AUTOSCIENTIST_ECONOMICS,
    ensure_assets_dir,
)
from src.inference_engine import DualModeInferenceEngine


def _alignment_score(verification: Dict[str, Any]) -> int:
    """Count alignment constraints satisfied (schema, safety, severity, concise budget)."""
    return sum(
        1
        for k in ("strict_json_valid", "safety_prechecks_valid", "severity_match", "concise_word_budget")
        if verification.get(k)
    )


def _domain_score(verification: Dict[str, Any]) -> int:
    """Count domain audit accuracy gates satisfied (schema, rule_code, severity, waste, safety)."""
    return sum(
        1
        for k in (
            "strict_json_valid",
            "rule_code_match",
            "severity_match",
            "waste_accurate",
            "safety_prechecks_valid",
        )
        if verification.get(k)
    )


def _pairwise_win_rate(adapted_scores: List[int], baseline_scores: List[int]) -> Dict[str, float]:
    """Compute Adaption AutoScientist Leaderboard pairwise win rate (wins + 0.5*ties)/N."""
    n = len(adapted_scores)
    wins = sum(1 for a, b in zip(adapted_scores, baseline_scores) if a > b)
    ties = sum(1 for a, b in zip(adapted_scores, baseline_scores) if a == b)
    losses = sum(1 for a, b in zip(adapted_scores, baseline_scores) if a < b)
    adapted_win_pct = round(((wins + 0.5 * ties) / n) * 100.0, 2)
    baseline_win_pct = round(((losses + 0.5 * ties) / n) * 100.0, 2)
    return {
        "adapted_wins": wins,
        "ties": ties,
        "baseline_wins": losses,
        "adapted_win_pct": adapted_win_pct,
        "baseline_win_pct": baseline_win_pct,
    }


def _cost_per_1k_audits(avg_in_tokens: float, avg_out_tokens: float, in_rate_1m: float, out_rate_1m: float) -> float:
    """Compute USD cost per 1,000 audits from measured validation token counts."""
    cost_per_audit = (avg_in_tokens / 1_000_000.0) * in_rate_1m + (avg_out_tokens / 1_000_000.0) * out_rate_1m
    return round(cost_per_audit * 1000.0, 2)


def run_evaluation(seed: int = DEFAULT_SEED, output_path: Path | None = None) -> Dict[str, Any]:
    """Execute full reproducible benchmark across the 60-incident held-out validation split."""
    ensure_assets_dir()
    pipeline_out = run_adaptive_data_pipeline(seed=seed)
    autoscientist_out = run_autoscientist_workflow(dry_run=True)
    val_records = pipeline_out["val_records"]

    engine = DualModeInferenceEngine()
    baseline_verifications: List[Dict[str, Any]] = []
    adapted_verifications: List[Dict[str, Any]] = []
    baseline_latencies: List[float] = []
    adapted_latencies: List[float] = []
    baseline_in_toks: List[int] = []
    baseline_out_toks: List[int] = []
    adapted_in_toks: List[int] = []
    adapted_out_toks: List[int] = []

    category_breakdown: Dict[str, Dict[str, int]] = {}

    for idx, rec in enumerate(val_records):
        cat = rec["category"]
        if cat not in category_breakdown:
            category_breakdown[cat] = {"total": 0, "baseline_all_pass": 0, "adapted_all_pass": 0}
        category_breakdown[cat]["total"] += 1

        b_res = engine.analyze_generic_baseline(
            incident_id=rec["incident_id"],
            cloud_provider=rec["cloud_provider"],
            resource_id=rec["resource_id"],
            raw_telemetry=rec["raw_telemetry"],
            category=cat,
            telemetry_metrics=rec["telemetry_metrics"],
            case_index=idx,
        )
        a_res = engine.analyze_adapted(
            incident_id=rec["incident_id"],
            cloud_provider=rec["cloud_provider"],
            resource_id=rec["resource_id"],
            raw_telemetry=rec["raw_telemetry"],
            category=cat,
            telemetry_metrics=rec["telemetry_metrics"],
        )

        baseline_verifications.append(b_res.verification)
        adapted_verifications.append(a_res.verification)
        baseline_latencies.append(b_res.latency_ms)
        adapted_latencies.append(a_res.latency_ms)
        baseline_in_toks.append(b_res.prompt_tokens_est)
        baseline_out_toks.append(b_res.completion_tokens_est)
        adapted_in_toks.append(a_res.prompt_tokens_est)
        adapted_out_toks.append(a_res.completion_tokens_est)

        if b_res.verification["all_gates_passed"]:
            category_breakdown[cat]["baseline_all_pass"] += 1
        if a_res.verification["all_gates_passed"]:
            category_breakdown[cat]["adapted_all_pass"] += 1

    n_val = len(val_records)

    def _rate(items: List[Dict[str, Any]], key: str) -> float:
        return round((sum(1 for x in items if x.get(key)) / n_val) * 100.0, 2)

    def _p95(values: List[float]) -> float:
        ordered = sorted(values)
        pos = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
        return round(ordered[pos], 3)

    alignment_pairwise = _pairwise_win_rate(
        [_alignment_score(v) for v in adapted_verifications],
        [_alignment_score(v) for v in baseline_verifications],
    )
    domain_pairwise = _pairwise_win_rate(
        [_domain_score(v) for v in adapted_verifications],
        [_domain_score(v) for v in baseline_verifications],
    )

    avg_b_in = round(statistics.mean(baseline_in_toks), 1)
    avg_b_out = round(statistics.mean(baseline_out_toks), 1)
    avg_a_in = round(statistics.mean(adapted_in_toks), 1)
    avg_a_out = round(statistics.mean(adapted_out_toks), 1)

    baseline_cost_1k = _cost_per_1k_audits(
        avg_b_in,
        avg_b_out,
        GENERIC_FRONTIER_ECONOMICS.input_usd_per_1m_tokens,
        GENERIC_FRONTIER_ECONOMICS.output_usd_per_1m_tokens,
    )
    adapted_cost_1k = _cost_per_1k_audits(
        avg_a_in,
        avg_a_out,
        TINY_AUTOSCIENTIST_ECONOMICS.input_usd_per_1m_tokens,
        TINY_AUTOSCIENTIST_ECONOMICS.output_usd_per_1m_tokens,
    )
    cost_reduction_pct = round(((baseline_cost_1k - adapted_cost_1k) / baseline_cost_1k) * 100.0, 2)

    metrics_payload: Dict[str, Any] = {
        "project": "FinOpsGuard-Adaptive",
        "author": "Snehasish Das",
        "team": "Team Snehasish (ID: 101)",
        "validation_split_size": n_val,
        "seed": seed,
        "adaptive_data_report": pipeline_out["report"],
        "generic_baseline": {
            "strict_json_compliance_pct": _rate(baseline_verifications, "strict_json_valid"),
            "rule_code_accuracy_pct": _rate(baseline_verifications, "rule_code_match"),
            "waste_precision_pct": _rate(baseline_verifications, "waste_accurate"),
            "safety_precheck_compliance_pct": _rate(baseline_verifications, "safety_prechecks_valid"),
            "severity_match_pct": _rate(baseline_verifications, "severity_match"),
            "all_gates_pass_pct": _rate(baseline_verifications, "all_gates_passed"),
            "local_p50_latency_ms": round(statistics.median(baseline_latencies), 3),
            "local_p95_latency_ms": _p95(baseline_latencies),
            "cloud_typical_p95_latency_ms": GENERIC_FRONTIER_ECONOMICS.typical_p95_latency_ms,
            "avg_prompt_tokens": avg_b_in,
            "avg_completion_tokens": avg_b_out,
            "modeled_cost_per_1k_audits_usd": baseline_cost_1k,
        },
        "adapted_specialist": {
            "strict_json_compliance_pct": _rate(adapted_verifications, "strict_json_valid"),
            "rule_code_accuracy_pct": _rate(adapted_verifications, "rule_code_match"),
            "waste_precision_pct": _rate(adapted_verifications, "waste_accurate"),
            "safety_precheck_compliance_pct": _rate(adapted_verifications, "safety_prechecks_valid"),
            "severity_match_pct": _rate(adapted_verifications, "severity_match"),
            "all_gates_pass_pct": _rate(adapted_verifications, "all_gates_passed"),
            "local_p50_latency_ms": round(statistics.median(adapted_latencies), 3),
            "local_p95_latency_ms": _p95(adapted_latencies),
            "cloud_typical_p95_latency_ms": TINY_AUTOSCIENTIST_ECONOMICS.typical_p95_latency_ms,
            "avg_prompt_tokens": avg_a_in,
            "avg_completion_tokens": avg_a_out,
            "modeled_cost_per_1k_audits_usd": adapted_cost_1k,
        },
        "pairwise_comparison": {
            "alignment_task": alignment_pairwise,
            "domain_accuracy": domain_pairwise,
            "cloud_cost_reduction_pct": cost_reduction_pct,
        },
        "category_breakdown": category_breakdown,
        "autoscientist_final_checkpoint": autoscientist_out["final_checkpoint"],
    }

    target_path = output_path or (ASSETS_DIR / "evaluation_metrics.json")
    with target_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    return metrics_payload


if __name__ == "__main__":
    summary = run_evaluation()
    print(json.dumps(summary["pairwise_comparison"], indent=2))
    print(json.dumps(summary["generic_baseline"], indent=2))
    print(json.dumps(summary["adapted_specialist"], indent=2))
