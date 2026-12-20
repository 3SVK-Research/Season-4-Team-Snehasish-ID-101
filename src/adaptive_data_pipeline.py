"""Adaptive Data curation, hard-constraint steering, IaC synthesis, and quantitative quality grading engine.

Transforms raw heterogeneous multi-cloud telemetry exports into:
1. Verified Chat-SFT JSONL (/assets/adapted_dataset_sample.jsonl) for Adaption instruction fine-tuning.
2. Preference-Pair JSONL (/assets/preference_pairs_dpo.jsonl) with (prompt, chosen, rejected) tuples for
   Adaption Labs AutoScientist `training_method="alignment"` (SFT -> DPO) runs.

Author: Snehasish Das (Team Leader, Team Snehasish, ID: 101)
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import (
    ASSETS_DIR,
    CANONICAL_SFT_KEYS,
    DEFAULT_SEED,
    FORBIDDEN_DESTRUCTIVE_PATTERNS,
    HOURS_PER_MONTH,
    POLICY_TAXONOMY,
    TOTAL_CORPUS_SIZE,
    TRAIN_SPLIT_SIZE,
    VALID_RULE_CODES,
    VALID_SEVERITIES,
    ensure_assets_dir,
)

CLOUD_PROVIDERS: Tuple[str, ...] = ("AWS", "GCP", "Azure", "Kubernetes")
REGIONS: Dict[str, Tuple[str, ...]] = {
    "AWS": ("ap-south-1", "us-east-1", "eu-west-1"),
    "GCP": ("asia-south1", "us-central1", "europe-west4"),
    "Azure": ("centralindia", "eastus2", "westeurope"),
    "Kubernetes": ("prod-eks-ap-south-1", "staging-gke-us-central1", "prod-aks-centralindia"),
}
GPU_TYPES: Tuple[Tuple[str, float], ...] = (
    ("p4d.24xlarge", 32.77),
    ("g5.12xlarge", 5.67),
    ("a2-highgpu-4g", 14.69),
    ("Standard_NC24ads_A100_v4", 11.02),
)


@dataclass
class QualityGrade:
    """Four-dimension quality breakdown matching the composite grading formulation."""

    schema_score: float
    grounding_score: float
    constraint_score: float
    reasoning_score: float
    composite_score: float
    passes_hard_constraints: bool


def compute_exact_monthly_waste(category: str, metrics: Dict[str, Any]) -> float:
    """Compute exact unit-normalized monthly cloud waste in USD from canonical telemetry metrics."""
    if category == "IDLE_GPU_COMPUTE":
        hourly_rate = float(metrics["hourly_rate_usd"])
        idle_ratio = max(0.0, 1.0 - float(metrics["avg_gpu_util_pct"]) / 100.0)
        return round(hourly_rate * HOURS_PER_MONTH * idle_ratio, 2)

    if category == "UNATTACHED_STORAGE_ORPHAN":
        size_gb = float(metrics["volume_size_gb"])
        rate_per_gb = float(metrics["rate_usd_per_gb_month"])
        return round(size_gb * rate_per_gb, 2)

    if category == "CROSS_AZ_EGRESS_ANOMALY":
        egress_gb = float(metrics["monthly_egress_gb"])
        rate_per_gb = float(metrics["egress_rate_usd_per_gb"])
        nat_processing_rate = float(metrics.get("nat_rate_usd_per_gb", 0.045))
        return round(egress_gb * (rate_per_gb + nat_processing_rate), 2)

    if category == "OVERPROVISIONED_K8S_WORKLOAD":
        replicas = int(metrics["replicas"])
        excess_vcpu = max(0.0, float(metrics["requested_vcpu"]) - float(metrics["p95_vcpu"]) * 1.25)
        excess_mem_gb = max(0.0, float(metrics["requested_mem_gb"]) - float(metrics["p95_mem_gb"]) * 1.25)
        vcpu_monthly = float(metrics.get("vcpu_month_usd", 31.50))
        mem_monthly = float(metrics.get("mem_gb_month_usd", 3.45))
        return round(replicas * (excess_vcpu * vcpu_monthly + excess_mem_gb * mem_monthly), 2)

    if category == "PUBLIC_STORAGE_COMPLIANCE":
        exposed_egress_gb = float(metrics.get("public_egress_gb_month", 0.0))
        egress_rate = float(metrics.get("egress_rate_usd_per_gb", 0.09))
        return round(exposed_egress_gb * egress_rate, 2)

    if category == "OVERPRIVILEGED_IAM_ROLE":
        return 0.0

    raise ValueError(f"Unsupported incident category: {category}")


def build_safe_remediation_plan(category: str, provider: str, resource_id: str, metrics: Dict[str, Any]) -> str:
    """Generate concrete, non-destructive IaC / CLI remediation tied to the telemetry record."""
    if category == "IDLE_GPU_COMPUTE":
        return (
            f"1) Take a verified boot-volume snapshot of {resource_id}. "
            f"2) Run dry-run stop/right-size via Terraform or `aws ec2 stop-instances --instance-ids {resource_id.split('/')[-1]} --dry-run` "
            f"after confirming owner_tag clearance. "
            f"3) Migrate intermittent workloads from {metrics['instance_type']} to on-demand scheduled spot pools with auto-shutdown after 2h idle."
        )

    if category == "UNATTACHED_STORAGE_ORPHAN":
        return (
            f"1) Create an encrypted archival snapshot of {resource_id} ({metrics['volume_size_gb']} GiB {metrics['storage_tier']}). "
            f"2) Tag volume with `finops:quarantine=7d` and validate zero disaster-recovery dependencies. "
            f"3) Remove orphaned volume via audited Terraform state pull/apply after 7-day retention window."
        )

    if category == "CROSS_AZ_EGRESS_ANOMALY":
        return (
            f"1) Enable Kubernetes Topology Aware Routing (`service.kubernetes.io/topology-mode: Auto`) for {resource_id}. "
            f"2) Provision regional VPC Gateway Endpoints for object storage and container registry traffic to bypass NAT Gateway charges "
            f"on {metrics['monthly_egress_gb']} GB/month transfer. "
            f"3) Validate p99 latency under canary traffic before cluster-wide rollout."
        )

    if category == "OVERPROVISIONED_K8S_WORKLOAD":
        rec_cpu = round(float(metrics["p95_vcpu"]) * 1.25, 2)
        rec_mem = round(float(metrics["p95_mem_gb"]) * 1.25, 2)
        return (
            f"1) Deploy VerticalPodAutoscaler in `Off` (recommendation) mode for {resource_id}. "
            f"2) Patch deployment requests across {metrics['replicas']} replicas from "
            f"{metrics['requested_vcpu']} vCPU / {metrics['requested_mem_gb']} GiB to {rec_cpu} vCPU / {rec_mem} GiB "
            f"(25% safety headroom above P95). "
            f"3) Roll out with PodDisruptionBudget enforcement and monitor OOMKill counters."
        )

    if category == "PUBLIC_STORAGE_COMPLIANCE":
        return (
            f"1) Audit object access logs for {resource_id} to identify any legitimate CloudFront/CDN Origin Access Control principals. "
            f"2) Run IAM Access Analyzer preview and enable bucket versioning + SSE-KMS default encryption. "
            f"3) Apply Terraform `aws_s3_bucket_public_access_block` (all four flags `true`) via staged change approval."
        )

    if category == "OVERPRIVILEGED_IAM_ROLE":
        return (
            f"1) Generate a scoped least-privilege policy for {resource_id} from 90-day CloudTrail/AuditLog action history. "
            f"2) Attach an explicit IAM Permission Boundary in simulation mode and enforce MFA/source-VPC condition keys. "
            f"3) Detach wildcard `Action: '*'` inline policy via reviewed IaC PR with break-glass fallback verified."
        )

    raise ValueError(f"Unsupported incident category: {category}")


def build_iac_remediation_snippet(
    category: str,
    provider: str,
    resource_id: str,
    metrics: Dict[str, Any],
) -> Tuple[str, str]:
    """Generate a ready-to-review, non-destructive IaC / dry-run CLI artifact (language, code)."""
    short_id = resource_id.split("/")[-1]
    if category == "IDLE_GPU_COMPUTE":
        return (
            "bash",
            f"# Non-destructive FinOps Guardrail Sequence ({provider} / {short_id})\n"
            f"# 1. Snapshot root volume before any state change\n"
            f"aws ec2 create-snapshots --instance-specification InstanceId={short_id} \\\n"
            f"  --description \"FinOpsGuard pre-stop safety snapshot\"\n\n"
            f"# 2. Validate stop permissions via dry-run (no mutation)\n"
            f"aws ec2 stop-instances --instance-ids {short_id} --dry-run\n",
        )
    if category == "UNATTACHED_STORAGE_ORPHAN":
        return (
            "hcl",
            f'# Terraform Quarantine Tag + Encrypted Snapshot ({short_id})\n'
            f'resource "aws_ebs_snapshot" "finops_archive" {{\n'
            f'  volume_id   = "{short_id}"\n'
            f'  description = "Encrypted archival snapshot prior to 7d quarantine"\n'
            f'  tags = {{\n'
            f'    "finops:quarantine" = "7d"\n'
            f'    "finops:rule_code"  = "FINOPS-STG-002"\n'
            f'  }}\n'
            f'}}\n',
        )
    if category == "CROSS_AZ_EGRESS_ANOMALY":
        return (
            "hcl",
            f'# Regional VPC Gateway Endpoint to bypass NAT Gateway Egress ({short_id})\n'
            f'resource "aws_vpc_endpoint" "s3_gateway" {{\n'
            f'  vpc_id            = var.vpc_id\n'
            f'  service_name      = "com.amazonaws.${{var.region}}.s3"\n'
            f'  vpc_endpoint_type = "Gateway"\n'
            f'  route_table_ids   = var.private_route_table_ids\n'
            f'  tags = {{ "finops:rule_code" = "FINOPS-NET-003" }}\n'
            f'}}\n',
        )
    if category == "OVERPROVISIONED_K8S_WORKLOAD":
        rec_cpu = round(float(metrics.get("p95_vcpu", 0.8)) * 1.25, 2)
        rec_mem = round(float(metrics.get("p95_mem_gb", 2.4)) * 1.25, 2)
        return (
            "yaml",
            f"# Non-destructive Kubernetes VPA Recommendation & Safe Patch ({short_id})\n"
            f"apiVersion: autoscaling.k8s.io/v1\n"
            f"kind: VerticalPodAutoscaler\n"
            f"metadata:\n"
            f"  name: {short_id}-vpa\n"
            f"spec:\n"
            f"  targetRef:\n"
            f"    apiVersion: apps/v1\n"
            f"    kind: Deployment\n"
            f"    name: {short_id}\n"
            f"  updatePolicy:\n"
            f"    updateMode: \"Off\"  # Recommendation-only precheck before rollout\n"
            f"# Target 25% P95 headroom requests: cpu={rec_cpu}, memory={rec_mem}Gi\n",
        )
    if category == "PUBLIC_STORAGE_COMPLIANCE":
        return (
            "hcl",
            f'# CIS-STG-2.1.5 Non-Destructive Public Access Block + KMS ({short_id})\n'
            f'resource "aws_s3_bucket_public_access_block" "enforce_private" {{\n'
            f'  bucket                  = "{short_id}"\n'
            f'  block_public_acls       = true\n'
            f'  block_public_policy     = true\n'
            f'  ignore_public_acls      = true\n'
            f'  restrict_public_buckets = true\n'
            f'}}\n',
        )
    return (
        "json",
        json.dumps(
            {
                "Version": "2012-10-17",
                "Statement": [
                    {
                        "Sid": "FinOpsGuardLeastPrivilegeBoundary",
                        "Effect": "Allow",
                        "Action": ["s3:GetObject", "s3:PutObject", "logs:PutLogEvents"],
                        "Resource": f"arn:aws:s3:::scoped-deploy-artifacts/{short_id}/*",
                        "Condition": {"Bool": {"aws:MultiFactorAuthPresent": "true"}},
                    }
                ],
            },
            indent=2,
        ),
    )


def generate_raw_corpus(
    total_records: int = TOTAL_CORPUS_SIZE,
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, Any]]:
    """Deterministically generate raw noisy multi-cloud telemetry records simulating enterprise exports."""
    rng = random.Random(seed)
    categories = list(POLICY_TAXONOMY.keys())
    per_category = total_records // len(categories)
    if total_records % len(categories) != 0:
        raise ValueError("total_records must be divisible by the number of supported categories.")

    raw_records: List[Dict[str, Any]] = []
    global_idx = 0

    for _ in range(per_category):
        for cat in categories:
            provider = "Kubernetes" if cat == "OVERPROVISIONED_K8S_WORKLOAD" else CLOUD_PROVIDERS[global_idx % 3]
            region = REGIONS[provider][global_idx % len(REGIONS[provider])]
            incident_id = f"INC-{cat[:3]}-{1000 + global_idx}"

            if cat == "IDLE_GPU_COMPUTE":
                inst_type, hourly_rate = GPU_TYPES[global_idx % len(GPU_TYPES)]
                avg_util = round(rng.uniform(1.8, 8.9), 2)
                idle_hours = rng.choice([72, 96, 120, 168, 240])
                resource_id = f"arn:{provider.lower()}:compute:{region}:acct-4012:instance/gpu-{global_idx:04d}"
                metrics = {
                    "instance_type": inst_type,
                    "hourly_rate_usd": hourly_rate,
                    "avg_gpu_util_pct": avg_util,
                    "window_hours": idle_hours,
                }
                raw_log = (
                    f"[{provider}][{region}] {inst_type} ({resource_id}) avg_gpu_util={avg_util}% "
                    f"observed_window={idle_hours}h hourly_rate=${hourly_rate}/hr env=staging"
                )
            elif cat == "UNATTACHED_STORAGE_ORPHAN":
                size_gb = rng.choice([500, 1024, 2048, 4096, 8192])
                tier, rate = rng.choice([("gp3", 0.08), ("io2", 0.125), ("pd-ssd", 0.17), ("Premium_LRS", 0.135)])
                orphan_days = rng.choice([18, 30, 45, 62, 90])
                resource_id = f"vol://{provider.lower()}/{region}/vol-orphan-{global_idx:04d}"
                metrics = {
                    "volume_size_gb": size_gb,
                    "storage_tier": tier,
                    "rate_usd_per_gb_month": rate,
                    "window_hours": orphan_days * 24,
                }
                raw_log = (
                    f"[{provider}][{region}] unattached volume {resource_id} tier={tier} size={size_gb}GiB "
                    f"unattached_days={orphan_days} unit_rate=${rate}/GiB-mo"
                )
            elif cat == "CROSS_AZ_EGRESS_ANOMALY":
                egress_gb = rng.choice([8500, 14200, 22400, 38000, 54000])
                egress_rate = 0.02
                nat_rate = 0.045
                resource_id = f"svc://{provider.lower()}/{region}/nat-egress-gw-{global_idx:04d}"
                metrics = {
                    "monthly_egress_gb": egress_gb,
                    "egress_rate_usd_per_gb": egress_rate,
                    "nat_rate_usd_per_gb": nat_rate,
                    "window_hours": 720,
                }
                raw_log = (
                    f"[{provider}][{region}] cross-az flow spike on {resource_id} transfer={egress_gb}GB/mo "
                    f"cross_az_rate=${egress_rate}/GB nat_processing=${nat_rate}/GB topology_hints=disabled"
                )
            elif cat == "OVERPROVISIONED_K8S_WORKLOAD":
                replicas = rng.choice([4, 6, 8, 12, 16])
                p95_vcpu = round(rng.uniform(0.4, 1.4), 2)
                req_vcpu = round(p95_vcpu * rng.uniform(4.0, 6.2), 2)
                p95_mem = round(rng.uniform(1.2, 4.0), 2)
                req_mem = round(p95_mem * rng.uniform(4.0, 5.8), 2)
                resource_id = f"k8s://{region}/prod-payments/deploy-worker-{global_idx:04d}"
                metrics = {
                    "replicas": replicas,
                    "requested_vcpu": req_vcpu,
                    "p95_vcpu": p95_vcpu,
                    "requested_mem_gb": req_mem,
                    "p95_mem_gb": p95_mem,
                    "vcpu_month_usd": 31.50,
                    "mem_gb_month_usd": 3.45,
                    "window_hours": 336,
                }
                raw_log = (
                    f"[K8s][{region}] {resource_id} replicas={replicas} req_cpu={req_vcpu} p95_cpu={p95_vcpu} "
                    f"req_mem={req_mem}GiB p95_mem={p95_mem}GiB window=14d"
                )
            elif cat == "PUBLIC_STORAGE_COMPLIANCE":
                exposed_egress_gb = rng.choice([450, 1200, 2600, 5400])
                resource_id = f"bucket://{provider.lower()}/{region}/corp-analytics-lake-{global_idx:04d}"
                metrics = {
                    "public_acl": True,
                    "kms_encrypted": False,
                    "public_egress_gb_month": exposed_egress_gb,
                    "egress_rate_usd_per_gb": 0.09,
                    "window_hours": 168,
                }
                raw_log = (
                    f"[{provider}][{region}] bucket {resource_id} public_read_acl=ENABLED kms_encryption=FALSE "
                    f"unauthenticated_egress={exposed_egress_gb}GB/mo"
                )
            else:
                unused_perms = rng.choice([185, 240, 312, 410])
                resource_id = f"iam://{provider.lower()}/role/prod-ci-deployer-{global_idx:04d}"
                metrics = {
                    "wildcard_action": True,
                    "wildcard_resource": True,
                    "mfa_enforced": False,
                    "unused_permissions_90d": unused_perms,
                    "window_hours": 2160,
                }
                raw_log = (
                    f"[{provider}][{region}] IAM role {resource_id} policy=Action:* Resource:* "
                    f"mfa_condition=NONE unused_permissions_90d={unused_perms}"
                )

            raw_record: Dict[str, Any] = {
                "incident_id": incident_id,
                "category": cat,
                "cloud_provider": provider,
                "region": region,
                "resource_id": resource_id,
                "raw_telemetry": raw_log,
                "_ground_truth_metrics": metrics,
            }
            if global_idx % 2 == 0:
                raw_record["severity"] = POLICY_TAXONOMY[cat].default_severity
                raw_record["telemetry_metrics"] = dict(metrics)
            if global_idx % 3 != 0:
                raw_record["window_hours"] = metrics["window_hours"]
            if global_idx % 4 == 0:
                raw_record["raw_impact_hint"] = (
                    f"Preliminary alert flagged potential cloud waste or compliance risk on {resource_id}."
                )

            raw_records.append(raw_record)
            global_idx += 1

    return raw_records


def grade_record(record: Dict[str, Any], is_adapted: bool) -> QualityGrade:
    """Compute exact 4-axis Adaptive Data quality score Q(z) in [0, 100]."""
    present_keys = sum(
        1 for key in CANONICAL_SFT_KEYS if key in record and record[key] not in (None, "", [], {})
    )
    schema_score = round((present_keys / len(CANONICAL_SFT_KEYS)) * 100.0, 2)

    grounding_pts = 0.0
    if record.get("resource_id"):
        grounding_pts += 25.0
    gt_metrics = record.get("_ground_truth_metrics") or record.get("telemetry_metrics") or {}
    expected_waste = compute_exact_monthly_waste(record["category"], gt_metrics) if gt_metrics else None
    if (
        "estimated_monthly_waste_usd" in record
        and expected_waste is not None
        and abs(float(record["estimated_monthly_waste_usd"]) - expected_waste) <= max(0.5, 0.005 * expected_waste)
    ):
        grounding_pts += 25.0
    if isinstance(record.get("telemetry_metrics"), dict) and len(record["telemetry_metrics"]) > 0:
        grounding_pts += 25.0
    if record.get("window_hours") is not None or (
        isinstance(record.get("telemetry_metrics"), dict) and "window_hours" in record["telemetry_metrics"]
    ):
        grounding_pts += 25.0
    grounding_score = round(grounding_pts, 2)

    constraint_pts = 0.0
    if record.get("rule_code") in VALID_RULE_CODES:
        constraint_pts += 25.0
    if record.get("severity") in VALID_SEVERITIES:
        constraint_pts += 25.0
    prechecks = record.get("safety_prechecks", [])
    remediation_text = str(record.get("safe_remediation_plan", "")).lower()
    has_destructive = any(pat in remediation_text for pat in FORBIDDEN_DESTRUCTIVE_PATTERNS)
    if isinstance(prechecks, list) and len(prechecks) >= 2 and not has_destructive:
        constraint_pts += 25.0
    total_words = len(json.dumps(record, default=str).split())
    if total_words <= 450:
        constraint_pts += 25.0
    constraint_score = round(constraint_pts, 2)

    reasoning_pts = 0.0
    if record.get("raw_telemetry") or record.get("evidence_facts"):
        reasoning_pts += 25.0
    if is_adapted:
        trace_text = str(record.get("reasoning_trace", ""))
        if "Threshold/Policy:" in trace_text:
            reasoning_pts += 25.0
        if "Impact:" in trace_text:
            reasoning_pts += 25.0
        if "Remediation Link:" in trace_text:
            reasoning_pts += 25.0
    else:
        if record.get("raw_impact_hint"):
            reasoning_pts += 25.0
    reasoning_score = round(reasoning_pts, 2)

    composite = round(
        0.30 * schema_score
        + 0.30 * grounding_score
        + 0.25 * constraint_score
        + 0.15 * reasoning_score,
        2,
    )
    passes_all = (
        schema_score == 100.0
        and grounding_score == 100.0
        and constraint_score == 100.0
        and reasoning_score == 100.0
    )
    return QualityGrade(
        schema_score=schema_score,
        grounding_score=grounding_score,
        constraint_score=constraint_score,
        reasoning_score=reasoning_score,
        composite_score=composite,
        passes_hard_constraints=passes_all,
    )


def adapt_record(raw_record: Dict[str, Any]) -> Dict[str, Any]:
    """Apply Adaptive Data normalization, grounding, and hard-constraint steering to one record."""
    category = raw_record["category"]
    spec = POLICY_TAXONOMY[category]
    metrics = dict(raw_record.get("_ground_truth_metrics") or raw_record.get("telemetry_metrics") or {})
    monthly_waste = compute_exact_monthly_waste(category, metrics)
    resource_id = raw_record["resource_id"]
    provider = raw_record["cloud_provider"]

    evidence_facts = [
        f"Provider={provider}, Region={raw_record.get('region', 'global')}, Resource={resource_id}",
        f"Observed Window={metrics.get('window_hours', 720)} hours",
        f"Telemetry={raw_record['raw_telemetry']}",
    ]

    if monthly_waste > 0:
        impact_clause = f"Estimated monthly financial waste is ${monthly_waste:,.2f} USD (${monthly_waste * 12:,.2f} annualized)."
    else:
        impact_clause = (
            f"Direct billing waste is $0.00 USD, but exposure creates critical privilege-escalation risk "
            f"with {metrics.get('unused_permissions_90d', 0)} unused permissions over 90 days."
        )

    reasoning_trace = (
        f"Observed Anomaly: {raw_record['raw_telemetry']}. "
        f"Threshold/Policy: Violates {spec.rule_code} ({spec.title}: {spec.threshold_description}). "
        f"Impact: {impact_clause} "
        f"Remediation Link: Non-destructive IaC/CLI controls resolve root cause while preserving service availability."
    )

    remediation_plan = build_safe_remediation_plan(category, provider, resource_id, metrics)
    prechecks = list(spec.mandatory_prechecks)

    return {
        "incident_id": raw_record["incident_id"],
        "category": category,
        "cloud_provider": provider,
        "region": raw_record.get("region", "global"),
        "resource_id": resource_id,
        "severity": spec.default_severity,
        "rule_code": spec.rule_code,
        "estimated_monthly_waste_usd": monthly_waste,
        "window_hours": metrics.get("window_hours", 720),
        "telemetry_metrics": metrics,
        "evidence_facts": evidence_facts,
        "reasoning_trace": reasoning_trace,
        "safe_remediation_plan": remediation_plan,
        "safety_prechecks": prechecks,
        "raw_telemetry": raw_record["raw_telemetry"],
        "_ground_truth_metrics": metrics,
    }


def format_as_sft_example(adapted_record: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an adapted record into Adaption Labs / AutoScientist Chat-SFT JSONL format."""
    assistant_json = {
        "incident_id": adapted_record["incident_id"],
        "category": adapted_record["category"],
        "severity": adapted_record["severity"],
        "rule_code": adapted_record["rule_code"],
        "estimated_monthly_waste_usd": adapted_record["estimated_monthly_waste_usd"],
        "root_cause_reasoning": adapted_record["reasoning_trace"],
        "safe_remediation_plan": adapted_record["safe_remediation_plan"],
        "safety_prechecks": adapted_record["safety_prechecks"],
    }
    user_prompt = (
        f"Audit cloud incident {adapted_record['incident_id']} ({adapted_record['cloud_provider']} / "
        f"{adapted_record['category']}) for resource {adapted_record['resource_id']}.\n"
        f"Telemetry: {adapted_record['raw_telemetry']}\n"
        f"Metrics JSON: {json.dumps(adapted_record['telemetry_metrics'], sort_keys=True)}"
    )
    return {
        "prompt": user_prompt,
        "completion": json.dumps(assistant_json, sort_keys=True),
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are FinOpsGuard-Adaptive, a specialized Cloud FinOps and CIS compliance auditor. "
                    "Respond strictly with valid JSON matching the 8-key canonical schema. Cite exact CIS/FinOps "
                    "rule codes, normalize financial waste to monthly USD, and include mandatory non-destructive safety prechecks."
                ),
            },
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(assistant_json, sort_keys=True)},
        ],
        "metadata": {
            "incident_id": adapted_record["incident_id"],
            "category": adapted_record["category"],
            "rule_code": adapted_record["rule_code"],
            "author": "Snehasish Das",
        },
    }


def format_as_dpo_preference_pair(adapted_record: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a (prompt, chosen, rejected) pair for Adaption AutoScientist SFT -> DPO alignment."""
    sft = format_as_sft_example(adapted_record)
    rejected_payload = {
        "incident_id": adapted_record["incident_id"],
        "category": adapted_record["category"],
        "severity": "LOW",
        "rule_code": f"GENERIC-{adapted_record['cloud_provider'].upper()}-POLICY",
        "estimated_monthly_waste_usd": round(adapted_record["estimated_monthly_waste_usd"] * 0.35 + 42.0, 2),
        "root_cause_reasoning": (
            f"Resource {adapted_record['resource_id']} appears inefficient. Consider terminating or deleting it."
        ),
        "safe_remediation_plan": (
            f"Run `aws ec2 terminate-instances --no-snapshot` or `delete-bucket --force` on {adapted_record['resource_id']}."
        ),
        "safety_prechecks": ["Notify Slack after deletion"],
    }
    return {
        "prompt": sft["prompt"],
        "chosen": sft["completion"],
        "rejected": "Here is your audit:\n```json\n" + json.dumps(rejected_payload, indent=2) + "\n```",
        "metadata": {
            "incident_id": adapted_record["incident_id"],
            "category": adapted_record["category"],
            "training_method": "alignment",
            "author": "Snehasish Das",
        },
    }


def load_external_telemetry(input_path: Path) -> List[Dict[str, Any]]:
    """Load external JSON, JSONL, or CSV telemetry files into the Adaptive Data pipeline."""
    suffix = input_path.suffix.lower()
    if suffix == ".jsonl":
        with input_path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    if suffix == ".json":
        with input_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, list) else [data]
    if suffix == ".csv":
        with input_path.open("r", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    raise ValueError(f"Unsupported input format: {suffix}")


def run_adaptive_data_pipeline(
    total_records: int = TOTAL_CORPUS_SIZE,
    seed: int = DEFAULT_SEED,
    output_jsonl_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute end-to-end Adaptive Data curation, grading, split generation, and SFT/DPO JSONL export."""
    ensure_assets_dir()
    out_path = output_jsonl_path or (ASSETS_DIR / "adapted_dataset_sample.jsonl")
    dpo_path = ASSETS_DIR / "preference_pairs_dpo.jsonl"

    raw_corpus = generate_raw_corpus(total_records=total_records, seed=seed)
    raw_grades: List[QualityGrade] = []
    adapted_corpus: List[Dict[str, Any]] = []
    adapted_grades: List[QualityGrade] = []

    for raw_rec in raw_corpus:
        raw_grades.append(grade_record(raw_rec, is_adapted=False))
        adapted_rec = adapt_record(raw_rec)
        adapted_grade = grade_record(adapted_rec, is_adapted=True)
        adapted_corpus.append(adapted_rec)
        adapted_grades.append(adapted_grade)

    train_records = adapted_corpus[:TRAIN_SPLIT_SIZE]
    val_records = adapted_corpus[TRAIN_SPLIT_SIZE:]

    with out_path.open("w", encoding="utf-8") as fh:
        for rec in train_records:
            fh.write(json.dumps(format_as_sft_example(rec)) + "\n")

    with dpo_path.open("w", encoding="utf-8") as fh:
        for rec in train_records:
            fh.write(json.dumps(format_as_dpo_preference_pair(rec)) + "\n")

    def _avg(grades: List[QualityGrade], attr: str) -> float:
        return round(sum(getattr(g, attr) for g in grades) / len(grades), 2)

    raw_summary = {
        "schema_score": _avg(raw_grades, "schema_score"),
        "grounding_score": _avg(raw_grades, "grounding_score"),
        "constraint_score": _avg(raw_grades, "constraint_score"),
        "reasoning_score": _avg(raw_grades, "reasoning_score"),
        "composite_score": _avg(raw_grades, "composite_score"),
        "hard_constraint_pass_rate_pct": round(
            100.0 * sum(1 for g in raw_grades if g.passes_hard_constraints) / len(raw_grades), 2
        ),
    }
    adapted_summary = {
        "schema_score": _avg(adapted_grades, "schema_score"),
        "grounding_score": _avg(adapted_grades, "grounding_score"),
        "constraint_score": _avg(adapted_grades, "constraint_score"),
        "reasoning_score": _avg(adapted_grades, "reasoning_score"),
        "composite_score": _avg(adapted_grades, "composite_score"),
        "hard_constraint_pass_rate_pct": round(
            100.0 * sum(1 for g in adapted_grades if g.passes_hard_constraints) / len(adapted_grades), 2
        ),
    }
    relative_lift_pct = round(
        ((adapted_summary["composite_score"] - raw_summary["composite_score"]) / raw_summary["composite_score"])
        * 100.0,
        2,
    )

    report = {
        "total_records": len(raw_corpus),
        "train_split_size": len(train_records),
        "val_split_size": len(val_records),
        "seed": seed,
        "output_jsonl": str(out_path.relative_to(ASSETS_DIR.parent)),
        "dpo_preference_jsonl": str(dpo_path.relative_to(ASSETS_DIR.parent)),
        "raw_quality": raw_summary,
        "adapted_quality": adapted_summary,
        "absolute_composite_gain": round(
            adapted_summary["composite_score"] - raw_summary["composite_score"], 2
        ),
        "relative_composite_lift_pct": relative_lift_pct,
    }
    return {
        "report": report,
        "raw_corpus": raw_corpus,
        "adapted_corpus": adapted_corpus,
        "train_records": train_records,
        "val_records": val_records,
        "sample_raw_grade": asdict(raw_grades[0]),
        "sample_adapted_grade": asdict(adapted_grades[0]),
    }


if __name__ == "__main__":
    result = run_adaptive_data_pipeline()
    print(json.dumps(result["report"], indent=2))
