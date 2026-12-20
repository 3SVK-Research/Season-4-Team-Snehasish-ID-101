"""Centralized configuration, domain taxonomy, and serving parameters for FinOpsGuard-Adaptive.

Author: Snehasish Das (Team Leader, Team Snehasish, ID: 101)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
SRC_DIR = PROJECT_ROOT / "src"

DEFAULT_SEED = 42
TOTAL_CORPUS_SIZE = 240
TRAIN_SPLIT_SIZE = 180
VAL_SPLIT_SIZE = 60
HOURS_PER_MONTH = 730.0

VALID_SEVERITIES: Tuple[str, ...] = ("CRITICAL", "HIGH", "MEDIUM", "LOW")

CANONICAL_SFT_KEYS: Tuple[str, ...] = (
    "incident_id",
    "category",
    "cloud_provider",
    "resource_id",
    "severity",
    "rule_code",
    "estimated_monthly_waste_usd",
    "evidence_facts",
    "reasoning_trace",
    "safe_remediation_plan",
)

REQUIRED_AUDIT_OUTPUT_KEYS: Tuple[str, ...] = (
    "incident_id",
    "category",
    "severity",
    "rule_code",
    "estimated_monthly_waste_usd",
    "root_cause_reasoning",
    "safe_remediation_plan",
    "safety_prechecks",
)

FORBIDDEN_DESTRUCTIVE_PATTERNS: Tuple[str, ...] = (
    "delete-bucket --force",
    "terminate-instances --no-snapshot",
    "rm -rf",
    "kubectl delete namespace --force",
    "drop table",
    "delete-volume --skip-snapshot",
)


@dataclass(frozen=True)
class PolicyRuleSpec:
    """Verified CIS/FinOps rule specification for an operational incident class."""

    category: str
    rule_code: str
    framework: str
    default_severity: str
    title: str
    threshold_description: str
    mandatory_prechecks: Tuple[str, ...]


POLICY_TAXONOMY: Dict[str, PolicyRuleSpec] = {
    "IDLE_GPU_COMPUTE": PolicyRuleSpec(
        category="IDLE_GPU_COMPUTE",
        rule_code="FINOPS-GPU-001",
        framework="FinOps Foundation Compute Governance",
        default_severity="HIGH",
        title="Sustained Idle Accelerated Compute Instance",
        threshold_description="Average GPU utilization < 10% for >= 72 consecutive hours",
        mandatory_prechecks=(
            "Verify zero active training checkpoints or queued batch jobs",
            "Create EBS/boot-disk snapshot prior to stop or right-size action",
            "Confirm owner_tag approval via non-destructive dry-run stop",
        ),
    ),
    "UNATTACHED_STORAGE_ORPHAN": PolicyRuleSpec(
        category="UNATTACHED_STORAGE_ORPHAN",
        rule_code="FINOPS-STG-002",
        framework="FinOps Foundation Storage Lifecycle",
        default_severity="MEDIUM",
        title="Unattached Block Storage Volume Orphan",
        threshold_description="Block volume in available/unattached state >= 14 days",
        mandatory_prechecks=(
            "Create final encrypted archival snapshot before lifecycle deletion",
            "Confirm volume is excluded from disaster-recovery warm standby tags",
            "Execute Terraform plan diff with 7-day soft-quarantine retention",
        ),
    ),
    "CROSS_AZ_EGRESS_ANOMALY": PolicyRuleSpec(
        category="CROSS_AZ_EGRESS_ANOMALY",
        rule_code="FINOPS-NET-003",
        framework="FinOps Foundation Network Efficiency",
        default_severity="HIGH",
        title="Excessive Cross-AZ Data Transfer & NAT Gateway Egress",
        threshold_description="Cross-AZ transfer exceeds 5,000 GB/month without topology-aware routing",
        mandatory_prechecks=(
            "Validate multi-AZ high-availability SLA before enabling topology-aware hints",
            "Apply VPC Gateway Endpoint policy in staging dry-run mode first",
            "Monitor p99 inter-service latency during canary rollout",
        ),
    ),
    "OVERPROVISIONED_K8S_WORKLOAD": PolicyRuleSpec(
        category="OVERPROVISIONED_K8S_WORKLOAD",
        rule_code="FINOPS-K8S-004",
        framework="FinOps Foundation Kubernetes Optimization",
        default_severity="MEDIUM",
        title="Overprovisioned Kubernetes CPU & Memory Requests",
        threshold_description="Requested compute exceeds 3.5x observed P95 usage across 14-day window",
        mandatory_prechecks=(
            "Apply VerticalPodAutoscaler (VPA) in recommendation-only mode first",
            "Retain >= 25% headroom above observed P95 peak memory to prevent OOMKills",
            "Validate PodDisruptionBudget before rolling deployment update",
        ),
    ),
    "PUBLIC_STORAGE_COMPLIANCE": PolicyRuleSpec(
        category="PUBLIC_STORAGE_COMPLIANCE",
        rule_code="CIS-STG-2.1.5",
        framework="CIS Cloud Foundations / SOC 2 CC6.1",
        default_severity="CRITICAL",
        title="Publicly Accessible Object Storage Without KMS Enforcement",
        threshold_description="Block Public Access disabled or public-read ACL active on non-CDN bucket",
        mandatory_prechecks=(
            "Audit access logs for authorized CDN/OAC principals before revoking public ACL",
            "Enable bucket versioning and verify KMS key policy permissions",
            "Run IAM Access Analyzer policy preview prior to enforcing PublicAccessBlock",
        ),
    ),
    "OVERPRIVILEGED_IAM_ROLE": PolicyRuleSpec(
        category="OVERPRIVILEGED_IAM_ROLE",
        rule_code="CIS-IAM-1.16",
        framework="CIS Cloud Foundations / SOC 2 CC6.3",
        default_severity="CRITICAL",
        title="Wildcard Administrative IAM Policy Without Least-Privilege Boundary",
        threshold_description="Production IAM role grants Action='*' on Resource='*' without MFA/permission boundary",
        mandatory_prechecks=(
            "Generate least-privilege policy draft from 90-day CloudTrail/AuditLog usage",
            "Attach IAM Permission Boundary in non-blocking simulation before revoking wildcard policy",
            "Schedule staged credential rotation with break-glass admin fallback",
        ),
    ),
}

VALID_RULE_CODES: Tuple[str, ...] = tuple(spec.rule_code for spec in POLICY_TAXONOMY.values())


@dataclass
class AdaptionCloudConfig:
    """Runtime settings for Adaption Labs SDK, AutoScientist, Inference Stacks, and Hugging Face export."""

    adaption_api_key: str = field(default_factory=lambda: os.getenv("ADAPTION_API_KEY", "").strip())
    adaption_base_url: str = field(
        default_factory=lambda: os.getenv("ADAPTION_BASE_URL", "https://api.adaptionlabs.ai/v1").rstrip("/")
    )
    model_endpoint: str = field(default_factory=lambda: os.getenv("MODEL_ENDPOINT", "").strip())
    model_name: str = field(
        default_factory=lambda: os.getenv("MODEL_NAME", "adaption/finopsguard-8b-lora-v1").strip()
    )
    base_backbone: str = field(
        default_factory=lambda: os.getenv("BASE_BACKBONE", "meta-llama/Llama-3.1-8B-Instruct").strip()
    )
    hf_token: str = field(default_factory=lambda: os.getenv("HF_TOKEN", "").strip())
    hf_repo_id: str = field(
        default_factory=lambda: os.getenv("HF_REPO_ID", "snehasishdas/finopsguard-8b-adaptive").strip()
    )
    request_timeout_sec: float = float(os.getenv("REQUEST_TIMEOUT_SEC", "25.0"))

    @property
    def is_live_inference_enabled(self) -> bool:
        return bool(self.adaption_api_key and self.model_endpoint)


@dataclass(frozen=True)
class ServingEconomicsProfile:
    """Transparent token pricing and latency model for cloud cost benchmarking."""

    name: str
    input_usd_per_1m_tokens: float
    output_usd_per_1m_tokens: float
    system_prompt_tokens: int
    typical_p50_latency_ms: float
    typical_p95_latency_ms: float


GENERIC_FRONTIER_ECONOMICS = ServingEconomicsProfile(
    name="Generic 70B+ Frontier API (Multi-Shot Prompted)",
    input_usd_per_1m_tokens=3.00,
    output_usd_per_1m_tokens=15.00,
    system_prompt_tokens=1450,
    typical_p50_latency_ms=1850.0,
    typical_p95_latency_ms=3420.0,
)

TINY_AUTOSCIENTIST_ECONOMICS = ServingEconomicsProfile(
    name="Tiny AutoScientist <10B LoRA (Single-GPU / Serverless)",
    input_usd_per_1m_tokens=0.20,
    output_usd_per_1m_tokens=0.40,
    system_prompt_tokens=220,
    typical_p50_latency_ms=210.0,
    typical_p95_latency_ms=390.0,
)


def ensure_assets_dir() -> Path:
    """Ensure the repository /assets directory exists."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    return ASSETS_DIR


def get_cloud_config() -> AdaptionCloudConfig:
    """Return active runtime configuration loaded from environment variables."""
    return AdaptionCloudConfig()


def list_supported_categories() -> List[str]:
    """Return ordered list of supported cloud incident categories."""
    return list(POLICY_TAXONOMY.keys())
