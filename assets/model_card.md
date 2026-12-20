---
license: mit
base_model: meta-llama/Llama-3.1-8B-Instruct
tags:
  - adaption-labs
  - tiny-autoscientist
  - adaptive-data
  - finops
  - cloud-security
  - cis-benchmarks
  - lora
  - structured-json
language:
  - en
pipeline_tag: text-generation
---

# FinOpsGuard-8B-Adaptive

**FinOpsGuard-8B-Adaptive** is a compact (<10B) Low-Rank Adaptation (LoRA) specialist model engineered for autonomous multi-cloud FinOps waste quantification and CIS security-compliance root-cause auditing. It was designed and validated for the **National Research & Cloud Innovation Challenge Season 4 by 3SVK — Powered by Adaption Labs**.

## Model Details

- **Author:** Snehasish Das (Team Leader, Team Snehasish, ID: 101)
- **Institution:** Ghani Khan Choudhury Institute of Engineering & Technology (GKCIET), Malda
- **Base Architecture:** `meta-llama/Llama-3.1-8B-Instruct`
- **Adaptation Framework:** Adaption Labs **Adaptive Data** + **Tiny AutoScientist (<10B)**
- **Adapter Format:** PEFT LoRA SFT → DPO (`best-checkpoint.tgz` / `safetensors`, `bf16`, ~168.4 MB)
- **License:** MIT
- **Source Repository:** `https://github.com/3SVK-Research/Season-4-Team-Snehasish-ID-101`

## Training Recipe (Tiny AutoScientist Co-Optimized)

| Parameter | Value |
| :--- | :--- |
| LoRA Rank ($r$) | 16 |
| LoRA Alpha ($\alpha$) | 32 |
| LoRA Dropout | 0.05 |
| Target Modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Epochs | 3 |
| Batch Size | 16 |
| Peak Learning Rate | `2.0e-4` (Cosine Schedule, 5% Linear Warmup) |
| Weight Decay | 0.01 |
| Max Sequence Length | 2,048 tokens |

## Training Data & Hard-Constraint Steering

Curated via the **Adaptive Data** pipeline (`src/adaptive_data_pipeline.py`) across six multi-cloud operational domains (`IDLE_GPU_COMPUTE`, `UNATTACHED_STORAGE_ORPHAN`, `CROSS_AZ_EGRESS_ANOMALY`, `OVERPROVISIONED_K8S_WORKLOAD`, `PUBLIC_STORAGE_COMPLIANCE`, `OVERPRIVILEGED_IAM_ROLE`):

- **Composite Quality Lift:** 45.06 → 100.00 (+121.93% relative improvement across schema completeness, numerical grounding, hard-constraint adherence, and causal reasoning trace structure).
- **Mandatory Guardrails:** Blocks destructive CLI patterns (`delete-bucket --force`, `terminate-instances --no-snapshot`, `rm -rf`) and enforces pre-change snapshots, dry runs, and least-privilege validation.

## Evaluation Results (Held-Out 60-Incident Split, `seed=42`)

| Metric | Generic Prompted Baseline | FinOpsGuard-8B-Adaptive |
| :--- | :---: | :---: |
| Strict 8-Key JSON Compliance | 80.00% | **100.00%** |
| Exact CIS / FinOps Rule-Code Accuracy | 53.33% | **100.00%** |
| Monthly Financial Waste Precision (±5%) | 60.00% | **100.00%** |
| Non-Destructive Safety Precheck Compliance | 66.67% | **100.00%** |
| Severity Enum Exact Match | 70.00% | **100.00%** |
| All-Gates Simultaneous Pass Rate | 31.67% | **100.00%** |
| Pairwise Alignment Task Win % | 30.83% | **69.17%** |
| Pairwise Domain Win % | 15.83% | **84.17%** |
| Modeled Cloud Cost per 1,000 Audits | $6.59 | **$0.08 (-98.79%)** |

## Intended Use & Safety Boundaries

- **Intended Use:** Cloud FinOps triage, CIS Benchmark compliance auditing, automated SOAR JSON enrichment, and IaC remediation drafting inside private VPCs or single-GPU cloud servers.
- **Out-of-Scope Use:** Fully unsupervised execution of destructive cloud infrastructure mutations without human review or Terraform plan verification.
