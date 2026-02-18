from __future__ import annotations

from pathlib import Path
from typing import Dict

from .utils import read_json


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def write_report_from_results(results_path: str | Path, report_path: str | Path) -> None:
    payload = read_json(results_path)
    systems: Dict[str, Dict[str, object]] = payload["systems"]

    lines = []
    lines.append("# AURORA Evaluation Report")
    lines.append("")
    lines.append(f"Generated at: {payload['created_at_utc']}")
    lines.append("")

    lines.append("## Systems (Overall)")
    lines.append("")
    lines.append("| System | MRR@10 | NDCG@10 | MAP@100 | Recall@100 | Recall@1000 | p50 ms | p95 ms | QPS | Index GB |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for name, data in systems.items():
        overall = data["overall"]
        sys = data["systems"]
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    _fmt(overall["MRR@10"]),
                    _fmt(overall["NDCG@10"]),
                    _fmt(overall["MAP@100"]),
                    _fmt(overall["Recall@100"]),
                    _fmt(overall["Recall@1000"]),
                    _fmt(sys["p50_latency_ms"]),
                    _fmt(sys["p95_latency_ms"]),
                    _fmt(sys["qps"]),
                    _fmt(sys["index_size_gb"]),
                ]
            )
            + " |"
        )

    lines.append("")
    lines.append("## Dataset Breakout")
    lines.append("")

    for system_name, system_data in systems.items():
        lines.append(f"### {system_name}")
        lines.append("")
        lines.append("| Dataset | MRR@10 | NDCG@10 | MAP@100 | Recall@100 | Recall@1000 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for dataset_name, metrics in system_data["datasets"].items():
            lines.append(
                "| "
                + " | ".join(
                    [
                        dataset_name,
                        _fmt(metrics["MRR@10"]),
                        _fmt(metrics["NDCG@10"]),
                        _fmt(metrics["MAP@100"]),
                        _fmt(metrics["Recall@100"]),
                        _fmt(metrics["Recall@1000"]),
                    ]
                )
                + " |"
            )
        lines.append("")

    sig = payload.get("significance", {}).get("adaptive_vs_fixed_alpha", {})
    if sig:
        lines.append("## Significance (Paired Bootstrap, 95% CI)")
        lines.append("")
        if "MRR@10" in sig:
            lines.append(
                f"- MRR@10 delta mean: {_fmt(sig['MRR@10']['delta_mean'])} "
                f"(CI {_fmt(sig['MRR@10']['ci95_low'])}, {_fmt(sig['MRR@10']['ci95_high'])})"
            )
        if "NDCG@10" in sig:
            lines.append(
                f"- NDCG@10 delta mean: {_fmt(sig['NDCG@10']['delta_mean'])} "
                f"(CI {_fmt(sig['NDCG@10']['ci95_low'])}, {_fmt(sig['NDCG@10']['ci95_high'])})"
            )
        lines.append("")

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
