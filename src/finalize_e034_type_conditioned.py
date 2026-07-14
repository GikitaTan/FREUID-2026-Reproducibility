"""Finalize the completed E034 run without touching prior experiment records."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .train_e034_type_conditioned import (
    write_checkpoint_summary,
    write_type_affine_summary,
)


MARKER = "## E034 - E023 document type-conditioned branch calibration"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Archive a completed E034 run")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--experiments", type=Path, default=Path("EXPERIMENTS.md"))
    return parser.parse_args()


def decimal(value: object) -> str:
    return f"{float(value):.8g}"


def append_report(run_dir: Path, experiments_path: Path) -> None:
    summary_path = write_checkpoint_summary(run_dir)
    affine_path = write_type_affine_summary(run_dir)
    summary = pd.read_csv(summary_path)
    if len(summary) != 10:
        raise RuntimeError(f"E034 requires 10 validation points, found {len(summary)}")
    affine = pd.read_csv(affine_path)
    final_affine = affine[affine["validation_index"] == summary["validation_index"].max()]
    existing = experiments_path.read_text(encoding="utf-8") if experiments_path.exists() else ""
    if MARKER in existing:
        raise RuntimeError(f"{MARKER} already exists; refusing to duplicate the report")

    metrics_rows = [
        "| val | step | epoch | train loss | val loss | AUC | AuDET | APCER@1%BPCER | FREUID | BPCER | public LB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary.itertuples(index=False):
        metrics_rows.append(
            "| {validation_index} | {step} | {epoch_fraction:.2f} | {train_loss} | "
            "{validation_loss} | {validation_auc} | {validation_audet} | "
            "{validation_apcer_at_1pct_bpcer} | {validation_freuid} | "
            "{validation_bpcer} | 待填写 |".format(
                validation_index=int(row.validation_index),
                step=int(row.step),
                epoch_fraction=float(row.epoch_fraction),
                train_loss=decimal(row.train_loss),
                validation_loss=decimal(row.validation_loss),
                validation_auc=decimal(row.validation_auc),
                validation_audet=decimal(row.validation_audet),
                validation_apcer_at_1pct_bpcer=decimal(
                    row.validation_apcer_at_1pct_bpcer
                ),
                validation_freuid=decimal(row.validation_freuid),
                validation_bpcer=decimal(row.validation_bpcer),
            )
        )
    affine_rows = [
        "| type | id | portrait scale | portrait bias | text scale | text bias |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in final_affine.itertuples(index=False):
        affine_rows.append(
            "| {type} | {type_id} | {portrait_scale} | {portrait_bias} | "
            "{text_scale} | {text_bias} |".format(
                type=row.type,
                type_id=int(row.type_id),
                portrait_scale=decimal(row.portrait_scale),
                portrait_bias=decimal(row.portrait_bias),
                text_scale=decimal(row.text_scale),
                text_bias=decimal(row.text_bias),
            )
        )
    last = summary.iloc[-1]
    report = "\n\n---\n\n" + MARKER + "\n\n"
    report += "- 日期：2026-07-10\n"
    report += "- 状态：训练、10 个 validation checkpoint public 推理和汇总已完成。\n"
    report += f"- run：`{run_dir}/`\n"
    report += "- config：`configs/e034_e023_type_conditioned_affine_5ep_halfval.yaml`\n"
    report += "- 初始化：严格加载 E023 `validation_008_step_022200.pt`；仅四个 type affine 参数为允许的 missing keys，零初始化时与 E023 输出逐元素一致。\n"
    report += "- 结构：保留 E023 的 shared ConvNeXt-Tiny、六 patch、portrait/text heads、group affine 和 noisy-or；只在两个 E023 group logits 后、最终 noisy-or 前增加 type-conditioned residual affine。\n"
    report += "- 类型映射：`BENIN/DL=0`、`EGYPT/DL=1`、`GUINEA/DL=2`、`MAURITIUS/ID=3`、`MOZAMBIQUE/DL=4`、`__GLOBAL_DEFAULT__=5`。public 无类型元数据，因此统一使用第 5 个 identity default。\n"
    report += "- loss：`BCEWithLogitsLoss + 1e-3 * (mean(log_scale^2) + mean(bias^2))`；无其他 auxiliary loss。\n"
    report += "- 优化：前 2,775 step 仅训练 type affine；之后 backbone `1e-5`、E023 原有参数 `5e-5`、type affine `3e-4`，AdamW + E023 cosine。\n"
    report += "- 实现：`src/model.py`、`src/dataset.py`、`src/train.py`、`src/infer.py`、`src/train_e034_type_conditioned.py`、`src/finalize_e034_type_conditioned.py`。\n"
    report += "- 产物：`predictions/checkpoint_summary.csv`、`predictions/type_affine_by_checkpoint.csv`、`validation/*_debug.csv`、`validation/*_type_stats.csv` 及 10 个 `validation_*_submission.csv`。\n\n"
    report += "验证指标与 public LB 待填写表：\n\n" + "\n".join(metrics_rows) + "\n\n"
    report += "最后 checkpoint 的 type affine：\n\n" + "\n".join(affine_rows) + "\n\n"
    report += (
        "最后 checkpoint 相对 E023 validation_008 public 输出差异："
        f"mean abs logit `{decimal(last.public_mean_abs_logit_diff_vs_e023)}`，"
        f"max abs logit `{decimal(last.public_max_abs_logit_diff_vs_e023)}`，"
        f"mean abs probability `{decimal(last.public_mean_abs_prob_diff_vs_e023)}`，"
        f"max abs probability `{decimal(last.public_max_abs_prob_diff_vs_e023)}`。\n"
    )
    experiments_path.write_text(existing + report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    append_report(args.run_dir, args.experiments)
    print(f"appended E034 report to {args.experiments}")


if __name__ == "__main__":
    main()
