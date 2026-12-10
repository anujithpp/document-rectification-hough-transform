"""
Parameter sensitivity experiments for the manual Hough Transform document rectifier.

Evaluates:
    A. Rho resolution: 1, 2, 5 pixels
    B. Theta resolution: 1, 2, 5 degrees
    C. Vote threshold: Low, Medium, High
and records number of detected lines, detected corners, corner errors (if ground truth
is provided), and rectified outputs.
"""

import os
import time
import cv2
import numpy as np

from document_detection import (
    detect_document_borders,
    draw_detected_document,
    scale_detection_to_original,
)
from evaluation import compute_corner_errors
from hough_transform import draw_hough_lines, manual_hough_lines
from rectification import rectify_document


def _run_single_setting(
    label,
    original_bgr,
    working_bgr,
    edges,
    scale,
    rho_res,
    theta_res,
    threshold,
    ground_truth_corners=None,
    border_config=None,
):
    """Execute manual Hough + border detection + rectification for one parameter set."""
    t0 = time.perf_counter()
    lines, _, _, _ = manual_hough_lines(
        edges,
        rho_res=rho_res,
        theta_res=theta_res,
        threshold=threshold,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    det_working = detect_document_borders(
        lines,
        working_bgr.shape,
        edges=edges,
        config=border_config,
    )
    det_orig = scale_detection_to_original(det_working, scale)

    lines_vis = draw_hough_lines(working_bgr, lines, color=(0, 255, 0), thickness=2, max_lines=30)
    rectified = None
    eval_res = None

    if det_working is not None and det_orig is not None:
        lines_vis = draw_detected_document(
            lines_vis,
            det_working["corners"],
            border_lines=det_working["lines"],
        )
        rectified, _ = rectify_document(original_bgr, det_orig["corners"])
        if ground_truth_corners is not None:
            eval_res = compute_corner_errors(det_orig["corners"], ground_truth_corners)

    return {
        "label": label,
        "rho_res": rho_res,
        "theta_res": theta_res,
        "threshold": threshold,
        "num_lines": len(lines),
        "time_ms": elapsed_ms,
        "detected": det_orig is not None,
        "corners": det_orig["corners"] if det_orig is not None else None,
        "mean_error": eval_res["mean_error"] if eval_res is not None else None,
        "rmse": eval_res["rmse"] if eval_res is not None else None,
        "lines_vis": lines_vis,
        "rectified": rectified,
    }


def _save_group_figure(group_title, results, output_path):
    """Save a 2-row comparison plot (detected lines on top, rectified document below)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(5 * n, 9))
    if n == 1:
        axes = axes.reshape(2, 1)

    for col, res in enumerate(results):
        vis_rgb = cv2.cvtColor(res["lines_vis"], cv2.COLOR_BGR2RGB)
        axes[0, col].imshow(vis_rgb)
        err_txt = f" | RMSE: {res['rmse']:.1f}px" if res["rmse"] is not None else ""
        axes[0, col].set_title(
            f"{res['label']}\nLines: {res['num_lines']} | {res['time_ms']:.0f}ms{err_txt}",
            fontsize=10,
        )
        axes[0, col].axis("off")

        if res["rectified"] is not None:
            rect_rgb = cv2.cvtColor(res["rectified"], cv2.COLOR_BGR2RGB)
            axes[1, col].imshow(rect_rgb)
            axes[1, col].set_title("Rectified A4")
        else:
            axes[1, col].text(0.5, 0.5, "Border Detection\nFailed", ha="center", va="center")
            axes[1, col].set_title("Rectification Failed")
        axes[1, col].axis("off")

    fig.suptitle(group_title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def run_parameter_experiments(
    original_bgr,
    working_bgr,
    edges,
    scale,
    output_dir,
    base_rho=1.0,
    base_theta=1.0,
    base_threshold=100,
    ground_truth_corners=None,
    border_config=None,
):
    """
    Run experiments A (rho resolution), B (theta resolution), and C (vote threshold).

    Saves visual comparisons and a formatted summary table under `output_dir`.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Low, Medium, High thresholds scaled around base_threshold.
    low_t = max(25, int(round(0.5 * base_threshold)))
    med_t = int(base_threshold)
    high_t = max(med_t + 25, int(round(1.7 * base_threshold)))

    groups = [
        (
            "Experiment A: Effect of Rho Resolution",
            "exp_a_rho_resolution.png",
            [
                ("rho = 1 px", 1.0, base_theta, med_t),
                ("rho = 2 px", 2.0, base_theta, med_t),
                ("rho = 5 px", 5.0, base_theta, med_t),
            ],
        ),
        (
            "Experiment B: Effect of Theta Resolution",
            "exp_b_theta_resolution.png",
            [
                ("theta = 1 deg", base_rho, 1.0, med_t),
                ("theta = 2 deg", base_rho, 2.0, med_t),
                ("theta = 5 deg", base_rho, 5.0, med_t),
            ],
        ),
        (
            "Experiment C: Effect of Vote Threshold",
            "exp_c_vote_threshold.png",
            [
                (f"Low ({low_t})", base_rho, base_theta, low_t),
                (f"Medium ({med_t})", base_rho, base_theta, med_t),
                (f"High ({high_t})", base_rho, base_theta, high_t),
            ],
        ),
    ]

    report_lines = []
    report_lines.append("=" * 94)
    report_lines.append("HOUGH TRANSFORM PARAMETER EXPERIMENT RESULTS")
    report_lines.append("=" * 94)

    all_results = {}

    for group_title, fig_name, configs in groups:
        report_lines.append("")
        report_lines.append(group_title)
        report_lines.append("-" * 94)
        report_lines.append(
            f"{'Setting':<18} | {'Rho':>5} | {'Theta':>6} | {'Thresh':>6} | {'Lines':>6} | {'Detected':>8} | {'MeanErr':>9} | {'RMSE':>9} | {'Time(ms)':>8}"
        )
        report_lines.append("-" * 94)

        group_res = []
        for label, rho_r, theta_r, thresh in configs:
            res = _run_single_setting(
                label=label,
                original_bgr=original_bgr,
                working_bgr=working_bgr,
                edges=edges,
                scale=scale,
                rho_res=rho_r,
                theta_res=theta_r,
                threshold=thresh,
                ground_truth_corners=ground_truth_corners,
                border_config=border_config,
            )
            group_res.append(res)

            mean_s = f"{res['mean_error']:.2f}px" if res["mean_error"] is not None else "N/A"
            rmse_s = f"{res['rmse']:.2f}px" if res["rmse"] is not None else "N/A"
            det_s = "Yes" if res["detected"] else "No"
            report_lines.append(
                f"{label:<18} | {rho_r:>5.1f} | {theta_r:>6.1f} | {thresh:>6d} | "
                f"{res['num_lines']:>6d} | {det_s:>8} | {mean_s:>9} | {rmse_s:>9} | {res['time_ms']:>8.1f}"
            )

            # Save rectified image for each experiment variant when successful.
            if res["rectified"] is not None:
                safe_name = (
                    label.lower()
                    .replace(" ", "_")
                    .replace("=", "")
                    .replace("(", "")
                    .replace(")", "")
                )
                cv2.imwrite(
                    os.path.join(output_dir, f"rectified_{safe_name}.jpg"),
                    res["rectified"],
                )

        _save_group_figure(group_title, group_res, os.path.join(output_dir, fig_name))
        all_results[group_title] = group_res

    report_text = "\n".join(report_lines)
    report_path = os.path.join(output_dir, "experiment_results.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    return {
        "results": all_results,
        "report_text": report_text,
        "report_path": report_path,
    }
