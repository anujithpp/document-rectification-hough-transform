"""
OpenCV HoughLines comparison, interactive ground-truth corner selection,
corner error evaluation, and comparison figure generation.
"""

import itertools
import os
import cv2
import numpy as np

from document_detection import (
    detect_document_borders,
    draw_detected_document,
    line_angle_difference,
    sort_corners_tl_tr_br_bl,
)
from hough_transform import draw_hough_lines


CORNER_LABELS = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]


def opencv_hough_lines(
    edges,
    rho_res=1.0,
    theta_res=1.0,
    threshold=100,
    dedup_rho_px=15.0,
    dedup_theta_deg=8.0,
):
    """
    Detect lines using OpenCV's built-in cv2.HoughLines() for comparison.

    Uses the exact same edge image, rho resolution, theta resolution, and vote
    threshold as the manual Hough implementation. Because cv2.HoughLines only
    performs 3x3 local suppression, an optional deduplication pass (preserving
    OpenCV's descending vote order) removes near-duplicate responses on the
    same border so border pairing receives distinct candidate lines.

    Args:
        edges (np.ndarray): Binary edge image.
        rho_res (float): Distance resolution in pixels.
        theta_res (float): Angle resolution in degrees.
        threshold (int): Minimum accumulator vote threshold.
        dedup_rho_px (float): Minimum rho separation between retained lines.
        dedup_theta_deg (float): Minimum angular separation between retained lines.

    Returns:
        tuple: (dedup_lines, raw_lines)
            Each is a list of (rho, theta_rad, rank_score_or_votes) tuples.
    """
    raw = cv2.HoughLines(
        edges,
        rho=float(rho_res),
        theta=float(np.deg2rad(theta_res)),
        threshold=int(threshold),
    )

    if raw is None or len(raw) == 0:
        return [], []

    # Count edge pixel support for each OpenCV line so vote magnitudes are directly
    # meaningful when scoring candidate quadrilaterals.
    y_idxs, x_idxs = np.nonzero(edges)
    has_edges = len(x_idxs) > 0
    if has_edges:
        x_f = x_idxs.astype(np.float64)
        y_f = y_idxs.astype(np.float64)

    raw_lines = []
    half_rho = max(0.5, 0.5 * float(rho_res))
    for rank_idx, entry in enumerate(raw):
        rho_val = float(entry[0][0])
        theta_val = float(entry[0][1])
        if has_edges:
            dists = np.abs(x_f * np.cos(theta_val) + y_f * np.sin(theta_val) - rho_val)
            votes = int(np.sum(dists <= half_rho))
        else:
            votes = len(raw) - rank_idx
        raw_lines.append((rho_val, theta_val, votes))

    # Deduplicate adjacent OpenCV peaks while respecting 0/pi wrap and rho sign flip.
    dedup_lines = []
    tol_theta = np.deg2rad(dedup_theta_deg)
    for rho_val, theta_val, votes in raw_lines:
        is_duplicate = False
        for kept_rho, kept_theta, _ in dedup_lines:
            d_theta = line_angle_difference(theta_val, kept_theta)
            if d_theta <= tol_theta:
                # Align sign if wrapped across 0 / pi boundary.
                if abs(theta_val - kept_theta) > (np.pi / 2.0):
                    d_rho = abs((-rho_val) - kept_rho)
                else:
                    d_rho = abs(rho_val - kept_rho)
                if d_rho <= dedup_rho_px:
                    is_duplicate = True
                    break
        if not is_duplicate:
            dedup_lines.append((rho_val, theta_val, votes))

    return dedup_lines, raw_lines


def select_ground_truth_corners(image, max_display_w=1200, max_display_h=800):
    """
    Open an interactive OpenCV window for manual selection of the 4 document corners.

    Prompts the user to click:
        1. Top-Left
        2. Top-Right
        3. Bottom-Right
        4. Bottom-Left

    Scales the displayed image to fit within (max_display_w, max_display_h) and
    converts mouse coordinates back into original full-resolution image coordinates.

    Controls:
        - Left click: record next corner
        - 'z': undo last click
        - 'r': reset all clicks
        - Enter / Space: confirm once 4 corners are selected
        - Esc / 'q': cancel selection (returns None)

    Returns:
        np.ndarray or None: Shape (4, 2) float32 array in original image coordinates,
            or None if cancelled.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot display empty image for corner selection.")

    orig_h, orig_w = image.shape[:2]
    scale = min(
        1.0,
        float(max_display_w) / float(orig_w),
        float(max_display_h) / float(orig_h),
    )
    disp_w = max(1, int(round(orig_w * scale)))
    disp_h = max(1, int(round(orig_h * scale)))

    base_display = (
        cv2.resize(image, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image.copy()
    )

    clicks_display = []
    window_name = "Select 4 Ground-Truth Corners (TL, TR, BR, BL)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks_display) < 4:
            clicks_display.append((float(x), float(y)))

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)

    confirmed = False
    while True:
        canvas = base_display.copy()

        # Draw instructions banner.
        if len(clicks_display) < 4:
            prompt = f"Click corner {len(clicks_display) + 1}/4: {CORNER_LABELS[len(clicks_display)]} | [z] Undo [r] Reset [Esc] Skip"
        else:
            prompt = "4 corners selected! Press [Enter/Space] to confirm, [z] Undo, [r] Reset"

        cv2.rectangle(canvas, (0, 0), (disp_w, 36), (25, 25, 25), -1)
        cv2.putText(
            canvas,
            prompt,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Draw already-selected points and connecting polygon.
        for idx, (dx, dy) in enumerate(clicks_display):
            pt = (int(round(dx)), int(round(dy)))
            cv2.circle(canvas, pt, 6, (0, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.putText(
                canvas,
                CORNER_LABELS[idx],
                (pt[0] + 8, pt[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if len(clicks_display) >= 2:
            poly = np.rint(clicks_display).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                canvas,
                [poly],
                isClosed=(len(clicks_display) == 4),
                color=(0, 220, 0),
                thickness=2,
                lineType=cv2.LINE_AA,
            )

        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key in (27, ord("q")):  # Esc or q -> cancel
            break
        elif key == ord("r"):
            clicks_display.clear()
        elif key == ord("z") and clicks_display:
            clicks_display.pop()
        elif key in (13, 10, 32) and len(clicks_display) == 4:  # Enter or Space
            confirmed = True
            break

    cv2.destroyWindow(window_name)

    if not confirmed or len(clicks_display) != 4:
        return None

    # Convert display coordinates back to original full-resolution image coordinates.
    orig_corners = np.array(
        [[dx / scale, dy / scale] for (dx, dy) in clicks_display],
        dtype=np.float32,
    )
    return sort_corners_tl_tr_br_bl(orig_corners)


def compute_corner_errors(detected_corners, ground_truth_corners):
    """
    Compute per-corner Euclidean error, mean error, and RMSE against ground truth.

    Correspondence is made invariant to arbitrary point ordering by:
    1. Canonicalizing ground-truth corners into [Top-Left, Top-Right, Bottom-Right, Bottom-Left].
    2. Evaluating all 4! = 24 permutations of detected_corners and selecting the
       bijection minimizing total Euclidean distance.

    Formula:
        E = sqrt((x1 - x2)^2 + (y1 - y2)^2)

    Args:
        detected_corners (array-like): Shape (4, 2).
        ground_truth_corners (array-like): Shape (4, 2).

    Returns:
        dict: Contains:
            - "corner_errors": dict mapping label -> float distance (pixels)
            - "mean_error": float (pixels)
            - "rmse": float (pixels)
            - "matched_detected": np.ndarray (4, 2) matched to ground truth order
            - "ground_truth": np.ndarray (4, 2) canonicalized [TL, TR, BR, BL]
    """
    gt = sort_corners_tl_tr_br_bl(ground_truth_corners).astype(np.float64)
    det = np.asarray(detected_corners, dtype=np.float64).reshape(4, 2)

    best_perm = None
    best_total = float("inf")
    for perm in itertools.permutations(range(4)):
        reordered = det[list(perm)]
        dists = np.linalg.norm(reordered - gt, axis=1)
        total = float(np.sum(dists))
        if total < best_total:
            best_total = total
            best_perm = perm

    matched_det = det[list(best_perm)]
    errors = np.sqrt(np.sum((matched_det - gt) ** 2, axis=1))

    corner_errors = {
        CORNER_LABELS[i]: float(errors[i]) for i in range(4)
    }
    mean_error = float(np.mean(errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    return {
        "corner_errors": corner_errors,
        "mean_error": mean_error,
        "rmse": rmse,
        "matched_detected": matched_det.astype(np.float32),
        "ground_truth": gt.astype(np.float32),
    }


def format_evaluation_table(manual_eval, opencv_eval):
    """
    Format a readable comparison table of Manual Hough vs OpenCV Hough corner errors.
    """
    lines = []
    lines.append("=" * 68)
    lines.append("CORNER DETECTION ERROR COMPARISON (Euclidean Distance in Pixels)")
    lines.append("=" * 68)
    lines.append(f"{'Metric':<20} | {'Manual Hough (px)':>20} | {'OpenCV Hough (px)':>20}")
    lines.append("-" * 68)

    for label in CORNER_LABELS:
        m_val = f"{manual_eval['corner_errors'][label]:.2f}" if manual_eval else "N/A (failed)"
        o_val = f"{opencv_eval['corner_errors'][label]:.2f}" if opencv_eval else "N/A (failed)"
        lines.append(f"{label:<20} | {m_val:>20} | {o_val:>20}")

    lines.append("-" * 68)
    m_mean = f"{manual_eval['mean_error']:.2f}" if manual_eval else "N/A"
    o_mean = f"{opencv_eval['mean_error']:.2f}" if opencv_eval else "N/A"
    lines.append(f"{'Mean Error':<20} | {m_mean:>20} | {o_mean:>20}")

    m_rmse = f"{manual_eval['rmse']:.2f}" if manual_eval else "N/A"
    o_rmse = f"{opencv_eval['rmse']:.2f}" if opencv_eval else "N/A"
    lines.append(f"{'RMSE':<20} | {m_rmse:>20} | {o_rmse:>20}")
    lines.append("=" * 68)
    return "\n".join(lines)


def create_comparison_figure(
    original_bgr,
    manual_lines_img,
    opencv_lines_img,
    rectified_manual,
    rectified_opencv,
    ground_truth_corners=None,
    manual_eval=None,
    opencv_eval=None,
    output_path=None,
    show=False,
):
    """
    Generate a 6-panel visual comparison figure showing:
        1. Original photograph (with optional ground-truth corners)
        2. Manual Hough detected lines
        3. OpenCV Hough detected lines
        4. Manual Hough rectification
        5. OpenCV Hough rectification
        6. Corner error bar chart (or detection summary if ground truth absent)
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def to_rgb(bgr):
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    ax_list = axes.ravel()

    # Panel 1: Original photograph (+ optional ground truth overlay)
    orig_vis = original_bgr.copy()
    if ground_truth_corners is not None:
        pts = np.rint(ground_truth_corners).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(orig_vis, [pts], True, (0, 255, 255), 3, cv2.LINE_AA)
        for idx, (gx, gy) in enumerate(ground_truth_corners):
            cv2.circle(orig_vis, (int(round(gx)), int(round(gy))), 8, (0, 255, 255), -1)
    ax_list[0].imshow(to_rgb(orig_vis))
    ax_list[0].set_title(
        "1. Original Photograph" + (" (+ Ground Truth)" if ground_truth_corners is not None else "")
    )
    ax_list[0].axis("off")

    # Panel 2: Manual Hough lines
    ax_list[1].imshow(to_rgb(manual_lines_img))
    ax_list[1].set_title("2. Manual Hough Detected Lines")
    ax_list[1].axis("off")

    # Panel 3: OpenCV Hough lines
    ax_list[2].imshow(to_rgb(opencv_lines_img))
    ax_list[2].set_title("3. OpenCV HoughLines Detected Lines")
    ax_list[2].axis("off")

    # Panel 4: Rectified Manual
    if rectified_manual is not None:
        ax_list[3].imshow(to_rgb(rectified_manual))
        ax_list[3].set_title("4. Manual Hough Rectification (1240x1754)")
    else:
        ax_list[3].text(0.5, 0.5, "Manual Border Detection Failed", ha="center", va="center")
        ax_list[3].set_title("4. Manual Hough Rectification")
    ax_list[3].axis("off")

    # Panel 5: Rectified OpenCV
    if rectified_opencv is not None:
        ax_list[4].imshow(to_rgb(rectified_opencv))
        ax_list[4].set_title("5. OpenCV Hough Rectification (1240x1754)")
    else:
        ax_list[4].text(0.5, 0.5, "OpenCV Border Detection Failed", ha="center", va="center")
        ax_list[4].set_title("5. OpenCV Hough Rectification")
    ax_list[4].axis("off")

    # Panel 6: Corner errors bar chart or status summary
    ax_err = ax_list[5]
    if manual_eval is not None or opencv_eval is not None:
        categories = CORNER_LABELS + ["Mean", "RMSE"]
        x_pos = np.arange(len(categories))
        width = 0.36

        m_vals = (
            [manual_eval["corner_errors"][lbl] for lbl in CORNER_LABELS]
            + [manual_eval["mean_error"], manual_eval["rmse"]]
            if manual_eval
            else [0.0] * len(categories)
        )
        o_vals = (
            [opencv_eval["corner_errors"][lbl] for lbl in CORNER_LABELS]
            + [opencv_eval["mean_error"], opencv_eval["rmse"]]
            if opencv_eval
            else [0.0] * len(categories)
        )

        ax_err.bar(x_pos - width / 2, m_vals, width, label="Manual Hough", color="#1f77b4")
        ax_err.bar(x_pos + width / 2, o_vals, width, label="OpenCV Hough", color="#ff7f0e")
        ax_err.set_xticks(x_pos)
        ax_err.set_xticklabels(["TL", "TR", "BR", "BL", "Mean", "RMSE"])
        ax_err.set_ylabel("Euclidean Error (pixels)")
        ax_err.set_title("6. Corner Localization Error Comparison")
        ax_err.legend()
        ax_err.grid(axis="y", linestyle="--", alpha=0.4)
    else:
        ax_err.axis("off")
        ax_err.text(
            0.5,
            0.5,
            "No ground-truth corners provided.\nRun interactively without --skip-gt\nor pass --gt-corners to compute errors.",
            ha="center",
            va="center",
            fontsize=11,
        )
        ax_err.set_title("6. Corner Evaluation")

    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fig.savefig(output_path, dpi=150)

    if show:
        plt.show()

    plt.close(fig)


def run_opencv_comparison_pipeline(
    working_bgr,
    original_bgr,
    edges,
    scale,
    rho_res=1.0,
    theta_res=1.0,
    threshold=100,
    border_config=None,
):
    """
    Convenience helper that runs OpenCV HoughLines, detects borders, scales corners
    back to original coordinates, and prepares visualization of detected lines.
    """
    dedup_lines, raw_lines = opencv_hough_lines(
        edges,
        rho_res=rho_res,
        theta_res=theta_res,
        threshold=threshold,
    )
    detection = detect_document_borders(
        dedup_lines,
        working_bgr.shape,
        edges=edges,
        config=border_config,
    )
    lines_vis = draw_hough_lines(working_bgr, dedup_lines, color=(0, 200, 255), thickness=2, max_lines=30)
    if detection is not None:
        lines_vis = draw_detected_document(
            lines_vis,
            detection["corners"],
            border_lines=detection["lines"],
        )
    return {
        "dedup_lines": dedup_lines,
        "raw_lines": raw_lines,
        "detection_working": detection,
        "lines_vis": lines_vis,
    }
