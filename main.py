"""
Main CLI application for Document Rectification Using Hough Transform.

Usage example:
    python main.py --image input/document.jpg
    python main.py --image input/document.jpg --skip-gt
    python main.py --image input/document.jpg --rho-res 1 --theta-res 1 --threshold 100
"""

import argparse
import os
import sys
import cv2
import numpy as np

from document_detection import (
    DEFAULT_BORDER_CONFIG,
    detect_document_borders,
    draw_detected_document,
    scale_detection_to_original,
    sort_corners_tl_tr_br_bl,
)
from evaluation import (
    compute_corner_errors,
    create_comparison_figure,
    format_evaluation_table,
    run_opencv_comparison_pipeline,
    select_ground_truth_corners,
)
from experiments import run_parameter_experiments
from hough_transform import (
    draw_hough_lines,
    manual_hough_lines,
    preprocess_image,
    visualize_accumulator,
)
from rectification import A4_HEIGHT_150DPI, A4_WIDTH_150DPI, rectify_document


def parse_gt_corners_arg(raw_str):
    """
    Parse '--gt-corners' formatted as 'x1,y1;x2,y2;x3,y3;x4,y4'.
    """
    try:
        pairs = [part.strip() for part in raw_str.split(";") if part.strip()]
        if len(pairs) != 4:
            raise ValueError("Expected exactly 4 'x,y' points separated by ';'.")
        pts = []
        for pair in pairs:
            xs, ys = pair.split(",")
            pts.append([float(xs), float(ys)])
        return sort_corners_tl_tr_br_bl(np.array(pts, dtype=np.float32))
    except Exception as exc:
        raise ValueError(f"Invalid --gt-corners format '{raw_str}': {exc}") from exc


def has_gui_display():
    """Return True if an X11 or Wayland display appears available."""
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def show_preview_window(title, image, max_dim=1000):
    """Display an OpenCV preview window scaled to fit on screen and wait for a key."""
    h, w = image.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    disp = (
        cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image
    )
    cv2.imshow(title, disp)
    cv2.waitKey(0)
    cv2.destroyWindow(title)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Document Rectification Using Manual Hough Transform vs OpenCV HoughLines"
    )
    parser.add_argument(
        "--image",
        type=str,
        default="input/document.jpg",
        help="Path to the input document photograph (default: input/document.jpg)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory where output images and evaluation results are saved (default: output)",
    )
    parser.add_argument("--rho-res", type=float, default=1.0, help="Hough rho resolution in pixels (default: 1.0)")
    parser.add_argument("--theta-res", type=float, default=1.0, help="Hough theta resolution in degrees (default: 1.0)")
    parser.add_argument(
        "--threshold",
        type=int,
        default=None,
        help="Accumulator vote threshold (default: adaptive ~14%% of min working dimension)",
    )
    parser.add_argument("--canny-low", type=int, default=50, help="Canny lower threshold (default: 50)")
    parser.add_argument("--canny-high", type=int, default=150, help="Canny upper threshold (default: 150)")
    parser.add_argument(
        "--max-dim",
        type=int,
        default=1200,
        help="Max working image dimension for edge/Hough detection (0 disables resizing, default: 1200)",
    )
    parser.add_argument(
        "--skip-gt",
        action="store_true",
        help="Skip interactive manual ground-truth corner selection",
    )
    parser.add_argument(
        "--gt-corners",
        type=str,
        default=None,
        help="Optional pre-specified ground-truth corners as 'x1,y1;x2,y2;x3,y3;x4,y4'",
    )
    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Skip running the rho/theta/threshold parameter sensitivity experiments",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display intermediate and rectified OpenCV windows interactively",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load and preprocess the photograph.
    print(f"[1/10] Loading and preprocessing image: {args.image}")
    try:
        prep = preprocess_image(
            args.image,
            canny_low=args.canny_low,
            canny_high=args.canny_high,
            max_dim=args.max_dim if args.max_dim > 0 else None,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    original_bgr = prep["original"]
    working_bgr = prep["working"]
    edges = prep["edges"]
    scale = prep["scale"]

    orig_h, orig_w = original_bgr.shape[:2]
    work_h, work_w = working_bgr.shape[:2]
    print(f"       Original size: {orig_w}x{orig_h} | Working size: {work_w}x{work_h} (scale={scale:.4f})")

    # Adaptive vote threshold if user did not specify one explicitly.
    vote_threshold = (
        int(args.threshold)
        if args.threshold is not None
        else max(45, int(round(0.09 * min(work_h, work_w))))
    )
    print(
        f"       Hough params: rho_res={args.rho_res}px, theta_res={args.theta_res}deg, threshold={vote_threshold}"
    )

    # 2. Save (and optionally display) Canny edge image.
    edges_path = os.path.join(args.output_dir, "edges.jpg")
    cv2.imwrite(edges_path, edges)
    print(f"[2/10] Saved edge image -> {edges_path}")
    if args.show and has_gui_display():
        show_preview_window("Canny Edges", edges)

    # 3. Run manual Hough Transform from scratch.
    print("[3/10] Running Manual Hough Transform (from scratch)...")
    manual_lines, accumulator, rhos, thetas = manual_hough_lines(
        edges,
        rho_res=args.rho_res,
        theta_res=args.theta_res,
        threshold=vote_threshold,
    )
    print(f"       Manual Hough detected {len(manual_lines)} candidate lines.")

    acc_path = os.path.join(args.output_dir, "hough_accumulator.png")
    visualize_accumulator(
        accumulator,
        rhos,
        thetas,
        detected_lines=manual_lines,
        output_path=acc_path,
        show=False,
    )
    print(f"       Saved Hough accumulator visualization -> {acc_path}")

    # 4. Detect document borders from manual Hough lines.
    print("[4/10] Detecting 4 document borders (Manual Hough)...")
    border_cfg = dict(DEFAULT_BORDER_CONFIG)
    manual_det_work = detect_document_borders(
        manual_lines,
        working_bgr.shape,
        edges=edges,
        config=border_cfg,
    )
    manual_det_orig = scale_detection_to_original(manual_det_work, scale)

    manual_lines_vis = draw_hough_lines(
        working_bgr, manual_lines, color=(0, 255, 0), thickness=2, max_lines=30
    )
    if manual_det_work is not None:
        manual_lines_vis = draw_detected_document(
            manual_lines_vis,
            manual_det_work["corners"],
            border_lines=manual_det_work["lines"],
        )
        print("       Manual Hough corners (original image coords):")
        for lbl, pt in zip(["TL", "TR", "BR", "BL"], manual_det_orig["corners"]):
            print(f"         {lbl}: ({pt[0]:.1f}, {pt[1]:.1f})")
    else:
        print("       Warning: Manual Hough could not find 4 valid document borders.")

    manual_lines_path = os.path.join(args.output_dir, "manual_hough_lines.jpg")
    cv2.imwrite(manual_lines_path, manual_lines_vis)
    print(f"       Saved manual Hough line detection -> {manual_lines_path}")

    # 5. Rectify page using Manual Hough corners.
    rectified_manual = None
    rect_manual_path = os.path.join(args.output_dir, "rectified_manual.jpg")
    if manual_det_orig is not None:
        print(f"[5/10] Rectifying document ({A4_WIDTH_150DPI}x{A4_HEIGHT_150DPI}) using Manual Hough...")
        rectified_manual, _ = rectify_document(original_bgr, manual_det_orig["corners"])
        cv2.imwrite(rect_manual_path, rectified_manual)
        print(f"       Saved manual rectification -> {rect_manual_path}")
        if args.show and has_gui_display():
            show_preview_window("Rectified Document (Manual Hough)", rectified_manual)
    else:
        print("[5/10] Skipping manual rectification (borders not detected).")

    # 6. Run OpenCV cv2.HoughLines() comparison.
    print("[6/10] Running OpenCV cv2.HoughLines() comparison...")
    opencv_res = run_opencv_comparison_pipeline(
        working_bgr=working_bgr,
        original_bgr=original_bgr,
        edges=edges,
        scale=scale,
        rho_res=args.rho_res,
        theta_res=args.theta_res,
        threshold=vote_threshold,
        border_config=border_cfg,
    )
    opencv_det_work = opencv_res["detection_working"]
    opencv_det_orig = scale_detection_to_original(opencv_det_work, scale)
    print(
        f"       OpenCV Hough detected {len(opencv_res['raw_lines'])} raw lines "
        f"({len(opencv_res['dedup_lines'])} after NMS deduplication)."
    )

    opencv_lines_path = os.path.join(args.output_dir, "opencv_hough_lines.jpg")
    cv2.imwrite(opencv_lines_path, opencv_res["lines_vis"])
    print(f"       Saved OpenCV Hough line detection -> {opencv_lines_path}")

    # 7. Rectify page using OpenCV Hough corners.
    rectified_opencv = None
    rect_opencv_path = os.path.join(args.output_dir, "rectified_opencv.jpg")
    if opencv_det_orig is not None:
        print(f"[7/10] Rectifying document ({A4_WIDTH_150DPI}x{A4_HEIGHT_150DPI}) using OpenCV Hough...")
        rectified_opencv, _ = rectify_document(original_bgr, opencv_det_orig["corners"])
        cv2.imwrite(rect_opencv_path, rectified_opencv)
        print(f"       Saved OpenCV rectification -> {rect_opencv_path}")
    else:
        print("[7/10] Skipping OpenCV rectification (borders not detected).")

    # 8. Manual ground-truth corner selection (or CLI override / skip).
    gt_corners = None
    if args.gt_corners:
        try:
            gt_corners = parse_gt_corners_arg(args.gt_corners)
            print("[8/10] Loaded ground-truth corners from --gt-corners.")
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    elif args.skip_gt:
        print("[8/10] Skipping manual ground-truth corner selection (--skip-gt).")
    elif not has_gui_display():
        print("[8/10] No GUI display detected; skipping interactive corner selection.")
    else:
        print("[8/10] Opening interactive window for manual ground-truth corner selection...")
        gt_corners = select_ground_truth_corners(original_bgr)
        if gt_corners is None:
            print("       Manual corner selection cancelled by user.")

    # 9. Calculate and display corner errors + comparison figure.
    print("[9/10] Evaluating results and generating comparison outputs...")
    manual_eval = (
        compute_corner_errors(manual_det_orig["corners"], gt_corners)
        if (gt_corners is not None and manual_det_orig is not None)
        else None
    )
    opencv_eval = (
        compute_corner_errors(opencv_det_orig["corners"], gt_corners)
        if (gt_corners is not None and opencv_det_orig is not None)
        else None
    )

    eval_lines = []
    eval_lines.append("DOCUMENT RECTIFICATION EVALUATION REPORT")
    eval_lines.append(f"Input Image: {args.image} ({orig_w}x{orig_h})")
    eval_lines.append(
        f"Parameters: rho_res={args.rho_res} px, theta_res={args.theta_res} deg, threshold={vote_threshold}"
    )
    eval_lines.append(f"Manual Hough lines: {len(manual_lines)}")
    eval_lines.append(
        f"OpenCV Hough lines: {len(opencv_res['raw_lines'])} raw, {len(opencv_res['dedup_lines'])} deduplicated"
    )
    eval_lines.append("")

    if gt_corners is not None:
        eval_lines.append("Ground-Truth Corners (TL, TR, BR, BL):")
        for lbl, pt in zip(["TL", "TR", "BR", "BL"], gt_corners):
            eval_lines.append(f"  {lbl}: ({pt[0]:.2f}, {pt[1]:.2f})")
        eval_lines.append("")
        table_str = format_evaluation_table(manual_eval, opencv_eval)
        eval_lines.append(table_str)
        print("\n" + table_str)
    else:
        eval_lines.append("Ground-truth corners: Not provided (evaluation metrics skipped).")
        if manual_det_orig is not None:
            eval_lines.append("Manual Hough Detected Corners (TL, TR, BR, BL):")
            for lbl, pt in zip(["TL", "TR", "BR", "BL"], manual_det_orig["corners"]):
                eval_lines.append(f"  {lbl}: ({pt[0]:.2f}, {pt[1]:.2f})")
        if opencv_det_orig is not None:
            eval_lines.append("OpenCV Hough Detected Corners (TL, TR, BR, BL):")
            for lbl, pt in zip(["TL", "TR", "BR", "BL"], opencv_det_orig["corners"]):
                eval_lines.append(f"  {lbl}: ({pt[0]:.2f}, {pt[1]:.2f})")

    eval_report_path = os.path.join(args.output_dir, "evaluation_results.txt")
    with open(eval_report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(eval_lines) + "\n")
    print(f"       Saved evaluation report -> {eval_report_path}")

    comp_fig_path = os.path.join(args.output_dir, "corner_comparison.png")
    create_comparison_figure(
        original_bgr=working_bgr,
        manual_lines_img=manual_lines_vis,
        opencv_lines_img=opencv_res["lines_vis"],
        rectified_manual=rectified_manual,
        rectified_opencv=rectified_opencv,
        ground_truth_corners=(gt_corners * scale) if gt_corners is not None else None,
        manual_eval=manual_eval,
        opencv_eval=opencv_eval,
        output_path=comp_fig_path,
        show=False,
    )
    print(f"       Saved visual comparison -> {comp_fig_path}")

    # 10. Parameter sensitivity experiments.
    if not args.skip_experiments:
        print("[10/10] Running parameter sensitivity experiments (rho, theta, threshold)...")
        exp_dir = os.path.join(args.output_dir, "experiments")
        exp_out = run_parameter_experiments(
            original_bgr=original_bgr,
            working_bgr=working_bgr,
            edges=edges,
            scale=scale,
            output_dir=exp_dir,
            base_rho=args.rho_res,
            base_theta=args.theta_res,
            base_threshold=vote_threshold,
            ground_truth_corners=gt_corners,
            border_config=border_cfg,
        )
        print(exp_out["report_text"])
        print(f"       Saved experiment outputs -> {exp_dir}")
    else:
        print("[10/10] Skipping parameter experiments (--skip-experiments).")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
