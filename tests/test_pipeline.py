"""
Automated tests for the Document Rectification project.
"""

import ast
import os
import sys
import cv2
import numpy as np
import pytest

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from document_detection import (
    detect_document_borders,
    intersect_hough_lines,
    sort_corners_tl_tr_br_bl,
)
from evaluation import compute_corner_errors, opencv_hough_lines
from hough_transform import (
    compute_hough_accumulator,
    manual_hough_lines,
    non_maximum_suppression,
    preprocess_image,
)
from main import main as cli_main
from rectification import A4_HEIGHT_150DPI, A4_WIDTH_150DPI, rectify_document


def create_synthetic_oblique_a4_scene(width=1200, height=900):
    """
    Create a synthetic oblique (~22 deg) printed A4 page on a textured desk
    with interior text blocks and a desk edge, returning (image, true_corners).
    """
    rng = np.random.default_rng(42)

    # Textured wooden desk background.
    desk = np.full((height, width, 3), (75, 105, 135), dtype=np.uint8)
    noise = rng.integers(-10, 11, size=(height, width, 3), dtype=np.int16)
    desk = np.clip(desk.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Add a strong diagonal/horizontal desk edge and a pen-like object outside the page.
    cv2.line(desk, (0, 60), (width - 1, 80), (40, 55, 70), 4)
    cv2.rectangle(desk, (40, 200), (110, 720), (35, 35, 45), -1)

    # Create a crisp A4 page with printed text lines inside.
    page_w, page_h = 620, 877
    page = np.full((page_h, page_w, 3), 245, dtype=np.uint8)
    cv2.putText(page, "DIVP EXAM DOCUMENT", (60, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (25, 25, 25), 3)
    cv2.line(page, (60, 120), (page_w - 60, 120), (40, 40, 40), 3)
    for row in range(180, 780, 45):
        line_len = int(rng.integers(320, page_w - 130))
        cv2.line(page, (65, row), (65 + line_len, row), (50, 50, 50), 4)

    # Oblique perspective projection (approx 22-degree tilt + slight in-plane rotation).
    src_pts = np.array(
        [[0, 0], [page_w - 1, 0], [page_w - 1, page_h - 1], [0, page_h - 1]],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [
            [0.30 * width, 0.13 * height],   # TL (foreshortened top)
            [0.69 * width, 0.15 * height],   # TR
            [0.77 * width, 0.88 * height],   # BR (wider bottom)
            [0.22 * width, 0.84 * height],   # BL
        ],
        dtype=np.float32,
    )

    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_page = cv2.warpPerspective(page, H, (width, height))
    mask = np.zeros((page_h, page_w), dtype=np.uint8)
    mask[:, :] = 255
    warped_mask = cv2.warpPerspective(mask, H, (width, height))

    scene = desk.copy()
    scene[warped_mask > 127] = warped_page[warped_mask > 127]
    return scene, dst_pts


def test_manual_hough_does_not_call_opencv_hough():
    """Ensure hough_transform.py contains zero calls to cv2.HoughLines / HoughLinesP."""
    src_path = os.path.join(PROJECT_DIR, "hough_transform.py")
    with open(src_path, "r", encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert "houghlines" not in node.attr.lower(), f"Forbidden OpenCV Hough call: {node.attr}"


def test_nms_periodic_theta_wrap_and_rho_sign_flip():
    """
    A peak at (rho=+200, theta=0 deg) and a slightly weaker neighbor at
    (rho=-202, theta=179 deg) represent nearly the same vertical line across the
    0/180 wrap boundary. Periodic NMS must suppress the wrapped neighbor.
    """
    edges = np.zeros((300, 300), dtype=np.uint8)
    acc, rhos, thetas = compute_hough_accumulator(edges, rho_res=1.0, theta_res=1.0)

    r_pos200 = int(np.argmin(np.abs(rhos - 200.0)))
    r_neg202 = int(np.argmin(np.abs(rhos - (-202.0))))

    acc[r_pos200, 0] = 150       # theta = 0 deg, rho = +200
    acc[r_neg202, 179] = 140     # theta = 179 deg, rho = -202 (wrapped neighbor!)

    peaks = non_maximum_suppression(
        acc, rhos, thetas, threshold=100, nms_rho_px=10.0, nms_theta_deg=5.0
    )
    assert len(peaks) == 1
    assert peaks[0][2] == 150


def test_manual_hough_detects_known_lines():
    """Verify accumulator voting and NMS recover exact lines on a clean rectangle."""
    edges = np.zeros((200, 200), dtype=np.uint8)
    edges[40, 30:170] = 255
    edges[160, 30:170] = 255
    edges[40:160, 30] = 255
    edges[40:160, 170] = 255

    lines, _, _, _ = manual_hough_lines(edges, rho_res=1.0, theta_res=1.0, threshold=80)
    assert len(lines) == 4
    det = detect_document_borders(lines, edges.shape, edges=edges)
    assert det is not None
    expected = np.array([[30, 40], [170, 40], [170, 160], [30, 160]], dtype=np.float32)
    err = compute_corner_errors(det["corners"], expected)
    assert err["rmse"] <= 2.5


def test_corner_error_invariant_to_ordering():
    """Shuffling detected corners must not alter per-corner or RMSE metrics."""
    gt = np.array([[100, 100], [500, 120], [520, 700], [80, 680]], dtype=np.float32)
    det = gt + np.array([[3.0, -4.0], [-2.0, 1.0], [0.0, 5.0], [-3.0, 4.0]], dtype=np.float32)

    res_ordered = compute_corner_errors(det, gt)
    res_shuffled = compute_corner_errors(det[[2, 0, 3, 1]], gt[[1, 3, 0, 2]])

    assert res_ordered["rmse"] == pytest.approx(res_shuffled["rmse"], abs=1e-5)
    assert res_ordered["mean_error"] == pytest.approx(res_shuffled["mean_error"], abs=1e-5)


def test_missing_image_handled_cleanly(tmp_path):
    """Missing input image raises FileNotFoundError in preprocess and exits 1 in CLI."""
    missing = str(tmp_path / "does_not_exist.jpg")
    with pytest.raises(FileNotFoundError):
        preprocess_image(missing)

    exit_code = cli_main(["--image", missing, "--skip-gt", "--skip-experiments"])
    assert exit_code == 1


def test_end_to_end_synthetic_document_and_cli(tmp_path):
    """Run full pipeline (manual + OpenCV + experiments + error eval) on synthetic A4."""
    scene, true_corners = create_synthetic_oblique_a4_scene()
    img_path = str(tmp_path / "synthetic_doc.jpg")
    out_dir = str(tmp_path / "output")
    cv2.imwrite(img_path, scene)

    gt_arg = ";".join(f"{x:.1f},{y:.1f}" for x, y in true_corners)
    exit_code = cli_main([
        "--image", img_path,
        "--output-dir", out_dir,
        "--gt-corners", gt_arg,
    ])
    assert exit_code == 0

    expected_files = [
        "edges.jpg",
        "hough_accumulator.png",
        "manual_hough_lines.jpg",
        "opencv_hough_lines.jpg",
        "rectified_manual.jpg",
        "rectified_opencv.jpg",
        "corner_comparison.png",
        "evaluation_results.txt",
        os.path.join("experiments", "experiment_results.txt"),
        os.path.join("experiments", "exp_a_rho_resolution.png"),
        os.path.join("experiments", "exp_b_theta_resolution.png"),
        os.path.join("experiments", "exp_c_vote_threshold.png"),
    ]
    for rel in expected_files:
        full = os.path.join(out_dir, rel)
        assert os.path.isfile(full), f"Missing output file: {full}"

    rect_manual = cv2.imread(os.path.join(out_dir, "rectified_manual.jpg"))
    rect_opencv = cv2.imread(os.path.join(out_dir, "rectified_opencv.jpg"))
    assert rect_manual.shape[:2] == (A4_HEIGHT_150DPI, A4_WIDTH_150DPI)
    assert rect_opencv.shape[:2] == (A4_HEIGHT_150DPI, A4_WIDTH_150DPI)

    with open(os.path.join(out_dir, "evaluation_results.txt"), "r", encoding="utf-8") as f:
        report = f.read()
    assert "Mean Error" in report and "RMSE" in report
