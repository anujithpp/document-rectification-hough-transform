"""
Document border detection from Hough lines using geometric and edge-support constraints.

Given candidate lines (rho, theta, votes) from either the manual Hough Transform or
OpenCV's cv2.HoughLines(), this module:
1. Groups lines into two approximately perpendicular orientation families, properly
   handling the 0/180 degree wrap-around of theta and sign reversal of rho.
2. Evaluates pairs of opposite borders from each family to form candidate quadrilaterals.
3. Rejects irrelevant desk edges and interior text lines using geometric validation
   (convexity, corner angles, area bounds, aspect ratio) and edge coverage along
   the four finite document segments.
4. Intersects adjacent borders to compute the four corners and orders them
   consistently as: [Top-left, Top-right, Bottom-right, Bottom-left].
"""

import cv2
import numpy as np


DEFAULT_BORDER_CONFIG = {
    "max_total_lines": 80,
    "max_lines_per_family": 25,
    "family_angle_tol_deg": 25.0,
    "max_opposite_angle_diff_deg": 25.0,
    "min_intersection_angle_deg": 40.0,
    "min_side_ratio": 0.15,
    "min_area_ratio": 0.08,
    "max_area_ratio": 0.96,
    "min_corner_angle_deg": 40.0,
    "max_corner_angle_deg": 140.0,
    "min_aspect_ratio": 0.95,
    "max_aspect_ratio": 2.6,
    "corner_margin_ratio": 0.10,
    "edge_dilate_ksize": 5,
    "min_edge_support": 0.25,
}


def line_angle_difference(theta1, theta2):
    """
    Compute the smallest undirected angular difference between two line normals
    in [0, pi/2] radians, accounting for pi (180 deg) periodicity.
    """
    diff = abs((float(theta1) - float(theta2)) % np.pi)
    return min(diff, np.pi - diff)


def align_line_to_reference(rho, theta, ref_theta):
    """
    Represent (rho, theta) using the equivalent representation closest to ref_theta.

    Since (rho, theta) and (-rho, theta +/- pi) describe the same geometric line,
    aligning theta near ref_theta ensures signed rho values are directly comparable
    even across the 0 / pi boundary.
    """
    best_rho = float(rho)
    best_theta = float(theta)
    best_dist = abs(best_theta - ref_theta)

    for k in (-1, 1):
        cand_theta = float(theta) + k * np.pi
        cand_dist = abs(cand_theta - ref_theta)
        if cand_dist < best_dist:
            best_dist = cand_dist
            best_theta = cand_theta
            best_rho = -float(rho)

    return best_rho, best_theta


def intersect_hough_lines(line1, line2, min_angle_deg=15.0):
    """
    Calculate the intersection point (x, y) of two lines given in (rho, theta) form.

    Solves the 2x2 linear system:
        x * cos(theta1) + y * sin(theta1) = rho1
        x * cos(theta2) + y * sin(theta2) = rho2

    Determinant = cos(theta1)*sin(theta2) - sin(theta1)*cos(theta2) = sin(theta2 - theta1).

    Returns:
        np.ndarray or None: (x, y) float64 coordinates, or None if nearly parallel.
    """
    rho1, theta1 = float(line1[0]), float(line1[1])
    rho2, theta2 = float(line2[0]), float(line2[1])

    cos1, sin1 = np.cos(theta1), np.sin(theta1)
    cos2, sin2 = np.cos(theta2), np.sin(theta2)

    det = cos1 * sin2 - sin1 * cos2
    if abs(det) < np.sin(np.deg2rad(min_angle_deg)):
        return None

    x = (rho1 * sin2 - rho2 * sin1) / det
    y = (rho2 * cos1 - rho1 * cos2) / det
    return np.array([x, y], dtype=np.float64)


def sort_corners_tl_tr_br_bl(points):
    """
    Consistently order 4 corner points into [Top-left, Top-right, Bottom-right, Bottom-left].

    First orders points clockwise around their centroid (in image coordinates where
    +x is right and +y is down) so the polygon never self-intersects, then rotates
    the cyclic order so the top-left corner (smallest x + y) is first.

    Args:
        points (array-like): 4 points of shape (4, 2).

    Returns:
        np.ndarray: Ordered points of shape (4, 2), dtype float32.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    centroid = np.mean(pts, axis=0)

    # In image coords (y down), ascending atan2(dy, dx) moves clockwise around centroid.
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    cw_pts = pts[np.argsort(angles)]

    # Top-left corner has the minimum (x + y) sum among the four corners.
    tl_idx = int(np.argmin(cw_pts[:, 0] + cw_pts[:, 1]))
    ordered = np.roll(cw_pts, -tl_idx, axis=0)
    return ordered.astype(np.float32)


def is_convex_quad(corners):
    """
    Check whether 4 ordered corners [TL, TR, BR, BL] form a strictly convex quadrilateral.
    """
    pts = np.asarray(corners, dtype=np.float64)
    cross_signs = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        if abs(cross) < 1e-6:
            return False
        cross_signs.append(cross > 0)
    return all(cross_signs) or not any(cross_signs)


def quad_area(corners):
    """Compute area of a 4-vertex polygon using the shoelace formula."""
    pts = np.asarray(corners, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def compute_corner_angles_deg(corners):
    """Compute the 4 interior angles (in degrees) of an ordered quadrilateral."""
    pts = np.asarray(corners, dtype=np.float64)
    angles = []
    for i in range(4):
        p_prev = pts[(i - 1) % 4]
        p_curr = pts[i]
        p_next = pts[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return []
        cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        angles.append(float(np.rad2deg(np.arccos(cos_a))))
    return angles


def compute_segment_edge_support(dilated_edges, p1, p2, num_samples=64):
    """
    Measure what fraction of the finite line segment p1 -> p2 is supported by edge pixels.

    This rejects desk edges extending beyond the document and helps distinguish full
    page boundaries from short or broken interior text lines.
    """
    h, w = dilated_edges.shape[:2]
    ts = np.linspace(0.05, 0.95, num_samples)
    xs = np.rint(p1[0] + ts * (p2[0] - p1[0])).astype(np.int32)
    ys = np.rint(p1[1] + ts * (p2[1] - p1[1])).astype(np.int32)

    in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if not np.any(in_bounds):
        return 0.0

    hits = np.zeros(num_samples, dtype=bool)
    hits[in_bounds] = dilated_edges[ys[in_bounds], xs[in_bounds]] > 0
    return float(np.mean(hits))


def group_perpendicular_families(lines, family_angle_tol_deg=25.0, max_lines_per_family=12):
    """
    Find candidate pairs of approximately perpendicular orientation families.

    Tests distinct dominant orientations among the top-voted lines so that a single
    strong diagonal desk edge does not hijack the orientation axes.

    Returns:
        list[tuple]: Candidate (ref_theta, family1, family2) sorted by combined votes.
    """
    if len(lines) < 4:
        return []

    tol_rad = np.deg2rad(family_angle_tol_deg)
    anchor_thetas = []
    min_anchor_sep = np.deg2rad(8.0)

    # Collect distinct candidate orientation modes in [0, pi/2) to avoid duplicate (F1, F2)/(F2, F1).
    for _, theta, _ in lines[:25]:
        t_mod = float(theta) % (np.pi / 2.0)
        if all(line_angle_difference(t_mod, existing) > min_anchor_sep for existing in anchor_thetas):
            anchor_thetas.append(t_mod)

    # Include standard horizontal/vertical reference in case top lines are slightly tilted.
    if not anchor_thetas:
        anchor_thetas = [0.0]

    candidates = []
    for ref_theta in anchor_thetas:
        perp_theta = (ref_theta + np.pi / 2.0) % np.pi
        fam1 = []
        fam2 = []

        for line in lines:
            rho, theta, votes = float(line[0]), float(line[1]), int(line[2])
            d1 = line_angle_difference(theta, ref_theta)
            d2 = line_angle_difference(theta, perp_theta)

            if d1 <= tol_rad and d1 <= d2:
                aligned_rho, aligned_theta = align_line_to_reference(rho, theta, ref_theta)
                fam1.append((aligned_rho, aligned_theta, votes))
            elif d2 <= tol_rad and d2 < d1:
                aligned_rho, aligned_theta = align_line_to_reference(rho, theta, perp_theta)
                fam2.append((aligned_rho, aligned_theta, votes))

        if len(fam1) >= 2 and len(fam2) >= 2:
            fam1 = sorted(fam1, key=lambda x: x[2], reverse=True)[:max_lines_per_family]
            fam2 = sorted(fam2, key=lambda x: x[2], reverse=True)[:max_lines_per_family]
            combined_votes = sum(x[2] for x in fam1[:4]) + sum(x[2] for x in fam2[:4])
            candidates.append((combined_votes, ref_theta, fam1, fam2))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(ref_t, f1, f2) for _, ref_t, f1, f2 in candidates]


def detect_document_borders(lines, image_shape, edges=None, config=None):
    """
    Detect the four borders and sorted corners of an A4 document from Hough lines.

    Args:
        lines (list): Sequence of (rho, theta_rad, votes) tuples sorted by votes desc.
        image_shape (tuple): (height, width, ...) of the image matching line coordinates.
        edges (np.ndarray, optional): Binary edge image used to verify segment support.
        config (dict, optional): Overrides for DEFAULT_BORDER_CONFIG thresholds.

    Returns:
        dict or None: If a valid document quadrilateral is detected, returns:
            - "corners": np.ndarray shape (4, 2) float32 in [TL, TR, BR, BL] order
            - "lines": list of 4 selected (rho, theta, votes) lines
            - "family1": list of lines in orientation family 1
            - "family2": list of lines in orientation family 2
            - "score": float candidate quality score
            - "metrics": dict with area_ratio, aspect_ratio, corner_angles, edge_support
        Returns None if fewer than 4 valid borders or no plausible quad is found.
    """
    cfg = dict(DEFAULT_BORDER_CONFIG)
    if config:
        cfg.update(config)

    if not lines or len(lines) < 4:
        return None

    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    img_area = float(img_h * img_w)
    if img_area <= 0:
        return None

    top_lines = sorted(lines, key=lambda x: x[2], reverse=True)[: cfg["max_total_lines"]]
    max_votes = float(max(item[2] for item in top_lines)) or 1.0

    family_candidates = group_perpendicular_families(
        top_lines,
        family_angle_tol_deg=cfg["family_angle_tol_deg"],
        max_lines_per_family=cfg["max_lines_per_family"],
    )
    if not family_candidates:
        return None

    dilated_edges = None
    if edges is not None and edges.size > 0:
        k = int(cfg["edge_dilate_ksize"])
        if k > 1:
            kernel = np.ones((k, k), dtype=np.uint8)
            dilated_edges = cv2.dilate(edges, kernel)
        else:
            dilated_edges = edges

    min_side_px = cfg["min_side_ratio"] * float(min(img_h, img_w))
    margin_x = cfg["corner_margin_ratio"] * float(img_w)
    margin_y = cfg["corner_margin_ratio"] * float(img_h)
    max_opp_diff_rad = np.deg2rad(cfg["max_opposite_angle_diff_deg"])

    best_result = None

    # Evaluate up to top 4 orientation family pairs.
    for _, fam1, fam2 in family_candidates[:4]:
        # Pre-check pairs inside fam1 and fam2.
        pairs1 = []
        for i in range(len(fam1)):
            for j in range(i + 1, len(fam1)):
                l1a, l1b = fam1[i], fam1[j]
                if line_angle_difference(l1a[1], l1b[1]) > max_opp_diff_rad:
                    continue
                # Quick separation check around image center.
                cx, cy = img_w * 0.5, img_h * 0.5
                d1 = cx * np.cos(l1a[1]) + cy * np.sin(l1a[1]) - l1a[0]
                d2 = cx * np.cos(l1b[1]) + cy * np.sin(l1b[1]) - l1b[0]
                if abs(d1 - d2) < min_side_px:
                    continue
                pairs1.append((l1a, l1b))

        pairs2 = []
        for i in range(len(fam2)):
            for j in range(i + 1, len(fam2)):
                l2a, l2b = fam2[i], fam2[j]
                if line_angle_difference(l2a[1], l2b[1]) > max_opp_diff_rad:
                    continue
                cx, cy = img_w * 0.5, img_h * 0.5
                d1 = cx * np.cos(l2a[1]) + cy * np.sin(l2a[1]) - l2a[0]
                d2 = cx * np.cos(l2b[1]) + cy * np.sin(l2b[1]) - l2b[0]
                if abs(d1 - d2) < min_side_px:
                    continue
                pairs2.append((l2a, l2b))

        for l1a, l1b in pairs1:
            for l2a, l2b in pairs2:
                p_aa = intersect_hough_lines(l1a, l2a, cfg["min_intersection_angle_deg"])
                p_ab = intersect_hough_lines(l1a, l2b, cfg["min_intersection_angle_deg"])
                p_bb = intersect_hough_lines(l1b, l2b, cfg["min_intersection_angle_deg"])
                p_ba = intersect_hough_lines(l1b, l2a, cfg["min_intersection_angle_deg"])

                if p_aa is None or p_ab is None or p_bb is None or p_ba is None:
                    continue

                raw_pts = np.array([p_aa, p_ab, p_bb, p_ba], dtype=np.float64)

                # Reject quadrilaterals whose corners fall far outside the image frame.
                if (
                    np.any(raw_pts[:, 0] < -margin_x)
                    or np.any(raw_pts[:, 0] > img_w + margin_x)
                    or np.any(raw_pts[:, 1] < -margin_y)
                    or np.any(raw_pts[:, 1] > img_h + margin_y)
                ):
                    continue

                corners = sort_corners_tl_tr_br_bl(raw_pts)
                if not is_convex_quad(corners):
                    continue

                area = quad_area(corners)
                area_ratio = area / img_area
                if area_ratio < cfg["min_area_ratio"] or area_ratio > cfg["max_area_ratio"]:
                    continue

                # Check all 4 side lengths.
                sides = [
                    float(np.linalg.norm(corners[(k + 1) % 4] - corners[k]))
                    for k in range(4)
                ]
                if min(sides) < min_side_px:
                    continue

                # Check interior corner angles for perspective plausibility.
                c_angles = compute_corner_angles_deg(corners)
                if (
                    len(c_angles) != 4
                    or min(c_angles) < cfg["min_corner_angle_deg"]
                    or max(c_angles) > cfg["max_corner_angle_deg"]
                ):
                    continue

                # Approximate aspect ratio between average opposite side lengths.
                width_est = 0.5 * (sides[0] + sides[2])
                height_est = 0.5 * (sides[1] + sides[3])
                aspect = max(width_est, height_est) / max(1e-6, min(width_est, height_est))
                if aspect < cfg["min_aspect_ratio"] or aspect > cfg["max_aspect_ratio"]:
                    continue

                # Compute edge coverage along the 4 finite border segments.
                if dilated_edges is not None:
                    side_supports = [
                        compute_segment_edge_support(
                            dilated_edges, corners[k], corners[(k + 1) % 4]
                        )
                        for k in range(4)
                    ]
                    min_sup = min(side_supports)
                    mean_sup = float(np.mean(side_supports))
                    if min_sup < cfg["min_edge_support"]:
                        continue
                    edge_score = min_sup * mean_sup
                else:
                    side_supports = [1.0, 1.0, 1.0, 1.0]
                    edge_score = 1.0

                # Combine finite-segment edge support (rejects desk clutter), outer area
                # preference (rejects interior text/rule sub-boxes), and gentle vote weight.
                avg_norm_votes = (l1a[2] + l1b[2] + l2a[2] + l2b[2]) / (4.0 * max_votes)
                vote_factor = avg_norm_votes ** 0.25
                area_factor = area_ratio ** 0.65
                score = float(vote_factor * edge_score * area_factor)

                if best_result is None or score > best_result["score"]:
                    best_result = {
                        "corners": corners,
                        "lines": [l1a, l1b, l2a, l2b],
                        "family1": fam1,
                        "family2": fam2,
                        "score": score,
                        "metrics": {
                            "area_ratio": float(area_ratio),
                            "aspect_ratio": float(aspect),
                            "corner_angles_deg": c_angles,
                            "side_supports": side_supports,
                        },
                    }

    return best_result


def scale_detection_to_original(detection, scale):
    """
    Scale detected corners and line rho parameters back to original image coordinates
    if preprocessing resized the working image by `scale`.
    """
    if detection is None or abs(scale - 1.0) < 1e-9:
        return detection

    inv_scale = 1.0 / float(scale)
    scaled = dict(detection)
    scaled["corners"] = (detection["corners"] * inv_scale).astype(np.float32)
    scaled["lines"] = [
        (float(rho) * inv_scale, float(theta), int(votes))
        for rho, theta, votes in detection["lines"]
    ]
    return scaled


def draw_detected_document(image, corners, border_lines=None, show_labels=True):
    """
    Draw the detected document borders, quadrilateral outline, and labeled corners.
    """
    canvas = image.copy()

    if border_lines:
        h, w = canvas.shape[:2]
        span = 2 * (h + w)
        for rho, theta, _ in border_lines:
            a, b = np.cos(theta), np.sin(theta)
            x0, y0 = a * rho, b * rho
            pt1 = (int(round(x0 + span * (-b))), int(round(y0 + span * a)))
            pt2 = (int(round(x0 - span * (-b))), int(round(y0 - span * a)))
            clipped, p1, p2 = cv2.clipLine((0, 0, w, h), pt1, pt2)
            if clipped:
                cv2.line(canvas, p1, p2, (255, 180, 0), 2, lineType=cv2.LINE_AA)

    pts = np.rint(corners).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 0), thickness=3, lineType=cv2.LINE_AA)

    labels = ["TL", "TR", "BR", "BL"]
    for idx, (x, y) in enumerate(corners):
        center = (int(round(x)), int(round(y)))
        cv2.circle(canvas, center, 8, (0, 0, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, center, 10, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        if show_labels:
            cv2.putText(
                canvas,
                labels[idx],
                (center[0] + 12, center[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

    return canvas
