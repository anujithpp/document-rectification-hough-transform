"""
Image preprocessing and from-scratch Line Hough Transform implementation.

This module implements:
1. Image loading, grayscale conversion, Gaussian blurring, and Canny edge detection.
2. Complete Line Hough Transform from scratch using:
       rho = x * cos(theta) + y * sin(theta)
   without calling cv2.HoughLines() or any other built-in Hough implementation.
3. Non-Maximum Suppression (NMS) in Hough parameter space with proper periodic
   wrapping of theta around 0/180 degrees and corresponding sign reversal of rho.
4. Accumulator visualization and line drawing utilities.
"""

import os
import cv2
import numpy as np


def preprocess_image(
    image_path,
    gaussian_ksize=(5, 5),
    gaussian_sigma=1.4,
    canny_low=50,
    canny_high=150,
    max_dim=1200,
):
    """
    Load an image and perform preprocessing for edge-based line detection.

    Steps:
        1. Load the BGR image from disk.
        2. Optionally downscale a working copy if max(height, width) > max_dim
           so Hough voting stays fast and edge thickness stays consistent.
        3. Convert to grayscale.
        4. Apply Gaussian blur to suppress high-frequency noise.
        5. Apply Canny edge detection.

    Args:
        image_path (str): Path to the input image file.
        gaussian_ksize (tuple): Odd kernel size (width, height) for Gaussian blur.
        gaussian_sigma (float): Standard deviation for Gaussian blur.
        canny_low (int): Lower hysteresis threshold for Canny edge detector.
        canny_high (int): Upper hysteresis threshold for Canny edge detector.
        max_dim (int or None): Maximum width/height for the working image.
            Set to None or 0 to process at full original resolution.

    Returns:
        dict: Contains:
            - "original": Original BGR image (uint8 ndarray)
            - "working": Working BGR image used for detection (uint8 ndarray)
            - "gray": Grayscale working image
            - "blurred": Gaussian-blurred grayscale image
            - "edges": Binary Canny edge image (0 or 255)
            - "scale": Scale factor (working_size / original_size)
    """
    if not image_path or not isinstance(image_path, str):
        raise ValueError("Image path must be a non-empty string.")

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Input image not found: {image_path}")

    original = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if original is None or original.size == 0:
        raise ValueError(
            f"Failed to decode image (unsupported format or corrupted file): {image_path}"
        )

    orig_h, orig_w = original.shape[:2]
    scale = 1.0
    working = original

    if max_dim is not None and max_dim > 0 and max(orig_h, orig_w) > max_dim:
        scale = float(max_dim) / float(max(orig_h, orig_w))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        working = cv2.resize(original, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Convert BGR color image to single-channel grayscale intensity.
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian smoothing to reduce sensor noise before gradient computation.
    kx, ky = gaussian_ksize
    if kx % 2 == 0:
        kx += 1
    if ky % 2 == 0:
        ky += 1
    blurred = cv2.GaussianBlur(gray, (kx, ky), gaussian_sigma)

    # Detect thin 1-pixel edges using Canny hysteresis thresholding.
    edges = cv2.Canny(blurred, canny_low, canny_high)

    return {
        "original": original,
        "working": working,
        "gray": gray,
        "blurred": blurred,
        "edges": edges,
        "scale": scale,
    }


def compute_hough_accumulator(edges, rho_res=1.0, theta_res=1.0):
    """
    Compute the Hough Transform accumulator matrix from scratch.

    Each edge pixel (x, y) votes for all lines passing through it across the
    parameterized angle range theta in [0, pi) radians using:
        rho = x * cos(theta) + y * sin(theta)

    The rho axis is constructed symmetrically around zero:
        rho_k = (k - K) * rho_res,   for k = 0, 1, ..., 2*K
    so that negating rho maps an index k exactly to (2*K - k), making periodic
    theta wrap-around exact without interpolation.

    Args:
        edges (np.ndarray): 2D binary edge image (nonzero pixels are edge points).
        rho_res (float): Distance resolution in pixels (must be > 0).
        theta_res (float): Angular resolution in degrees (must be > 0).

    Returns:
        tuple: (accumulator, rhos, thetas)
            - accumulator (np.ndarray): 2D int32 vote array of shape (num_rhos, num_thetas).
            - rhos (np.ndarray): 1D float64 array of rho bin centers in pixels.
            - thetas (np.ndarray): 1D float64 array of theta bin values in radians.
    """
    if edges is None or edges.ndim != 2 or edges.size == 0:
        raise ValueError("Input 'edges' must be a non-empty 2D array.")
    if rho_res <= 0:
        raise ValueError("rho_res must be positive.")
    if theta_res <= 0 or theta_res > 180:
        raise ValueError("theta_res must be in (0, 180].")

    height, width = edges.shape

    # Maximum possible perpendicular distance from origin (0, 0) is image diagonal.
    diag_len = float(np.hypot(height, width))
    max_bin = int(np.ceil(diag_len / float(rho_res)))

    # Symmetric rho bins around 0: index max_bin corresponds to rho = 0.0.
    rhos = np.arange(-max_bin, max_bin + 1, dtype=np.float64) * float(rho_res)
    num_rhos = len(rhos)

    # Theta spans [0, 180) degrees (periodic with period pi and rho sign flip).
    num_thetas = max(1, int(round(180.0 / float(theta_res))))
    thetas_deg = np.linspace(0.0, 180.0, num_thetas, endpoint=False)
    thetas = np.deg2rad(thetas_deg)

    # Precompute cos(theta) and sin(theta) for every angle bin.
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    # Initialize the 2D accumulator array with zeros.
    accumulator = np.zeros((num_rhos, num_thetas), dtype=np.int32)

    # Extract (x, y) coordinates of all edge pixels (note: row=y, col=x).
    y_idxs, x_idxs = np.nonzero(edges)
    num_edges = len(x_idxs)
    if num_edges == 0:
        return accumulator, rhos, thetas

    x_coords = x_idxs.astype(np.float64)
    y_coords = y_idxs.astype(np.float64)

    # Process edge pixels in chunks to balance speed and memory usage.
    chunk_size = 10000
    for start in range(0, num_edges, chunk_size):
        end = min(start + chunk_size, num_edges)
        xc = x_coords[start:end, None]  # shape (N, 1)
        yc = y_coords[start:end, None]  # shape (N, 1)

        # Compute rho = x * cos(theta) + y * sin(theta) for all thetas at once.
        rho_vals = xc * cos_t[None, :] + yc * sin_t[None, :]

        # Map continuous rho values to nearest integer bin index.
        rho_bin_idxs = np.rint(rho_vals / float(rho_res)).astype(np.int64) + max_bin
        rho_bin_idxs = np.clip(rho_bin_idxs, 0, num_rhos - 1)

        # Accumulate votes per theta column using fast bincount.
        for t_idx in range(num_thetas):
            counts = np.bincount(rho_bin_idxs[:, t_idx], minlength=num_rhos)
            accumulator[:, t_idx] += counts.astype(np.int32)

    return accumulator, rhos, thetas


def non_maximum_suppression(
    accumulator,
    rhos,
    thetas,
    threshold,
    nms_rho_px=15.0,
    nms_theta_deg=8.0,
):
    """
    Detect line peaks in the Hough accumulator using Non-Maximum Suppression (NMS).

    Handles the periodic boundary at theta = 0 / 180 degrees:
        A line at (rho, theta + pi) is identical to (-rho, theta).
        When a neighborhood offset dt wraps past 0 or num_thetas, the wrapped
        theta index flips sign in rho, mapping bin r to (num_rhos - 1 - r)
        because rhos is symmetric around zero.

    Args:
        accumulator (np.ndarray): 2D accumulator array of shape (num_rhos, num_thetas).
        rhos (np.ndarray): Symmetric 1D array of rho values.
        thetas (np.ndarray): 1D array of theta values in radians over [0, pi).
        threshold (int): Minimum vote count required for a peak candidate.
        nms_rho_px (float): Suppression half-window along rho in pixels.
        nms_theta_deg (float): Suppression half-window along theta in degrees.

    Returns:
        list[tuple[float, float, int]]: Detected lines as (rho, theta_rad, votes),
            sorted in descending order of votes.
    """
    if threshold < 1:
        threshold = 1

    num_rhos, num_thetas = accumulator.shape
    rho_res = float(rhos[1] - rhos[0]) if num_rhos > 1 else 1.0
    theta_res_deg = (180.0 / float(num_thetas)) if num_thetas > 0 else 180.0

    r_radius = max(1, int(round(float(nms_rho_px) / rho_res)))
    t_radius = max(0, int(round(float(nms_theta_deg) / theta_res_deg)))
    # Never wrap more than half the circle in one neighborhood check.
    if num_thetas > 1:
        t_radius = min(t_radius, (num_thetas - 1) // 2)
    else:
        t_radius = 0

    # Candidate cells exceeding the vote threshold.
    cand_r, cand_t = np.where(accumulator >= threshold)
    if len(cand_r) == 0:
        return []

    detected_lines = []

    for r_idx, t_idx in zip(cand_r, cand_t):
        center_val = int(accumulator[r_idx, t_idx])
        center_flat = int(r_idx) * num_thetas + int(t_idx)
        is_local_max = True

        for dt in range(-t_radius, t_radius + 1):
            t_raw = int(t_idx) + dt
            # Number of 180-degree wraps (negative or positive).
            wraps = t_raw // num_thetas
            t_wrap = t_raw % num_thetas
            flip_rho = (wraps % 2) != 0

            for dr in range(-r_radius, r_radius + 1):
                if dt == 0 and dr == 0:
                    continue

                r_raw = int(r_idx) + dr
                # When theta wraps across 0/180 deg, rho changes sign: (rho, theta+pi) == (-rho, theta).
                r_wrap = (num_rhos - 1 - r_raw) if flip_rho else r_raw

                if r_wrap < 0 or r_wrap >= num_rhos:
                    continue

                neighbor_val = int(accumulator[r_wrap, t_wrap])
                if neighbor_val > center_val:
                    is_local_max = False
                    break
                # Deterministic tie-breaker so flat equal-vote plateaus yield one peak.
                if neighbor_val == center_val:
                    neighbor_flat = r_wrap * num_thetas + t_wrap
                    if neighbor_flat < center_flat:
                        is_local_max = False
                        break

            if not is_local_max:
                break

        if is_local_max:
            detected_lines.append((float(rhos[r_idx]), float(thetas[t_idx]), center_val))

    # Sort detected lines from strongest votes to weakest.
    detected_lines.sort(key=lambda item: item[2], reverse=True)
    return detected_lines


def manual_hough_lines(
    edges,
    rho_res=1.0,
    theta_res=1.0,
    threshold=100,
    nms_rho_px=15.0,
    nms_theta_deg=8.0,
):
    """
    Run the complete manual Hough Line Transform (voting + NMS peak detection).

    Args:
        edges (np.ndarray): Binary edge image.
        rho_res (float): Rho resolution in pixels.
        theta_res (float): Theta resolution in degrees.
        threshold (int): Minimum vote threshold for peak detection.
        nms_rho_px (float): NMS window radius in rho (pixels).
        nms_theta_deg (float): NMS window radius in theta (degrees).

    Returns:
        tuple: (lines, accumulator, rhos, thetas)
            - lines: List of (rho, theta_rad, votes) tuples sorted by votes desc.
            - accumulator: 2D accumulator array.
            - rhos: 1D rho values array.
            - thetas: 1D theta values array (radians).
    """
    accumulator, rhos, thetas = compute_hough_accumulator(
        edges, rho_res=rho_res, theta_res=theta_res
    )
    lines = non_maximum_suppression(
        accumulator,
        rhos,
        thetas,
        threshold=threshold,
        nms_rho_px=nms_rho_px,
        nms_theta_deg=nms_theta_deg,
    )
    return lines, accumulator, rhos, thetas


def visualize_accumulator(
    accumulator,
    rhos,
    thetas,
    detected_lines=None,
    output_path=None,
    show=False,
):
    """
    Visualize the Hough accumulator matrix and optional detected peaks using Matplotlib.

    Args:
        accumulator (np.ndarray): 2D vote matrix (num_rhos, num_thetas).
        rhos (np.ndarray): 1D rho values (pixels).
        thetas (np.ndarray): 1D theta values (radians).
        detected_lines (list, optional): List of (rho, theta, votes) peaks to highlight.
        output_path (str, optional): File path to save the figure (e.g. PNG).
        show (bool): If True, display the figure interactively.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    thetas_deg = np.rad2deg(thetas)
    theta_step = (thetas_deg[1] - thetas_deg[0]) if len(thetas_deg) > 1 else 1.0
    rho_step = (rhos[1] - rhos[0]) if len(rhos) > 1 else 1.0

    fig, ax = plt.subplots(figsize=(10, 7))
    extent = [
        thetas_deg[0] - 0.5 * theta_step,
        thetas_deg[-1] + 0.5 * theta_step,
        rhos[-1] + 0.5 * rho_step,
        rhos[0] - 0.5 * rho_step,
    ]
    im = ax.imshow(
        accumulator,
        cmap="hot",
        aspect="auto",
        extent=extent,
    )
    fig.colorbar(im, ax=ax, label="Accumulator Votes")

    if detected_lines:
        peak_thetas = [np.rad2deg(line[1]) for line in detected_lines]
        peak_rhos = [line[0] for line in detected_lines]
        ax.scatter(
            peak_thetas,
            peak_rhos,
            s=45,
            facecolors="none",
            edgecolors="cyan",
            linewidths=1.4,
            label=f"Detected peaks ({len(detected_lines)})",
        )
        ax.legend(loc="upper right")

    ax.set_title("Hough Transform Accumulator Space")
    ax.set_xlabel("Theta (degrees)")
    ax.set_ylabel("Rho (pixels)")
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fig.savefig(output_path, dpi=150)

    if show:
        plt.show()

    plt.close(fig)


def draw_hough_lines(image, lines, color=(0, 255, 0), thickness=2, max_lines=None):
    """
    Draw Hough lines (rho, theta, votes) onto a copy of an image.

    Uses cv2.clipLine so infinite lines are cleanly clipped to image boundaries.

    Args:
        image (np.ndarray): Input BGR or grayscale image.
        lines (list): Sequence of (rho, theta_rad, votes) or (rho, theta_rad) tuples.
        color (tuple): BGR color for drawn lines.
        thickness (int): Line thickness in pixels.
        max_lines (int, optional): Maximum number of lines to draw.

    Returns:
        np.ndarray: Copy of image with lines drawn.
    """
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = image.copy()

    height, width = canvas.shape[:2]
    span = 2 * (height + width)
    subset = lines[:max_lines] if max_lines is not None else lines

    for item in subset:
        rho, theta = float(item[0]), float(item[1])
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        pt1 = (int(round(x0 + span * (-b))), int(round(y0 + span * a)))
        pt2 = (int(round(x0 - span * (-b))), int(round(y0 - span * a)))
        clipped, p1, p2 = cv2.clipLine((0, 0, width, height), pt1, pt2)
        if clipped:
            cv2.line(canvas, p1, p2, color, thickness, lineType=cv2.LINE_AA)

    return canvas
