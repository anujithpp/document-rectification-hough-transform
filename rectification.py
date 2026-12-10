"""
Perspective rectification of a detected A4 document using a 2D homography.

Maps the four detected source corners [Top-left, Top-right, Bottom-right, Bottom-left]
to canonical A4 dimensions (1240 x 1754 pixels, approximating A4 at 150 DPI)
using cv2.getPerspectiveTransform() and cv2.warpPerspective().
"""

import cv2
import numpy as np


A4_WIDTH_150DPI = 1240
A4_HEIGHT_150DPI = 1754


def rectify_document(
    image,
    src_corners,
    target_width=A4_WIDTH_150DPI,
    target_height=A4_HEIGHT_150DPI,
    auto_orientation=False,
):
    """
    Rectify a perspective-distorted document into a top-down A4 view.

    Args:
        image (np.ndarray): Original BGR photograph.
        src_corners (array-like): 4 source corners of shape (4, 2) ordered as
            [Top-left, Top-right, Bottom-right, Bottom-left].
        target_width (int): Destination width in pixels (default 1240).
        target_height (int): Destination height in pixels (default 1754).
        auto_orientation (bool): If True and the detected page is wider than tall,
            swap destination width and height to landscape A4.

    Returns:
        tuple: (rectified_image, homography_matrix)
            - rectified_image (np.ndarray): Warped BGR document image.
            - homography_matrix (np.ndarray): 3x3 perspective transform matrix.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image for rectification is empty.")

    src = np.asarray(src_corners, dtype=np.float32).reshape(4, 2)

    out_w = int(target_width)
    out_h = int(target_height)

    if auto_orientation:
        top_w = np.linalg.norm(src[1] - src[0])
        bottom_w = np.linalg.norm(src[2] - src[3])
        left_h = np.linalg.norm(src[3] - src[0])
        right_h = np.linalg.norm(src[2] - src[1])
        if 0.5 * (top_w + bottom_w) > 1.1 * 0.5 * (left_h + right_h) and out_h > out_w:
            out_w, out_h = out_h, out_w

    # Destination corners in matching [TL, TR, BR, BL] order.
    dst = np.array(
        [
            [0.0, 0.0],
            [float(out_w - 1), 0.0],
            [float(out_w - 1), float(out_h - 1)],
            [0.0, float(out_h - 1)],
        ],
        dtype=np.float32,
    )

    # Solve the 3x3 homography matrix H mapping src -> dst.
    homography = cv2.getPerspectiveTransform(src, dst)

    # Warp the input photograph into the rectified A4 plane.
    rectified = cv2.warpPerspective(
        image,
        homography,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )

    return rectified, homography
