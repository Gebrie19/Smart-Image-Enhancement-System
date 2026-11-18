
import cv2
import numpy as np


# ==========================================
# 1. SOBEL EDGE DETECTION
# ==========================================

def sobel_edge_detection(image):
    """
    Detect image edges using the Sobel operator.
    """

    if image is None:
        raise ValueError("Input image cannot be empty.")

    if len(image.shape) == 3:
        gray_image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )
    else:
        gray_image = image

    sobel_x = cv2.Sobel(
        gray_image,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    sobel_y = cv2.Sobel(
        gray_image,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    magnitude = np.sqrt(
        sobel_x ** 2 + sobel_y ** 2
    )

    edge_image = np.clip(
        magnitude,
        0,
        255
    ).astype(np.uint8)

    return edge_image


# ==========================================
# 2. PREWITT EDGE DETECTION
# ==========================================

def prewitt_edge_detection(image):
    """
    Detect image edges using the Prewitt operator.
    """

    if image is None:
        raise ValueError("Input image cannot be empty.")

    if len(image.shape) == 3:
        gray_image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )
    else:
        gray_image = image

    kernel_x = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float32)

    kernel_y = np.array([
        [-1, -1, -1],
        [ 0,  0,  0],
        [ 1,  1,  1]
    ], dtype=np.float32)

    prewitt_x = cv2.filter2D(
        gray_image,
        cv2.CV_32F,
        kernel_x
    )

    prewitt_y = cv2.filter2D(
        gray_image,
        cv2.CV_32F,
        kernel_y
    )

    magnitude = np.sqrt(
        prewitt_x ** 2 + prewitt_y ** 2
    )

    edge_image = np.clip(
        magnitude,
        0,
        255
    ).astype(np.uint8)

    return edge_image


# ==========================================
# 3. CANNY EDGE DETECTION
# ==========================================

def canny_edge_detection(
    image,
    low_threshold=50,
    high_threshold=150
):
    """
    Detect image edges using the Canny algorithm.

    low_threshold:
        Lower threshold for edge detection.

    high_threshold:
        Upper threshold for edge detection.
    """

    if image is None:
        raise ValueError("Input image cannot be empty.")

    if low_threshold < 0 or high_threshold < 0:
        raise ValueError("Thresholds cannot be negative.")

    if low_threshold >= high_threshold:
        raise ValueError(
            "Low threshold must be smaller than high threshold."
        )

    # Convert RGB image to grayscale
    if len(image.shape) == 3:

        gray_image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

    elif len(image.shape) == 2:

        gray_image = image

    else:
        raise ValueError("Unsupported image format.")

    # Apply Gaussian smoothing to reduce noise
    blurred_image = cv2.GaussianBlur(
        gray_image,
        (5, 5),
        1.4
    )

    # Apply Canny edge detection
    edge_image = cv2.Canny(
        blurred_image,
        low_threshold,
        high_threshold
    )

    return edge_image
