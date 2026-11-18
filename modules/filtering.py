
import cv2


# ==========================================
# 1. MEAN FILTER
# ==========================================

def mean_filter(image, kernel_size=3):
    """
    Apply mean filtering to an image.

    kernel_size:
        3 = 3x3 neighborhood
        5 = 5x5 neighborhood
        7 = 7x7 neighborhood
    """

    if image is None:
        raise ValueError("Input image cannot be empty.")

    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(
            "Kernel size must be an odd number greater than or equal to 3."
        )

    filtered_image = cv2.blur(
        image,
        (kernel_size, kernel_size)
    )

    return filtered_image


# ==========================================
# 2. MEDIAN FILTER
# ==========================================

def median_filter(image, kernel_size=3):
    """
    Apply median filtering to an image.

    Each pixel is replaced by the median
    value of its neighboring pixels.
    """

    if image is None:
        raise ValueError("Input image cannot be empty.")

    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(
            "Kernel size must be an odd number greater than or equal to 3."
        )

    filtered_image = cv2.medianBlur(
        image,
        kernel_size
    )

    return filtered_image
