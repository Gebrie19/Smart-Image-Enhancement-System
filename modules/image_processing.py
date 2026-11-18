
import cv2
import numpy as np


# ==========================================
# 1. Convert RGB image to Grayscale
# ==========================================

def convert_to_grayscale(image):
    """
    Convert an RGB image into a grayscale image.
    """

    gray_image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    return gray_image


# ==========================================
# 2. Image Negative Transformation
# ==========================================

def image_negative(image):
    """
    Create the negative of an image.

    Formula:
    s = 255 - r
    """

    negative = 255 - image

    return negative


# ==========================================
# 3. Brightness Adjustment
# ==========================================

def adjust_brightness(image, value):
    """
    Increase or decrease image brightness.

    Positive value: Brighter image
    Negative value: Darker image
    """

    image_float = image.astype(np.float32)

    bright_image = image_float + value

    bright_image = np.clip(
        bright_image,
        0,
        255
    )

    return bright_image.astype(np.uint8)


# ==========================================
# 4. Contrast Adjustment
# ==========================================

def adjust_contrast(image, factor):
    """
    Adjust image contrast.

    factor > 1: Increase contrast
    factor < 1: Decrease contrast
    """

    image_float = image.astype(np.float32)

    contrast_image = (
        128 + factor * (image_float - 128)
    )

    contrast_image = np.clip(
        contrast_image,
        0,
        255
    )

    return contrast_image.astype(np.uint8)


# ==========================================
# 5. Gamma Correction
# ==========================================

def gamma_correction(image, gamma):
    """
    Apply gamma correction.

    Gamma < 1: Brightens the image
    Gamma > 1: Darkens the image
    """

    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero.")

    normalized_image = image.astype(
        np.float32
    ) / 255.0

    corrected_image = np.power(
        normalized_image,
        gamma
    )

    corrected_image = corrected_image * 255

    return np.clip(
        corrected_image,
        0,
        255
    ).astype(np.uint8)
