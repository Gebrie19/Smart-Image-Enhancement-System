
import cv2
import matplotlib.pyplot as plt


# ==========================================
# 1. CALCULATE IMAGE HISTOGRAM
# ==========================================

def calculate_histogram(image):
    """
    Calculate the grayscale histogram of an RGB
    or grayscale image.
    """

    if image is None:
        raise ValueError("Input image cannot be empty.")

    if len(image.shape) == 2:

        gray_image = image

    elif len(image.shape) == 3 and image.shape[2] == 3:

        gray_image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

    else:
        raise ValueError("Unsupported image format.")

    histogram = cv2.calcHist(
        [gray_image],
        [0],
        None,
        [256],
        [0, 256]
    )

    return histogram.flatten()


# ==========================================
# 2. CREATE HISTOGRAM PLOT
# ==========================================

def create_histogram_plot(image):
    """
    Create a visual grayscale histogram.
    """

    histogram = calculate_histogram(image)

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        range(256),
        histogram,
        color="black"
    )

    ax.set_title("Grayscale Image Histogram")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Number of Pixels")

    ax.set_xlim(0, 255)
    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig


# ==========================================
# 3. HISTOGRAM EQUALIZATION
# ==========================================

def histogram_equalization(image):
    """
    Improve image contrast using histogram equalization.

    Supports RGB and grayscale images.
    """

    if image is None:
        raise ValueError("Input image cannot be empty.")

    # Grayscale image
    if len(image.shape) == 2:

        return cv2.equalizeHist(image)

    # RGB image
    elif len(image.shape) == 3 and image.shape[2] == 3:

        # Convert RGB to YCrCb
        ycrcb_image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2YCrCb
        )

        # Separate channels
        y_channel, cr_channel, cb_channel = cv2.split(
            ycrcb_image
        )

        # Equalize brightness information
        equalized_y = cv2.equalizeHist(
            y_channel
        )

        # Combine channels
        equalized_ycrcb = cv2.merge(
            [equalized_y, cr_channel, cb_channel]
        )

        # Convert back to RGB
        equalized_image = cv2.cvtColor(
            equalized_ycrcb,
            cv2.COLOR_YCrCb2RGB
        )

        return equalized_image

    else:
        raise ValueError("Unsupported image format.")
