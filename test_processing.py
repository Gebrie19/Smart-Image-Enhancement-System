
import cv2
import numpy as np
import matplotlib.pyplot as plt

from modules.image_processing import (
    convert_to_grayscale,
    image_negative,
    adjust_brightness,
    adjust_contrast,
    gamma_correction
)

from modules.histogram import (
    calculate_histogram,
    create_histogram_plot,
    histogram_equalization
)

from modules.filtering import (
    mean_filter,
    median_filter
)

from modules.edge_detection import (
    sobel_edge_detection,
    prewitt_edge_detection,
    canny_edge_detection
)


print("IMAGE PROCESSING TESTS")
print("----------------------")


# ==========================================
# 1. GRAYSCALE CONVERSION
# ==========================================

print("\n1. GRAYSCALE CONVERSION")

image = np.zeros((100, 100, 3), dtype=np.uint8)
image[:] = [100, 150, 200]

gray = convert_to_grayscale(image)

assert gray.shape == (100, 100)
assert gray.dtype == np.uint8

print("Image shape:", gray.shape)


# ==========================================
# 2. IMAGE NEGATIVE
# ==========================================

print("\n2. IMAGE NEGATIVE")

negative = image_negative(image)

assert np.array_equal(negative, 255 - image)

print("First pixel:", negative[0, 0])


# ==========================================
# 3. BRIGHTNESS ADJUSTMENT
# ==========================================

print("\n3. BRIGHTNESS ADJUSTMENT")

bright = adjust_brightness(image, 30)

assert bright.dtype == np.uint8

print("First pixel:", bright[0, 0])


# ==========================================
# 4. CONTRAST ADJUSTMENT
# ==========================================

print("\n4. CONTRAST ADJUSTMENT")

contrast = adjust_contrast(image, 1.5)

assert contrast.dtype == np.uint8

print("First pixel:", contrast[0, 0])


# ==========================================
# 5. GAMMA CORRECTION
# ==========================================

print("\n5. GAMMA CORRECTION")

gamma = gamma_correction(image, 0.7)

assert gamma.dtype == np.uint8

print("First pixel:", gamma[0, 0])


# ==========================================
# 6. HISTOGRAM ANALYSIS
# ==========================================

print("\n6. HISTOGRAM ANALYSIS")

histogram = calculate_histogram(image)

assert histogram.shape == (256,)
assert int(histogram.sum()) == 10000

print("Histogram shape:", histogram.shape)
print("Total pixels counted:", int(histogram.sum()))

histogram_plot = create_histogram_plot(image)

assert histogram_plot is not None

plt.close(histogram_plot)

print("Histogram plot created successfully!")


# ==========================================
# 7. HISTOGRAM EQUALIZATION
# ==========================================

print("\n7. HISTOGRAM EQUALIZATION")

equalized_rgb = histogram_equalization(image)

assert equalized_rgb.shape == image.shape
assert equalized_rgb.dtype == np.uint8

print("RGB equalization test passed!")

equalized_gray = histogram_equalization(gray)

assert equalized_gray.shape == gray.shape
assert equalized_gray.dtype == np.uint8

print("Grayscale equalization test passed!")


# ==========================================
# 8. MEAN FILTERING
# ==========================================

print("\n8. MEAN FILTERING")

mean_result = mean_filter(image, 3)

assert mean_result.shape == image.shape
assert mean_result.dtype == np.uint8

print("Mean filtering test passed!")


# ==========================================
# 9. MEDIAN FILTERING
# ==========================================

print("\n9. MEDIAN FILTERING")

median_result = median_filter(image, 3)

assert median_result.shape == image.shape
assert median_result.dtype == np.uint8

print("Median filtering test passed!")


# ==========================================
# 10. SALT AND PEPPER NOISE TEST
# ==========================================

print("\n10. SALT AND PEPPER NOISE TEST")

clean_image = np.full(
    (100, 100),
    128,
    dtype=np.uint8
)

noisy_image = clean_image.copy()

noisy_image[20, 20] = 255
noisy_image[30, 30] = 0
noisy_image[40, 40] = 255
noisy_image[50, 50] = 0

noise_before = np.sum(noisy_image != clean_image)

denoised_image = median_filter(noisy_image, 3)

noise_after = np.sum(denoised_image != clean_image)

print("Noise before filtering:", noise_before)
print("Noise after filtering:", noise_after)

assert noise_before == 4
assert noise_after == 0

print("Salt and pepper noise removal test passed!")


# ==========================================
# EXTRA: FILTERING DIFFERENCE TEST
# ==========================================

print("\nFILTERING DIFFERENCE TEST")

sample = np.zeros((100, 100), dtype=np.uint8)
sample[20:80, 20:80] = 200

sample[30, 30] = 255
sample[40, 40] = 0
sample[50, 50] = 255

mean_result = mean_filter(sample, 7)
median_result = median_filter(sample, 7)

mean_difference = np.mean(
    np.abs(
        sample.astype(np.float32) -
        mean_result.astype(np.float32)
    )
)

median_difference = np.mean(
    np.abs(
        sample.astype(np.float32) -
        median_result.astype(np.float32)
    )
)

print("Mean filter difference:", mean_difference)
print("Median filter difference:", median_difference)

assert mean_difference > 0
assert median_difference > 0

print("Both filters produce visible pixel changes!")


# ==========================================
# 11. SOBEL EDGE DETECTION
# ==========================================

print("\n11. SOBEL EDGE DETECTION")

sample = np.zeros((100, 100), dtype=np.uint8)
sample[25:75, 25:75] = 255

sobel_result = sobel_edge_detection(sample)

assert sobel_result.shape == sample.shape
assert sobel_result.dtype == np.uint8
assert np.max(sobel_result) > 0

print("Output shape:", sobel_result.shape)
print("Output data type:", sobel_result.dtype)
print("Maximum edge intensity:", np.max(sobel_result))

print("Sobel edge detection test passed!")


# ==========================================
# 12. PREWITT EDGE DETECTION
# ==========================================

print("\n12. PREWITT EDGE DETECTION")

prewitt_result = prewitt_edge_detection(sample)

assert prewitt_result.shape == sample.shape
assert prewitt_result.dtype == np.uint8
assert np.max(prewitt_result) > 0

print("Output shape:", prewitt_result.shape)
print("Output data type:", prewitt_result.dtype)
print("Maximum edge intensity:", np.max(prewitt_result))

print("Prewitt edge detection test passed!")


# ==========================================
# 13. CANNY EDGE DETECTION
# ==========================================

print("\n13. CANNY EDGE DETECTION")

canny_result = canny_edge_detection(
    sample,
    low_threshold=50,
    high_threshold=150
)

assert canny_result.shape == sample.shape
assert canny_result.dtype == np.uint8
assert np.max(canny_result) > 0

print("Output shape:", canny_result.shape)
print("Output data type:", canny_result.dtype)
print("Maximum edge intensity:", np.max(canny_result))

print("Canny edge detection test passed!")


# ==========================================
# FINAL RESULT
# ==========================================

print("\n----------------------")
print("ALL TESTS PASSED SUCCESSFULLY!")
print("----------------------")
