# OpenCV preprocessing and structural rejection filters.
import cv2
import numpy as np
from scipy import ndimage


def _apply_threshold_and_polarity(gray: np.ndarray, use_adaptive: bool = False) -> np.ndarray:
    """Applies Otsu or adaptive thresholding and normalizes to dark bg / white fg."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if use_adaptive:
        thresh = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=10,
        )
    else:
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Check border pixels to determine background polarity (MNIST = dark bg, white fg)
    border_pixels = np.concatenate([
        thresh[0, :], thresh[-1, :], thresh[:, 0], thresh[:, -1]
    ])
    if np.mean(border_pixels) > 127:
        thresh = cv2.bitwise_not(thresh)

    return thresh


def validate_and_preprocess_image(image_bytes: bytes):
    """
    Validates that an image contains a single clear foreground object (potential digit)
    and formats it to match the 28x28 MNIST distribution.

    Returns:
        is_valid (bool): Whether the image passes structural checks.
        message (str): Reason for rejection or success status.
        processed_img (np.ndarray | None): (1, 28, 28, 1) normalized array.
        preview_img (np.ndarray | None): (28, 28) uint8 image for UI visualization.
    """
    # Decode image from bytes
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return False, "Invalid image file. Unable to decode.", None, None

    # 1. Check image variance (reject solid/blank images)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if np.std(gray) < 12.0:
        return False, "Rejected: Image is blank or lacks sufficient contrast.", None, None

    # 2. Check color saturation / photo complexity (reject natural color photos)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean_saturation = np.mean(hsv[:, :, 1])
    if mean_saturation > 65.0:
        return False, "Rejected: Colorful natural scene/object detected instead of handwritten digit.", None, None

    # 3. Otsu thresholding with adaptive fallback for uneven lighting/shadows
    thresh = _apply_threshold_and_polarity(gray, use_adaptive=False)
    fg_ratio = np.count_nonzero(thresh) / thresh.size

    if fg_ratio > 0.65:
        adaptive_thresh = _apply_threshold_and_polarity(gray, use_adaptive=True)
        adaptive_fg_ratio = np.count_nonzero(adaptive_thresh) / adaptive_thresh.size
        if adaptive_fg_ratio <= 0.65:
            thresh = adaptive_thresh
            fg_ratio = adaptive_fg_ratio

    # 4. Foreground pixel ratio check
    if fg_ratio < 0.015:
        return False, "Rejected: No clear digit stroke detected (too empty).", None, None
    if fg_ratio > 0.65:
        return False, "Rejected: Too much foreground clutter/background noise.", None, None

    # 5. Contour analysis (reject multiple disconnected objects like words/scenes)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, "Rejected: No contours found.", None, None

    # Filter out tiny noise speckles (< 0.8% of image area)
    min_area = 0.008 * thresh.size
    significant_contours = [c for c in contours if cv2.contourArea(c) > min_area]

    if len(significant_contours) == 0:
        return False, "Rejected: Detected strokes are too small or noisy.", None, None
    if len(significant_contours) > 3:
        return False, f"Rejected: Multiple objects/characters detected ({len(significant_contours)} regions). Upload a single digit.", None, None

    # Get bounding box encompassing significant contours
    x_min, y_min, x_max, y_max = thresh.shape[1], thresh.shape[0], 0, 0
    for c in significant_contours:
        x, y, w, h = cv2.boundingRect(c)
        x_min = min(x_min, x)
        y_min = min(y_min, y)
        x_max = max(x_max, x + w)
        y_max = max(y_max, y + h)

    box_w = x_max - x_min
    box_h = y_max - y_min
    aspect_ratio = box_w / float(box_h + 1e-5)

    # Reject extreme aspect ratios (e.g., horizontal lines, long text strings)
    if aspect_ratio > 2.2 or aspect_ratio < 0.15:
        return False, "Rejected: Shape aspect ratio does not match a single digit.", None, None

    # Crop ROI and lightly dilate large high-res strokes so they don't vanish on downscale
    roi = thresh[y_min:y_max, x_min:x_max]
    if max(box_w, box_h) > 150:
        kernel_size = max(3, int(max(box_w, box_h) * 0.015) | 1)
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        roi = cv2.dilate(roi, kernel, iterations=1)

    # Pad ROI into a square while preserving aspect ratio
    max_dim = max(roi.shape[0], roi.shape[1])
    pad_x = (max_dim - roi.shape[1]) // 2
    pad_y = (max_dim - roi.shape[0]) // 2
    squared = cv2.copyMakeBorder(
        roi, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0
    )

    # Resize to 20x20 and place inside 28x28 canvas (official MNIST centering standard)
    resized_20 = cv2.resize(squared, (20, 20), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    canvas[4:24, 4:24] = resized_20

    # Shift image by center of mass
    cy, cx = ndimage.center_of_mass(canvas)
    if not np.isnan(cx) and not np.isnan(cy):
        shift_x = int(np.round(14.0 - cx))
        shift_y = int(np.round(14.0 - cy))
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, M, (28, 28))

    # Normalize for CNN input
    normalized = canvas.astype("float32") / 255.0
    model_input = np.expand_dims(normalized, axis=(0, -1))  # Shape: (1, 28, 28, 1)

    return True, "Valid digit candidate", model_input, canvas