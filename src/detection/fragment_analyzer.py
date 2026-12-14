
import cv2
import numpy as np


def analyze_fragments(frame, binary_mask, min_area):

    output = frame.copy()

    # Ensure a valid binary mask
    mask = (binary_mask > 0).astype(np.uint8)

    # Connected component analysis
    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
            ltype=cv2.CV_32S
        )
    )

    fragments = []

    # Label 0 represents the background
    for label in range(1, num_labels):

        area = stats[label, cv2.CC_STAT_AREA]

        if area < min_area:
            continue

        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]

        width = stats[label, cv2.CC_STAT_WIDTH]
        height = stats[label, cv2.CC_STAT_HEIGHT]

        center_x, center_y = centroids[label]

        # Save fragment properties
        fragments.append({
            "label": label,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "centroid": (center_x, center_y),
            "area": area
        })

        # Draw bounding box
        cv2.rectangle(
            output,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            1
        )

        # Draw centroid
        cv2.circle(
            output,
            (int(center_x), int(center_y)),
            2,
            (0, 0, 255),
            -1
        )

        # Draw fragment label
        cv2.putText(
            output,
            str(label),
            (x, max(y - 3, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 0, 0),
            1
        )

    return output, labels, fragments


def visualize_fragments(frame, fragments):

    output = frame.copy()

    for fragment in fragments:

        x = fragment["x"]
        y = fragment["y"]

        w = fragment["width"]
        h = fragment["height"]

        cx, cy = fragment["centroid"]

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            1
        )

        cv2.circle(
            output,
            (int(cx), int(cy)),
            2,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            output,
            str(fragment["label"]),
            (x, max(y - 3, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 0, 0),
            1
        )

    return output


def Draw_Box(frame, mask, min_area):

    output, labels, fragments = analyze_fragments(
        frame,
        mask,
        min_area
    )

    return output, labels, fragments
