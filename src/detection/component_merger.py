
def _boxes_are_close(box_a, box_b, max_distance):
    """
    Check whether two bounding boxes are close enough to merge.

    The distance is measured between the nearest edges of the boxes.
    """

    ax, ay = box_a["x"], box_a["y"]
    aw, ah = box_a["width"], box_a["height"]

    bx, by = box_b["x"], box_b["y"]
    bw, bh = box_b["width"], box_b["height"]

    # Horizontal gap between the boxes.
    dx = max(
        ax - (bx + bw),
        bx - (ax + aw),
        0
    )

    # Vertical gap between the boxes.
    dy = max(
        ay - (by + bh),
        by - (ay + ah),
        0
    )

    # Euclidean distance between the nearest edges.
    distance_squared = dx * dx + dy * dy

    return distance_squared <= max_distance * max_distance


def merge_nearby_components(fragments, max_distance=20):
    """
    Merge fragments whose bounding boxes are close to each other.

    Args:
        fragments: List of fragment dictionaries from fragment_analyzer.
        max_distance: Maximum allowed distance between bounding boxes,
                      measured in pixels.

    Returns:
        A new list containing the merged fragments.
    """

    if not fragments:
        return []

    count = len(fragments)

    # Each fragment initially belongs to its own group.
    parent = list(range(count))

    def find(index):
        # Find the root of this fragment's group.
        if parent[index] != index:
            parent[index] = find(parent[index])

        return parent[index]

    def union(index_a, index_b):
        root_a = find(index_a)
        root_b = find(index_b)

        if root_a != root_b:
            parent[root_b] = root_a

    # Compare every pair of bounding boxes.
    for i in range(count):
        for j in range(i + 1, count):

            if _boxes_are_close(
                fragments[i],
                fragments[j],
                max_distance
            ):
                union(i, j)

    # Collect fragments belonging to the same group.
    groups = {}

    for index in range(count):
        root = find(index)
        groups.setdefault(root, []).append(fragments[index])

    merged_fragments = []

    # Create one bounding box for each group.
    for group in groups.values():

        x_min = min(fragment["x"] for fragment in group)
        y_min = min(fragment["y"] for fragment in group)

        x_max = max(
            fragment["x"] + fragment["width"]
            for fragment in group
        )

        y_max = max(
            fragment["y"] + fragment["height"]
            for fragment in group
        )

        total_area = sum(
            fragment["area"] for fragment in group
        )

        # Calculate an area-weighted centroid.
        if total_area > 0:
            center_x = sum(
                fragment["centroid"][0] * fragment["area"]
                for fragment in group
            ) / total_area

            center_y = sum(
                fragment["centroid"][1] * fragment["area"]
                for fragment in group
            ) / total_area
        else:
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2

        source_labels = [
            fragment["label"] for fragment in group
        ]

        merged_fragments.append({
            "label": min(source_labels),
            "source_labels": source_labels,
            "x": x_min,
            "y": y_min,
            "width": x_max - x_min,
            "height": y_max - y_min,
            "centroid": (center_x, center_y),
            "area": total_area
        })

    return merged_fragments
