
import cv2
import time

from src.input.providers.video_file import VideoFileProvider
from src.detection.preprocessing import FramePreprocessor
from src.detection.background_subtractor import BackgroundSubtractor
from src.detection.mask_cleaner import MaskCleaner

from src.detection.fragment_analyzer import (
    Draw_Box,
    visualize_fragments
)

from src.detection.component_merger import merge_nearby_components

from src.detection.object_tracker import ObjectTracker

from globalvar import (
    OPENING_ITERATIONS,
    CLOSING_ITERATIONS,
    MIN_FRAGMENT_AREA_RATIO,
    MIN_DISTANCE_AREA_MERGE_FRAGMENT
)


def main():

    video_path = "D:/vasayayeemam/pford/allwork/pyworks/git hub/Motion-Detection-Classification/Datas/AI_1_720p_30fps.mp4"

    stream = VideoFileProvider(video_path)

    preprocessor = FramePreprocessor()

    background_subtractor = BackgroundSubtractor(
        history=500,
        var_threshold=16,
        detect_shadows=False,
        classical_approach=True
    )

    if not stream.open():
        print("Error: Could not open video.")
        return

    resolution = stream.get_resolution()

    min_fragment_area = int(
        resolution[0] * resolution[1] * MIN_FRAGMENT_AREA_RATIO
    )

    print(
        f"Video resolution: {resolution}, "
        f"minimum fragment area: {min_fragment_area}"
    )

    print("Motion detection started.")
    print("Press 'q' to quit.")
    print("Press 'r' to reset the background model.")
    print("Press SPACE to pause/resume.")

    mask_cleaner = MaskCleaner(
        kernel_size=(5, 5),
        opening_iterations=OPENING_ITERATIONS,
        closing_iterations=CLOSING_ITERATIONS,
    )

    object_tracker = ObjectTracker(
        max_disappeared=10,
        max_distance=50,
    )


    paused = False
    previous_time = time.perf_counter()

    try:

        while True:

            if not paused:

                success, frame = stream.read()

                if not success or frame is None:
                    print("Video playback finished.")
                    break

                processed_frame = preprocessor.process(frame)

                if processed_frame is None:
                    continue

                # 1. Background subtraction
                foreground_mask = background_subtractor.apply(
                    processed_frame
                )

                # 2. Clean the motion mask
                cleaned_mask = mask_cleaner.clean(
                    foreground_mask
                )

                # 3. Extract individual fragments
                _, labels, fragments = Draw_Box(
                    frame,
                    cleaned_mask,
                    min_area=min_fragment_area
                )

                # 4. Merge nearby fragments
                merged_fragments = merge_nearby_components(
                    fragments,
                    max_distance=MIN_DISTANCE_AREA_MERGE_FRAGMENT
                )

                # 5. Draw the merged bounding boxes
                output_frame = visualize_fragments(
                    frame,
                    merged_fragments
                )

                # FPS calculation
                current_time = time.perf_counter()
                elapsed = current_time - previous_time
                previous_time = current_time

                fps = 1.0 / elapsed if elapsed > 0 else 0.0

                # Display original fragment count
                cv2.putText(
                    output_frame,
                    f"Original fragments: {len(fragments)}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                # Display merged region count
                cv2.putText(
                    output_frame,
                    f"Merged regions: {len(merged_fragments)}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                # Display FPS
                cv2.putText(
                    output_frame,
                    f"FPS: {fps:.1f}",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                cv2.imshow("Live Motion Detection", output_frame)
                cv2.imshow("Original Foreground Mask", foreground_mask)
                cv2.imshow("Cleaned Foreground Mask", cleaned_mask)

            # Keyboard controls
            key = cv2.waitKey(30 if paused else 1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord(" "):
                paused = not paused

            elif key == ord("r"):
                background_subtractor.reset()
                object_tracker.reset()
                print("Background model reset.")

    finally:
        stream.release()
        cv2.destroyAllWindows()
        print("Motion detection stopped.")


if __name__ == "__main__":
    main()
