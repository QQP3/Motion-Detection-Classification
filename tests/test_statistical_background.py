
import cv2

from src.input.input_manager import InputManager
from src.input.providers.video_file import VideoFileProvider
from src.input.input_normalizer import InputNormalizer

from src.detection.statistical_background_subtractor import (
    StatisticalBackgroundSubtractor
)

from src.detection.mask_cleaner import MaskCleaner
from src.detection.fragment_analyzer import Draw_Box


VIDEO_PATH = "Datas/AI_1_720p_30fps.mp4"

MIN_FRAGMENT_AREA = 500


def create_input_manager():

    manager = InputManager()

    provider = VideoFileProvider(VIDEO_PATH)

    manager.add_provider(provider)

    opened = manager.open_all()

    if not opened or not all(opened.values()):

        manager.release_all()

        raise RuntimeError("Could not open video provider.")

    provider_name = next(iter(opened))

    return manager, provider_name


def main():

    # ==================================
    # Initialize components
    # ==================================

    normalizer = InputNormalizer(
        width=640,
        height=480,
        grayscale=False
    )

    background_subtractor = StatisticalBackgroundSubtractor(
        sample_count=100,
        motion_threshold=20,
        batch_rows=16,
        random_seed=42
    )

    mask_cleaner = MaskCleaner(
        kernel_size=(5, 5),
        opening_iterations=2,
        closing_iterations=2
    )

    # ==================================
    # Build background model
    # ==================================

    manager, provider_name = create_input_manager()

    try:

        print("Building statistical background model...")

        background = background_subtractor.build(
            manager,
            provider_name,
            normalizer
        )

        print("Background model successfully created.")

    finally:

        manager.release_all()

    cv2.imshow("Estimated Background", background)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # ==================================
    # Object detection
    # ==================================

    manager, provider_name = create_input_manager()


    try:

        paused = False

        while True:

            # Handle pause mode
            if paused:
                key = cv2.waitKey(30) & 0xFF

                if key == ord('p'):
                    paused = False
                    print("Resumed")

                elif key == ord('q') or key == 27:
                    break

                continue

            # Read frame
            success, frame = manager.read(provider_name)

            if not success:
                break

            # Normalize frame
            normalized_frame = normalizer.normalize(frame)

            # Apply background subtraction
            motion_mask = background_subtractor.apply(normalized_frame)

            # Clean motion mask
            cleaned_mask = mask_cleaner.clean(motion_mask)

            # Analyze fragments
            detected_frame, labels, fragments = Draw_Box(
                normalized_frame,
                cleaned_mask,
                MIN_FRAGMENT_AREA
            )

            # Display results
            cv2.imshow("Original Frame", normalized_frame)
            cv2.imshow("Motion Mask", motion_mask)
            cv2.imshow("Cleaned Mask", cleaned_mask)
            cv2.imshow("Detected Objects", detected_frame)

            print(f"\rDetected fragments: {len(fragments)}", end="")

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF

            if key == ord('p'):
                paused = True
                print("\nPaused. Press 'p' to resume.")

            elif key == ord('q') or key == 27:
                break

    finally:

        manager.release_all()
        cv2.destroyAllWindows()

        print("\nTest finished.")


if __name__ == "__main__":
    main()
