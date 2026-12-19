import cv2

from src.input.providers.video_file import VideoFileProvider
from src.detection.statistical_background_subtractor import (
    StatisticalBackgroundSubtractor
)


VIDEO_PATH = "Datas/AI_1_720p_30fps.mp4"

SAMPLE_COUNT = 100
TOLERANCE = 20
MOTION_THRESHOLD = 30


def main():

    background_subtractor = StatisticalBackgroundSubtractor(
        sample_count=SAMPLE_COUNT,
        tolerance=TOLERANCE,
        motion_threshold=MOTION_THRESHOLD
    )

    # ---------------------------------------
    # Phase 1: Build the background model
    # ---------------------------------------

    print("Building statistical background model...")

    background_provider = VideoFileProvider(VIDEO_PATH)

    try:
        if not background_provider.open():
            raise RuntimeError("Could not open video for background sampling.")

        background = background_subtractor.build(background_provider)

        print("Background model successfully created.")
        print("Background type:", type(background))
        print("Background shape:", background.shape)
        print("Background size:", background.size)
        print("Background dtype:", background.dtype)
        cv2.imshow("Estimated Background", background)
        cv2.waitKey(0)

    finally:
        background_provider.release()
        cv2.destroyAllWindows()

    # ---------------------------------------
    # Phase 2: Test background subtraction
    # ---------------------------------------

    video_provider = VideoFileProvider(VIDEO_PATH)

    try:
        if not video_provider.open():
            raise RuntimeError("Could not reopen video.")

        paused = False

        while True:

            if not paused:
                success, frame = video_provider.read()

                if not success:
                    break

                mask = background_subtractor.apply(frame)

                cv2.imshow("Original Video", frame)
                cv2.imshow("Motion Mask", mask)

            key = cv2.waitKey(30) & 0xFF

            if key == ord("q") or key == 27:
                break

            elif key == ord("p"):
                paused = not paused

    finally:
        video_provider.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
