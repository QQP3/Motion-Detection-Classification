
import cv2
import sys
import time

from src.input.providers.video_file import VideoFileProvider
from src.detection.fragment_analyzer import Draw_Box

from globalvar import MIN_FRAGMENT_AREA_RATIO


def main():

    if len(sys.argv) < 2:
        print(
            "Usage: python -m tests.test_bgremover_otsu "
            "<video_path>"
        )
        return

    video = VideoFileProvider(sys.argv[1])

    try:
        if not video.open():
            print("ERROR: Could not open video.")
            return

        resolution = video.get_resolution()

        min_fragment_area = int(
            resolution[0] * resolution[1] * MIN_FRAGMENT_AREA_RATIO
        )

        print("Video opened successfully.")
        print("Resolution:", resolution)
        print("Minimum fragment area:", min_fragment_area)
        print()
        print("SPACE: Pause / Resume")
        print("O: Toggle Otsu / Manual threshold")
        print("Q: Quit")

        fps = video.get_fps()

        if fps <= 0:
            fps = 30.0

        delay = max(1, int(1000 / fps))

        use_otsu = True
        paused = False

        cv2.namedWindow("Binary")
        cv2.createTrackbar(
            "Threshold",
            "Binary",
            127,
            255,
            lambda value: None
        )

        previous_time = time.perf_counter()

        while True:

            if not paused:

                success, frame = video.read()

                if not success or frame is None:
                    print("Video playback finished.")
                    break

                # 1. Convert original frame to grayscale
                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                # 2. Read manual threshold value
                threshold_value = cv2.getTrackbarPos(
                    "Threshold",
                    "Binary"
                )

                # 3. Apply thresholding
                if use_otsu:

                    _, binary = cv2.threshold(
                        gray,
                        0,
                        255,
                        cv2.THRESH_BINARY + cv2.THRESH_OTSU
                    )

                else:

                    _, binary = cv2.threshold(
                        gray,
                        threshold_value,
                        255,
                        cv2.THRESH_BINARY
                    )

                # 4. Analyze connected fragments and draw boxes
                output_frame, labels = Draw_Box(
                    frame,
                    binary,
                    min_area=min_fragment_area
                )

                # 5. Calculate FPS
                current_time = time.perf_counter()
                elapsed = current_time - previous_time
                previous_time = current_time

                current_fps = (
                    1.0 / elapsed if elapsed > 0 else 0.0
                )

                # 6. Display information
                cv2.putText(
                    output_frame,
                    f"Fragments: {len(labels)}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    output_frame,
                    f"FPS: {current_fps:.1f}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    output_frame,
                    f"Mode: {'Otsu' if use_otsu else 'Manual'}",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                cv2.imshow("Original", frame)
                cv2.imshow("Grayscale", gray)
                cv2.imshow("Binary", binary)
                cv2.imshow("Fragment Detection", output_frame)

            # 7. Handle keyboard input
            key = cv2.waitKey(0 if paused else delay) & 0xFF

            if key == ord("q"):
                break

            elif key == ord(" "):
                paused = not paused

            elif key == ord("o"):
                use_otsu = not use_otsu

                print(
                    "Threshold mode:",
                    "Otsu" if use_otsu else "Manual"
                )

    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
