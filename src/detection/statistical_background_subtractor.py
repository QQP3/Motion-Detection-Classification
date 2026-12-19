import cv2
import numpy as np
import random


class StatisticalBackgroundSubtractor:
    """
    Estimates a static background using randomly sampled video frames
    and a tolerance-based dominant pixel value.
    """

    def __init__(
        self,
        sample_count=100,
        tolerance=20,
        motion_threshold=30,
        random_seed=None
    ):
        if sample_count < 1:
            raise ValueError("sample_count must be positive.")

        if tolerance < 0:
            raise ValueError("tolerance cannot be negative.")

        if not 0 <= motion_threshold <= 255:
            raise ValueError("motion_threshold must be between 0 and 255.")

        self.sample_count = sample_count
        self.tolerance = tolerance
        self.motion_threshold = motion_threshold

        self.rng = random.Random(random_seed)

        self.background = None

    def _select_frames(self, provider):
        """
        Select a random sample of frames using reservoir sampling.

        Only sample_count frames are retained in memory.
        """

        sampled_frames = []
        total_frames = 0

        while True:
            success, frame = provider.read()

            if not success:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if total_frames < self.sample_count:
                sampled_frames.append(gray.copy())

            else:
                index = self.rng.randint(0, total_frames)

                if index < self.sample_count:
                    sampled_frames[index] = gray.copy()

            total_frames += 1

        if not sampled_frames:
            raise ValueError("No frames could be read from the video.")

        return sampled_frames

    def _estimate_pixel(self, pixel_values):
        """
        Find the densest value range whose total width does not
        exceed tolerance.

        If multiple ranges have the same maximum count,
        select the one whose median is closest to the overall median.
        """

        pixel_values.sort()

        overall_median = float(np.median(pixel_values))

        best_count = 0
        best_distance = float("inf")
        best_value = 0

        count = len(pixel_values)

        for left in range(count):

            right = left

            while (
                right < count
                and pixel_values[right] - pixel_values[left]
                <= self.tolerance
            ):
                right += 1

            window = pixel_values[left:right]

            window_count = len(window)
            window_median = float(np.median(window))

            distance = abs(window_median - overall_median)

            if (
                window_count > best_count
                or (
                    window_count == best_count
                    and distance < best_distance
                )
            ):
                best_count = window_count
                best_distance = distance
                best_value = window_median

        return best_value

    def _build_background(self, sampled_frames):

        frames = np.stack(sampled_frames, axis=0)

        sample_count, height, width = frames.shape

        background = np.zeros((height, width), dtype=np.uint8)

        batch_size = 32

        for start_y in range(0, height, batch_size):

            end_y = min(start_y + batch_size, height)

            batch = frames[:, start_y:end_y, :]

            # Shape: (samples, batch_height, width)
            sorted_batch = np.sort(batch, axis=0)

            overall_median = np.median(
                sorted_batch,
                axis=0
            )

            best_count = np.zeros(
                overall_median.shape,
                dtype=np.int16
            )

            best_distance = np.full(
                overall_median.shape,
                np.inf,
                dtype=np.float32
            )

            best_value = np.zeros(
                overall_median.shape,
                dtype=np.float32
            )

            for left in range(sample_count):

                for right in range(left, sample_count):

                    if right > left:

                        valid_range = (
                                sorted_batch[right].astype(np.int16)
                                - sorted_batch[left].astype(np.int16)
                        )

                        if np.all(valid_range > self.tolerance):
                            break

                        # Each pixel has its own valid window.
                        valid = valid_range <= self.tolerance

                    else:
                        valid = np.ones(
                            overall_median.shape,
                            dtype=bool
                        )

                    window_count = right - left + 1

                    # Select pixels for which this window is better.
                    distance = np.abs(
                        (sorted_batch[left].astype(np.float32)
                         + sorted_batch[right].astype(np.float32)) / 2
                        - overall_median
                    )

                    better = (
                            valid
                            & (
                                    (window_count > best_count)
                                    | (
                                            (window_count == best_count)
                                            & (distance < best_distance)
                                    )
                            )
                    )

                    # Median of the selected window.
                    window_median = np.median(
                        sorted_batch[left:right + 1].astype(np.float32),
                        axis=0
                    )

                    best_count[better] = window_count
                    best_distance[better] = distance[better]
                    best_value[better] = window_median[better]

            background[start_y:end_y] = np.clip(
                np.rint(best_value),
                0,
                255
            ).astype(np.uint8)

        return background

    def build(self, provider):
        """
        Build the background model from a video provider.

        The provider must already be opened.
        """

        sampled_frames = self._select_frames(provider)

        self.background = self._build_background(sampled_frames)

        return self.background

    def apply(self, frame):
        """
        Compare a frame against the estimated background.

        Returns a binary motion mask.
        """

        if self.background is None:
            raise RuntimeError(
                "Background model has not been initialized."
            )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if gray.shape != self.background.shape:
            raise ValueError(
                "Frame dimensions do not match the background model."
            )

        difference = cv2.absdiff(gray, self.background)

        _, mask = cv2.threshold(
            difference,
            self.motion_threshold,
            255,
            cv2.THRESH_BINARY
        )

        return mask

    def reset(self):
        """Remove the current background model."""

        self.background = None
