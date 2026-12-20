
import cv2
import numpy as np
import random


class StatisticalBackgroundSubtractor:

    def __init__(
        self,
        sample_count=100,
        motion_threshold=10,
        batch_rows=16,
        random_seed=None
    ):

        if sample_count < 1:
            raise ValueError("sample_count must be positive.")

        if not 0 <= motion_threshold <= 255:
            raise ValueError(
                "motion_threshold must be between 0 and 255."
            )

        if batch_rows < 1:
            raise ValueError("batch_rows must be positive.")

        self.sample_count = sample_count
        self.motion_threshold = motion_threshold
        self.batch_rows = batch_rows

        self.rng = random.Random(random_seed)

        self.background = None

    @staticmethod
    def _to_gray(frame):

        if frame is None:
            raise ValueError("Received an empty frame.")

        if frame.ndim == 2:
            return frame

        if frame.ndim == 3 and frame.shape[2] == 3:
            return cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

        raise ValueError("Unsupported frame format.")

    def _select_frames(
        self,
        input_manager,
        provider_name,
        normalizer
    ):
        """
        Read normalized frames through InputManager.

        Reservoir sampling ensures that frames are selected
        uniformly from the entire video.
        """

        sampled_frames = []
        total_frames = 0

        while True:

            success, frame = input_manager.read(provider_name)

            if not success:
                break

            normalized = normalizer.normalize(frame)

            if normalized is None:
                continue

            gray = self._to_gray(normalized)

            if total_frames < self.sample_count:

                sampled_frames.append(gray.copy())

            else:

                index = self.rng.randint(0, total_frames)

                if index < self.sample_count:
                    sampled_frames[index] = gray.copy()

            total_frames += 1

        if not sampled_frames:
            raise ValueError(
                "No valid frames could be read."
            )

        return np.stack(sampled_frames, axis=0)

    def _process_batch(self, frames):
        """
        Calculate the exact mode for every pixel
        in a batch of image rows.

        In case of a tie, the smallest grayscale value wins.
        """

        sample_count, height, width = frames.shape

        pixel_count = height * width

        values = frames.reshape(
            sample_count,
            pixel_count
        )

        count_dtype = (
            np.uint16 if sample_count <= 65535
            else np.uint32
        )

        histogram = np.zeros(
            (256, pixel_count),
            dtype=count_dtype
        )

        pixel_indices = np.broadcast_to(
            np.arange(pixel_count, dtype=np.intp)[None, :],
            values.shape
        )

        np.add.at(
            histogram,
            (
                values.astype(np.intp),
                pixel_indices
            ),
            1
        )

        # np.argmax returns the first maximum.
        # Since histogram values are ordered from 0 to 255,
        # ties select the smallest grayscale value.

        mode_values = np.argmax(
            histogram,
            axis=0
        )

        return mode_values.astype(
            np.uint8
        ).reshape(height, width)

    def _build_background(self, frames):
        """
        Build the complete background image using
        batched histogram calculations.
        """

        sample_count, height, width = frames.shape

        background = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        for start in range(0, height, self.batch_rows):

            end = min(
                start + self.batch_rows,
                height
            )

            batch = frames[:, start:end, :]

            background[start:end] = self._process_batch(
                batch
            )

        return background

    def build(
        self,
        input_manager,
        provider_name,
        normalizer
    ):
        """
        Build the statistical background model.

        The provider must already be opened through InputManager.
        """

        sampled_frames = self._select_frames(
            input_manager,
            provider_name,
            normalizer
        )

        self.background = self._build_background(
            sampled_frames
        )

        return self.background

    def apply(self, normalized_frame):
        """
        Compare the current normalized frame against
        the estimated background.

        Differences >= motion_threshold are considered motion.
        """

        if self.background is None:

            raise RuntimeError(
                "Background model has not been initialized."
            )

        gray = self._to_gray(normalized_frame)

        if gray.shape != self.background.shape:

            raise ValueError(
                "Frame dimensions do not match the background model."
            )

        difference = cv2.absdiff(
            gray,
            self.background
        )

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
