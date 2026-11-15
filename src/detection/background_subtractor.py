
from typing import Optional

import cv2
import numpy as np
from globalvar import SUBTRACTOR_THRESHOLD
import matplotlib.pyplot as plt


class BackgroundSubtractor:
    """Background subtraction using OpenCV MOG2."""

    def __classical_approch_apply(self, preframe, frame):

        diff = cv2.absdiff(frame, preframe)

        if frame.ndim == 3:
            gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        else:
            gray_diff = diff

        _, mask = cv2.threshold(gray_diff, SUBTRACTOR_THRESHOLD, 255, cv2.THRESH_BINARY)

        return mask
    
    def __init__(
        self,
        history: int = 500,
        var_threshold: float = 16.0,
        detect_shadows: bool = False,
        classical_approach: bool = False
    ):
        if history <= 0:
            raise ValueError("History must be positive.")

        if var_threshold <= 0:
            raise ValueError("Variance threshold must be positive.")

        self.history = history
        self.var_threshold = var_threshold
        self.detect_shadows = detect_shadows
        self.classical_approach = classical_approach
        self.previows_frame = None
        

        
        self.subtractor = self._create_subtractor()
        

    def _create_subtractor(self):
        """Create a fresh MOG2 background subtractor."""
        if self.classical_approach:
            return None
        
        return cv2.createBackgroundSubtractorMOG2(
            history=self.history,
            varThreshold=self.var_threshold,
            detectShadows=self.detect_shadows,
        )
    
    def apply(
        self,
        frame: Optional[np.ndarray],
        learning_rate: float = -1,
    ) -> Optional[np.ndarray]:
        """Generate a foreground mask from an input frame."""

        if (
            frame is None
            or not isinstance(frame, np.ndarray)
            or frame.size == 0
        ):
            return None

        if frame.dtype != np.uint8:
            return None

        if frame.ndim == 2:
            pass

        elif frame.ndim == 3:
            if frame.shape[2] != 3:
                return None
        else:
            return None
        
        if self.classical_approach:
            pre_frame = self.previows_frame
            self.previows_frame = frame

            if pre_frame is None:
                return frame

            if pre_frame.shape != frame.shape:
                self.reset()
                return frame
            
            return self.__classical_approch_apply(pre_frame, frame)

        if not -1 <= learning_rate <= 1:
            raise ValueError(
                "Learning rate must be between -1 and 1."
            )

        mask = self.subtractor.apply(
            frame,
            learningRate=learning_rate,
        )

        return mask

    def reset(self) -> None:
        """Reset the background model."""

        self.subtractor = self._create_subtractor()

    def get_background(self, frame = None) -> Optional[np.ndarray]:
        """Retrieve the current estimated background."""
        if self.classical_approach:
            if self.previows_frame is None:
                return frame
            if frame == None:
                return self.previows_frame

            forground = self.previows_frame - frame
            background = frame.copy()
            background[forground != 0] = 0
            return abs(background)

        return self.subtractor.getBackgroundImage()
