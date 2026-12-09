
import numpy as np


class FaceCalibration:
    """Estimate neutral facial expressions from blendshape samples.

    Collects facial blendshape measurements over a configurable
    number of frames and calculates their average as the neutral
    expression reference.
    """
    def __init__(self, required_frames=30):
        """Initialize neutral calibration.

        Args:
            required_frames: Number of frames required to calculate
                the neutral facial expression.
        """
        self.required_frames = required_frames
        self.samples = []
        self.neutral_blendshapes = {}

        self.calibrated = False

    def reset(self):
        """Reset calibration to allow a new neutral-face measurement."""
        self.samples.clear()
        self.neutral_blendshapes = {}
        self.calibrated = False

    def add_sample(self, blendshapes):
        """Add a facial blendshape sample to the calibration dataset.

        Args:
            blendshapes: Dictionary containing facial channel values.

        Returns:
            True if calibration is complete, otherwise False.
        """
        if self.calibrated:
            return True
        if not blendshapes:
            return False
        sample = {
            name: float(value)
            for name, value in blendshapes.items()
        }

        self.samples.append(sample)

        if len(self.samples) >= self.required_frames:
            self.calculate_neutral()
            self.calibrated = True
            print("\nNEUTRAL EXPRESSION CALIBRATION COMPLETE\n")

        return self.calibrated

    def calculate_neutral(self):
        """Calculate the average neutral value for each blendshape.

        Missing channels are treated as zero so all samples contribute
        consistently to the neutral reference.
        """
        if not self.samples:
            return

        names = set()
        for sample in self.samples:
            names.update(sample.keys())
        for name in names:
            values = [sample.get(name, 0.0) for sample in self.samples]
            self.neutral_blendshapes[name] = float(np.mean(values))

    def get_neutral(self):
        """Return a copy of the calibrated neutral blendshape values.

        Returns:
            Dictionary of neutral values, or an empty dictionary
            if calibration has not finished.
        """
        if not self.calibrated:
            return {}

        return self.neutral_blendshapes.copy()

    def apply(self, blendshapes):
        """Normalize blendshape values relative to the neutral face.

        The neutral reference is mapped to zero and the maximum
        expression value is mapped to one.

        Formula:
            normalized = (value - neutral) / (1 - neutral)

        Values are clipped to the range [0, 1].

        Before calibration finishes, the original values pass
        through unchanged.

        Args:
            blendshapes: Dictionary of current facial blendshape values.

        Returns:
            Dictionary of normalized facial blendshape values.
        """
        if not self.calibrated:
            return blendshapes

        result = {}
        for name, value in blendshapes.items():
            neutral = self.neutral_blendshapes.get(name, 0.0)
            scaled = (value - neutral) / max(1.0 - neutral, 1e-3)
            result[name] = float(min(1.0, max(0.0, scaled)))
        return result
