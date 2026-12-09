
import numpy as np


class FaceCalibration:
    """Neutral-expression calibration on blendshape values."""

    def __init__(self, required_frames=30):
        self.required_frames = required_frames

        self.samples = []
        self.neutral_blendshapes = {}

        self.calibrated = False

    def reset(self):
        self.samples.clear()
        self.neutral_blendshapes = {}
        self.calibrated = False

    def add_sample(self, blendshapes):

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
        if not self.samples:
            return

        names = set()
        for sample in self.samples:
            names.update(sample.keys())
        for name in names:
            values = [sample.get(name, 0.0) for sample in self.samples]
            self.neutral_blendshapes[name] = float(np.mean(values))

    def get_neutral(self):

        if not self.calibrated:
            return {}

        return self.neutral_blendshapes.copy()

    def apply(self, blendshapes):
        """Remap so the neutral face reads 0 and full expression reads 1.

        value' = clip((value - neutral) / (1 - neutral), 0, 1)
        Before calibration finishes, values pass through unchanged.
        """
        if not self.calibrated:
            return blendshapes

        result = {}
        for name, value in blendshapes.items():
            neutral = self.neutral_blendshapes.get(name, 0.0)
            scaled = (value - neutral) / max(1.0 - neutral, 1e-3)
            result[name] = float(min(1.0, max(0.0, scaled)))
        return result
