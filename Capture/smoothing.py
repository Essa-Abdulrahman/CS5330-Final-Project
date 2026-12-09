
class ExponentialSmoother:
    """Apply exponential smoothing to facial tracking values.

    Maintains previous values for each blendshape channel to reduce
    frame-to-frame fluctuations in facial expression tracking.
    """
    def __init__(self, alpha=0.45):
        """Initialize the smoother.

        Args:
            alpha: Smoothing factor between 0 and 1.
                   Higher values respond faster to changes.
        """
        # Clamp alpha to keep the smoothing factor within its valid range.
        self.alpha = max(0.0, min(1.0, alpha))
        self.values = {}

    # SMOOTH INDIVIDUAL VALUE
    def update(self, name, value):
        """Apply smoothing to all values in a blendshape dictionary.

        Args:
            data: Dictionary containing blendshape names and values.

        Returns:
            Dictionary containing smoothed blendshape values.
        """
        value = float(value)
        if name not in self.values:
            self.values[name] = value
        else:
            previous = self.values[name]
            self.values[name] = (previous + self.alpha * (value - previous))
        return self.values[name]
    
    # SMOOTH DICTIONARY
    def update_dict(self, data):

        return {
            name: self.update(name, value)
            for name, value in data.items()
        }
    
    # RESET SMOOTHING
    def reset(self):
        """Clear stored values to restart the smoothing process.

        Useful when facial neutral calibration is restarted.
        """
        self.values.clear()
