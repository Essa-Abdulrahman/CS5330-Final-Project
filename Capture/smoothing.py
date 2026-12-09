
class ExponentialSmoother:

    def __init__(self, alpha=0.45):

        self.alpha = max(0.0, min(1.0, alpha))
        self.values = {}

    # SMOOTH INDIVIDUAL VALUE
    def update(self, name, value):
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
        self.values.clear()
