"""One-sided detector for normalized, already issued service forecasts."""
from dataclasses import dataclass, field

SCALE = 7.5  # Mb/s, public stream support


def observed_rate(t, stamp, mbps):
    """A stale receipt is unavailable. A future stamp is an interface violation."""
    if type(t) is not int or t < 1:
        raise ValueError("Expected positive integer clock")
    if stamp is None and mbps is None:
        return None
    if (type(stamp) is not int or not 1 <= stamp <= t
            or type(mbps) not in (float, int) or not 0 <= mbps <= SCALE):
        raise ValueError("Invalid service receipt")
    return mbps/SCALE if stamp == t else None


@dataclass
class CUSUM:
    stat: float = field(default=0., init=False)

    def update(self, error: float | None):
        if error is not None:
            if type(error) not in (int, float) or not 0 <= error <= 1.:
                raise ValueError("Invalid normalized error")
            self.stat = max(0., self.stat + (error - (.002 + .018)))
        return self.stat

    @property
    def light(self):
        return self.stat > .06

    @property
    def structural(self):
        return self.stat > 3.5
