"""Keep the complete physical and point-forecast path from revision F."""
from agents.v3.online_control import Controller as Parent
from agents.v3.extended_intervals import Intervals


class Controller(Parent):
    def __init__(self, head, n, nominal, seed):
        super().__init__(head, n, nominal, seed)
        self.intervals = Intervals(n, seed)
