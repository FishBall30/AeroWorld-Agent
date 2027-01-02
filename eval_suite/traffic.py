from random import Random

PROFILES = ("stable", "mild", "s0", "s25", "s50", "s75", "s100")

def quota(t):
    return 6. if t <= 96 else (6., 6.5, 7.5, 7.)[(t-97) % 4]

def service(profile, seed, t, demand, branch="main"):
    if profile not in PROFILES:
        raise ValueError("Unknown fixture")
    noise = Random(f"{seed}/{t}/{branch}").uniform(-.01, .01)
    rate = demand
    if t >= 65 and profile != "stable":
        rate = .85*demand if profile == "mild" else 1.2 + int(profile[1:])*(demand-6.)/100.
    return min(demand, max(0., rate+noise))
