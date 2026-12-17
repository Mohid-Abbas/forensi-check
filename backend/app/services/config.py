import math
import os


def get_float_env(name: str, default: float, maximum: float = math.inf) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) and 0 <= parsed <= maximum else default
    except ValueError:
        return default


NOISE_WEIGHT = get_float_env("FORENSICHECK_NOISE_WEIGHT", 0.35)
VIT_WEIGHT = get_float_env("FORENSICHECK_VIT_WEIGHT", 0.65)
AUTHENTIC_THRESHOLD = get_float_env("FORENSICHECK_AUTHENTIC_THRESHOLD", 50.0, maximum=100)
