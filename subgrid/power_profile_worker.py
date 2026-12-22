"""One bounded CPU batch. No project imports, paths, coordinates or reference labels."""
import json
from statistics import median
import sys


def background(profile):
    """41 samples at 5 m spacing, replicating the two end values."""
    padded = [profile[0]] * 20 + profile + [profile[-1]] * 20
    return [median(padded[i:i+41]) for i in range(len(profile))]


if __name__ == '__main__':
    profiles = json.load(sys.stdin)
    json.dump({key: background(row) for key, row in profiles.items()}, sys.stdout,
              allow_nan=False, separators=(',', ':'))
