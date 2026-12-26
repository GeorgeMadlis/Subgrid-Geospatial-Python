"""Stage 2 decision rule only. No acquisition, fitting, extraction or file access."""
from numbers import Integral

PARTITIONS = {'train': 185, 'inner_val': 62}
CONTROLS = ('A0', 'D2', 'D2-window')
CANDIDATES = ('T1', 'T2')


def advancing_arms(counts):
    """Return all passing arms from {partition: {arm: (all candidates, primary shortlist)}}.

    Only the main comparison enters. A missing result is an incomplete screen, never a zero.
    """
    if counts.keys() != PARTITIONS.keys():
        raise ValueError('Expected grouped training and inner validation separately')
    eligible = set(CANDIDATES)
    for part, denominator in PARTITIONS.items():
        results = counts[part]
        for arm in CONTROLS + CANDIDATES:
            if arm not in results:
                raise ValueError(f'Missing {part}/{arm}')
            total, primary = results[arm]
            if (not all(isinstance(x, Integral) and not isinstance(x, bool) for x in (total, primary))
                    or not 0 <= primary <= total <= denominator):
                raise ValueError(f'Invalid candidate or shortlisted count for {part}/{arm}')
        for metric in (0, 1):
            best = max(results[arm][metric] for arm in CONTROLS)
            eligible = {arm for arm in eligible if results[arm][metric] > best}
    return tuple(arm for arm in CANDIDATES if arm in eligible)
