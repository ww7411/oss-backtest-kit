"""Built-in synthetic inputs, shared with the offline examples."""

import numpy as np


def overfitted_group(seed=0, days=365, variants=40):
    """Pure noise, 1% daily volatility: any apparent edge is luck."""
    return np.random.default_rng(seed).normal(0.0, 0.01, (days, variants))


def demo_report(seed=0):
    """Use the README sample input; seed controls only the bootstrap."""
    from .checkup import checkup

    rep = checkup(overfitted_group(), n_trials=40, seed=seed)
    rep.is_demo = True
    return rep
