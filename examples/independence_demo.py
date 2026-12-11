"""Offline demonstration of unchanged thesis functions; not a thesis replication."""
from pathlib import Path
import sys
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from test_functions import LRM_ind, LRMgen_ind, Jh_ind, runs_p_value, RVaR_p_value


def main():
    np.random.seed(2025)  # Also seeds the original randomized runs procedure.
    rng = np.random.default_rng(2025)
    independent = np.zeros(500, dtype=int)
    independent[rng.choice(500, 25, replace=False)] = 1
    clustered = np.zeros(500, dtype=int)
    for start in [40, 130, 220, 310, 400]:
        clustered[start:start + 5] = 1
    tests = [
        ('Markov', LRM_ind),
        ('Generalized Markov (s=5)', lambda x: LRMgen_ind(x, 5)),
        ('Duration polynomial (h=2)', lambda x: Jh_ind(x, 2)),
        ('Discrete runs', runs_p_value),
        ('Randomized runs', RVaR_p_value),
    ]
    print('Synthetic example: T=500, 25 violations per sequence. Values are p-values.')
    print(f'{"Procedure":30} {"Independent":>12} {"Clustered":>12}')
    for name, fn in tests:
        # safe_log in the archived implementation evaluates log(0) before selection.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='divide by zero encountered in log', category=RuntimeWarning)
            a, b = float(fn(independent)), float(fn(clustered))
        if not all(np.isfinite(x) and 0 <= x <= 1 for x in [a, b]):
            raise ValueError(f'{name}: invalid p-value')
        print(f'{name:30} {a:12.6g} {b:12.6g}')
    print('Illustrative only; this does not establish size, power, or empirical validity.')


if __name__ == '__main__':
    main()
