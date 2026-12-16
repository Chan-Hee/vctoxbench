"""Use artificial ranks to demonstrate which candidates may change at a fixed budget."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'study' / 'panels' / 'ranking'))
from sampling import simulate


def example():
    # Scores put A,B first. Only C,D,E,F compete for the last two slots.
    # A high secondary rank for G must never move it into the candidate window.
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0], dtype=np.int32)
    weights = np.ones((1, len(y)), dtype=np.int32)
    orders = np.array([np.arange(len(y)), [6, 5, 4, 3, 2, 1, 0, 7]], dtype=np.int32)
    hits, _, tested = simulate(weights, y, orders, np.array([4]), np.array([0.0]))
    return int(hits[0, 0]), int(hits[0, 1]), int(tested[0])


if __name__ == '__main__':
    baseline, reranked, profiles = example()
    print('Synthetic example, four follow-up assays.')
    print(f'Initial selection A B C D: {baseline} active.')
    print(f'Reranked selection A B F E: {reranked} active. Profiles consulted: {profiles}.')
