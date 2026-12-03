"""Focused numerical checks for part (d); no changes to the student's solution."""
import ast
from collections import deque
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import runpy

import matplotlib
matplotlib.use('Agg')
import numpy as np

root = Path(__file__).resolve().parents[1]
source = root / 'KONG-MO-CORREA-DIEGO-Lab1/problem_1.py'
ns = runpy.run_path(str(source))
Maze, dp = ns['Maze'], ns['dynamic_programming']
tiny = np.array([[0, 0, 2], [0, 1, 0], [0, 0, 0]])
checks = 0

for can_stay in (False, True):
    env = Maze(tiny, minotaur_can_stay=can_stay)
    P = env.transition_probabilities
    assert np.allclose(P.sum(axis=0), 1)
    for terminal in ('Win', 'Eaten'):
        index = env.map[terminal]
        assert np.all(P[index, index, :] == 1)
        assert np.all(env.rewards[index] == 0)
    for m, neighbor_count in (((0, 0), 2), ((1, 1), 4)):
        state = ((2, 0), m)
        s = env.map[state]
        distribution = P[:, s, env.STAY]
        count = neighbor_count + int(can_stay)
        assert np.count_nonzero(distribution) == count
        assert np.allclose(distribution[distribution > 0], 1 / count)
        assert np.isclose(distribution[s], 1 / count if can_stay else 0)

    # Derive moves independently, and use exact rational arithmetic to verify
    # both the optimal probability and the successful-escape-time tie-breaker.
    @lru_cache(None)
    def exact(state, remaining):
        if remaining == 0 or isinstance(state, str):
            return Fraction(0), Fraction(0), 0
        p, m = state
        neighbors = [(m[0] + dr, m[1] + dc)
                     for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0))
                     if 0 <= m[0] + dr < 3 and 0 <= m[1] + dc < 3]
        if can_stay:
            neighbors.append(m)
        scores = []
        for a, (dr, dc) in enumerate(((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))):
            p_new = (p[0] + dr, p[1] + dc)
            if not (0 <= p_new[0] < 3 and 0 <= p_new[1] < 3) or tiny[p_new] == 1:
                p_new = p
            q, h_future = Fraction(0), Fraction(0)
            for m_new in neighbors:
                if p_new == m_new:
                    next_state = 'Eaten'
                elif tiny[p_new] == 2:
                    next_state = 'Win'
                else:
                    next_state = (p_new, m_new)
                v_next, h_next, _ = exact(next_state, remaining - 1)
                q += int(next_state == 'Win') + v_next
                h_future += h_next
            q /= len(neighbors)
            h = q + h_future / len(neighbors)
            scores.append((q, h, a))
        return max(scores, key=lambda score: (score[0], -score[1], -score[2]))

    maximum = 6
    values, policy = dp(env, maximum)
    for T in range(1, maximum + 1):
        separate_values, separate_policy = dp(env, T)
        assert np.allclose(values[:, maximum - T], separate_values[:, 0])
        assert np.array_equal(policy[:, maximum - T:], separate_policy)
        for s, state in env.states.items():
            probability, duration, _ = exact(state, T)
            chosen = int(policy[s, maximum - T])
            assert abs(values[s, maximum - T] - float(probability)) < 1e-12
            # Compare the selected action to the exact lexicographic optimum.
            assert chosen == exact(state, T)[2]
            checks += 1

tree = ast.parse(source.read_text())
main = next(n for n in tree.body if isinstance(n, ast.If) and '__name__' in ast.unparse(n.test))
assignment = next(n for n in main.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'maze' for t in n.targets))
maze = eval(compile(ast.Expression(assignment.value), str(source), 'eval'), ns)
queue = deque([((0, 0), 0)])
seen = {(0, 0)}
while queue:
    (r, c), distance = queue.popleft()
    if maze[r, c] == 2:
        assert distance == 15
        break
    for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        p = (r + dr, c + dc)
        if 0 <= p[0] < maze.shape[0] and 0 <= p[1] < maze.shape[1] and maze[p] != 1 and p not in seen:
            seen.add(p)
            queue.append((p, distance + 1))
else:
    raise AssertionError('Exit is unreachable')

directory = source.parent / 'figures/Part d'
data = np.loadtxt(directory / 'escape_probabilities.csv', delimiter=',', skiprows=1)
assert data.shape == (30, 3)
assert np.array_equal(data[:, 0], np.arange(1, 31))
assert np.all(data[:14, 1:] == 0)
assert np.allclose(data[14:, 1], 1)
assert np.all((data[:, 1:] >= 0) & (data[:, 1:] <= 1))
assert np.all(np.diff(data[:, 1:], axis=0) >= -1e-10)
assert np.all(data[14:, 2] < data[14:, 1])
for basename in ('escape_probability_comparison', 'escape_probability_no_stay', 'escape_probability_stay'):
    for extension in ('png', 'svg'):
        assert (directory / f'{basename}.{extension}').stat().st_size > 1000
    svg = (directory / f'{basename}.svg').read_text(encoding='utf-8')
    assert 'Probability of winning' in svg and 'Time horizon T (moves)' in svg
assert (directory / 'captions.txt').stat().st_size > 0
print(f'PASS: {checks} exact state/horizon checks across both variants.')
print('PASS: boundary/interior move probabilities, absorbing states, and no repeated terminal rewards.')
print('PASS: horizon suffixes equal separate solves, including escape-time tie-breaking.')
print('PASS: shortest maze route = 15; CSV covers T=1..30 and valid monotone curves; all six figure files exist.')
