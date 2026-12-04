import ast
import json
from pathlib import Path
import random
import runpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
import numpy as np

root = Path(__file__).resolve().parents[2]
source = root / 'KONG-MO-CORREA-DIEGO-Lab1/problem_1.py'
ns = runpy.run_path(str(source))
tree = ast.parse(source.read_text())
main = next(n for n in tree.body if isinstance(n, ast.If) and '__name__' in ast.unparse(n.test))
assignment = next(n for n in main.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'maze' for t in n.targets))
maze = eval(compile(ast.Expression(assignment.value), str(source), 'eval'), ns)
env = ns['Maze'](maze)
HORIZON = 20
# Recompute from the current solution, including its escape-time tie-breaker.
V, policy = ns['dynamic_programming'](env, HORIZON)
assert np.allclose(env.transition_probabilities.sum(axis=0), 1)
assert np.all((V >= -1e-12) & (V <= 1 + 1e-12))
random.seed(7)
indices = []
original_choice = random.choice
def recorded_choice(items):
    index = random.randrange(len(items))
    indices.append(index)
    return items[index]
random.choice = recorded_choice
start = ((0, 0), (6, 5))
try:
    path, horizon = env.simulate(start, policy, 'DynProg')
finally:
    random.choice = original_choice
terminal_time = next((t for t, state in enumerate(path) if isinstance(state, str)), None)
assert terminal_time is not None
positions = list(path[:terminal_time])
previous = positions[-1]
a = int(policy[env.map[previous], terminal_time - 1])
dr, dc = env.actions[a]
pr, pc = previous[0]
candidate = (pr + dr, pc + dc)
if not (0 <= candidate[0] < maze.shape[0] and 0 <= candidate[1] < maze.shape[1]) or maze[candidate] == 1:
    candidate = previous[0]
mr, mc = previous[1]
neighbors = [(mr + dr, mc + dc) for dr, dc in ((0,-1),(0,1),(-1,0),(1,0)) if 0 <= mr + dr < maze.shape[0] and 0 <= mc + dc < maze.shape[1]]
positions.append((candidate, neighbors[indices[terminal_time - 1]]))
assert maze[candidate] == 2 and positions[-1][0] != positions[-1][1] if path[terminal_time] == 'Win' else positions[-1][0] == positions[-1][1]

plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'svg.fonttype':'none'})
fig = plt.figure(figsize=(14, 7), facecolor='white')
grid = fig.add_gridspec(1, 2, left=.055, right=.98, bottom=.16, top=.86, wspace=.18, width_ratios=[1, 1])
red = '#ff0000'
def board(ax, title):
    ax.set_facecolor('white')
    for r in range(maze.shape[0]):
        for c in range(maze.shape[1]):
            color = '#000000' if maze[r,c] == 1 else '#00ff00' if maze[r,c] == 2 else '#ffffff'
            ax.add_patch(Rectangle((c-.5,r-.5),1,1,facecolor=color,edgecolor='black',linewidth=.65))
    ax.set(xlim=(-.5,7.5), ylim=(6.5,-.5), xticks=range(8), yticks=range(7),
           xlabel='Column', ylabel='Row')
    ax.set_aspect('equal')
    ax.set_title(title, loc='left', fontsize=13, fontweight='bold', pad=15)
    for spine in ax.spines.values(): spine.set_visible(False)

players = [p for p,m in positions]
monsters = [m for p,m in positions]
ax1 = fig.add_subplot(grid[0,0]); board(ax1, 'Player Route')
ax2 = fig.add_subplot(grid[0,1]); board(ax2, 'Minotaur route')
for ax, track, color in ((ax1, players, red),(ax2,monsters,red)):
    for old,new in zip(track,track[1:]):
        if old != new:
            ax.annotate('', xy=(new[1],new[0]), xytext=(old[1],old[0]), arrowprops={'arrowstyle':'->','color':color,'lw':2.2,'shrinkA':5,'shrinkB':5}, zorder=3)
    visits = {}
    for t, pos in enumerate(track):
        visits.setdefault(pos, []).append(t)
    for (r, c), times in visits.items():
        label = ','.join(map(str, times))
        if len(times) > 3:
            label = ','.join(map(str, times[:2])) + '\n' + ','.join(map(str, times[2:]))
        ax.text(c, r, label, ha='center', va='center', color=color,
                fontsize=8 if len(times) > 1 else 11, fontweight='bold', zorder=5,
                bbox={'boxstyle': 'round,pad=0.3', 'facecolor': 'white',
                      'edgecolor': color, 'linewidth': 1.4})

probability = float(V[env.map[start],0])
fig.suptitle(f'Optimal Policy Simulation (T = {HORIZON})', y=.965, fontsize=19, fontweight='bold', color='black')
fig.legend(handles=[
    Line2D([0], [0], color=red, linewidth=2.2, label='Route (numbers = time steps)'),
    Patch(facecolor='black', edgecolor='black', label='Wall'),
    Patch(facecolor='#00ff00', edgecolor='black', label='Exit'),
], loc='lower center', bbox_to_anchor=(.5, .025), ncol=3, frameon=False)
out = root / 'KONG-MO-CORREA-DIEGO-Lab1/figures'
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out/'problem_1c_policy_game.png',dpi=220,facecolor=fig.get_facecolor())
fig.savefig(out/'problem_1c_policy_game.svg',facecolor=fig.get_facecolor())
(root/'tmp/policy-figure/trajectory.json').write_text(json.dumps({'seed':7,'escape_probability':probability,'terminal_time':terminal_time,'outcome':path[terminal_time],'positions':positions},indent=2))
print(json.dumps({'escape_probability':probability,'terminal_time':terminal_time,'outcome':path[terminal_time],'player_positions':players}))
