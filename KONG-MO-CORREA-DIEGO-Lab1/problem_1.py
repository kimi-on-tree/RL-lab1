# EL2805 Reinforcement Learning - Computer Lab 1
# Mo Kong - Personal number: 040312-9620
# Diego Correa - Personal number: 011101-5913

# Copyright [2025] [KTH Royal Institute of Technology] 
# Licensed under the Educational Community License, Version 2.0 (ECL-2.0)
# This file is part of the Computer Lab 1 for EL2805 - Reinforcement Learning.

import numpy as np
import matplotlib.pyplot as plt
import time
from IPython import display
import random
import argparse
import json
import csv
from pathlib import Path

# Implemented methods
methods = ['DynProg', 'ValIter']

# Some colours
LIGHT_RED    = '#FFC4CC'
LIGHT_GREEN  = '#95FD99'
BLACK        = '#000000'
WHITE        = '#FFFFFF'
LIGHT_PURPLE = '#E8D0FF'

class Maze:

    # Actions
    STAY       = 0
    MOVE_LEFT  = 1
    MOVE_RIGHT = 2
    MOVE_UP    = 3
    MOVE_DOWN  = 4

    # Give names to actions
    actions_names = {
        STAY: "stay",
        MOVE_LEFT: "move left",
        MOVE_RIGHT: "move right",
        MOVE_UP: "move up",
        MOVE_DOWN: "move down"
    }

    # Reward values 
    STEP_REWARD = 0
    GOAL_REWARD = 1
    IMPOSSIBLE_REWARD = 0
    MINOTAUR_REWARD = 0

    def __init__(self, maze, minotaur_can_stay=False):
        """ Constructor of the environment Maze.
            The minotaur chooses uniformly among legal moves, including staying
            when minotaur_can_stay is True.
        """
        self.maze                     = maze
        self.minotaur_can_stay        = minotaur_can_stay
        self.actions                  = self.__actions()
        self.states, self.map         = self.__states()
        self.n_actions                = len(self.actions)
        self.n_states                 = len(self.states)
        self.transition_probabilities = self.__transitions()
        self.rewards                  = self.__rewards()

    def __actions(self):
        actions = dict()
        actions[self.STAY]       = (0, 0)
        actions[self.MOVE_LEFT]  = (0,-1)
        actions[self.MOVE_RIGHT] = (0, 1)
        actions[self.MOVE_UP]    = (-1,0)
        actions[self.MOVE_DOWN]  = (1,0)
        return actions

    def __states(self):
        
        states = dict()
        map = dict()
        s = 0
        for i in range(self.maze.shape[0]):
            for j in range(self.maze.shape[1]):
                for k in range(self.maze.shape[0]):
                    for l in range(self.maze.shape[1]):
                        if self.maze[i,j] != 1:
                            states[s] = ((i,j), (k,l))
                            map[((i,j), (k,l))] = s
                            s += 1
        
        states[s] = 'Eaten'
        map['Eaten'] = s
        s += 1
        
        states[s] = 'Win'
        map['Win'] = s
        
        return states, map

    def __move(self, state, action):               
        """ Makes a step in the maze, given a current position and an action. 
            If the action STAY or an inadmissible action is used, the player stays in place.
        
            :return list of tuples next_state: Possible states ((x,y), (x',y')) on the maze that the system can transition to.
        """
        
        if self.states[state] == 'Eaten' or self.states[state] == 'Win': # In these states, the game is over
            return [self.states[state]]
        
        else: # Compute the future possible positions given current (state, action)
            row_player = self.states[state][0][0] + self.actions[action][0] # Row of the player's next position 
            col_player = self.states[state][0][1] + self.actions[action][1] # Column of the player's next position 
            
            # Is the player getting out of the limits of the maze or hitting a wall?
            impossible_action_player = (row_player < 0 or
                                        col_player < 0 or
                                        row_player >= self.maze.shape[0] or
                                        col_player >= self.maze.shape[1] or
                                        self.maze[row_player, col_player] == 1)
            
        
            actions_minotaur = [[0, -1], [0, 1], [-1, 0], [1, 0]] # Possible moves for the Minotaur
            if self.minotaur_can_stay:
                actions_minotaur.append([0, 0])
            rows_minotaur, cols_minotaur = [], []
            for i in range(len(actions_minotaur)):
                # Is the minotaur getting out of the limits of the maze?
                impossible_action_minotaur = (self.states[state][1][0] + actions_minotaur[i][0] == -1) or \
                                             (self.states[state][1][0] + actions_minotaur[i][0] == self.maze.shape[0]) or \
                                             (self.states[state][1][1] + actions_minotaur[i][1] == -1) or \
                                             (self.states[state][1][1] + actions_minotaur[i][1] == self.maze.shape[1])
            
                if not impossible_action_minotaur:
                    rows_minotaur.append(self.states[state][1][0] + actions_minotaur[i][0])
                    cols_minotaur.append(self.states[state][1][1] + actions_minotaur[i][1])  
          

            # Based on the impossiblity check return the next possible states.
            if impossible_action_player: # The action is not possible, so the player remains in place
                states = []
                for i in range(len(rows_minotaur)):
                    
                    if rows_minotaur[i] == self.states[state][0][0] and  cols_minotaur[i] == self.states[state][0][1]: # TODO: We met the minotaur
                        states.append('Eaten')
                    
                    elif self.maze[self.states[state][0]] == 2: # TODO: We are at the exit state, without meeting the minotaur
                        states.append('Win')
                
                    else:     # The player remains in place, the minotaur moves randomly
                        states.append(((self.states[state][0][0], self.states[state][0][1]), (rows_minotaur[i], cols_minotaur[i])))
                
                return states
          
            else: # The action is possible, the player and the minotaur both move
                states = []
                for i in range(len(rows_minotaur)):
                
                    if rows_minotaur[i] == row_player and cols_minotaur[i] == col_player: # TODO: We met the minotaur
                        states.append('Eaten')
                    
                    elif self.maze[row_player, col_player] == 2:                          # TODO:We are at the exit state, without meeting the minotaur
                        states.append('Win')
                    
                    else: # The player moves, the minotaur moves randomly
                        states.append(((row_player, col_player), (rows_minotaur[i], cols_minotaur[i])))
              
                return states
        
        
        

    def __transitions(self):
        """ Computes the transition probabilities for every state action pair.
            :return numpy.tensor transition probabilities: tensor of transition
            probabilities of dimension S*S*A
        """
        # Initialize the transition probailities tensor (S,S,A)
        dimensions = (self.n_states,self.n_states,self.n_actions)
        transition_probabilities = np.zeros(dimensions)

        # TODO: Compute the transition probabilities.
        for s in range(self.n_states):
            for a in range(self.n_actions):
                next_states = self.__move(s, a)

                for next_state in next_states:
                    next_state_index = self.map[next_state]
                    transition_probabilities[next_state_index, s, a] += 1/len(next_states)
        
  
    
    
        return transition_probabilities



    # def __rewards(self):
        
    #     """ Computes the rewards for every state action pair """

    #     rewards = np.zeros((self.n_states, self.n_actions))
        
    #     for s in range(self.n_states):
    #         for a in range(self.n_actions):

    #             if self.states[s] == 'Eaten': # The player has been eaten
    #                 rewards[s, a] = self.MINOTAUR_REWARD
                
    #             elif self.states[s] == 'Win': # The player has won
    #                 rewards[s, a] = self.GOAL_REWARD
                
    #             else:
    #                 next_states = self.__move(s,a)
    #                 next_s = next_states[0] # The reward does not depend on the next position of the minotaur, we just consider the first one
                    
    #                 if self.states[s][0] == next_s[0] and a != self.STAY: # The player hits a wall
    #                     rewards[s, a] = self.IMPOSSIBLE_REWARD
                    
    #                 else: # Regular move
    #                     rewards[s, a] = self.STEP_REWARD

    #     return rewards
    def __rewards(self):
        """Compute expected immediate rewards for each state-action pair."""
        rewards = np.zeros((self.n_states, self.n_actions))
        win_index = self.map['Win']

        for s in range(self.n_states):
            if self.states[s] in ('Win', 'Eaten'):
                continue

            for a in range(self.n_actions):
                rewards[s, a] = (
                    self.transition_probabilities[win_index, s, a]
                    * self.GOAL_REWARD
                )

        return rewards



    def simulate(self, start, policy, method, lifetime=None, rng=None):
        """Simulate a policy; ValIter uses a geometric lifetime of mean 30.

        Escaping on the final allowed move counts as success. An optional fixed
        lifetime and NumPy generator allow reproducible simulations and checks.
        """
        if method not in methods:
            error = 'ERROR: the argument method must be in {}'.format(methods)
            raise NameError(error)

        path = list()
        
        if method == 'DynProg':
            horizon = policy.shape[1] # Deduce the horizon from the policy shape
            t = 0 # Initialize current time
            s = self.map[start] # Initialize current state 
            path.append(start) # Add the starting position in the maze to the path
            
            while t < horizon:
                a = policy[s, t] # Move to next state given the policy and the current state
                next_states = self.__move(s, a) 
                next_s = random.choice(next_states)
                path.append(next_s) # Add the next state to the path
                t +=1 # Update time and state for next iteration
                s = self.map[next_s]
                
        if method == 'ValIter':
            if rng is None:
                rng = np.random.default_rng()
            horizon = int(rng.geometric(1 / 30)) if lifetime is None else int(lifetime)
            if horizon < 1:
                raise ValueError('The lifetime must allow at least one move.')
            s = self.map[start]
            path.append(start)

            for t in range(horizon):
                if self.states[s] in ('Win', 'Eaten'):
                    break
                next_states = self.__move(s, policy[s])
                # Sample one equally likely minotaur move, retaining duplicates.
                next_s = next_states[int(rng.integers(len(next_states)))]
                path.append(next_s)
                s = self.map[next_s]
        
        return [path, horizon] # Return the horizon as well, to plot the histograms for the VI



    def show(self):
        print('The states are :')
        print(self.states)
        print('The actions are:')
        print(self.actions)
        print('The mapping of the states:')
        print(self.map)
        print('The rewards:')
        print(self.rewards)



class KeysMaze:
    """Sample-based environment for (h) and the Q-learning/SARSA bonus parts.

    States are ((player_row, player_col), (minotaur_row, minotaur_col), has_keys),
    plus Win and Eaten. reset() and step() return integer indices for a Q table.
    Poison is represented by gamma, not sampled here: training episodes end on
    escape or capture. Chasing uses the player's position BEFORE both moves.
    """

    STAY = Maze.STAY
    MOVE_LEFT = Maze.MOVE_LEFT
    MOVE_RIGHT = Maze.MOVE_RIGHT
    MOVE_UP = Maze.MOVE_UP
    MOVE_DOWN = Maze.MOVE_DOWN
    actions_names = Maze.actions_names.copy()

    def __init__(self, maze, key_position=(0, 7), start=None,
                 chase_probability=0.35, seed=None):
        self.maze = np.array(maze, copy=True)
        self.key_position = tuple(key_position)
        self.chase_probability = chase_probability
        self.gamma = 49 / 50
        self.actions = {
            self.STAY: (0, 0), self.MOVE_LEFT: (0, -1),
            self.MOVE_RIGHT: (0, 1), self.MOVE_UP: (-1, 0),
            self.MOVE_DOWN: (1, 0),
        }
        self.n_actions = len(self.actions)
        if self.maze.ndim != 2 or not all(self.maze.shape):
            raise ValueError('The maze must be a nonempty two-dimensional array.')
        exits = np.argwhere(self.maze == 2)
        if len(exits) != 1:
            raise ValueError('The maze must contain exactly one exit, marked 2.')
        self.exit_position = tuple(int(coordinate) for coordinate in exits[0])
        if not self._inside(self.key_position) or self.maze[self.key_position] == 1:
            raise ValueError('The keys must be in a non-wall cell inside the maze.')
        if not 0 <= chase_probability <= 1:
            raise ValueError('The chasing probability must be between 0 and 1.')

        self.states, self.map = {}, {}
        for r, c in np.ndindex(self.maze.shape):
            if self.maze[r, c] == 1:
                continue
            for mr, mc in np.ndindex(self.maze.shape):
                for has_keys in (0, 1):
                    state = ((r, c), (mr, mc), has_keys)
                    index = len(self.states)
                    self.states[index] = state
                    self.map[state] = index
        for terminal in ('Eaten', 'Win'):
            index = len(self.states)
            self.states[index] = terminal
            self.map[terminal] = index
        self.n_states = len(self.states)
        self.initial_state = ((0, 0), self.exit_position, 0) if start is None else start
        self.rng = np.random.default_rng(seed)
        # Cache small distributions on demand, rather than allocate an S*S*A tensor.
        self._minotaur_cache = {}
        self._transition_cache = {}
        self.reset()

    def _inside(self, position):
        return (0 <= position[0] < self.maze.shape[0]
                and 0 <= position[1] < self.maze.shape[1])

    def reset(self, start=None, seed=None):
        """Start a new episode; the default start has no keys. Return its index."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        state = self.initial_state if start is None else start
        if state not in self.map:
            raise ValueError('The initial state is not in the state space.')
        if not isinstance(state, str):
            player, minotaur, has_keys = state
            has_keys = int(has_keys or player == self.key_position)
            if player == minotaur:
                state = 'Eaten'
            elif player == self.exit_position and has_keys:
                state = 'Win'
            else:
                state = (player, minotaur, has_keys)
        self.state = self.map[state]
        return self.state

    def minotaur_distribution(self, player, minotaur):
        """Return (destination, probability) pairs for the 65/35 mixture."""
        cache_key = (player, minotaur)
        if cache_key not in self._minotaur_cache:
            neighbors = [
                (minotaur[0] + dr, minotaur[1] + dc)
                for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0))
                if self._inside((minotaur[0] + dr, minotaur[1] + dc))
            ]
            if not neighbors:
                raise ValueError('The minotaur must have at least one adjacent cell.')
            distances = [abs(m[0] - player[0]) + abs(m[1] - player[1])
                         for m in neighbors]
            closest = min(distances)
            n_closest = distances.count(closest)
            self._minotaur_cache[cache_key] = tuple(
                (m, (1 - self.chase_probability) / len(neighbors)
                 + (self.chase_probability / n_closest if distance == closest else 0))
                for m, distance in zip(neighbors, distances)
            )
        return self._minotaur_cache[cache_key]

    def transition_distribution(self, state, action):
        """Return (next_state_index, probability) pairs; combine terminal outcomes."""
        if action not in self.actions:
            raise ValueError('Unknown player action.')
        cache_key = (state, action)
        if cache_key in self._transition_cache:
            return self._transition_cache[cache_key]
        current = self.states[state]
        if isinstance(current, str):
            return ((state, 1.0),)

        player, minotaur, has_keys = current
        dr, dc = self.actions[action]
        player_next = (player[0] + dr, player[1] + dc)
        if not self._inside(player_next) or self.maze[player_next] == 1:
            player_next = player
        keys_next = int(has_keys or player_next == self.key_position)
        outcomes = {}
        for minotaur_next, probability in self.minotaur_distribution(player, minotaur):
            if player_next == minotaur_next:
                next_state = 'Eaten'
            elif player_next == self.exit_position and keys_next:
                next_state = 'Win'
            else:
                next_state = (player_next, minotaur_next, keys_next)
            index = self.map[next_state]
            outcomes[index] = outcomes.get(index, 0) + probability
        distribution = tuple(outcomes.items())
        self._transition_cache[cache_key] = distribution
        return distribution

    def step(self, action):
        """Take simultaneous moves. Return (next_state_index, reward, done)."""
        distribution = self.transition_distribution(self.state, action)
        # There are at most four outcomes. A scalar cumulative draw avoids
        # building a probability array at every step of a 50,000-episode run.
        draw = self.rng.random()
        cumulative = 0.0
        next_state = distribution[-1][0]
        for destination, probability in distribution:
            cumulative += probability
            if draw < cumulative:
                next_state = destination
                break
        reward = float(self.state != self.map['Win'] and next_state == self.map['Win'])
        self.state = next_state
        done = self.states[next_state] in ('Win', 'Eaten')
        return next_state, reward, done


def epsilon_greedy(Q, state, epsilon, rng):
    """Explore uniformly; break greedy ties uniformly rather than favor STAY."""
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    row = Q[state]
    best_actions = np.flatnonzero(row == row.max())
    if len(best_actions) == 1:
        return int(best_actions[0])
    return int(best_actions[rng.integers(len(best_actions))])


def q_learning(env, n_episodes=50000, epsilon=0.1, beta=2/3,
               initial_q=1.0, seed=7, progress_every=5000):
    """Tabular episodic Q-learning with per-pair step size 1/n(s,a)**beta.

    Poison is represented by env.gamma. Only escape/capture terminates training.
    Return Q, a greedy policy, and raw per-episode histories plus visit counts.
    """
    if n_episodes < 1:
        raise ValueError('Run at least one episode.')
    if not 0 <= epsilon <= 1:
        raise ValueError('epsilon must be between 0 and 1.')
    if not 0.5 < beta <= 1:
        raise ValueError('The step-size exponent beta must be in (0.5, 1].')
    if not np.isfinite(initial_q):
        raise ValueError('The initial Q-value must be finite.')

    rng = np.random.default_rng(seed)
    initial_state = env.reset(seed=seed + 1)
    Q = np.full((env.n_states, env.n_actions), initial_q, dtype=float)
    Q[env.map['Win']] = 0
    Q[env.map['Eaten']] = 0
    visits = np.zeros(Q.shape, dtype=np.int64)
    initial_values = np.empty(n_episodes)
    episode_returns = np.empty(n_episodes)
    episode_lengths = np.empty(n_episodes, dtype=int)
    successes = np.zeros(n_episodes, dtype=bool)
    started = time.perf_counter()

    for episode in range(n_episodes):
        state = env.reset()
        done = False
        discount = 1.0
        total_return = 0.0
        length = 0
        while not done:
            action = epsilon_greedy(Q, state, epsilon, rng)
            next_state, reward, done = env.step(action)
            visits[state, action] += 1
            learning_rate = float(visits[state, action]) ** (-beta)
            target = reward if done else reward + env.gamma * Q[next_state].max()
            Q[state, action] += learning_rate * (target - Q[state, action])
            total_return += discount * reward
            discount *= env.gamma
            length += 1
            state = next_state

        initial_values[episode] = Q[initial_state].max()
        episode_returns[episode] = total_return
        episode_lengths[episode] = length
        successes[episode] = state == env.map['Win']
        if progress_every and (episode + 1) % progress_every == 0:
            recent = episode_returns[max(0, episode + 1 - progress_every):episode + 1]
            print(f'  Episode {episode + 1:,}/{n_episodes:,}: '
                  f'max Q(s0,a)={initial_values[episode]:.6f}, '
                  f'recent mean return={recent.mean():.6f}', flush=True)

    history = {
        'initial_values': initial_values,
        'episode_returns': episode_returns,
        'episode_lengths': episode_lengths,
        'successes': successes,
        'visits': visits,
        'elapsed_seconds': time.perf_counter() - started,
    }
    return Q, np.argmax(Q, axis=1), history


def part_i(maze, n_episodes=50000, seed=7, show=True):
    """Run the exploration, step-size, and initialization studies for (i.2)-(i.3)."""
    output_dir = Path(__file__).resolve().parent / 'figures' / 'Part i'
    output_dir.mkdir(parents=True, exist_ok=True)
    experiments = {
        'epsilon_010': dict(epsilon=0.1, beta=2/3, initial_q=1.0),
        'epsilon_020': dict(epsilon=0.2, beta=2/3, initial_q=1.0),
        'beta_100': dict(epsilon=0.1, beta=1.0, initial_q=1.0),
        'initial_zero': dict(epsilon=0.1, beta=2/3, initial_q=0.0),
    }
    results = {}
    summary = {}
    for name, parameters in experiments.items():
        print(f'\nPart (i): {name}, {parameters}, seed={seed}', flush=True)
        env = KeysMaze(maze, key_position=(0, 7), seed=seed + 1)
        Q, policy, history = q_learning(
            env, n_episodes=n_episodes, seed=seed, **parameters)
        results[name] = history['initial_values']
        np.savez_compressed(
            output_dir / f'{name}.npz', Q=Q, policy=policy,
            visits=history['visits'], initial_values=history['initial_values'],
            episode_returns=history['episode_returns'],
            episode_lengths=history['episode_lengths'], successes=history['successes'],
            gamma=env.gamma, seed=seed, n_episodes=n_episodes, **parameters,
        )
        last = min(5000, n_episodes)
        summary[name] = {
            **parameters, 'seed': seed, 'episodes': n_episodes,
            'final_initial_value': float(history['initial_values'][-1]),
            'training_wins': int(history['successes'].sum()),
            'total_steps': int(history['episode_lengths'].sum()),
            'last_window_episodes': last,
            'last_window_mean_return': float(history['episode_returns'][-last:].mean()),
            'elapsed_seconds': history['elapsed_seconds'],
        }
        print(f'  Finished: {summary[name]}', flush=True)
        # Save progress after each experiment, so a completed run is reusable.
        (output_dir / 'summary.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        del env, Q, policy, history

    episodes = np.arange(1, n_episodes + 1)
    names = list(experiments)
    np.savetxt(
        output_dir / 'initial_state_values.csv',
        np.column_stack([episodes] + [results[name] for name in names]),
        delimiter=',', header='episode,' + ','.join(names), comments='',
        fmt=['%d'] + ['%.12f'] * len(names),
    )
    plots = [
        ('exploration_comparison', 'Q-learning: Effect of Exploration',
         [('epsilon_010', r'$\varepsilon=0.1$'),
          ('epsilon_020', r'$\varepsilon=0.2$')]),
        ('step_size_comparison', 'Q-learning: Effect of Step Size',
         [('epsilon_010', r'$\beta=2/3$'), ('beta_100', r'$\beta=1$')]),
        ('initialization_comparison', 'Q-learning: Effect of Initialization',
         [('epsilon_010', r'$Q_0=1$'), ('initial_zero', r'$Q_0=0$')]),
    ]
    captions = [
        f'All curves show max_a Q(s0,a) after each episode, with {n_episodes:,} '
        f'episodes per run and seed {seed}. Poison is represented by gamma=49/50. '
        'Curves are raw, not smoothed. These are single-seed training results; '
        'a plateau alone does not establish convergence to the optimal value.\n',
    ]
    figures = []
    for filename, title, series in plots:
        fig, ax = plt.subplots(figsize=(8.5, 5.8), facecolor='white')
        for (name, label), color, linestyle in zip(series, ('black', 'red'), ('-', '--')):
            ax.plot(episodes, results[name], label=label, color=color,
                    linestyle=linestyle, linewidth=1.4)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
        ax.set_xlabel('Training episode')
        ax.set_ylabel(r'Estimated initial-state value $\max_a Q(s_0,a)$')
        ax.set_xlim(1, n_episodes)
        ax.set_ylim(-0.025, 1.025)
        ax.grid(True, linestyle=':', linewidth=0.6, alpha=0.4)
        ax.legend()
        fig.tight_layout()
        for extension in ('png', 'svg'):
            fig.savefig(output_dir / f'{filename}.{extension}', dpi=220)
        figures.append(fig)
    captions += [
        'Exploration comparison: epsilon=0.1 versus 0.2, beta=2/3, Q0=1.\n',
        'Step-size comparison: beta=2/3 versus 1, epsilon=0.1, Q0=1; '
        'learning rate is 1/n(s,a)^beta.\n',
        'Initialization comparison: Q0=1 versus 0, epsilon=0.1, beta=2/3.\n',
    ]
    (output_dir / 'captions.txt').write_text('\n'.join(captions), encoding='utf-8')
    print(f'\nPart (i) plots and results saved to: {output_dir}', flush=True)
    if show:
        plt.show()
    else:
        for fig in figures:
            plt.close(fig)
    return summary


def sarsa(env, n_episodes=50000, epsilon=0.1, beta=2/3,
          delta=None, initial_q=1.0, seed=7, progress_every=5000):
    """On-policy SARSA; optionally use epsilon_k = k**(-delta) per episode.

    Choose the next action before updating and carry that action into the next
    step. The plotted initial value is that of the epsilon-greedy behavior:
    (1-epsilon_k)*max Q(s0,:) + epsilon_k*mean Q(s0,:).
    The returned policy array is its greedy projection, not the behavior itself.
    """
    if n_episodes < 1:
        raise ValueError('Run at least one episode.')
    if not 0 <= epsilon <= 1:
        raise ValueError('epsilon must be between 0 and 1.')
    if not 0.5 < beta <= 1:
        raise ValueError('The step-size exponent beta must be in (0.5, 1].')
    if delta is not None and not 0.5 < delta <= 1:
        raise ValueError('The exploration exponent delta must be in (0.5, 1].')
    if not np.isfinite(initial_q):
        raise ValueError('The initial Q-value must be finite.')

    rng = np.random.default_rng(seed)
    initial_state = env.reset(seed=seed + 1)
    Q = np.full((env.n_states, env.n_actions), initial_q, dtype=float)
    Q[env.map['Win']] = 0
    Q[env.map['Eaten']] = 0
    visits = np.zeros(Q.shape, dtype=np.int64)
    initial_values = np.empty(n_episodes)
    greedy_initial_values = np.empty(n_episodes)
    epsilons = np.empty(n_episodes)
    episode_returns = np.empty(n_episodes)
    episode_lengths = np.empty(n_episodes, dtype=int)
    successes = np.zeros(n_episodes, dtype=bool)
    started = time.perf_counter()

    for episode in range(n_episodes):
        epsilon_k = epsilon if delta is None else (episode + 1) ** (-delta)
        epsilons[episode] = epsilon_k
        state = env.reset()
        action = epsilon_greedy(Q, state, epsilon_k, rng)
        done = False
        discount = 1.0
        total_return = 0.0
        length = 0
        while not done:
            next_state, reward, done = env.step(action)
            if done:
                target = reward
            else:
                next_action = epsilon_greedy(Q, next_state, epsilon_k, rng)
                target = reward + env.gamma * Q[next_state, next_action]
            visits[state, action] += 1
            learning_rate = float(visits[state, action]) ** (-beta)
            Q[state, action] += learning_rate * (target - Q[state, action])
            total_return += discount * reward
            discount *= env.gamma
            length += 1
            state = next_state
            if not done:
                action = next_action

        row = Q[initial_state]
        greedy_initial_values[episode] = row.max()
        initial_values[episode] = (1 - epsilon_k) * row.max() + epsilon_k * row.mean()
        episode_returns[episode] = total_return
        episode_lengths[episode] = length
        successes[episode] = state == env.map['Win']
        if progress_every and (episode + 1) % progress_every == 0:
            recent = episode_returns[max(0, episode + 1 - progress_every):episode + 1]
            print(f'  Episode {episode + 1:,}/{n_episodes:,}: '
                  f'V_epsilon(s0)={initial_values[episode]:.6f}, '
                  f'epsilon={epsilon_k:.6f}, recent mean return={recent.mean():.6f}',
                  flush=True)

    history = {
        'initial_values': initial_values,
        'greedy_initial_values': greedy_initial_values,
        'epsilons': epsilons,
        'episode_returns': episode_returns,
        'episode_lengths': episode_lengths,
        'successes': successes,
        'visits': visits,
        'elapsed_seconds': time.perf_counter() - started,
    }
    return Q, np.argmax(Q, axis=1), history


def plot_sarsa_results(output_dir=None, show=True):
    """Render part (j) from saved checkpoints without repeating training."""
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / 'figures' / 'Part j'
    output_dir = Path(output_dir)
    names = ('epsilon_010', 'epsilon_020', 'initial_zero', 'delta_060', 'delta_090')
    values, epsilons = {}, {}
    run_seeds = set()
    for name in names:
        with np.load(output_dir / f'{name}.npz') as saved:
            values[name] = saved['initial_values'].copy()
            epsilons[name] = saved['epsilons'].copy()
            run_seeds.add(int(saved['seed']))
    n_episodes = len(values[names[0]])
    if any(len(values[name]) != n_episodes for name in names):
        raise ValueError('All experiments must contain the same number of episodes.')
    if len(run_seeds) != 1:
        raise ValueError('All experiments must use the same seed for this comparison.')
    seed = run_seeds.pop()
    episodes = np.arange(1, n_episodes + 1)
    np.savetxt(
        output_dir / 'initial_state_values.csv',
        np.column_stack([episodes] + [values[name] for name in names]),
        delimiter=',', header='episode,' + ','.join(names), comments='',
        fmt=['%d'] + ['%.12f'] * len(names),
    )
    plots = [
        ('sarsa_exploration_comparison', 'SARSA: Effect of Exploration',
         [('epsilon_010', r'$\varepsilon=0.1$'),
          ('epsilon_020', r'$\varepsilon=0.2$')]),
        ('sarsa_initialization_comparison', 'SARSA: Effect of Initialization',
         [('epsilon_010', r'$Q_0=1$'), ('initial_zero', r'$Q_0=0$')]),
        ('sarsa_decay_comparison', 'SARSA: Decreasing Exploration',
         [('epsilon_010', r'Fixed $\varepsilon=0.1$'),
          ('delta_060', r'$\delta=0.6$ ($\beta>\delta$)'),
          ('delta_090', r'$\delta=0.9$ ($\beta<\delta$)')]),
    ]
    figures = []
    for filename, title, series in plots:
        fig, ax = plt.subplots(figsize=(8.5, 5.8), facecolor='white')
        for (name, label), color, linestyle in zip(
                series, ('black', 'red', 'green'), ('-', '--', '-.')):
            ax.plot(episodes, values[name], label=label, color=color,
                    linestyle=linestyle, linewidth=1.4)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
        ax.set_xlabel('Training episode')
        ax.set_ylabel(r'Estimated on-policy initial-state value $\hat V(s_0)$')
        ax.set_xlim(1, n_episodes)
        ax.set_ylim(-0.025, 1.025)
        ax.grid(True, linestyle=':', linewidth=0.6, alpha=0.4)
        ax.legend()
        fig.tight_layout()
        for extension in ('png', 'svg'):
            fig.savefig(output_dir / f'{filename}.{extension}', dpi=220)
        figures.append(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.8), facecolor='white')
    for name, label, color, linestyle in (
            ('epsilon_010', r'Fixed $\varepsilon=0.1$', 'black', '-'),
            ('delta_060', r'$\varepsilon_k=k^{-0.6}$', 'red', '--'),
            ('delta_090', r'$\varepsilon_k=k^{-0.9}$', 'green', '-.')):
        ax.plot(episodes, epsilons[name], label=label, color=color,
                linestyle=linestyle, linewidth=1.4)
    ax.set_title('SARSA: Exploration Schedules', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Training episode (log scale)')
    ax.set_ylabel(r'Exploration probability $\varepsilon_k$ (log scale)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1, n_episodes)
    ax.grid(True, linestyle=':', linewidth=0.6, alpha=0.4)
    ax.legend()
    fig.tight_layout()
    for extension in ('png', 'svg'):
        fig.savefig(output_dir / f'sarsa_exploration_schedules.{extension}', dpi=220)
    figures.append(fig)

    captions = (
        f'All runs use {n_episodes:,} episodes, gamma=49/50, beta=2/3, and seed {seed}.\n'
        'State-value curves show (1-epsilon_k)*max_a Q(s0,a) + '
        'epsilon_k*mean_a Q(s0,a), not training win fractions or max Q alone.\n'
        'Exploration: epsilon=0.1 versus 0.2, Q0=1.\n'
        'Initialization: Q0=1 versus 0, epsilon=0.1.\n'
        'Decreasing exploration: fixed epsilon=0.1 versus k^-0.6 and k^-0.9, Q0=1.\n'
        'The schedule plot uses logarithmic axes; no epsilon floor is imposed.\n'
        'Single-seed finite-training curves do not prove convergence or a universal '
        'ordering of exponents. Step sizes use per-pair visits; exploration uses '
        'episode number. Decaying epsilon alone does not ensure GLIE.\n'
    )
    (output_dir / 'captions.txt').write_text(captions, encoding='utf-8')
    print(f'Part (j) plots saved to: {output_dir}', flush=True)
    if show:
        plt.show()
    else:
        for fig in figures:
            plt.close(fig)


def part_j(maze, n_episodes=50000, seed=7, show=True):
    """Run the SARSA studies required by (j.2) and (j.3)."""
    output_dir = Path(__file__).resolve().parent / 'figures' / 'Part j'
    output_dir.mkdir(parents=True, exist_ok=True)
    experiments = {
        'epsilon_010': dict(epsilon=0.1, beta=2/3, delta=None, initial_q=1.0),
        'epsilon_020': dict(epsilon=0.2, beta=2/3, delta=None, initial_q=1.0),
        'initial_zero': dict(epsilon=0.1, beta=2/3, delta=None, initial_q=0.0),
        'delta_060': dict(epsilon=1.0, beta=2/3, delta=0.6, initial_q=1.0),
        'delta_090': dict(epsilon=1.0, beta=2/3, delta=0.9, initial_q=1.0),
    }
    summary = {}
    for name, parameters in experiments.items():
        print(f'\nPart (j): {name}, {parameters}, seed={seed}', flush=True)
        env = KeysMaze(maze, key_position=(0, 7), seed=seed + 1)
        Q, policy, history = sarsa(
            env, n_episodes=n_episodes, seed=seed, **parameters)
        saved_parameters = dict(parameters)
        saved_parameters['delta'] = np.nan if parameters['delta'] is None else parameters['delta']
        np.savez_compressed(
            output_dir / f'{name}.npz', Q=Q, policy=policy,
            visits=history['visits'], initial_values=history['initial_values'],
            greedy_initial_values=history['greedy_initial_values'],
            epsilons=history['epsilons'], episode_returns=history['episode_returns'],
            episode_lengths=history['episode_lengths'], successes=history['successes'],
            gamma=env.gamma, seed=seed, n_episodes=n_episodes, **saved_parameters,
        )
        last = min(5000, n_episodes)
        summary[name] = {
            **parameters, 'seed': seed, 'episodes': n_episodes,
            'final_epsilon': float(history['epsilons'][-1]),
            'final_on_policy_value': float(history['initial_values'][-1]),
            'final_greedy_action_value': float(history['greedy_initial_values'][-1]),
            'training_wins': int(history['successes'].sum()),
            'total_steps': int(history['episode_lengths'].sum()),
            'last_window_episodes': last,
            'last_window_mean_return': float(history['episode_returns'][-last:].mean()),
            'elapsed_seconds': history['elapsed_seconds'],
        }
        (output_dir / 'summary.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print(f'  Finished: {summary[name]}', flush=True)
        del env, Q, policy, history
    plot_sarsa_results(output_dir, show=show)
    return summary


def evaluate_keys_policy(env, Q, n_games=10000, epsilon=0.0,
                         first_action_greedy=False, seed=2026):
    """Evaluate frozen Q-derived actions with explicit geometric poison.

    No Q updates or additional discounting: a Win before exhausting L moves
    counts as one success, with L geometric on 1,2,... of mean 50.
    Greedy deployment uses the saved-policy convention (first argmax on ties).
    The optional forced first action matches max_a Q^pi(s0,a) for SARSA.
    """
    if n_games < 1:
        raise ValueError('Evaluate at least one game.')
    if not 0 <= epsilon <= 1:
        raise ValueError('epsilon must be between 0 and 1.')
    if Q.shape != (env.n_states, env.n_actions):
        raise ValueError('The Q-table does not match the evaluation environment.')
    action_rng = np.random.default_rng(seed)
    lifetime_rng = np.random.default_rng(seed + 1)
    initial_state = env.reset(seed=seed + 2)
    outcomes = {'Win': 0, 'Eaten': 0, 'Poisoned': 0}

    for game in range(n_games):
        state = env.reset()
        lifetime = int(lifetime_rng.geometric(1 / 50))
        for move in range(lifetime):
            if epsilon == 0 or (move == 0 and first_action_greedy):
                action = int(np.argmax(Q[state]))
            else:
                action = epsilon_greedy(Q, state, epsilon, action_rng)
            state, reward, done = env.step(action)
            if done:
                outcomes['Win' if state == env.map['Win'] else 'Eaten'] += 1
                break
        else:
            outcomes['Poisoned'] += 1

    estimate = outcomes['Win'] / n_games
    # Wilson interval remains meaningful even if every game wins or loses.
    z = 1.96
    denominator = 1 + z*z / n_games
    center = (estimate + z*z / (2*n_games)) / denominator
    radius = z * np.sqrt(estimate*(1-estimate)/n_games
                         + z*z/(4*n_games*n_games)) / denominator
    learned_value = (Q[initial_state].max() if first_action_greedy or epsilon == 0
                     else (1-epsilon)*Q[initial_state].max()
                     + epsilon*Q[initial_state].mean())
    return {
        'games': n_games, 'seed': seed, 'epsilon': epsilon,
        'first_action_greedy': first_action_greedy,
        'wins': outcomes['Win'], 'caught': outcomes['Eaten'],
        'poisoned': outcomes['Poisoned'], 'estimate': estimate,
        'ci_low': max(0.0, center-radius), 'ci_high': min(1.0, center+radius),
        'learned_value': float(learned_value),
        'estimate_minus_learned': estimate - float(learned_value),
    }


def part_k(maze, n_games=10000, seed=2026, show=True):
    """Evaluate saved 50,000-episode policies; do not train or modify their Q-tables."""
    base = Path(__file__).resolve().parent / 'figures'
    output_dir = base / 'Part k'
    output_dir.mkdir(parents=True, exist_ok=True)
    experiments = [
        ('q_learning_greedy', base / 'Part i' / 'epsilon_010.npz', 0.0, False),
        ('sarsa_greedy', base / 'Part j' / 'epsilon_010.npz', 0.0, False),
        ('sarsa_behavior', base / 'Part j' / 'epsilon_010.npz', 0.1, False),
        ('sarsa_greedy_first', base / 'Part j' / 'epsilon_010.npz', 0.1, True),
    ]
    results = {}
    for index, (name, checkpoint, epsilon, first_greedy) in enumerate(experiments):
        print(f'\nPart (k): evaluating {name}, {n_games:,} fresh games...', flush=True)
        with np.load(checkpoint) as saved:
            Q = saved['Q'].copy()
            training_episodes = int(saved['n_episodes'])
            training_epsilon = float(saved['epsilon'])
            training_gamma = float(saved['gamma'])
        env = KeysMaze(maze, key_position=(0, 7))
        if not np.isclose(training_gamma, env.gamma):
            raise ValueError('Training and evaluation poison models must match.')
        result = evaluate_keys_policy(
            env, Q, n_games=n_games, epsilon=epsilon,
            first_action_greedy=first_greedy, seed=seed + 10*index)
        result.update(training_episodes=training_episodes,
                      training_epsilon=training_epsilon,
                      checkpoint=str(checkpoint))
        results[name] = result
        print(f'  Escaped {result["wins"]:,}/{n_games:,}: '
              f'p_hat={result["estimate"]:.6f}, '
              f'95% CI=[{result["ci_low"]:.6f}, {result["ci_high"]:.6f}]\n'
              f'  Learned estimate={result["learned_value"]:.6f}; '
              f'caught={result["caught"]:,}, poisoned={result["poisoned"]:,}', flush=True)
        del env, Q

    (output_dir / 'results.json').write_text(
        json.dumps(results, indent=2), encoding='utf-8')
    columns = ('policy', 'games', 'seed', 'epsilon', 'first_action_greedy',
               'wins', 'caught', 'poisoned', 'estimate', 'ci_low', 'ci_high',
               'learned_value', 'estimate_minus_learned')
    with (output_dir / 'escape_probabilities.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for name, result in results.items():
            writer.writerow({'policy': name, **result})

    estimates = np.array([r['estimate'] for r in results.values()])
    lower = np.array([r['ci_low'] for r in results.values()])
    upper = np.array([r['ci_high'] for r in results.values()])
    learned = np.array([r['learned_value'] for r in results.values()])
    x = np.arange(len(results))
    fig, ax = plt.subplots(figsize=(9, 5.8), facecolor='white')
    ax.errorbar(x-0.06, estimates, yerr=np.vstack((estimates-lower, upper-estimates)),
                fmt='o', color='black', capsize=5, label='Monte Carlo (95% Wilson CI)')
    ax.scatter(x+0.06, learned, color='red', marker='x', s=60,
               linewidths=1.8, label='Learned estimate')
    ax.set_xticks(x, ('Q-learning\ngreedy', 'SARSA\ngreedy',
                      'SARSA\nepsilon-greedy', 'SARSA\ngreedy first, then\nepsilon-greedy'))
    ax.set_xlabel('Frozen evaluation policy')
    ax.set_ylabel('Probability / learned value')
    ax.set_title('Learned Values vs Escape Probabilities', fontsize=14,
                 fontweight='bold', pad=12)
    ax.set_ylim(-0.025, 1.025)
    ax.grid(True, axis='y', linestyle=':', linewidth=0.6, alpha=0.4)
    ax.legend()
    fig.tight_layout()
    for extension in ('png', 'svg'):
        fig.savefig(output_dir / f'policy_evaluation_comparison.{extension}', dpi=220)
    caption = (
        f'Frozen policies evaluated in {n_games:,} fresh games per case, '
        'with independent geometric lifetimes of mean 50. Escape on the final '
        'allowed move counts. No Q updates or additional discounting are used.\n'
        'Both models were trained with epsilon=0.1, beta=2/3, and Q0=1. '
        'The first two cases deploy greedy policies and compare against max Q(s0,a). '
        'The third compares the SARSA behavior policy against its epsilon-weighted '
        'state value. The fourth forces a greedy first action and then follows '
        'epsilon=0.1, matching the action-value interpretation of max Q^pi(s0,a). '
        'Confidence intervals quantify Monte Carlo uncertainty, not training error.\n'
    )
    (output_dir / 'captions.txt').write_text(caption, encoding='utf-8')
    print(f'\nPart (k) results saved to: {output_dir}', flush=True)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return results


def dynamic_programming(env, horizon):
    """ Solves the shortest path problem using dynamic programming
        :input Maze env           : The maze environment in which we seek to
                                    find the shortest path.
        :input int horizon        : The time T up to which we solve the problem.
        :return numpy.array V     : Escape probabilities, shape (S, T + 1).
        :return numpy.array policy: Optimal actions, shape (S, T). Among actions
                                    with equal success probability, minimize
                                    expected escape time conditional on success.
    """
    T = horizon
    V = np.zeros((env.n_states, T + 1 ))
    policy = np.zeros((env.n_states, T), dtype=int)
    H = np.zeros((env.n_states, T + 1))
    for t in range(T - 1, -1, -1):
        for s in range(env.n_states):
            action_values = np.zeros(env.n_actions)
            action_times = np.zeros(env.n_actions)
            for a in range (env.n_actions):
                probabilities = env.transition_probabilities[:, s, a]
                future_values = V[:, t + 1]

                action_values[a] = (env.rewards[s, a] + np.sum(probabilities * future_values))
                action_times[a] = (action_values[a] + np.sum(probabilities * H[:, t + 1]))

            best_probability = np.max(action_values)

            # Compare probabilities with a tight tolerance for floating-point rounding.
            candidates = np.flatnonzero(np.isclose(action_values, best_probability, rtol=0, atol=1e-12))

            best_action = candidates[np.argmin(action_times[candidates])]

            policy[s, t] = best_action
            V[s, t] = action_values[best_action]
            H[s, t] = action_times[best_action]
    return V, policy

def part_d(maze, start, max_horizon=30, show=True):
    """Compare optimal escape probabilities with and without minotaur staying.

    Return horizons, probability curves, and a policy for each variant/horizon.
    For example, policies[True][20] is the S-by-20 policy when staying is allowed.
    Save the plots and their numerical values next to this file in figures/Part d.
    """
    horizons = np.arange(1, max_horizon + 1)
    probabilities = {}
    policies = {}

    for can_stay in (False, True):
        label = 'can stay' if can_stay else 'cannot stay'
        print(f'Part (d): computing policies, minotaur {label}...', flush=True)
        env = Maze(maze, minotaur_can_stay=can_stay)
        V, full_policy = dynamic_programming(env, max_horizon)

        # With stationary transitions, column max_horizon - T is exactly the
        # problem with T moves remaining. Its policy is the corresponding suffix.
        probabilities[can_stay] = V[env.map[start], max_horizon - horizons].copy()
        policies[can_stay] = {
            int(T): full_policy[:, max_horizon - T:]
            for T in horizons
        }
        # The dense transition tensor is large; release it before the next model.
        del env, V

    output_dir = Path(__file__).resolve().parent / 'figures' / 'Part d'
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output_dir / 'escape_probabilities.csv',
        np.column_stack((horizons, probabilities[False], probabilities[True])),
        delimiter=',', fmt=['%d', '%.12f', '%.12f'], comments='',
        header='T,minotaur_cannot_stay,minotaur_can_stay',
    )

    labels = {False: 'Minotaur cannot stay', True: 'Minotaur can stay'}
    styles = {
        False: dict(color='black', linestyle='--', marker='o',
                    markerfacecolor='white', markersize=6, linewidth=2.3),
        True: dict(color='red', linestyle='-', marker='x',
                   markersize=5, linewidth=1.6),
    }
    plots = [
        ((False, True), 'Optimal Escape Probability vs Time Horizon',
         'escape_probability_comparison'),
        ((False,), 'Escape Probability - Minotaur Cannot Stay',
         'escape_probability_no_stay'),
        ((True,), 'Escape Probability - Minotaur Can Stay',
         'escape_probability_stay'),
    ]
    figures = []
    captions = []
    for variants, title, filename in plots:
        fig, ax = plt.subplots(figsize=(8.5, 5.8), facecolor='white')
        for can_stay in variants:
            ax.plot(horizons, probabilities[can_stay],
                    label=labels[can_stay], **styles[can_stay])

        ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
        ax.set_xlabel('Time horizon T (moves)')
        ax.set_ylabel('Probability of winning')
        ax.set_xlim(0.5, max_horizon + 0.5)
        ax.set_ylim(-0.025, 1.05)
        ax.set_xticks(sorted({1, max_horizon, *range(5, max_horizon + 1, 5)}))
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.grid(True, linestyle=':', linewidth=0.6, alpha=0.4)
        ax.legend(loc='lower right')

        caption = (
            f'Optimal escape probabilities from player {start[0]} and minotaur {start[1]}, '
            'computed by dynamic programming.\n'
            'The minotaur chooses uniformly among legal moves; staying is included '
            'only in the enabled variant.'
        )
        fig.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.12)
        for extension in ('png', 'svg'):
            fig.savefig(output_dir / f'{filename}.{extension}', dpi=220)
        captions.append(f'{filename}\n{caption}\n')
        figures.append(fig)

    (output_dir / 'captions.txt').write_text('\n'.join(captions), encoding='utf-8')
    print('\n T | Cannot stay | Can stay')
    for index, T in enumerate(horizons):
        print(f'{T:2d} | {probabilities[False][index]:.6f}    | '
              f'{probabilities[True][index]:.6f}')
    print(f'\nPart (d) figures saved to: {output_dir}')

    if show:
        plt.show()
    else:
        for fig in figures:
            plt.close(fig)
    return horizons, probabilities, policies

def value_iteration(env, gamma, epsilon):
    """ Solves the shortest path problem using value iteration
        :input Maze env           : The maze environment in which we seek to
                                    find the shortest path.
        :input float gamma        : The discount factor.
        :input float epsilon      : accuracy of the value iteration procedure.
        :return numpy.array V     : Optimal values for every state at every
                                    time, dimension S*T
        :return numpy.array policy: Optimal time-varying policy at every state,
                                    dimension S*T
    """
    V = np.zeros(env.n_states)
    policy = np.zeros(env.n_states, dtype=int)
    while True:
        new_V = np.zeros(env.n_states)
        for s in range(env.n_states):
            action_values = np.zeros(env.n_actions)
            for a in range(env.n_actions):
                probabilities = env.transition_probabilities[:, s, a]
                action_values[a] = (env.rewards[s, a] + gamma * np.sum(probabilities * V))
            new_V[s] = np.max(action_values)
        difference = np.max(np.abs(new_V - V))
        V = new_V
        if difference <= epsilon * (1 - gamma):
            break
    for s in range(env.n_states):
        action_values = np.zeros(env.n_actions)
        for a in range(env.n_actions):
            probabilities = env.transition_probabilities[:, s, a]
            action_values[a] = (env.rewards[s, a] + gamma * np.sum(probabilities * V))
        policy[s] = np.argmax(action_values)

    return V, policy



def part_f(env, start, policy, n_games=10000, seed=7):
    """Estimate escape probability using independent games and poison lifetimes."""
    rng = np.random.default_rng(seed)
    outcomes = {'Win': 0, 'Eaten': 0, 'Poisoned': 0}

    for game in range(n_games):
        path, lifetime = env.simulate(start, policy, 'ValIter', rng=rng)
        if path[-1] == 'Win':
            outcomes['Win'] += 1
        elif path[-1] == 'Eaten':
            outcomes['Eaten'] += 1
        else:
            outcomes['Poisoned'] += 1

    estimate = outcomes['Win'] / n_games
    standard_error = np.sqrt(estimate * (1 - estimate) / n_games)
    interval = (max(0, estimate - 1.96 * standard_error),
                min(1, estimate + 1.96 * standard_error))
    print(f'\nPart (f): {n_games:,} simulated games (seed {seed})')
    print(f'Successful escapes: {outcomes["Win"]:,}')
    print(f'Caught by minotaur: {outcomes["Eaten"]:,}')
    print(f'Died from poison: {outcomes["Poisoned"]:,}')
    print(f'Estimated escape probability: {estimate:.6f} ({estimate:.2%})')
    print(f'Approximate 95% confidence interval: '
          f'[{interval[0]:.6f}, {interval[1]:.6f}]')
    return estimate, outcomes, interval


def animate_solution(maze, path):

    # Map a color to each cell in the maze
    col_map = {0: WHITE, 1: BLACK, 2: LIGHT_GREEN, -1: LIGHT_RED, -2: LIGHT_PURPLE}
    
    rows, cols = maze.shape # Size of the maze
    fig = plt.figure(1, figsize=(cols, rows)) # Create figure of the size of the maze

    # Remove the axis ticks and add title
    ax = plt.gca()
    ax.set_title('Policy simulation')
    ax.set_xticks([])
    ax.set_yticks([])

    # Give a color to each cell
    colored_maze = [[col_map[maze[j, i]] for i in range(cols)] for j in range(rows)]

    # Create a table to color
    grid = plt.table(
        cellText = None, 
        cellColours = colored_maze, 
        cellLoc = 'center', 
        loc = (0,0), 
        edges = 'closed'
    )
    
    # Modify the height and width of the cells in the table
    tc = grid.properties()['children']
    for cell in tc:
        cell.set_height(1.0/rows)
        cell.set_width(1.0/cols)

    for i in range(0, len(path)):
        if path[i-1] != 'Eaten' and path[i-1] != 'Win':
            grid.get_celld()[(path[i-1][0])].set_facecolor(col_map[maze[path[i-1][0]]])
            grid.get_celld()[(path[i-1][1])].set_facecolor(col_map[maze[path[i-1][1]]])
        if path[i] != 'Eaten' and path[i] != 'Win':
            grid.get_celld()[(path[i][0])].set_facecolor(col_map[-2]) # Position of the player
            grid.get_celld()[(path[i][1])].set_facecolor(col_map[-1]) # Position of the minotaur
        display.display(fig)
        time.sleep(0.1)
        display.clear_output(wait = True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='EL2805 Lab 1 - Maze and Minotaur')
    parser.add_argument('--part', choices=('c', 'd', 'e', 'f', 'h', 'i', 'j', 'k'), default='c',
                        help='Run (c)-(f), inspect (h), train (i)/(j), or evaluate (k).')
    parser.add_argument('--games', type=int, default=10000,
                        help='Fresh games per policy for part (k); default 10000.')
    parser.add_argument('--episodes', type=int, default=50000,
                        help='Episodes per learning experiment (parts i/j; default 50000).')
    parser.add_argument('--seed', type=int, default=7,
                        help='Random seed for the learning studies.')
    parser.add_argument('--plot-only', action='store_true',
                        help='Regenerate part (j) plots from saved runs without training.')
    parser.add_argument('--no-show', action='store_true',
                        help='Run without opening figures; plot studies still save them.')
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend('Agg')

    # Description of the maze as a numpy array
    maze = np.array([
        [0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0, 1, 1, 1],
        [0, 0, 1, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 1, 2, 0, 0]])
    # With the convention 0 = empty cell, 1 = obstacle, 2 = exit of the Maze
    
    start  = ((0,0), (6,5))
    if args.part == 'd':
        horizons, probabilities, policies = part_d(maze, start, show=not args.no_show)
    elif args.part == 'i':
        summary = part_i(maze, n_episodes=args.episodes, seed=args.seed,
                         show=not args.no_show)
    elif args.part == 'j':
        if args.plot_only:
            plot_sarsa_results(show=not args.no_show)
        else:
            summary = part_j(maze, n_episodes=args.episodes, seed=args.seed,
                             show=not args.no_show)
    elif args.part == 'k':
        evaluation = part_k(maze, n_games=args.games, seed=2026,
                            show=not args.no_show)
    elif args.part == 'h':
        env = KeysMaze(maze, key_position=(0, 7), seed=7)
        s = env.reset()
        print('Part (h): maze with keys and a chasing minotaur')
        print('Initial state:', env.states[s])
        print('Keys:', env.key_position, '| Exit:', env.exit_position)
        print('Number of states:', env.n_states, '| Actions:', env.n_actions)
        print('Chase probability:', env.chase_probability, '| Discount:', env.gamma)
        print('One sampled STAY step:', end=' ')
        next_s, reward, done = env.step(env.STAY)
        print(env.states[next_s], '| reward:', reward, '| done:', done)
    elif args.part in ('e', 'f'):
        env = Maze(maze, minotaur_can_stay=False)
        gamma = 29 / 30
        epsilon = 1e-6
        print('Part (e): computing the policy with value iteration...', flush=True)
        V_vi, policy_vi = value_iteration(env, gamma, epsilon)
        print('Probability of escaping alive:', V_vi[env.map[start]])
        # L is geometric on 1, 2, ...; escaping on move L counts as success.
        # The shortest safe route takes 15 moves, so P(L >= 15) = gamma**14.
        print('Expected value (15-move escape):', gamma ** 14)
        if args.part == 'f':
            estimate, outcomes, interval = part_f(env, start, policy_vi)
    else:
        env = Maze(maze) # Create an environment maze
        horizon = 20
        V, policy = dynamic_programming(env, horizon)
        method = 'DynProg'
        path = env.simulate(start, policy, method)[0]
        print("Escape probability:", V[env.map[start], 0])
        print("Escape time:", path.index('Win') if 'Win' in path else "Did not escape")
        if not args.no_show:
            animate_solution(maze, path)
