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
    parser.add_argument('--part', choices=('c', 'd', 'e', 'f'), default='c',
                        help='Run (c) simulation, (d) comparison, (e) value iteration, or (f) 10,000 games.')
    parser.add_argument('--no-show', action='store_true',
                        help='Run without opening figures; part (d) still saves them.')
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
