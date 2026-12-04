# EL2805 Reinforcement Learning - Computer Lab 1
# Mo Kong - Personal number: 040312-9620
# Diego Correa - Personal number: 011101-5913

# Copyright [2025] [KTH Royal Institute of Technology]
# Licensed under the Educational Community License, Version 2.0 (ECL-2.0)
# This file is part of the Computer Lab 1 for EL2805 - Reinforcement Learning.

# Problem 2 (b): Sarsa(lambda) with linear function approximation on a
# Fourier basis of order p = 2, applied to MountainCar-v0.
#
#   Q_w(s, a) = w_a^T phi(s),    phi_i(s) = cos(pi * eta_i^T s),   s in [0,1]^2
#
# The weights are stored in a k x m matrix W (one row w_a per action) and the
# frequency vectors in an m x n matrix N (one row eta_i per basis function),
# exactly the format expected by check_solution.py.

# Load packages
import pickle
import itertools
import numpy as np
import gymnasium as gym
import torch
import matplotlib.pyplot as plt

# Import and initialize Mountain Car Environment
env = gym.make('MountainCar-v0')
env.reset()
k = env.action_space.n      # tells you the number of actions
low, high = env.observation_space.low, env.observation_space.high

# Parameters
N_episodes = 200        # Number of episodes to run for training
discount_factor = 1.    # Value of gamma
p = 2                   # Order of the Fourier basis
lambda_ = 0.9           # Eligibility trace parameter (lambda)
alpha = 0.001           # Base learning rate (scaled per basis by 1/||eta_i||)
momentum = 0.0          # Momentum m for SGD with Nesterov acceleration (0 = plain SGD)
epsilon = 0.0           # Exploration rate of the epsilon-greedy policy
                        # (exploration comes from the optimistic zero init of Q)
trace_clip = 5.         # Eligibility trace clipped to [-trace_clip, trace_clip]
seed = 0                # Random seed (for reproducibility)


# Functions used during training
def running_average(x, N):
    ''' Function used to compute the running mean
        of the last N elements of a vector x
    '''
    if len(x) >= N:
        y = np.copy(x)
        y[N-1:] = np.convolve(x, np.ones((N, )) / N, mode='valid')
    else:
        y = np.zeros_like(x)
    return y

def scale_state_variables(s, low=env.observation_space.low, high=env.observation_space.high):
    ''' Rescaling of s to the box [0,1]^2 '''
    x = (s - low) / (high - low)
    return x


# ---------------------------------------------------------------------------
# Fourier basis
# ---------------------------------------------------------------------------
def fourier_basis(p, n=2):
    ''' Full (coupled) Fourier basis of order p in n variables.
        Returns the m x n matrix N whose rows are all eta in {0,...,p}^n,
        so m = (p+1)^n (= 9 for p = 2, n = 2). The row [0, 0] gives the
        constant feature cos(0) = 1, i.e. a bias term.
    '''
    return np.array(list(itertools.product(range(p + 1), repeat=n)), dtype=float)

def features(x, eta):
    ''' Feature vector phi(x) = cos(pi * N x), x already scaled to [0,1]^2 '''
    return np.cos(np.pi * eta @ x)

def Qvalues(phi, W):
    ''' Q(s, .) for all actions: vector of length k, Q(s, a) = w_a^T phi(s) '''
    return W @ phi

def epsilon_greedy(q, epsilon, rng):
    ''' With probability epsilon a uniformly random action, otherwise greedy
        (ties broken at random so that a zero-initialised Q does not always
        pick action 0).
    '''
    if rng.random() < epsilon:
        return int(rng.integers(len(q)))
    best = np.flatnonzero(q == q.max())
    return int(rng.choice(best))


# ---------------------------------------------------------------------------
# Sarsa(lambda) training
# ---------------------------------------------------------------------------
def train(env, eta, n_episodes=N_episodes, alpha=alpha, lambda_=lambda_,
          gamma=discount_factor, momentum=momentum, epsilon=epsilon,
          trace_clip=trace_clip, W0=None, seed=seed, verbose=True,
          select_action=None):
    ''' Episodic Sarsa(lambda) with linear function approximation.

        For every step t we observe (s_t, a_t, r_t, s_{t+1}, a_{t+1}) and do
            z_a  <- gamma*lambda*z_a + grad_{w_a} Q(s_t, a)   (a = a_t)
            z_a  <- gamma*lambda*z_a                           (a != a_t)
            z    <- clip(z, -5, 5)
            delta = r_t + gamma*Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t)
        followed by SGD with Nesterov acceleration
            v <- m v + alpha_i delta z
            w <- w + m v + alpha_i delta z
        where alpha_i = alpha / ||eta_i||_2 (alpha_i = alpha if eta_i = 0).

        select_action(q, rng) -> action can replace the epsilon-greedy policy
        (used for the exploration strategy of (e)(3)).

        Returns the learned weights W (k x m) and the list of episode rewards.
    '''
    rng = np.random.default_rng(seed)
    if select_action is None:
        select_action = lambda q, rng: epsilon_greedy(q, epsilon, rng)
    n_actions = env.action_space.n
    m = eta.shape[0]

    # Q-function weights: one row per action. Zero init is *optimistic*
    # because every true Q-value is negative (reward -1 per step), so the
    # greedy policy naturally tries actions it has not yet tried.
    W = np.zeros((n_actions, m)) if W0 is None else W0.copy()

    # Per-basis learning rate alpha_i = alpha / ||eta_i|| (broadcast over actions)
    norms = np.linalg.norm(eta, axis=1)
    norms[norms == 0] = 1.
    alphas = alpha / norms                       # shape (m,)

    episode_rewards = []
    for ep in range(n_episodes):
        # Reset environment, eligibility trace and velocity at every episode
        s, _ = env.reset(seed=int(rng.integers(2**31)))
        phi = features(scale_state_variables(s), eta)
        z = np.zeros_like(W)
        v = np.zeros_like(W)

        a = select_action(Qvalues(phi, W), rng)
        done = truncated = False
        total_reward = 0.

        while not (done or truncated):
            next_s, r, done, truncated, _ = env.step(a)
            next_phi = features(scale_state_variables(next_s), eta)
            next_a = select_action(Qvalues(next_phi, W), rng)
            total_reward += r

            # Eligibility trace update: gradient of Q(s,a) wrt w_a is phi(s)
            z *= gamma * lambda_
            z[a] += phi
            np.clip(z, -trace_clip, trace_clip, out=z)

            # TD error. Reaching the goal (done) is a true terminal state, so
            # its value is 0. Hitting the 200-step limit (truncated) is NOT a
            # terminal state of the MDP (the time is not part of the state),
            # so there we still bootstrap from Q(s', a').
            q_sa = W[a] @ phi
            target = r if done else r + gamma * (W[next_a] @ next_phi)
            delta = target - q_sa

            # SGD with Nesterov acceleration, per-basis scaled learning rate
            step = alphas * delta * z
            v = momentum * v + step
            W += momentum * v + step

            phi, a = next_phi, next_a

        episode_rewards.append(total_reward)
        if verbose and (ep + 1) % 20 == 0:
            print('Episode {:4d} | reward {:6.1f} | avg last 20: {:7.2f}'.format(
                ep + 1, total_reward, np.mean(episode_rewards[-20:])))

    return W, episode_rewards


def evaluate(env, W, eta, n_episodes=50, seed=None):
    ''' Run the greedy policy (exactly like check_solution.py) and return
        the list of episode rewards.
    '''
    rng = np.random.default_rng(seed)
    rewards = []
    for _ in range(n_episodes):
        s, _ = env.reset(seed=int(rng.integers(2**31)))
        done = truncated = False
        total = 0.
        while not (done or truncated):
            a = int(np.argmax(Qvalues(features(scale_state_variables(s), eta), W)))
            s, r, done, truncated, _ = env.step(a)
            total += r
        rewards.append(total)
    return rewards


# ---------------------------------------------------------------------------
# Problem 2 (d): analysis of the learned policy
# ---------------------------------------------------------------------------
ACTION_NAMES = ['Push left (0)', 'No push (1)', 'Push right (2)']
ACTION_COLORS = ['#257de0', '#f47230', '#00b894']   # blue, orange, aqua
REWARD_COLOR, AVG_COLOR = '#9fc3ee', '#257de0'      # light / dark blue

def q_on_grid(W, eta, n_points=100):
    ''' Evaluate Q(s, a) on an n_points x n_points grid covering the whole
        state space (original units). Returns position grid, velocity grid
        and Q with shape (n_points, n_points, k).
    '''
    pos = np.linspace(low[0], high[0], n_points)
    vel = np.linspace(low[1], high[1], n_points)
    P, V = np.meshgrid(pos, vel)
    states = np.stack([P.ravel(), V.ravel()], axis=1)
    phi = np.cos(np.pi * scale_state_variables(states) @ eta.T)   # (n^2, m)
    Q = (phi @ W.T).reshape(n_points, n_points, -1)
    return P, V, Q

def plot_training_rewards(curves, fname, title):
    ''' (d)(1): episodic total reward during training.
        curves: list of (label, rewards); one curve -> raw + running average,
        several curves -> running averages only (for comparisons).
    '''
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if len(curves) == 1:
        label, rewards = curves[0]
        x = np.arange(1, len(rewards) + 1)
        ax.plot(x, rewards, color=REWARD_COLOR, lw=1, label='Episode reward')
        ax.plot(x, running_average(rewards, 10), color=AVG_COLOR, lw=2,
                label='Running average (10 episodes)')
    else:
        for (label, rewards), c in zip(curves, ACTION_COLORS):
            x = np.arange(1, len(rewards) + 1)
            ax.plot(x, running_average(rewards, 10), color=c, lw=2,
                    label=label + ' (10-episode running average)')
    ax.axhline(-135, color='#666666', ls='--', lw=1, label='Target (-135)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total episode reward')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    return fig

def plot_value_function(W, eta, fname, title):
    ''' (d)(2): 3D surface of V(s) = max_a Q(s, a) over the state space. '''
    P, V, Q = q_on_grid(W, eta)
    value = Q.max(axis=2)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection='3d')
    surf = ax.plot_surface(P, V, value, cmap='Blues_r', linewidth=0, antialiased=True)
    fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, label='$V(s)=\\max_a Q(s,a)$')
    ax.set_xlabel('Position')
    ax.set_ylabel('Velocity')
    ax.set_zlabel('Value')
    ax.set_xticks([-1.2, -0.6, 0.0, 0.6])
    ax.set_yticks([-0.07, 0.0, 0.07])
    ax.set_title(title)
    ax.view_init(elev=30, azim=-130)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    return fig

def plot_policy(W, eta, fname, title):
    ''' (d)(3): greedy policy argmax_a Q(s, a) over the state space,
        as a 3D plot (height = action) next to its top view.
    '''
    P, V, Q = q_on_grid(W, eta, n_points=60)
    policy = Q.argmax(axis=2)
    fig = plt.figure(figsize=(13, 5.5))
    ax3d = fig.add_subplot(1, 2, 1, projection='3d')
    ax2d = fig.add_subplot(1, 2, 2)
    for a in range(len(ACTION_NAMES)):
        mask = policy == a
        ax3d.scatter(P[mask], V[mask], policy[mask], color=ACTION_COLORS[a], s=8,
                     depthshade=False, label=ACTION_NAMES[a])
        ax2d.scatter(P[mask], V[mask], color=ACTION_COLORS[a], s=10, marker='s',
                     label=ACTION_NAMES[a])
    ax3d.set_xlabel('Position')
    ax3d.set_ylabel('Velocity')
    ax3d.set_zlabel('Action')
    ax3d.set_zticks([0, 1, 2])
    ax3d.set_xticks([-1.2, -0.6, 0.0, 0.6])
    ax3d.set_yticks([-0.07, 0.0, 0.07])
    ax3d.set_title('3D view')
    ax3d.view_init(elev=25, azim=-60)
    ax2d.set_xlabel('Position')
    ax2d.set_ylabel('Velocity')
    ax2d.set_title('Top view')
    ax2d.axvline(0.5, color='#191919', lw=1, ls='--')
    ax2d.text(0.49, high[1] * 0.92, 'goal', ha='right', va='top', fontsize=9)
    ax2d.legend(loc='upper left', framealpha=0.9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    return fig


# ---------------------------------------------------------------------------
# Problem 2 (e): analysis of the training process
# Run with:  python problem_2.py --part-e   (about 7 minutes)
# Every configuration is trained with E_SEEDS different seeds; each trained
# agent is tested greedily on 50 episodes. Confidence intervals are taken
# over the seeds (95%, normal approximation).
# ---------------------------------------------------------------------------
E_SEEDS = 10
SERIES_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600']   # blue, orange, aqua, yellow

def softmax_policy(tau):
    ''' (e)(3) Boltzmann exploration: P(a|s) proportional to exp(Q(s,a)/tau).
        Depends only on the current Q-values of the state. An action that is
        estimated to cost one extra step (Q lower by 1) is chosen exp(-1/tau)
        times as often as the best action, so clearly bad actions are almost
        never tried while nearly-equal actions are explored often.
    '''
    def select(q, rng):
        prob = np.exp((q - q.max()) / tau)
        prob /= prob.sum()
        return int(rng.choice(len(q), p=prob))
    return select

def run_seeds(eta, n_seeds=E_SEEDS, W0_fn=None, **train_kwargs):
    ''' Train with n_seeds seeds. Returns (test means per seed (n_seeds,),
        training rewards (n_seeds, n_episodes), test rewards of seed 0).
    '''
    test_means, train_rewards = [], []
    for s in range(n_seeds):
        W0 = None if W0_fn is None else W0_fn(np.random.default_rng(1000 + s))
        W, rewards = train(env, eta, seed=s, W0=W0, verbose=False, **train_kwargs)
        test = evaluate(env, W, eta, n_episodes=50, seed=100 + s)
        test_means.append(np.mean(test))
        train_rewards.append(rewards)
        if s == 0:
            test_seed0 = test
    return np.array(test_means), np.array(train_rewards), test_seed0

def ci95(x):
    return 1.96 * np.std(x) / np.sqrt(len(x))

def plot_sweep(values, means, cis, xlabel, fname, title, logx=False):
    ''' (e)(1): average total reward of the greedy policy vs a parameter. '''
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.fill_between(values, means - cis, means + cis, color=SERIES_COLORS[0], alpha=0.2,
                    label='95% confidence interval')
    ax.plot(values, means, color=SERIES_COLORS[0], lw=2, marker='o', ms=6,
            label='Average total reward ({} seeds x 50 test episodes)'.format(E_SEEDS))
    ax.axhline(-135, color='#666666', ls='--', lw=1, label='Target (-135)')
    if logx:
        ax.set_xscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Average total reward of the greedy policy')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    return fig

def plot_mean_training_curves(curves, fname, title, ax=None):
    ''' Mean (over seeds) of the 10-episode running average of the training reward. '''
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(8, 5))
    for (label, rewards), c in zip(curves, SERIES_COLORS):
        smooth = np.array([running_average(r, 10) for r in rewards])
        x = np.arange(1, smooth.shape[1] + 1)
        ax.plot(x, smooth.mean(axis=0), color=c, lw=2, label=label)
    ax.axhline(-135, color='#666666', ls='--', lw=1, label='Target (-135)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total episode reward')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=9)
    if own_fig:
        fig.tight_layout()
        fig.savefig(fname, dpi=200)
        return fig

def run_part_e(eta, parts='123'):
    bias_idx = int(np.flatnonzero(np.linalg.norm(eta, axis=1) == 0)[0])   # row of eta = [0, 0]

    # ---- (e)(1) learning rate alpha and eligibility trace lambda ----
    alphas_e = np.array([1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2])
    lambdas_e = np.array([0., 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.])
    for name, values, kwarg, logx in ([('alpha', alphas_e, 'alpha', True),
                                       ('lambda', lambdas_e, 'lambda_', False)] if '1' in parts else []):
        means, cis = [], []
        for v in values:
            tm, _, _ = run_seeds(eta, **{kwarg: v})
            means.append(tm.mean()); cis.append(ci95(tm))
            print('(e)(1) {} = {:<7g}: {:7.1f} +/- {:4.1f}'.format(name, v, means[-1], cis[-1]))
        symbol = '\\alpha' if name == 'alpha' else '\\lambda'
        other = '$\\lambda={}$'.format(lambda_) if name == 'alpha' else '$\\alpha={}$'.format(alpha)
        plot_sweep(values, np.array(means), np.array(cis), 'Learning rate $\\alpha$' if name == 'alpha'
                   else 'Eligibility trace $\\lambda$', 'images/Prob2-e1-{}.png'.format(name),
                   'Average total reward vs ${}$ ({}, 200 training episodes)'.format(symbol, other),
                   logx=logx)

    # ---- (e)(2) initialisation of the Q-values ----
    def constant_init(q0):
        def make(rng):
            W0 = np.zeros((k, eta.shape[0]))
            W0[:, bias_idx] = q0          # Q(s, a) = q0 for every s and a
            return W0
        return make
    inits = [('Zero, $Q=0$ (used in (b))', None),
             ('Constant $Q=-130$', constant_init(-130.)),
             ('Constant $Q=+50$', constant_init(50.)),
             ('Random, $w \\sim \\mathcal{N}(0,1)$', lambda rng: rng.normal(0, 1, (k, eta.shape[0])))]
    curves = []
    for label, W0_fn in (inits if '2' in parts else []):
        tm, tr, _ = run_seeds(eta, W0_fn=W0_fn)
        first = [next((i + 1 for i, r in enumerate(rw) if r > -200), None) for rw in tr]
        print('(e)(2) {:<40s}: test {:7.1f} +/- {:4.1f} | first success per seed {}'.format(
            label, tm.mean(), ci95(tm), first))
        curves.append((label, tr))
    if '2' in parts:
        plot_mean_training_curves(curves, 'images/Prob2-e2-init.png',
                                  'Training reward for different Q-value initialisations')

    if '3' not in parts:
        return

    # ---- (e)(3) own exploration strategy vs the agent of (b) ----
    tm_b, tr_b, test_b = run_seeds(eta)
    tm_s, tr_s, test_s = run_seeds(eta, select_action=softmax_policy(1.0))
    for label, tm, tr in [('(b) greedy, eps=0', tm_b, tr_b), ('softmax, tau=1', tm_s, tr_s)]:
        first = [next((i + 1 for i, r in enumerate(rw) if r > -200), None) for rw in tr]
        print('(e)(3) {:<18s}: test {:7.1f} +/- {:4.1f} | mean training reward {:6.1f} | first success {}'.format(
            label, tm.mean(), ci95(tm), tr.mean(), first))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    plot_mean_training_curves([('(b) $\\varepsilon$-greedy, $\\varepsilon=0$', tr_b),
                               ('Softmax exploration, $\\tau=1$', tr_s)], None,
                              'Training (mean over {} seeds)'.format(E_SEEDS), ax=ax1)
    x = np.arange(1, 51)
    for (label, test), c in zip([('(b) $\\varepsilon$-greedy, $\\varepsilon=0$', test_b),
                                 ('Softmax exploration, $\\tau=1$', test_s)], SERIES_COLORS):
        ax2.plot(x, test, color=c, lw=1.5, marker='o', ms=4, label='{} (mean {:.1f})'.format(label, np.mean(test)))
        ax2.axhline(np.mean(test), color=c, lw=1, ls=':')
    ax2.axhline(-135, color='#666666', ls='--', lw=1, label='Target (-135)')
    ax2.set_xlabel('Test episode')
    ax2.set_ylabel('Total episode reward')
    ax2.set_title('Greedy policy after training, 50 test episodes (seed 0)')
    ax2.grid(alpha=0.3)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig('images/Prob2-e3-exploration.png', dpi=200)


if __name__ == '__main__':
    import os
    import sys
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.makedirs('images', exist_ok=True)

    # Basis: all eta in {0,1,2}^2 -> m = 9 basis functions
    eta = fourier_basis(p, n=2)

    # Training process
    W, episode_reward_list = train(env, eta)

    # Evaluate the greedy policy on 50 fresh episodes (same test as check_solution.py)
    test_rewards = evaluate(env, W, eta, n_episodes=50, seed=seed + 1)
    avg = np.mean(test_rewards)
    ci = 1.96 * np.std(test_rewards) / np.sqrt(len(test_rewards))
    print('Greedy policy: average total reward {:.1f} +/- {:.1f} (95% CI) over 50 episodes'.format(avg, ci))

    # Save weights in the format required by check_solution.py
    with open('weights.pkl', 'wb') as f:
        pickle.dump({'W': W, 'N': eta}, f)
    print('Saved W {} and N {} to weights.pkl'.format(W.shape, eta.shape))

    # ---------------- (d)(1)-(3): analysis of the learned policy ----------------
    plot_training_rewards([('With [0,0]', episode_reward_list)], 'images/Prob2-d1-rewards.png',
                          'Total reward per training episode (Sarsa($\\lambda$), Fourier basis p=2)')
    plot_value_function(W, eta, 'images/Prob2-d2-value.png',
                        'Value function $V(s)=\\max_a Q(s,a)$ of the learned policy')
    plot_policy(W, eta, 'images/Prob2-d3-policy.png',
                'Greedy policy $\\pi(s)=\\arg\\max_a Q(s,a)$ over the state space')

    # ---------------- (d)(4): basis without eta = [0, 0] ----------------
    # Same hyperparameters and seed; only the constant basis function is removed.
    eta_nobias = eta[np.linalg.norm(eta, axis=1) > 0]
    W_nb, rewards_nb = train(env, eta_nobias, verbose=False)
    test_nb = evaluate(env, W_nb, eta_nobias, n_episodes=50, seed=seed + 1)
    print('Without eta=[0,0]: greedy policy average total reward {:.1f} +/- {:.1f} (95% CI)'.format(
        np.mean(test_nb), 1.96 * np.std(test_nb) / np.sqrt(len(test_nb))))
    _, _, Q_b = q_on_grid(W, eta)
    _, _, Q_nb = q_on_grid(W_nb, eta_nobias)
    print('Mean of V(s) over the state grid: with [0,0] {:.1f}, without {:.1f}'.format(
        Q_b.max(axis=2).mean(), Q_nb.max(axis=2).mean()))

    plot_training_rewards([('With [0,0]', episode_reward_list), ('Without [0,0]', rewards_nb)],
                          'images/Prob2-d4-rewards.png',
                          'Training reward with and without the constant basis $\\eta=[0,0]$')
    plot_value_function(W_nb, eta_nobias, 'images/Prob2-d4-value.png',
                        'Value function without $\\eta=[0,0]$')
    plot_policy(W_nb, eta_nobias, 'images/Prob2-d4-policy.png',
                'Greedy policy without $\\eta=[0,0]$')

    # ---------------- (e): analysis of the training process ----------------
    if '--part-e' in sys.argv:
        run_part_e(eta)

    env.close()
    plt.show()
