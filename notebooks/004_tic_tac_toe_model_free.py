"""
Notebook 004 — Model-Free RL on Tic-Tac-Toe
===========================================

Companion to book Chapter 13 / chapter_13_tic_tac_toe_model_free.py.

Tic-Tac-Toe is small enough to train tabular SARSA and Q-learning from
scratch, yet rich enough to plug into TF-Agents DQN. One environment,
three model-free techniques, and a clear pros/cons comparison.

Roadmap
-------
1. Custom Tic-Tac-Toe PyEnvironment (agent = X, random opponent = O)
2. Model-free landscape: on-policy vs off-policy, tabular vs deep
3. Tabular SARSA (on-policy TD) and Q-learning (off-policy TD)
4. Simultaneous self-play: both X and O learn to win
5. Side-by-side comparison
6. TF-Agents DQN on the fixed-opponent env
7. Dual Q-network self-play (separate nets for X and O)
8. Techniques pros & cons
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import matplotlib.pyplot as plt

# TF-Agents / NumPy 2.x compatibility helpers
_orig_unique = np.unique


def _unique_compat(ar, *args, **kwargs):
    out = _orig_unique(ar, *args, **kwargs)
    if isinstance(out, np.ndarray) and out.ndim >= 1 and out.size >= 1:
        class _Compat(np.ndarray):
            def __int__(self):
                return int(np.asarray(self).reshape(-1)[0])
        return np.asarray(out).view(_Compat)
    return out


np.unique = _unique_compat

from tf_agents.environments import py_environment
from tf_agents.environments import tf_py_environment
from tf_agents.environments import utils as env_utils
from tf_agents.specs import array_spec
from tf_agents.trajectories import time_step as ts

# ─────────────────────────────────────────────────────────────────────
# 13.1 Shared Tic-Tac-Toe environment
# ─────────────────────────────────────────────────────────────────────
#
# Board encoding (from the agent's perspective):
#   0 = empty, 1 = agent (X), -1 = opponent (O)
# Actions: cell indices 0..8 (row-major).
# Illegal move (occupied cell) → immediate loss (-1).
# Opponent plays a uniformly random legal move after each agent move.

WIN_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
    (0, 4, 8), (2, 4, 6),             # diagonals
)

print("=" * 60)
print("13.1 Tic-Tac-Toe Environment")
print("=" * 60)


def winner(board):
    """Return 1 if X wins, -1 if O wins, else 0."""
    for a, b, c in WIN_LINES:
        s = board[a] + board[b] + board[c]
        if s == 3:
            return 1
        if s == -3:
            return -1
    return 0


def legal_actions(board):
    return [i for i in range(9) if board[i] == 0]


class TicTacToeEnv(py_environment.PyEnvironment):
    """Agent (X) vs random opponent (O). Observation is a flat 9-vector."""

    def __init__(self, seed=None):
        super().__init__()
        self._rng = np.random.RandomState(seed)
        self._action_spec = array_spec.BoundedArraySpec(
            shape=(), dtype=np.int32, minimum=0, maximum=8, name="action"
        )
        self._observation_spec = array_spec.BoundedArraySpec(
            shape=(9,), dtype=np.float32, minimum=-1.0, maximum=1.0,
            name="observation"
        )
        self._board = np.zeros(9, dtype=np.float32)
        self._episode_ended = False

    def action_spec(self):
        return self._action_spec

    def observation_spec(self):
        return self._observation_spec

    def _obs(self):
        return self._board.copy()

    def _reset(self):
        self._board[:] = 0.0
        self._episode_ended = False
        return ts.restart(self._obs())

    def _opponent_move(self):
        moves = legal_actions(self._board)
        if not moves:
            return
        cell = moves[self._rng.randint(len(moves))]
        self._board[cell] = -1.0

    def _step(self, action):
        if self._episode_ended:
            return self.reset()

        action = int(action)

        # Illegal move → instant loss
        if self._board[action] != 0:
            self._episode_ended = True
            return ts.termination(self._obs(), reward=np.float32(-1.0))

        self._board[action] = 1.0
        w = winner(self._board)
        if w == 1:
            self._episode_ended = True
            return ts.termination(self._obs(), reward=np.float32(1.0))
        if not legal_actions(self._board):
            self._episode_ended = True
            return ts.termination(self._obs(), reward=np.float32(0.0))

        self._opponent_move()
        w = winner(self._board)
        if w == -1:
            self._episode_ended = True
            return ts.termination(self._obs(), reward=np.float32(-1.0))
        if not legal_actions(self._board):
            self._episode_ended = True
            return ts.termination(self._obs(), reward=np.float32(0.0))

        return ts.transition(self._obs(), reward=np.float32(0.0))


# Validate and smoke-test
env_utils.validate_py_environment(TicTacToeEnv(seed=0), episodes=3)
demo = TicTacToeEnv(seed=0)
ts0 = demo.reset()
print(f"Observation spec: {demo.observation_spec()}")
print(f"Action spec:      {demo.action_spec()}")
print(f"Initial board:    {ts0.observation}")
ts1 = demo.step(np.int32(4))  # take center
print(f"After X center:   {ts1.observation}  reward={ts1.reward}")


# ─────────────────────────────────────────────────────────────────────
# 13.2 Tabular helpers (shared by SARSA and Q-learning)
# ─────────────────────────────────────────────────────────────────────

def board_key(obs):
    """Hashable state key for the Q-table."""
    return tuple(int(x) for x in np.asarray(obs).reshape(-1))


class QTable:
    """Sparse dict Q-table with ε-greedy over legal moves."""

    def __init__(self, n_actions=9, alpha=0.2, gamma=0.95, epsilon=0.2):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q = {}

    def _row(self, key):
        if key not in self.q:
            self.q[key] = np.zeros(self.n_actions, dtype=np.float64)
        return self.q[key]

    def select_action(self, obs, rng, greedy=False):
        key = board_key(obs)
        legal = legal_actions(np.asarray(obs).reshape(-1))
        if not legal:
            return 0
        if (not greedy) and rng.rand() < self.epsilon:
            return int(legal[rng.randint(len(legal))])
        row = self._row(key)
        best = max(legal, key=lambda a: row[a])
        return int(best)

    def update(self, s, a, r, s_next, a_next_or_none, done, mode="q"):
        """mode='q' uses max over legal next actions; mode='sarsa' uses a_next."""
        key = board_key(s)
        row = self._row(key)
        if done:
            target = r
        elif mode == "sarsa":
            next_row = self._row(board_key(s_next))
            target = r + self.gamma * next_row[a_next_or_none]
        else:
            next_obs = np.asarray(s_next).reshape(-1)
            legal = legal_actions(next_obs)
            next_row = self._row(board_key(s_next))
            max_next = max((next_row[a] for a in legal), default=0.0)
            target = r + self.gamma * max_next
        row[a] += self.alpha * (target - row[a])


def run_tabular(mode, n_episodes=8000, seed=0, eval_every=500, eval_games=200):
    """Train SARSA or Q-learning; return win-rate curve and final table."""
    assert mode in ("sarsa", "q")
    rng = np.random.RandomState(seed)
    env = TicTacToeEnv(seed=seed + 1)
    table = QTable(alpha=0.25, gamma=0.95, epsilon=0.2)
    curve = []  # (episode, win_rate, draw_rate)

    for ep in range(1, n_episodes + 1):
        time_step = env.reset()
        s = time_step.observation
        a = table.select_action(s, rng)

        while not time_step.is_last():
            time_step = env.step(np.int32(a))
            r = float(time_step.reward)
            s_next = time_step.observation
            done = time_step.is_last()

            if mode == "sarsa":
                a_next = 0 if done else table.select_action(s_next, rng)
                table.update(s, a, r, s_next, a_next, done, mode="sarsa")
                a = a_next
            else:
                table.update(s, a, r, s_next, None, done, mode="q")
                if not done:
                    a = table.select_action(s_next, rng)
            s = s_next

        if ep % eval_every == 0 or ep == n_episodes:
            wr, dr = evaluate_table(table, n_games=eval_games, seed=10_000 + ep)
            curve.append((ep, wr, dr))

    return table, curve


def evaluate_table(table, n_games=200, seed=123):
    """Greedy policy vs random opponent → (win_rate, draw_rate)."""
    rng = np.random.RandomState(seed)
    env = TicTacToeEnv(seed=seed + 7)
    wins = draws = 0
    for _ in range(n_games):
        time_step = env.reset()
        while not time_step.is_last():
            a = table.select_action(time_step.observation, rng, greedy=True)
            time_step = env.step(np.int32(a))
        r = float(time_step.reward)
        if r > 0:
            wins += 1
        elif r == 0:
            draws += 1
    return wins / n_games, draws / n_games


# ─────────────────────────────────────────────────────────────────────
# 13.3 Train SARSA and Q-learning
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("13.3 Tabular SARSA (on-policy)")
print("=" * 60)

table_sarsa, curve_sarsa = run_tabular("sarsa", n_episodes=8000, seed=42)
print(f"SARSA states visited: {len(table_sarsa.q)}")
print(f"Final win rate vs random: {curve_sarsa[-1][1]:.1%}  "
      f"draws: {curve_sarsa[-1][2]:.1%}")

print("\n" + "=" * 60)
print("13.4 Tabular Q-learning (off-policy)")
print("=" * 60)

table_ql, curve_ql = run_tabular("q", n_episodes=8000, seed=42)
print(f"Q-learning states visited: {len(table_ql.q)}")
print(f"Final win rate vs random: {curve_ql[-1][1]:.1%}  "
      f"draws: {curve_ql[-1][2]:.1%}")

# ─────────────────────────────────────────────────────────────────────
# 13.5 Compare learning curves
# ─────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot([e for e, _, _ in curve_sarsa],
        [w for _, w, _ in curve_sarsa],
        marker="o", label="SARSA (on-policy)")
ax.plot([e for e, _, _ in curve_ql],
        [w for _, w, _ in curve_ql],
        marker="s", label="Q-learning (off-policy)")
ax.set_xlabel("Training episodes")
ax.set_ylabel("Win rate vs random (greedy)")
ax.set_title("Tabular model-free methods on Tic-Tac-Toe")
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig("chapter_13_tabular_comparison.png", dpi=150)
print("\nSaved chapter_13_tabular_comparison.png")

# ─────────────────────────────────────────────────────────────────────
# 13.6 Simultaneous self-play (both sides learn)
# ─────────────────────────────────────────────────────────────────────
#
# Random O is optional scaffolding. Here Q_X and Q_O train together;
# each sees obs = board * mark so their own stones are always +1.

print("\n" + "=" * 60)
print("13.6 Simultaneous self-play (both sides try to win)")
print("=" * 60)


def perspective(board, mark):
    return (board * mark).astype(np.float32)


def play_greedy(qx, qo, seed=0):
    rng = np.random.RandomState(seed)
    board = np.zeros(9, dtype=np.float32)
    mark = 1.0
    while True:
        table = qx if mark > 0 else qo
        a = table.select_action(perspective(board, mark), rng, greedy=True)
        if board[a] != 0:
            return -mark
        board[a] = mark
        w = winner(board)
        if w != 0:
            return float(w)
        if not legal_actions(board):
            return 0.0
        mark = -mark


def evaluate_self_play(qx, qo, n_games=200, seed=0):
    x_wins = draws = o_wins = 0
    for i in range(n_games):
        outcome = play_greedy(qx, qo, seed=seed + i)
        if outcome > 0:
            x_wins += 1
        elif outcome < 0:
            o_wins += 1
        else:
            draws += 1
    n = float(n_games)
    return x_wins / n, draws / n, o_wins / n


def run_self_play(n_episodes=8000, seed=42, eval_every=500, eval_games=200):
    rng = np.random.RandomState(seed)
    qx, qo = QTable(), QTable()
    curve = []

    for ep in range(1, n_episodes + 1):
        board = np.zeros(9, dtype=np.float32)
        mark = 1.0
        last = {1.0: None, -1.0: None}

        while True:
            table = qx if mark > 0 else qo
            s = perspective(board, mark)
            a = table.select_action(s, rng)

            if board[a] != 0:
                table.update(s, a, -1.0, s, None, True, mode="q")
                break

            if last[mark] is not None:
                s_prev, a_prev = last[mark]
                table.update(s_prev, a_prev, 0.0, s, None, False, mode="q")

            board[a] = mark
            w = winner(board)
            opp = -mark
            opp_table = qo if mark > 0 else qx

            if w == mark:
                table.update(s, a, 1.0, s, None, True, mode="q")
                if last[opp] is not None:
                    so, ao = last[opp]
                    opp_table.update(so, ao, -1.0, so, None, True, mode="q")
                break
            if not legal_actions(board):
                table.update(s, a, 0.0, s, None, True, mode="q")
                if last[opp] is not None:
                    so, ao = last[opp]
                    opp_table.update(so, ao, 0.0, so, None, True, mode="q")
                break

            last[mark] = (s, a)
            mark = opp

        if ep % eval_every == 0 or ep == n_episodes:
            wr, _ = evaluate_table(qx, n_games=eval_games, seed=20_000 + ep)
            _, draw_sp, _ = evaluate_self_play(
                qx, qo, n_games=eval_games, seed=30_000 + ep)
            curve.append((ep, wr, draw_sp))

    return qx, qo, curve


qx_sp, qo_sp, curve_sp = run_self_play()
print(f"Self-play Q_X states={len(qx_sp.q)}  Q_O states={len(qo_sp.q)}")
print(f"Q_X win vs random:   {curve_sp[-1][1]:.1%}")
print(f"Greedy X vs O draws: {curve_sp[-1][2]:.1%}")
x_w, d_sp, o_w = evaluate_self_play(qx_sp, qo_sp, n_games=400, seed=1)
print(f"Head-to-head: X={x_w:.1%}  draws={d_sp:.1%}  O={o_w:.1%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot([e for e, _, _ in curve_ql], [w for _, w, _ in curve_ql],
             label="Q-learning vs random O")
axes[0].plot([e for e, _, _ in curve_sp], [w for _, w, _ in curve_sp],
             label="Self-play Q_X vs random O")
axes[0].set_xlabel("Training episodes")
axes[0].set_ylabel("Win rate vs random")
axes[0].set_title("Transfer: still beat randomness?")
axes[0].set_ylim(0, 1.05)
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[1].plot([e for e, _, _ in curve_sp], [d for _, _, d in curve_sp],
             color="C3", marker="o")
axes[1].set_xlabel("Training episodes")
axes[1].set_ylabel("Draw rate (greedy X vs O)")
axes[1].set_title("Self-play skill: draws should rise")
axes[1].set_ylim(0, 1.05)
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("chapter_13_self_play.png", dpi=150)
print("Saved chapter_13_self_play.png")

# ─────────────────────────────────────────────────────────────────────
# 13.7 TF-Agents DQN (fixed random opponent — stationary MDP)
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("13.7 TF-Agents DQN on Tic-Tac-Toe")
print("=" * 60)

import tensorflow as tf
from tf_agents.agents.dqn import dqn_agent
from tf_agents.drivers import dynamic_step_driver
from tf_agents.networks import q_network
from tf_agents.policies import random_tf_policy
from tf_agents.replay_buffers import tf_uniform_replay_buffer
from tf_agents.utils import common

train_py_env = TicTacToeEnv(seed=0)
eval_py_env = TicTacToeEnv(seed=1)
train_env = tf_py_environment.TFPyEnvironment(train_py_env)
eval_env = tf_py_environment.TFPyEnvironment(eval_py_env)

q_net = q_network.QNetwork(
    train_env.observation_spec(),
    train_env.action_spec(),
    fc_layer_params=(64, 64),
)

try:
    optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=1e-3)
except AttributeError:
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
train_step_counter = tf.Variable(0)

agent = dqn_agent.DqnAgent(
    train_env.time_step_spec(),
    train_env.action_spec(),
    q_network=q_net,
    optimizer=optimizer,
    td_errors_loss_fn=common.element_wise_squared_loss,
    gamma=0.95,
    train_step_counter=train_step_counter,
    epsilon_greedy=0.2,
    target_update_period=50,
)
agent.initialize()

replay_buffer = tf_uniform_replay_buffer.TFUniformReplayBuffer(
    data_spec=agent.collect_data_spec,
    batch_size=train_env.batch_size,
    max_length=20_000,
)

# Seed buffer so as_dataset() has data
random_policy = random_tf_policy.RandomTFPolicy(
    train_env.time_step_spec(), train_env.action_spec()
)
dynamic_step_driver.DynamicStepDriver(
    train_env, random_policy,
    observers=[replay_buffer.add_batch],
    num_steps=200,
).run()

dataset = replay_buffer.as_dataset(
    sample_batch_size=64,
    num_steps=2,
    num_parallel_calls=3,
).prefetch(3)
iterator = iter(dataset)

collect_driver = dynamic_step_driver.DynamicStepDriver(
    train_env,
    agent.collect_policy,
    observers=[replay_buffer.add_batch],
    num_steps=1,
)

agent.train = common.function(agent.train)
collect_driver.run = common.function(collect_driver.run)


def compute_avg_return(environment, policy, num_episodes=50):
    total = 0.0
    wins = draws = 0
    for _ in range(num_episodes):
        time_step = environment.reset()
        ep_return = 0.0
        while not time_step.is_last():
            action_step = policy.action(time_step)
            time_step = environment.step(action_step.action)
            ep_return += float(time_step.reward.numpy()[0])
        total += ep_return
        if ep_return > 0:
            wins += 1
        elif ep_return == 0:
            draws += 1
    return total / num_episodes, wins / num_episodes, draws / num_episodes


NUM_ITERATIONS = 4000
EVAL_INTERVAL = 500
returns_dqn = []
wins_dqn = []

avg_ret, wr, dr = compute_avg_return(eval_env, agent.policy)
print(f"Initial  avg_return={avg_ret:.3f}  win={wr:.1%}  draw={dr:.1%}")
returns_dqn.append((0, avg_ret))
wins_dqn.append((0, wr))

for i in range(1, NUM_ITERATIONS + 1):
    collect_driver.run()
    experience, _ = next(iterator)
    agent.train(experience)

    if i % EVAL_INTERVAL == 0:
        avg_ret, wr, dr = compute_avg_return(eval_env, agent.policy)
        returns_dqn.append((i, avg_ret))
        wins_dqn.append((i, wr))
        print(f"Iter {i:5d}  avg_return={avg_ret:.3f}  "
              f"win={wr:.1%}  draw={dr:.1%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot([e for e, _ in wins_dqn], [w for _, w in wins_dqn],
             marker="o", color="C2")
axes[0].set_xlabel("Training iterations")
axes[0].set_ylabel("Win rate vs random")
axes[0].set_title("TF-Agents DQN on Tic-Tac-Toe")
axes[0].set_ylim(0, 1.05)
axes[0].grid(True, alpha=0.3)

axes[1].plot([e for e, _, _ in curve_sarsa],
             [w for _, w, _ in curve_sarsa],
             label="SARSA")
axes[1].plot([e for e, _, _ in curve_ql],
             [w for _, w, _ in curve_ql],
             label="Q-learning")
axes[1].plot([e for e, _ in wins_dqn],
             [w for _, w in wins_dqn],
             label="DQN", linestyle="--")
axes[1].set_xlabel("Episodes / iterations")
axes[1].set_ylabel("Win rate vs random")
axes[1].set_title("All three model-free methods")
axes[1].set_ylim(0, 1.05)
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("chapter_13_all_methods.png", dpi=150)
print("\nSaved chapter_13_all_methods.png")

# ─────────────────────────────────────────────────────────────────────
# 13.8 Two separate Q-networks (self-play DQN)
# ─────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("13.8 Dual Q-network self-play")
print("=" * 60)

from collections import deque


def make_q_net():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(9,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(9),
    ])


def make_adam(lr=1e-3):
    try:
        return tf.keras.optimizers.legacy.Adam(lr)
    except AttributeError:
        return tf.keras.optimizers.Adam(lr)


class DualDQNPlayer:
    def __init__(self, name, epsilon=0.2, gamma=0.95):
        self.name = name
        self.epsilon = epsilon
        self.gamma = gamma
        self.q = make_q_net()
        self.q_target = make_q_net()
        self.q(tf.zeros((1, 9)))
        self.q_target(tf.zeros((1, 9)))
        self.q_target.set_weights(self.q.get_weights())
        self.opt = make_adam()
        self.buf = deque(maxlen=10_000)

    def select(self, obs, board, rng, greedy=False):
        legal = legal_actions(board)
        if not legal:
            return 0
        if (not greedy) and rng.rand() < self.epsilon:
            return int(legal[rng.randint(len(legal))])
        q = self.q(obs[None, :].astype(np.float32)).numpy()[0]
        mask = np.full(9, -1e9, dtype=np.float32)
        mask[legal] = q[legal]
        return int(np.argmax(mask))

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sync_target(self):
        self.q_target.set_weights(self.q.get_weights())

    def train_step(self, batch_size=64):
        if len(self.buf) < batch_size:
            return None
        idx = np.random.randint(0, len(self.buf), size=batch_size)
        batch = [self.buf[i] for i in idx]
        s = np.stack([b[0] for b in batch]).astype(np.float32)
        a = np.array([b[1] for b in batch], dtype=np.int32)
        r = np.array([b[2] for b in batch], dtype=np.float32)
        s2 = np.stack([b[3] for b in batch]).astype(np.float32)
        done = np.array([b[4] for b in batch], dtype=np.float32)

        next_q = self.q_target(s2).numpy()
        for i in range(batch_size):
            for cell in range(9):
                if s2[i, cell] != 0:
                    next_q[i, cell] = -1e9
        max_next = next_q.max(axis=1)
        max_next = np.where(max_next > -1e8, max_next, 0.0)
        target = r + self.gamma * max_next * (1.0 - done)

        with tf.GradientTape() as tape:
            q_all = self.q(s)
            q_a = tf.reduce_sum(q_all * tf.one_hot(a, 9), axis=1)
            loss = tf.reduce_mean(tf.square(target - q_a))
        grads = tape.gradient(loss, self.q.trainable_variables)
        self.opt.apply_gradients(zip(grads, self.q.trainable_variables))
        return float(loss)


def dual_play_greedy(px, po, seed=0):
    rng = np.random.RandomState(seed)
    board = np.zeros(9, dtype=np.float32)
    mark = 1.0
    while True:
        player = px if mark > 0 else po
        obs = perspective(board, mark)
        a = player.select(obs, board, rng, greedy=True)
        if board[a] != 0:
            return -mark
        board[a] = mark
        w = winner(board)
        if w != 0:
            return float(w)
        if not legal_actions(board):
            return 0.0
        mark = -mark


def eval_dual(px, po, n=100, seed=0):
    draws = xw = ow = 0
    for i in range(n):
        o = dual_play_greedy(px, po, seed=seed + i)
        if o > 0:
            xw += 1
        elif o < 0:
            ow += 1
        else:
            draws += 1
    return xw / n, draws / n, ow / n


def run_dual_dqn(n_episodes=4000, seed=0, eval_every=500):
    rng = np.random.RandomState(seed)
    px, po = DualDQNPlayer("X"), DualDQNPlayer("O")
    curve = []
    for ep in range(1, n_episodes + 1):
        board = np.zeros(9, dtype=np.float32)
        mark = 1.0
        last = {1.0: None, -1.0: None}

        while True:
            player = px if mark > 0 else po
            obs = perspective(board, mark)
            a = player.select(obs, board, rng)
            if board[a] != 0:
                player.push(obs, a, -1.0, obs, True)
                break

            if last[mark] is not None:
                s_prev, a_prev = last[mark]
                player.push(s_prev, a_prev, 0.0, obs, False)

            board[a] = mark
            w = winner(board)
            opp = -mark
            opp_player = po if mark > 0 else px

            if w == mark:
                player.push(obs, a, 1.0, obs, True)
                if last[opp] is not None:
                    so, ao = last[opp]
                    opp_player.push(so, ao, -1.0, so, True)
                break
            if not legal_actions(board):
                player.push(obs, a, 0.0, obs, True)
                if last[opp] is not None:
                    so, ao = last[opp]
                    opp_player.push(so, ao, 0.0, so, True)
                break

            last[mark] = (obs, a)
            mark = opp

        px.train_step()
        po.train_step()
        if ep % 50 == 0:
            px.sync_target()
            po.sync_target()

        if ep % eval_every == 0 or ep == n_episodes:
            _, draw_rate, _ = eval_dual(px, po, n=80, seed=50_000 + ep)
            curve.append((ep, draw_rate))
            print(f"Dual-DQN ep {ep:5d}  greedy draw rate={draw_rate:.1%}")
    return px, po, curve


px_nn, po_nn, curve_dual = run_dual_dqn()
print(f"Final greedy X vs O draws: {curve_dual[-1][1]:.1%}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot([e for e, _ in curve_dual], [d for _, d in curve_dual],
        marker="o", color="C4", label="Dual Q-network self-play")
ax.plot([e for e, _, _ in curve_sp], [d for _, _, d in curve_sp],
        marker="s", alpha=0.7, label="Tabular self-play")
ax.set_xlabel("Training episodes")
ax.set_ylabel("Draw rate (greedy X vs O)")
ax.set_title("Separate Q-networks vs separate Q-tables")
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("chapter_13_dual_dqn.png", dpi=150)
print("Saved chapter_13_dual_dqn.png")

print("\n" + "=" * 60)
print("Techniques snapshot (see chapter prose for full pros/cons)")
print("=" * 60)
print(f"{'Method':<22} {'Win vs rand':>12} {'Notes':>22}")
print(f"{'SARSA':<22} {curve_sarsa[-1][1]:>11.1%} {'on-policy table':>22}")
print(f"{'Q-learning':<22} {curve_ql[-1][1]:>11.1%} {'off-policy table':>22}")
print(f"{'Self-play Q_X':<22} {curve_sp[-1][1]:>11.1%} "
      f"{'tab draws '+f'{curve_sp[-1][2]:.0%}':>22}")
print(f"{'DQN vs random':<22} {wins_dqn[-1][1]:>11.1%} {'single Q-net':>22}")
print(f"{'Dual DQN self-play':<22} {'—':>12} "
      f"{'draws '+f'{curve_dual[-1][1]:.0%}':>22}")

print("""
Key takeaways
-------------
- Random O is optional scaffolding — not required to teach.
- Two Q-tables or two Q-networks can learn simultaneously.
- Single DQN + TF-Agents drivers fit a fixed opponent best.
- Judge self-play by head-to-head draw rate.
""")
