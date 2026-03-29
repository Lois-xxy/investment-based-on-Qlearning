import numpy as np
import random
from collections import defaultdict
from itertools import product
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['axes.unicode_minus'] = False

# ==================== Environment Class ====================

class MultiAssetTradingEnv:
    """Multi-Asset Trading Environment"""
    
    def __init__(self, T, n_assets, r, means, stds, init_weights, risk_aversion, trading_limit=0.1):
        self.T = T
        self.n = n_assets
        self.r = r
        self.means = np.array(means)
        self.stds = np.array(stds)
        self.init_weights = np.array(init_weights)
        self.risk_aversion = risk_aversion
        self.trading_limit = trading_limit
        
        assert abs(np.sum(self.init_weights) - 1.0) < 1e-6 
        
    def reset(self):
        self.t = 0
        self.W = 1.0
        self.weights = self.init_weights.copy()
        return self._get_state()
    
    def _get_state(self):
        return (self.t, self.W, tuple(self.weights[1:]))
    
    def _apply_trading_limit(self, current_weights, target_weights):
        delta = np.sum(np.abs(target_weights - current_weights))
        if delta <= self.trading_limit:
            return target_weights
        else:
            scale = self.trading_limit / delta
            return current_weights + scale * (target_weights - current_weights)
    
    def step(self, target_risk_weights):
        current_risk_weights = self.weights[1:]
        target_risk_weights = np.array(target_risk_weights)
        
        actual_risk_weights = self._apply_trading_limit(current_risk_weights, target_risk_weights)
        actual_cash_weight = 1.0 - np.sum(actual_risk_weights)
        
        if actual_cash_weight < 0:
            actual_cash_weight = 0
            if np.sum(actual_risk_weights) > 0:
                actual_risk_weights = actual_risk_weights / np.sum(actual_risk_weights) * (1 - actual_cash_weight)
        
        amounts = self.W * np.concatenate([[actual_cash_weight], actual_risk_weights])
        returns = np.random.normal(self.means, self.stds)
        
        cash_return = 1.0 + self.r
        asset_returns = 1.0 + returns
        all_returns = np.concatenate([[cash_return], asset_returns])
        
        next_W = np.sum(amounts * all_returns)
        next_amounts = amounts * all_returns
        next_weights = next_amounts / next_W
        
        if self.t == self.T - 1:
            reward = (1.0 - np.exp(-self.risk_aversion * next_W)) / self.risk_aversion
            done = True
        else:
            reward = 0.0
            done = False
        
        self.W = next_W
        self.weights = next_weights
        self.t += 1
        next_state = (self.t, self.W, tuple(next_weights[1:]))
        
        return next_state, reward, done


# ==================== Q-learning Agent ====================

class QLearningAgent:
    """Q-learning Agent"""
    
    def __init__(self, T, n_assets, W_min, W_max, N_W, N_w, 
                 epsilon=0.1, alpha=0.1, gamma=1.0, trading_limit=0.1):
        self.T = T
        self.n = n_assets
        self.W_min = W_min
        self.W_max = W_max
        self.N_W = N_W
        self.N_w = N_w
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.trading_limit = trading_limit
        
        self.W_grid = np.linspace(W_min, W_max, N_W)
        self.w_grid = np.linspace(0, 1, N_w)
        
        self.Q = defaultdict(lambda: defaultdict(float))
        self._precompute_actions()
        
    def _precompute_actions(self):
        self.all_actions = []
        step = 0.1
        vals = np.arange(0, 0.81, step)
        for a in product(vals, repeat=self.n):
            if sum(a) <= 0.8:
                self.all_actions.append(tuple(round(x,2) for x in a))
        
    def _discretize_wealth(self, W):
        idx = np.digitize(W, self.W_grid) - 1
        return np.clip(idx, 0, self.N_W - 1)
    
    def _discretize_weights(self, risk_weights):
        return tuple(np.clip(np.digitize(w, self.w_grid) - 1, 0, self.N_w - 1) 
                     for w in risk_weights)
    
    def discretize_state(self, t, W, risk_weights):
        W_idx = self._discretize_wealth(W)
        w_idxs = self._discretize_weights(risk_weights)
        return (t, W_idx) + w_idxs
    
    def get_feasible_actions(self, current_risk_weights):
        current = np.array(current_risk_weights)
        feasible = []
        for a in self.all_actions:
            delta = np.sum(np.abs(np.array(a) - current))
            if delta <= self.trading_limit + 1e-6:
                feasible.append(a)
        return feasible
    
    def act(self, state, current_risk_weights, train=True):
        feasible = self.get_feasible_actions(current_risk_weights)
        if not feasible:
            return tuple(current_risk_weights)
        
        if train and random.random() < self.epsilon:
            return random.choice(feasible)
        else:
            best_action = None
            best_value = -np.inf
            for a in feasible:
                value = self.Q[state].get(a, 0.0)
                if value > best_value:
                    best_value = value
                    best_action = a
            return best_action if best_action is not None else feasible[0]
    
    def get_max_next_q(self, next_state, next_risk_weights):
        feasible_next = self.get_feasible_actions(next_risk_weights)
        if not feasible_next:
            return 0.0
        max_value = -np.inf
        for a in feasible_next:
            value = self.Q[next_state].get(a, 0.0)
            if value > max_value:
                max_value = value
        return max_value if max_value > -np.inf else 0.0
    
    def update(self, state, action, reward, next_state, next_risk_weights, done):
        if done:
            td_target = reward
        else:
            max_next_q = self.get_max_next_q(next_state, next_risk_weights)
            td_target = reward + self.gamma * max_next_q
        
        old_value = self.Q[state].get(action, 0.0)
        self.Q[state][action] = old_value + self.alpha * (td_target - old_value)


# ==================== Training & Evaluation ====================

def train(env, agent, episodes=5000, verbose=True):
    episode_rewards = []
    for ep in range(episodes):
        t, W, risk_weights = env.reset()
        risk_weights = tuple(risk_weights)
        total_reward = 0
        
        while t < env.T:
            state = agent.discretize_state(t, W, risk_weights)
            action = agent.act(state, risk_weights, train=True)
            next_state_raw, reward, done = env.step(action)
            t_next, W_next, risk_weights_next = next_state_raw
            risk_weights_next = tuple(risk_weights_next)
            
            next_state = agent.discretize_state(t_next, W_next, risk_weights_next)
            agent.update(state, action, reward, next_state, risk_weights_next, done)
            
            t, W, risk_weights = t_next, W_next, risk_weights_next
            total_reward += reward
            
            if done:
                episode_rewards.append(reward)
        
        if verbose and (ep + 1) % 1000 == 0:
            recent = episode_rewards[-1000:] if episode_rewards else [0]
            avg = np.mean(recent)
            print(f"Episode {ep+1}/{episodes}, Avg Reward: {avg:.4f}")
    return episode_rewards


def evaluate_terminal_returns(env, agent, episodes=500):
    terminal_returns = []
    for _ in range(episodes):
        env.reset()
        t, W, risk_weights = env.t, env.W, tuple(env.weights[1:])
        W0 = W
        
        while t < env.T:
            state = agent.discretize_state(t, W, risk_weights)
            action = agent.act(state, risk_weights, train=False)
            next_state_raw, _, done = env.step(action)
            t, W, risk_weights = env.t, env.W, tuple(env.weights[1:])
            if done:
                ret = (W - W0) / W0
                terminal_returns.append(ret)
    return terminal_returns


def evaluate_baseline_terminal_returns(env, strategy_func, episodes=500):
    terminal_returns = []
    for _ in range(episodes):
        env.reset()
        t, W, risk_weights = env.t, env.W, tuple(env.weights[1:])
        W0 = W
        
        while t < env.T:
            action = strategy_func(env, risk_weights)
            next_state_raw, _, done = env.step(action)
            t, W, risk_weights = env.t, env.W, tuple(env.weights[1:])
            if done:
                ret = (W - W0) / W0
                terminal_returns.append(ret)
    return terminal_returns


def calculate_sharpe(terminal_returns, risk_free_rate):
    ret_arr = np.array(terminal_returns)
    mean_ret = np.mean(ret_arr)
    std_ret = np.std(ret_arr)
    if std_ret == 0:
        return 0.0
    sharpe = (mean_ret - risk_free_rate) / std_ret
    return sharpe


def compare_strategies(env, agent, episodes=500):
    print("\n" + "="*60)
    print("Strategy Performance Comparison")
    print("="*60)
    
    q_rets = evaluate_terminal_returns(env, agent, episodes)
    q_sharpe = calculate_sharpe(q_rets, env.r)
    q_mean = np.mean(q_rets)
    
    def hold_strategy(env, w):
        return w
    hold_rets = evaluate_baseline_terminal_returns(env, hold_strategy, episodes)
    hold_sharpe = calculate_sharpe(hold_rets, env.r)
    hold_mean = np.mean(hold_rets)
    
    n = env.n
    eq_w = (1.0 - 0.2)/n if n>0 else 0.0
    eq_action = tuple([eq_w]*n)
    def equal_strategy(env, w):
        return eq_action
    eq_rets = evaluate_baseline_terminal_returns(env, equal_strategy, episodes)
    eq_sharpe = calculate_sharpe(eq_rets, env.r)
    eq_mean = np.mean(eq_rets)
    
    print(f"\n{'Strategy':<25} {'Mean Return':<15} {'Sharpe Ratio':<15}")
    print("-" * 55)
    print(f"{'Q-learning':<25} {q_mean:<15.4f} {q_sharpe:<15.4f}")
    print(f"{'Hold Initial Weights':<25} {hold_mean:<15.4f} {hold_sharpe:<15.4f}")
    print(f"{'Equal Weight':<25} {eq_mean:<15.4f} {eq_sharpe:<15.4f}")
    print()
    
    return q_mean, q_sharpe, hold_mean, hold_sharpe, eq_mean, eq_sharpe


def get_avg_weight_path(env, agent, episodes=100):
    all_weights = []
    for _ in range(episodes):
        env.reset()
        t, W, risk_weights = env.reset()
        risk_weights = tuple(risk_weights)
        ep_weights = [env.weights.copy()]
        
        while t < env.T:
            state = agent.discretize_state(t, W, risk_weights)
            action = agent.act(state, risk_weights, train=False)
            next_state_raw, _, done = env.step(action)
            t, W, risk_weights = next_state_raw
            risk_weights = tuple(risk_weights)
            ep_weights.append(env.weights.copy())
            if done:
                break
        
        all_weights.append(ep_weights)
    
    max_len = max(len(w) for w in all_weights)
    for w in all_weights:
        while len(w) < max_len:
            w.append(w[-1].copy())
    return np.mean(all_weights, axis=0)


def print_strategy_weights(avg_weights):
    print("\n" + "="*60)
    print("Optimal Strategy - Average Asset Allocation")
    print("="*60)
    n_assets = avg_weights.shape[1] - 1
    asset_names = ["Cash"] + [f"Risk {i+1}" for i in range(n_assets)]
    
    print(f"\n{'Step':<6}", end="")
    for name in asset_names:
        print(f"{name:<12}", end="")
    print()
    print("-" * (6 + 12 * len(asset_names)))
    
    for t in range(len(avg_weights)):
        print(f"t={t:<4}", end="")
        for w in avg_weights[t]:
            print(f"{w:<12.4f}", end="")
        print()
    print()


def plot_allocation(avg_weights):
    n_assets = avg_weights.shape[1] - 1
    asset_names = ["Cash"] + [f"Risk {i+1}" for i in range(n_assets)]
    time_steps = np.arange(len(avg_weights))
    
    fig, ax = plt.subplots(figsize=(11,5))
    bottom = np.zeros(len(avg_weights))
    colors = ['#2ecc71','#3498db','#e74c3c','#f39c12','#9b59b6']
    
    for i, name in enumerate(asset_names):
        ax.fill_between(time_steps, bottom, bottom+avg_weights[:,i],
                        label=name, alpha=0.8, color=colors[i%len(colors)])
        bottom += avg_weights[:,i]
    
    ax.set_xlabel('Time Step', fontsize=12)
    ax.set_ylabel('Allocation', fontsize=12)
    ax.set_title('Optimal Asset Allocation Over Time', fontsize=14)
    ax.set_xlim(0, len(avg_weights)-1)
    ax.set_ylim(0,1)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('asset_allocation.png', dpi=150)
    plt.show()


def plot_learning_curve(rewards, window=100):
    plt.figure(figsize=(10,5))
    plt.plot(rewards, alpha=0.3, label='Raw Reward')
    if len(rewards) >= window:
        ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(ma, label=f'Moving Avg ({window})', linewidth=2, color='red')
    plt.xlabel('Episode')
    plt.ylabel('Terminal Reward')
    plt.title('Q-learning Learning Curve')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('learning_curve.png', dpi=150)
    plt.show()
    print("Learning curve saved as learning_curve.png\n")


# ==================== Main ====================

def main():
    T = 8
    n_assets = 2
    r = 0.02
    means = [0.08, 0.10]
    stds = [0.20, 0.25]
    init_weights = [0.3, 0.2, 0.5]
    risk_aversion = 2.0
    trading_limit = 0.1
    
    # ================== FAST & STRONG PARAMETERS ==================
    W_min, W_max = 0.5, 2.5
    N_W = 10
    N_w = 7
    episodes = 5000
    epsilon = 0.05
    alpha = 0.25
    gamma = 1.0
    
    print("="*60)
    print("Discrete-Time Asset Allocation with Q-Learning")
    print("="*60)
    print(f"Time Steps T: {T}")
    print(f"Risk Assets: {n_assets}")
    print(f"Risk-Free Rate: {r:.1%}")
    print(f"Trading Limit: {trading_limit:.1%}")
    
    env = MultiAssetTradingEnv(
        T=T, n_assets=n_assets, r=r, means=means, stds=stds,
        init_weights=init_weights, risk_aversion=risk_aversion, trading_limit=trading_limit
    )
    
    agent = QLearningAgent(
        T=T, n_assets=n_assets, W_min=W_min, W_max=W_max, N_W=N_W, N_w=N_w,
        epsilon=epsilon, alpha=alpha, gamma=gamma, trading_limit=trading_limit
    )
    
    print("\nStarting training...")
    rewards = train(env, agent, episodes=episodes, verbose=True)
    
    compare_strategies(env, agent, episodes=500)
    
    avg_w = get_avg_weight_path(env, agent, episodes=100)
    print_strategy_weights(avg_w)
    plot_allocation(avg_w)
    
    plot_learning_curve(rewards, window=100)
    
    return env, agent, rewards


if __name__ == "__main__":
    env, agent, rewards = main()
    print("Program completed successfully!\n")