import json
import os
import pickle
import numpy as np
import random
from dataclasses import dataclass, asdict
import time
import math
from collections import deque
from decimal import Decimal, ROUND_FLOOR, ROUND_UP, ROUND_DOWN
import logging
import multiprocessing as mp

# Setup logging for this module (redirects to training.log)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
training_logger = logging.getLogger('training')
fh = logging.FileHandler('training.log')
fh.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)
training_logger.addHandler(fh)

# -----------------------
# Helper / indicators (UNCHANGED)
# -----------------------
def calculate_rsi(prices, period=14):
    if len(prices) < period:
        return 50.0
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = np.mean(gains[-period:]) if len(gains) > 0 else 0.0
    avg_loss = np.mean(losses[-period:]) if len(losses) > 0 else 0.0
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def calculate_sma(prices, period=20):
    if len(prices) < period:
        return prices[-1] if prices else 0.0
    return np.mean(prices[-period:])

def calculate_sharpe_ratio(equity_curve, risk_free_rate=0.0):
    returns = np.diff(equity_curve) / np.array(equity_curve[:-1]) if len(equity_curve) > 1 else np.array([0.0])
    if len(returns) == 0 or np.std(returns) == 0:
        return 0.0
    return (np.mean(returns) - risk_free_rate) / np.std(returns) * np.sqrt(252)

def calculate_max_drawdown(equity_curve):
    if not equity_curve:
        return 0.0
    peak = equity_curve[0]
    max_dd = 0.0
    for eq in equity_curve:
        peak = max(peak, eq)
        dd = (peak - eq) / peak if peak != 0 else 0.0
        max_dd = max(max_dd, dd)
    return max_dd

# -----------------------
# Genome / Defaults (UNCHANGED)
# -----------------------
@dataclass
class Genome:
    buy_frac: float
    sell_frac: float
    cooldown_steps: int
    max_actions: int
    max_exposure_pct: float
    daily_loss_limit_pct: float
    daily_profit_target_pct: float
    trailing_dd_limit_pct: float
    commission: float
    slippage: float
    stop_loss_pct: float
    take_profit_pct: float
    rsi_period: int
    sma_period: int
    alpha: float
    gamma: float
    epsilon: float
    last_fitness: float = 0.0

    @staticmethod
    def random_genome(risk_mode="balanced"):
        if risk_mode == "turtle":
            return Genome(
                buy_frac=random.uniform(0.005, 0.02),
                sell_frac=random.uniform(0.2, 0.5),
                cooldown_steps=random.randint(10, 40),
                max_actions=random.randint(10, 60),
                max_exposure_pct=0.3,
                daily_loss_limit_pct=0.03,
                daily_profit_target_pct=0.06,
                trailing_dd_limit_pct=0.15,
                commission=0.001, slippage=0.0005,
                stop_loss_pct=random.uniform(0.01, 0.03),
                take_profit_pct=random.uniform(0.02, 0.06),
                rsi_period=random.randint(14, 20), sma_period=random.randint(20, 50),
                alpha=random.uniform(0.01, 0.1),
                gamma=random.uniform(0.95, 0.99),
                epsilon=random.uniform(0.01, 0.05)
            )
        elif risk_mode == "berserk":
            return Genome(
                buy_frac=random.uniform(0.01, 0.2),
                sell_frac=random.uniform(0.05, 0.9),
                cooldown_steps=random.randint(1, 12),
                max_actions=random.randint(60, 400),
                max_exposure_pct=0.95,
                daily_loss_limit_pct=0.15,
                daily_profit_target_pct=1.0,
                trailing_dd_limit_pct=0.6,
                commission=0.001, slippage=0.001,
                stop_loss_pct=random.uniform(0.02, 0.2),
                take_profit_pct=random.uniform(0.05, 0.5),
                rsi_period=random.randint(8, 18), sma_period=random.randint(8, 40),
                alpha=random.uniform(0.1, 0.5),
                gamma=random.uniform(0.8, 0.95),
                epsilon=random.uniform(0.1, 0.3)
            )
        else:  # balanced
            return Genome(
                buy_frac=random.uniform(0.01, 0.04),
                sell_frac=random.uniform(0.15, 0.45),
                cooldown_steps=random.choice(range(40, 91, 10)),
                max_actions=random.randint(20, 120),
                max_exposure_pct=random.uniform(0.45, 0.60),
                daily_loss_limit_pct=random.uniform(0.04, 0.06),
                daily_profit_target_pct=random.uniform(0.10, 0.25),
                trailing_dd_limit_pct=random.uniform(0.28, 0.38),
                commission=0.001, slippage=random.uniform(0.0005, 0.001),
                stop_loss_pct=random.uniform(0.025, 0.045), take_profit_pct=random.uniform(0.05, 0.12),
                rsi_period=random.randint(13, 17), sma_period=random.randint(18, 28),
                alpha=random.uniform(0.05, 0.2),
                gamma=random.uniform(0.9, 0.98),
                epsilon=random.uniform(0.05, 0.1)
            )

# -----------------------
# QAgent (UNCHANGED)
# -----------------------
class QAgent:
    def __init__(self, alpha=0.05, gamma=0.98, epsilon=0.4):
        self.q_table = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.min_epsilon = 0.02

    def discretize_state(self, pr, v, dr, upnl, rsi, sma_signal):
        rsi_bin = 0 if rsi < 30 else 1 if rsi < 70 else 2
        sma_bin = 0 if sma_signal < 0 else 1
        pr_bin = int(np.clip(pr * 10, 0, 9))
        v_bin = int(np.clip(v * 100, 0, 9))
        dr_bin = int(np.clip(dr * 10, 0, 9))
        upnl_bin = int(np.clip(upnl * 20, -9, 9))
        return (pr_bin, v_bin, dr_bin, upnl_bin, rsi_bin, sma_bin)

    def choose_action(self, state):
        if state not in self.q_table:
            self.q_table[state] = {'buy': 0.0, 'sell': 0.0, 'hold': 0.0}
        if random.random() < self.epsilon:
            return random.choice(['buy', 'sell', 'hold'])
        qv = self.q_table[state]
        ba = max(qv, key=qv.get)
        return ba

    def update(self, state, action, reward, next_state):
        if state not in self.q_table:
            self.q_table[state] = {'buy': 0.0, 'sell': 0.0, 'hold': 0.0}
        if next_state not in self.q_table:
            self.q_table[next_state] = {'buy': 0.0, 'sell': 0.0, 'hold': 0.0}
        q_current = self.q_table[state][action]
        q_next_max = max(self.q_table[next_state].values())
        self.q_table[state][action] = q_current + self.alpha * (reward + self.gamma * q_next_max - q_current)

    def decay_epsilon(self, factor=0.995):
        self.epsilon = max(self.min_epsilon, self.epsilon * factor)

# -----------------------
# Learning Persistence (UNCHANGED)
# -----------------------
LEARNING_FILE = "learning.json"

def save_learning_entry(symbol, risk_mode, genome, q_table):
    """Save best strategy to learning.json. States in q_table converted to str for JSON."""
    key = f"{symbol}_{risk_mode}"
    q_serial = {}
    for state, actions in q_table.items():
        q_serial[str(state)] = actions   # str(tuple) for JSON
    entry = {
        "genome": asdict(genome),
        "q_table": q_serial
    }
    try:
        if os.path.exists(LEARNING_FILE):
            with open(LEARNING_FILE, "r") as f:
                data = json.load(f)
        else:
            data = {}
        data[key] = entry
        with open(LEARNING_FILE, "w") as f:
            json.dump(data, f, indent=4)
        training_logger.info(f"Saved best strategy for {key} to learning.json")
    except Exception as e:
        logging.getLogger('errors').error(f"Error saving learning: {e}")

def load_learning_entry(symbol, risk_mode):
    """Load best strategy from learning.json. Parse str states back to tuples."""
    key = f"{symbol}_{risk_mode}"
    try:
        if not os.path.exists(LEARNING_FILE):
            return None, None
        with open(LEARNING_FILE, "r") as f:
            data = json.load(f)
        if key not in data:
            return None, None
        entry = data[key]
        genome_dict = entry["genome"]
        genome = Genome(**genome_dict)
        
        q_serial = entry["q_table"]
        q_table = {}
        for state_str, actions in q_serial.items():
            state = eval(state_str)  # Safe: tuples from str
            q_table[state] = actions
        
        agent = QAgent(genome.alpha, genome.gamma, genome.epsilon)
        agent.q_table = q_table
        training_logger.info(f"Loaded best strategy for {key} from learning.json")
        return genome, agent
    except Exception as e:
        logging.getLogger('errors').error(f"Error loading learning: {e}")
        return None, None

# -----------------------
# Simulation Function (UNCHANGED)
# -----------------------
def simulate_strategy_q(genome, prices, start_balance=15.0, agent=None, reward_mode="equity", risk_mode="balanced"):
    if prices is None or len(prices) == 0:
        return {'final_equity': start_balance, 'buys': 0, 'sells': 0, 'wins': 0, 'win_rate': 0.0, 'sharpe_ratio': 0.0, 'max_drawdown': 0.0, 'equity_curve': [start_balance], 'stop_loss_triggered': 0, 'take_profit_triggered': 0}
    cash = start_balance
    qty = 0.0
    avg_cost = 0.0
    equity_curve = []
    rl_agent = agent if agent else QAgent(genome.alpha, genome.gamma, genome.epsilon)
    last_trade_step = -10 ** 9
    cooldown = genome.cooldown_steps
    max_actions = genome.max_actions
    actions_done = 0
    buys = sells = wins = 0
    peak_equity = start_balance
    daily_start_equity = start_balance
    daily_steps = 1440
    stop_loss_triggered = 0
    take_profit_triggered = 0
    price_history = deque(maxlen=max(genome.rsi_period, genome.sma_period) + 1)
    safe_mode = False

    for t, price in enumerate(prices):
        if np.isnan(price) or price <= 0:
            continue
        price_history.append(price)
        equity = cash + qty * price
        equity_curve.append(equity)
        peak_equity = max(peak_equity, equity)
        drawdown_ratio = (peak_equity - equity) / max(peak_equity, 1e-9)
        position_ratio = qty * price / max(equity, 1e-9)

        rsi = calculate_rsi(list(price_history), genome.rsi_period)
        sma = calculate_sma(list(price_history), genome.sma_period)
        sma_signal = price - sma
        returns = np.diff(list(price_history)) / np.array(list(price_history)[:-1]) if len(price_history) > 1 else np.array([0.0])
        volatility = float(np.std(returns)) if len(returns) > 0 else 0.0
        upnl = (price - avg_cost) * qty / max(equity, 1e-9) if qty > 0 else 0.0

        if t % daily_steps == 0 and t > 0:
            daily_change = (equity - daily_start_equity) / daily_start_equity if daily_start_equity > 0 else 0
            daily_start_equity = equity
            if daily_change < -genome.daily_loss_limit_pct:
                action = 'sell'
                safe_mode = True
                peak_equity = equity
            if daily_change > genome.daily_profit_target_pct:
                action = 'sell'
        if drawdown_ratio > genome.trailing_dd_limit_pct:
            action = 'sell'
            safe_mode = True
            peak_equity = equity
        if position_ratio > genome.max_exposure_pct:
            action = 'sell'
        else:
            state = rl_agent.discretize_state(position_ratio, volatility, drawdown_ratio, upnl, rsi, sma_signal)
            action = rl_agent.choose_action(state)
            if safe_mode and action == 'buy':
                action = 'hold'

        if qty > 0:
            price_change = (price - avg_cost) / avg_cost if avg_cost > 0 else 0.0
            if price_change <= -genome.stop_loss_pct:
                action = 'sell'
                stop_loss_triggered += 1
            elif price_change >= genome.take_profit_pct:
                action = 'sell'
                take_profit_triggered += 1

        reward = 0.0
        if len(equity_curve) > 1:
            delta_equity = equity - equity_curve[-2]
            reward += delta_equity / max(start_balance, 1e-9)
        if action in ["buy", "sell"]:
            reward -= 0.001
        if action == "hold" and len(price_history) > 1 and price > list(price_history)[-2]:
            reward += 0.001
        if action == "hold" and qty == 0:
            reward -= 0.0005
        if action == "buy" and rsi < 30:
            reward += 0.002
        if action == "sell" and rsi > 70:
            reward += 0.002
        if action == "buy" and sma_signal > 0:
            reward += 0.0015
        if action == "sell" and sma_signal < 0:
            reward += 0.0015

        if action == "buy" and actions_done < max_actions and t - last_trade_step >= cooldown and not safe_mode:
            frac = genome.buy_frac
            spend = equity * frac  # Use equity for spend calculation
            max_allowed_spend = max(0.0, (genome.max_exposure_pct - position_ratio) * equity)
            spend = min(spend, max_allowed_spend, cash)
            if spend <= 0 or spend < 1e-8:
                reward -= 0.0005
            else:
                qty_add = spend / price
                qty += qty_add
                cash -= spend
                buys += 1
                last_trade_step = t
                actions_done += 1
                avg_cost = ((avg_cost * (qty - qty_add)) + price * qty_add) / qty if qty > 0 else 0.0

        elif action == "sell" and qty > 0 and actions_done < max_actions and t - last_trade_step >= cooldown:
            frac = genome.sell_frac
            sell_qty = qty * frac
            if sell_qty * price < 1e-12:
                pass
            else:
                traded_price = price * (1 - genome.slippage)
                gross = sell_qty * traded_price
                fee = gross * genome.commission
                realized = (traded_price - avg_cost) * sell_qty - fee
                cash += gross - fee
                qty -= sell_qty
                if qty < 1e-12:
                    qty = 0.0
                    avg_cost = 0.0
                sells += 1
                actions_done += 1
                last_trade_step = t
                if realized > 0:
                    wins += 1

        returns_next = np.diff(list(price_history)) / np.array(list(price_history)[:-1]) if len(price_history) > 1 else np.array([0.0])
        volatility_next = float(np.std(returns_next)) if len(returns_next) > 0 else 0.0
        upnl_next = (price - avg_cost) * qty / max(equity, 1e-9) if qty > 0 else 0.0
        next_drawdown = (peak_equity - (cash + qty * price)) / max(peak_equity, 1e-9)
        rsi_next = calculate_rsi(list(price_history), genome.rsi_period)
        sma_next = calculate_sma(list(price_history), genome.sma_period)
        sma_signal_next = price - sma_next
        next_state = rl_agent.discretize_state(position_ratio, volatility_next, next_drawdown, upnl_next, rsi_next, sma_signal_next)
        try:
            rl_agent.update(state, action, reward, next_state)
        except Exception:
            pass

    final_equity = cash + qty * prices[-1]
    win_rate = wins / sells if sells > 0 else 0.0
    sharpe_ratio = calculate_sharpe_ratio(equity_curve)
    max_drawdown = calculate_max_drawdown(equity_curve)
    return {
        'final_equity': final_equity,
        'buys': buys, 'sells': sells, 'wins': wins,
        'win_rate': win_rate, 'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown, 'equity_curve': equity_curve,
        'stop_loss_triggered': stop_loss_triggered,
        'take_profit_triggered': take_profit_triggered
    }

# -----------------------
# GA evolution (UNCHANGED)
# -----------------------
def evolve_population(population, fitnesses, sim_results):
    if not fitnesses or not population:
        return population
    fit = np.array(fitnesses, dtype=float)
    if np.any(np.isnan(fit)):
        fit = np.nan_to_num(fit, nan=-np.inf)
    if len(fit) == 0:
        return population
    if np.allclose(fit, fit[0]):
        new_population = []
        for g in population:
            d = asdict(g)
            for k, v in d.items():
                if isinstance(v, float):
                    d[k] = max(0.0, v + np.random.normal(0, 0.01))
            new_population.append(Genome(**d))
        return new_population

    eqs = [r['final_equity'] for r in sim_results]
    sharpes = [r['sharpe_ratio'] for r in sim_results]
    dds = [r['max_drawdown'] for r in sim_results]
    fitness_a = eqs
    fitness_b = [sharpes[i] / dds[i] if dds[i] > 0 else sharpes[i] * 100 for i in range(len(dds))]

    indices_a = np.argsort(fitness_a)[::-1]
    indices_b = np.argsort(fitness_b)[::-1]
    top_n_group = max(1, len(population) // 4)
    top_indices = list(set(indices_a[:top_n_group]) | set(indices_b[:top_n_group]))
    top_genomes = [population[i] for i in top_indices]

    new_population = top_genomes.copy()
    while len(new_population) < len(population):
        parent1, parent2 = random.choices(top_genomes, k=2)
        child_dict = {}
        for field in asdict(parent1).keys():
            v1 = getattr(parent1, field)
            v2 = getattr(parent2, field)
            if isinstance(v1, float):
                child_dict[field] = float((v1 + v2) / 2.0 + np.random.normal(0, 0.02))
            elif isinstance(v1, int):
                child_dict[field] = int(max(1, random.choice([v1, v2]) + random.randint(-2, 2)))
            else:
                child_dict[field] = v1
        child = Genome(**child_dict)
        child.stop_loss_pct = max(0.005, min(0.5, child.stop_loss_pct))
        child.take_profit_pct = max(0.005, min(0.5, child.take_profit_pct))
        new_population.append(child)
    return new_population

# -----------------------
# Training workers (ОБНОВЛЕНО: Бесконечный цикл до stop_event, train_balance вместо sim_balance)
# -----------------------
def training_worker_synth(population_size, train_balance, reward_mode, risk_mode_name, agent_q_table, queue, stop_event, symbol="SYNTH"):
    try:
        population = [Genome.random_genome(risk_mode_name) for _ in range(population_size)]
        gen = 0
        best_value = float("-inf")
        best_genome = None
        best_agent = None
        while not stop_event.is_set():
            fitnesses = []
            sim_results = []
            for i, genome in enumerate(population):
                if stop_event.is_set():
                    break
                agent = QAgent(genome.alpha, genome.gamma, genome.epsilon)
                prices = generate_ton_prices(1000, start_price=2.0, volatility=0.02)
                results = simulate_strategy_q(genome, prices, start_balance=train_balance, agent=agent, reward_mode=reward_mode, risk_mode=risk_mode_name)
                fitness = results['final_equity'] - train_balance * results['max_drawdown']
                fitnesses.append(fitness)
                sim_results.append(results)
                queue.put({'type':'log','text': f"[synth] gen={gen} pop={i} fit={fitness:.2f} eq={results['final_equity']:.2f} win_rate={results['win_rate']:.2%} sharpe={results['sharpe_ratio']:.2f} max_dd={results['max_drawdown']:.2%}"})
                if fitness > best_value:
                    best_value = fitness
                    best_genome = genome
                    best_agent = agent
                    queue.put({'type':'best','which':'synth','genome': asdict(genome), 'agent_q_table': agent.q_table, 'best_value': best_value})
                    save_learning_entry(symbol, risk_mode_name, best_genome, best_agent.q_table)
            if stop_event.is_set():
                break
            population = evolve_population(population, fitnesses, sim_results)
            gen += 1
            time.sleep(0.1)  # Небольшая пауза, чтобы не перегружать
        queue.put({'type':'done','which':'synth'})
    except Exception as e:
        logging.getLogger('errors').error(f'Training (synth) error: {e}')
        queue.put({'type':'log','text': f'Training (synth) error: {e}'})
        queue.put({'type':'done','which':'synth'})

def training_worker_hist(symbol, population_size, train_balance, reward_mode, risk_mode_name, agent_q_table, queue, stop_event):
    try:
        prices = load_price_history_fast(symbol)
        if prices is None or len(prices) == 0:
            queue.put({'type':'log','text': f'История для {symbol} не найдена в child process'})
            queue.put({'type':'done','which':'hist'})
            return
        population = [Genome.random_genome(risk_mode_name) for _ in range(population_size)]
        gen = 0
        best_value = float("-inf")
        best_genome = None
        best_agent = None
        while not stop_event.is_set():
            fitnesses = []
            sim_results = []
            for i, genome in enumerate(population):
                if stop_event.is_set():
                    break
                agent = QAgent(genome.alpha, genome.gamma, genome.epsilon)
                results = simulate_strategy_q(genome, prices, start_balance=train_balance, agent=agent, reward_mode=reward_mode, risk_mode=risk_mode_name)
                fitness = results['final_equity'] - train_balance * results['max_drawdown']
                fitnesses.append(fitness)
                sim_results.append(results)
                queue.put({'type':'log','text': f"[hist-{symbol}] gen={gen} pop={i} fit={fitness:.2f} eq={results['final_equity']:.2f} win_rate={results['win_rate']:.2%} sharpe={results['sharpe_ratio']:.2f} max_dd={results['max_drawdown']:.2%}"})
                if fitness > best_value:
                    best_value = fitness
                    best_genome = genome
                    best_agent = agent
                    queue.put({'type':'best','which':'hist','genome': asdict(genome), 'agent_q_table': agent.q_table, 'best_value': best_value})
                    save_learning_entry(symbol, risk_mode_name, best_genome, best_agent.q_table)
            if stop_event.is_set():
                break
            population = evolve_population(population, fitnesses, sim_results)
            gen += 1
            time.sleep(0.1)
        queue.put({'type':'done','which':'hist'})
    except Exception as e:
        logging.getLogger('errors').error(f'Training (hist) error: {e}')
        queue.put({'type':'log','text': f'Training (hist) error: {e}'})
        queue.put({'type':'done','which':'hist'})

# Helper functions for training (UNCHANGED)
def generate_ton_prices(n_steps=200, start_price=2.0, volatility=0.02):
    prices = np.empty(n_steps)
    prices[0] = start_price
    for t in range(1, n_steps):
        shock = np.random.normal(0, volatility)
        prices[t] = max(0.01, prices[t - 1] * (1 + shock))
    return prices

def load_price_history_fast(symbol):
    fname = f"{symbol.lower().replace('usdt','')}_prices_history.json"
    if os.path.exists(fname):
        with open(fname) as f:
            prices = json.load(f)
        prices = [p for p in prices if not np.isnan(p) and p > 0]
        return np.array(prices)
    return None

# -----------------------
# Module Connections (Dependencies/Imports for other files)
# -----------------------
# This is the AI core. Other files import: Genome, QAgent, simulate_strategy_q, evolve_population, training_worker_synth/hist, save/load_learning_entry.
# For training: Import multiprocessing, queue, event.
# Logs to training.log. Errors to errors.log.
# Future: Add more indicators if needed.