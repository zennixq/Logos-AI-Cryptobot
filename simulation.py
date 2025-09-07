import json
import os
import time
import random
import numpy as np
import threading
import tkinter as tk
import logging

# Imports from other modules
from ai_core import simulate_strategy_q, load_learning_entry, generate_ton_prices, load_price_history_fast
from api_handler import get_instrument_info, get_market_price  # If needed for realism

# Setup logging for simulation
sim_logger = logging.getLogger('simulation')
fh = logging.FileHandler('simulation.log')
fh.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)
sim_logger.addHandler(fh)

def generate_randomized_prices(symbol, n_steps=200):
    """From original, with randomization."""
    fname = f"{symbol.lower().replace('usdt','')}_prices_history.json"
    if not os.path.exists(fname):
        return generate_ton_prices(n_steps, start_price=random.uniform(0.5, 1000), volatility=0.08)
    with open(fname) as f:
        prices = json.load(f)
    if len(prices) < n_steps:
        n_steps = len(prices)
    start_index = random.randint(0, max(0, len(prices) - n_steps))
    selected = prices[start_index:start_index + n_steps]
    noise = np.random.normal(0, 0.08, len(selected))
    randomized = np.array(selected) * (1 + noise)
    randomized = np.clip(randomized, 0.01, None)
    return randomized

def run_simulation(app, symbol, balance, n_steps, accel, risk_mode_name, train_balance=None):
    """Run simulation using best strategy from learning.json. Uses train_balance if provided."""
    balance = train_balance or balance  # Prefer train_balance for accuracy
    genome, agent = load_learning_entry(symbol, risk_mode_name)
    if genome is None or agent is None:
        # Fallback to random if no learned strategy
        from ai_core import Genome
        genome = Genome.random_genome(risk_mode_name)
        agent = None  # Will create new in simulate
        sim_logger.warning(f"No learned strategy for {symbol}_{risk_mode_name}, using random")
    
    prices = generate_randomized_prices(symbol, n_steps=n_steps)
    if len(prices) < n_steps:
        app.append_log(app.log_train_display, f"Недостаточно данных для симуляции {symbol}.")
        return
    results = simulate_strategy_q(genome, prices, start_balance=balance, agent=agent, reward_mode="equity", risk_mode=risk_mode_name)
    equity_curve = results.get('equity_curve', [])
    final_balance = results.get('final_equity', balance)
    steps = len(equity_curve) - 1
    delay = 24 / accel if accel > 0 else 1.0  # sec per step
    for i in range(1, len(equity_curve)):
        app.draw_equity_curve(equity_curve[:i])  # Call GUI method
        time.sleep(delay)
    change_pct = (final_balance - balance) / balance * 100
    app.append_log(app.log_train_display, f"Симуляция для {symbol} завершена. Сделок: {steps}, Баланс: {final_balance:.2f} USDT, Изменение: {change_pct:.2f}%, Win Rate: {results['win_rate']:.2%}, Sharpe: {results['sharpe_ratio']:.2f}, Max DD: {results['max_drawdown']:.2%}")
    app.add_simulation_result(steps, final_balance, change_pct)
    sim_logger.info(f"Simulation complete for {symbol}: final {final_balance}, change {change_pct}%")

# GUI integration methods (to be called from gui.py)
def draw_equity_curve(app, equity_curve):
    app.sim_canvas.delete("all")
    if not equity_curve:
        return
    w = app.sim_canvas.winfo_width()
    h = app.sim_canvas.winfo_height()
    margin = 40
    max_val = max(100.0, max(equity_curve) * 1.05)
    min_val = min(0.0, min(equity_curve) * 0.95)
    length = len(equity_curve)
    max_steps = 50
    app.sim_canvas.create_line(margin, h - margin, w - margin, h - margin)
    app.sim_canvas.create_line(margin, margin, margin, h - margin)
    for i in range(6):
        val = min_val + (max_val - min_val) * i / 5
        y = h - margin - i * (h - 2 * margin) / 5
        app.sim_canvas.create_line(margin - 5, y, margin, y)
        app.sim_canvas.create_text(margin - 10, y, text=f"{val:.0f}", anchor="e")
    step_interval = max_steps / 5
    w_plot = w - 2 * margin
    for i in range(6):
        x = margin + i * w_plot / 5
        app.sim_canvas.create_line(x, h - margin, x, h - margin + 5)
        app.sim_canvas.create_text(x, h - margin + 15, text=f"{i * step_interval}", anchor="n")
    points = []
    max_points = min(length, max_steps)
    for i in range(max_points):
        val = equity_curve[-max_points + i]
        x = margin + i * w_plot / (max_steps - 1) if max_steps > 1 else margin
        y = h - margin - (val - min_val) * (h - 2 * margin) / (max_val - min_val) if max_val != min_val else h/2
        points.extend([x, y])
    if len(points) > 3:
        app.sim_canvas.create_line(points, width=2, fill='red')

def add_simulation_result(app, steps, balance, change_percent):
    app.simulation_results.append((steps, balance, change_percent))
    if len(app.simulation_results) > 10:
        app.simulation_results.pop(0)
    app.sim_results_text.config(state="normal")
    app.sim_results_text.delete("1.0", tk.END)
    for i, (s, b, c) in enumerate(reversed(app.simulation_results), 1):
        app.sim_results_text.insert(tk.END, f"{i}. Сделок: {s}, Баланс: {b:.2f} USDT, Изменение: {c:.2f}%\n")
    app.sim_results_text.config(state="disabled")

# -----------------------
# Module Connections
# -----------------------
# Imports: ai_core (simulate, load_learning, price helpers), api_handler (if needed).
# Used by: gui.py (start_simulation calls run_simulation).
# Logs to simulation.log. Errors to errors.log.
# Future: Integrate more price realism from API.