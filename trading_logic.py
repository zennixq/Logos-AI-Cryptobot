import json
import os
import time
import random
import numpy as np
from collections import deque
import logging
from decimal import Decimal, ROUND_FLOOR
import threading

# Imports from other modules
from ai_core import Genome, QAgent, load_learning_entry, calculate_rsi, calculate_sma
from api_handler import (load_config, save_config, fetch_balance, get_position, get_instrument_info,
                         get_market_price, safe_place_order, set_leverage)

# Setup logging for trading
trading_logger = logging.getLogger('trading')
fh = logging.FileHandler('trading.log')
fh.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)
trading_logger.addHandler(fh)

CONFIG_FILE = "config.json"

def save_symbol_config(symbol, settings):
    """Save per-symbol trading settings to config.json."""
    cfg = load_config()
    if 'symbols' not in cfg:
        cfg['symbols'] = {}
    cfg['symbols'][symbol] = settings
    save_config(cfg)
    trading_logger.info(f"Saved config for {symbol} to config.json")

def load_symbol_config(symbol):
    """Load per-symbol trading settings from config.json."""
    cfg = load_config()
    return cfg.get('symbols', {}).get(symbol, {})

# -----------------------
# Trading Loop (Adapted from original, uses real USDT balance)
# -----------------------
def trading_loop(app, symbol, genome, agent, api_key, api_secret, base_url, disable_dd_limit, risk_mode_name):
    """Main trading loop. Uses loaded genome/agent from learning.json."""
    info = get_instrument_info(symbol, base_url=base_url)
    min_qty = info['min_qty']
    qty_step = info['qty_step']
    max_qty = info['max_qty']
    min_notional = info['min_notional']
    min_price = info['min_price']
    max_price = info['max_price']
    tick_size = info['tick_size']
    tick_d = Decimal(str(tick_size))
    leverage_map = {'turtle': 5, 'balanced': 10, 'berserk': 50}
    leverage = leverage_map.get(risk_mode_name, 10)
    set_lev_res = set_leverage(api_key, api_secret, base_url, symbol, leverage)
    trading_logger.info(f"Set leverage to {leverage}x: {set_lev_res}")
    
    # Save leverage to config
    save_symbol_config(symbol, {"leverage": leverage})
    
    position_qty = 0.0
    avg_cost = 0.0
    last_trade_time = time.time() - 3600
    last_trade_time_ref = [last_trade_time]
    peak_equity = 0.0
    prev_equity = 0.0
    price_history = deque(maxlen=max(genome.rsi_period, genome.sma_period) + 1)
    daily_start_equity = 0.0
    daily_start_time = time.time()
    stop_loss_triggered = 0
    take_profit_triggered = 0
    safe_mode = False
    initial_equity = 0.0

    while app.trading_running:
        now = time.time()
        if now - last_trade_time_ref[0] < genome.cooldown_steps:
            time.sleep(1)
            continue
        position_qty, avg_cost = get_position(api_key, api_secret, base_url, symbol)
        price = get_market_price(base_url, symbol)
        if price <= 0:
            trading_logger.error("Ошибка получения цены")
            time.sleep(5)
            continue
        if price > max_price or price < min_price:
            trading_logger.info(f"Skip action: price {price} out of range [{min_price}, {max_price}]")
            time.sleep(1)
            continue
        price_history.append(price)
        balances = fetch_balance(api_key, api_secret, base_url)
        cash = next((float(b['available']) for b in balances if b['coin'] == 'USDT'), 0.0)  # Real USDT balance
        equity = cash + position_qty * price
        if initial_equity == 0.0:
            initial_equity = equity
        if daily_start_equity == 0.0:
            daily_start_equity = equity
            daily_start_time = now
        peak_equity = max(peak_equity, equity)
        drawdown_ratio = (peak_equity - equity) / max(peak_equity, 1e-9)
        position_ratio = position_qty * price / max(equity, 1e-9)

        if now - daily_start_time >= 86400:
            daily_change = (equity - daily_start_equity) / daily_start_equity if daily_start_equity > 0 else 0
            if daily_change < -genome.daily_loss_limit_pct:
                safe_mode = handle_limit_breach(app, "Дневной лимит убытков достигнут", symbol, position_qty, price, last_trade_time_ref, api_key, api_secret, base_url)
                daily_start_equity = equity
                daily_start_time = now
                peak_equity = equity
            if daily_change > genome.daily_profit_target_pct:
                safe_mode = handle_limit_breach(app, "Дневная цель прибыли достигнута", symbol, position_qty, price, last_trade_time_ref, api_key, api_secret, base_url)
                daily_start_equity = equity
                daily_start_time = now
                peak_equity = equity

        if not disable_dd_limit and drawdown_ratio > genome.trailing_dd_limit_pct:
            safe_mode = handle_limit_breach(app, "Лимит просадки достигнут", symbol, position_qty, price, last_trade_time_ref, api_key, api_secret, base_url)
            peak_equity = equity

        rsi = calculate_rsi(list(price_history), genome.rsi_period)
        sma = calculate_sma(list(price_history), genome.sma_period)
        sma_signal = price - sma
        returns = np.diff(list(price_history)) / np.array(list(price_history)[:-1]) if len(price_history) > 1 else np.array([0.0])
        volatility = float(np.std(returns)) if len(returns) > 0 else 0.0
        upnl = (price - avg_cost) * position_qty / max(equity, 1e-9) if position_qty > 0 else 0.0

        state = agent.discretize_state(position_ratio, volatility, drawdown_ratio, upnl, rsi, sma_signal)
        action = agent.choose_action(state)
        if safe_mode and action == 'buy':
            action = 'hold'

        is_close_all = False
        if position_qty > 0:
            price_change = (price - avg_cost) / avg_cost if avg_cost > 0 else 0.0
            if price_change <= -genome.stop_loss_pct:
                action = 'sell'
                is_close_all = True
                stop_loss_triggered += 1
                app.append_log(app.log_trade_display, f"Stop-loss triggered at {price:.2f}")
            elif price_change >= genome.take_profit_pct:
                action = 'sell'
                is_close_all = True
                take_profit_triggered += 1
                app.append_log(app.log_trade_display, f"Take-profit triggered at {price:.2f}")

        reward = 0.0
        if prev_equity > 0:
            delta_equity = equity - prev_equity
            reward += delta_equity / max(app.sim_balance.get(), 1e-9)
        if action in ["buy", "sell"]:
            reward -= 0.001
        if action == "hold" and len(price_history) > 1 and price > list(price_history)[-2]:
            reward += 0.001
        if action == "hold" and position_qty == 0:
            reward -= 0.0005
        if action == "buy" and rsi < 30:
            reward += 0.002
        if action == "sell" and rsi > 70:
            reward += 0.002
        if action == "buy" and sma_signal > 0:
            reward += 0.0015
        if action == "sell" and sma_signal < 0:
            reward += 0.0015

        effective_min_qty = max(min_qty, min_notional / price if price > 0 else min_qty)

        if action == 'buy' and position_ratio < genome.max_exposure_pct and not safe_mode:
            reduce_only = (position_qty < 0)
            frac = genome.buy_frac
            if equity < initial_equity * 0.5:
                frac *= 0.5
            spend = max(0.0, min(cash, equity * frac))  # Limited by real cash USDT
            if spend < min_notional:
                app.append_log(app.log_trade_display, f"[BUY] Skipped: spend {spend} below min_notional {min_notional}")
                action = 'hold'
                continue
            desired_qty = spend / price if price > 0 else 0.0
            desired_qty = min(desired_qty, max_qty)

            if desired_qty < effective_min_qty and not reduce_only:
                min_spend_needed = price * effective_min_qty
                if cash >= min_spend_needed:
                    desired_qty = effective_min_qty
                    app.append_log(app.log_trade_display, f"[BUY] Adjusted to min qty {desired_qty:.6f} since calculated was too small")

            if desired_qty >= effective_min_qty:
                qty_d = Decimal(str(desired_qty))
                qty_step_d = Decimal(str(qty_step))
                floored = (qty_d / qty_step_d).to_integral_value(rounding=ROUND_FLOOR)
                desired_qty_float = float(qty_step_d * floored)
                if desired_qty_float >= effective_min_qty:
                    res = safe_place_order(api_key, api_secret, base_url, symbol, "Buy", qty=desired_qty_float, order_type="Market", reduce_only=reduce_only)
                    app.append_log(app.log_trade_display, f"[BUY] {symbol} @ {price:.2f} qty={desired_qty_float:.6f} -> {res}")
                    if isinstance(res, dict) and (res.get("retCode")==0 or res.get("result")) or ("Success" in str(res)):
                        position_qty += desired_qty_float
                        avg_cost = ((avg_cost * (position_qty - desired_qty_float)) + price * desired_qty_float) / position_qty if position_qty > 0 else 0
                        last_trade_time_ref[0] = now
                else:
                    app.append_log(app.log_trade_display, f"[BUY] Skipped: qty too small after rounding {desired_qty:.6f}")
            else:
                app.append_log(app.log_trade_display, f"[BUY] Skipped: qty below effective min {desired_qty:.6f} < {effective_min_qty}")

            if reduce_only and abs(position_qty) < effective_min_qty and position_qty < 0:
                close_qty = abs(position_qty)
                qty_d = Decimal(str(close_qty))
                qty_step_d = Decimal(str(qty_step))
                floored = (qty_d / qty_step_d).to_integral_value(rounding=ROUND_FLOOR)
                close_qty_float = float(qty_step_d * floored)
                if close_qty_float > 0:
                    res = safe_place_order(api_key, api_secret, base_url, symbol, "Buy", qty=close_qty_float, order_type="Market", reduce_only=True)
                    app.append_log(app.log_trade_display, f"[BUY CLOSE SMALL] {symbol} @ {price:.2f} qty={close_qty_float:.6f} -> {res}")
                    if isinstance(res, dict) and (res.get("retCode")==0 or res.get("result")) or ("Success" in str(res)):
                        position_qty += close_qty_float  
                        if abs(position_qty) < 1e-8:
                            position_qty = 0.0
                            avg_cost = 0.0
                        last_trade_time_ref[0] = now

        elif action == 'sell' and abs(position_qty) > 0:
            reduce_only = (position_qty > 0)
            frac = 1.0 if is_close_all else genome.sell_frac
            sell_qty_calc = abs(position_qty) * frac
            sell_qty_calc = min(sell_qty_calc, max_qty)
            if sell_qty_calc >= effective_min_qty:
                qty_step_d = Decimal(str(qty_step))
                sell_qty_calc_d = Decimal(str(sell_qty_calc))
                floored = (sell_qty_calc_d / qty_step_d).to_integral_value(rounding=ROUND_FLOOR)
                sell_qty = qty_step_d * floored
                sell_qty_float = float(sell_qty)
                sell_qty_float = min(sell_qty_float, abs(position_qty))
                if sell_qty_float >= effective_min_qty:
                    res = safe_place_order(api_key, api_secret, base_url, symbol, "Sell", qty=sell_qty_float, order_type="Market", reduce_only=reduce_only)
                    app.append_log(app.log_trade_display, f"[SELL] {symbol} @ {price:.2f} qty={sell_qty_float:.6f} -> {res}")
                    if isinstance(res, dict) and (res.get("retCode")==0 or res.get("result")) or ("Success" in str(res)):
                        position_qty -= sell_qty_float if position_qty > 0 else -sell_qty_float  # Fixed sign
                        if abs(position_qty) < 1e-8:
                            position_qty = 0.0
                            avg_cost = 0.0
                        last_trade_time_ref[0] = now
                else:
                    app.append_log(app.log_trade_display, f"[SELL] Skipped: qty too small after rounding {sell_qty_calc:.6f}")
            else:
                if is_close_all or reduce_only:
                    sell_qty_float = abs(position_qty)
                    qty_d = Decimal(str(sell_qty_float))
                    qty_step_d = Decimal(str(qty_step))
                    floored = (qty_d / qty_step_d).to_integral_value(rounding=ROUND_FLOOR)
                    sell_qty_float = float(qty_step_d * floored)
                    if sell_qty_float > 0:
                        res = safe_place_order(api_key, api_secret, base_url, symbol, "Sell", qty=sell_qty_float, order_type="Market", reduce_only=reduce_only)
                        app.append_log(app.log_trade_display, f"[SELL CLOSE SMALL] {symbol} @ {price:.2f} qty={sell_qty_float:.6f} -> {res}")
                        if isinstance(res, dict) and (res.get("retCode")==0 or res.get("result")) or ("Success" in str(res)):
                            position_qty -= sell_qty_float if position_qty > 0 else -sell_qty_float
                            if abs(position_qty) < 1e-8:
                                position_qty = 0.0
                                avg_cost = 0.0
                            last_trade_time_ref[0] = now
                    else:
                        app.append_log(app.log_trade_display, f"[SELL] Skipped: qty below effective min {sell_qty_calc:.6f} < {effective_min_qty}")
        else:
            unreal = (price - avg_cost) * position_qty if position_qty != 0 else 0.0
            app.append_log(app.log_trade_display, f"[HOLD] {symbol} @ {price:.2f} UnrealPnL={unreal:.4f}")

        # Update agent
        rsi_next = calculate_rsi(list(price_history), genome.rsi_period)
        sma_next = calculate_sma(list(price_history), genome.sma_period)
        sma_signal_next = price - sma_next
        volatility_next = volatility
        next_drawdown = drawdown_ratio
        upnl_next = upnl
        next_state = agent.discretize_state(position_ratio, volatility_next, next_drawdown, upnl_next, rsi_next, sma_signal_next)
        agent.update(state, action, reward, next_state)
        agent.decay_epsilon()
        prev_equity = equity
        time.sleep(1)

    trading_logger.info("Трейдинг остановлен (loop завершён)")

def handle_limit_breach(app, reason, symbol, position_qty, price, last_trade_time_ref, api_key, api_secret, base_url):
    app.append_log(app.log_trade_display, f"{reason}, closing positions and entering safe mode")
    if abs(position_qty) > 0:
        side = "Sell" if position_qty > 0 else "Buy"
        res = safe_place_order(api_key, api_secret, base_url, symbol, side, qty=abs(position_qty), order_type="Market", reduce_only=True)
        app.append_log(app.log_trade_display, f"[FORCE CLOSE] {symbol} @ {price:.2f} qty={abs(position_qty):.6f} -> {res}")
    last_trade_time_ref[0] = time.time() + 3600
    return True

# -----------------------
# Module Connections
# -----------------------
# Imports: ai_core (Genome, QAgent, load_learning_entry, helpers), api_handler (all).
# Used by: gui.py (toggle_trading calls this loop).
# Saves per-symbol config (leverage, etc.) to config.json.
# Logs to trading.log. Errors to errors.log.
# Future: Add stop_loss/cooldown settings from GUI.