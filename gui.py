import json
import os
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import multiprocessing as mp
import random
import numpy as np
from collections import deque

# Imports from other modules
from ai_core import (Genome, QAgent, training_worker_synth, training_worker_hist)
from api_handler import (load_config, save_config, fetch_balance, download_bybit_history, download_cryptocompare_history)
from trading_logic import trading_loop
from simulation import run_simulation

# -----------------------
# TraderApp (ОБНОВЛЕНО: train_balance поле, download_history, передача в workers/sim)
# -----------------------
class TraderApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Logos Cryptobot AI Compact")
        self.geometry("500x920")
        if os.path.exists('icon.ico'):
            self.iconbitmap('icon.ico')
        self.cfg = load_config()
        self.api_key = tk.StringVar(value=self.cfg.get('api_key', ''))
        self.api_secret = tk.StringVar(value=self.cfg.get('api_secret', ''))
        self.base_url = tk.StringVar(value=self.cfg.get('base_url', 'https://api-testnet.bybit.com'))
        self.status_connected = tk.BooleanVar(value=False)
        self.selected_symbol = tk.StringVar(value="BTCUSDT")
        self.risk_mode_var = tk.IntVar(value=1)  # 0=turtle,1=balanced,2=berserk
        self.ga_iterations = tk.IntVar(value=10000)  # Игнорируется теперь
        self.sim_balance = tk.DoubleVar(value=50.0)
        self.train_balance = tk.DoubleVar(value=50.0)  # NEW: Виртуальный баланс для обучения
        self.sim_days = tk.IntVar(value=150)
        self.sim_accel = tk.DoubleVar(value=24.0)
        self.reward_mode = "equity"
        self.disable_dd_limit_var = tk.BooleanVar(value=False)

        risk_mode_name = self._risk_mode_name()
        from ai_core import load_learning_entry
        self.genome, self.agent = load_learning_entry(self.selected_symbol.get(), risk_mode_name)
        if self.genome is None:
            from ai_core import Genome
            self.genome = Genome.random_genome(risk_mode_name)
            self.agent = QAgent(self.genome.alpha, self.genome.gamma, self.genome.epsilon)
        self.agent.epsilon = 0.3
        self.training_synth_flag = False
        self.training_hist_flag = False
        self.sim_thread = None
        self.trading_running = False
        self.simulation_results = []
        self.best_synth = 0.0
        self.best_hist = 0.0
        self.price_history = deque(maxlen=6)
        self.prev_equity = 0.0

        self.train_process_synth = None
        self.train_queue_synth = None
        self.train_stop_event_synth = None

        self.train_process_hist = None
        self.train_queue_hist = None
        self.train_stop_event_hist = None

        self.create_widgets()
        self.update_balance()  # Initial balance update

    def _risk_mode_name(self):
        v = self.risk_mode_var.get()
        return {0: "turtle", 1: "balanced", 2: "berserk"}.get(v, "balanced")

    def create_widgets(self):
        notebook = ttk.Notebook(self)
        tab_conn = ttk.Frame(notebook)
        notebook.add(tab_conn, text="Ключи/Подключение")
        labels = ["API Key:", "API Secret:", "Биржа:"]
        varlist = [self.api_key, self.api_secret, self.base_url]
        for i, (lbl, var) in enumerate(zip(labels, varlist)):
            ttk.Label(tab_conn, text=lbl).grid(row=i, column=0, sticky="w", padx=3, pady=2)
            if lbl == "Биржа:":
                ttk.OptionMenu(tab_conn, var, "https://api-testnet.bybit.com", "https://api-testnet.bybit.com", "https://api.bybit.com").grid(row=i, column=1, sticky="ew", padx=3, pady=2)
            else:
                show_char = "*" if "Secret" in lbl else ""
                ttk.Entry(tab_conn, textvariable=var, width=30, show=show_char).grid(row=i, column=1, sticky="ew", padx=3, pady=2)
        self.conn_status = ttk.Label(tab_conn, text="(Отключено)", foreground="red")
        self.conn_status.grid(row=3, column=1, sticky="w", padx=3)
        ttk.Button(tab_conn, text="Проверить подключение", command=self.connect).grid(row=4, column=1, sticky="ew", padx=3, pady=4)
        ttk.Button(tab_conn, text="Сохранить ключ и секрет", command=self.save_keys).grid(row=5, column=1, sticky="ew", padx=3, pady=4)
        tab_conn.grid_columnconfigure(1, weight=1)

        tab_trader = ttk.Frame(notebook)
        notebook.add(tab_trader, text="Трейд")
        ttk.Label(tab_trader, text="Актив:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        ttk.OptionMenu(tab_trader, self.selected_symbol, "BTCUSDT", "BTCUSDT", "ETHUSDT", "XRPUSDT", "APEXUSDT").grid(row=0, column=1, sticky="ew", padx=5, pady=5)

        ttk.Label(tab_trader, text="Режим риска:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
        risk_frame = ttk.Frame(tab_trader)
        risk_frame.grid(row=1, column=1, sticky="ew", padx=5, pady=5)
        risk_scale = ttk.Scale(risk_frame, from_=0, to=2, orient="horizontal", command=self._on_risk_scale_change, variable=self.risk_mode_var)
        risk_scale.pack(fill="x", expand=True)
        label_frame = ttk.Frame(risk_frame)
        label_frame.pack(fill="x")
        ttk.Label(label_frame, text="Черепаха").pack(side="left", anchor="w", padx=2)
        ttk.Label(label_frame, text="Сбалансированный").pack(side="left", expand=True)
        ttk.Label(label_frame, text="Берсерк").pack(side="right", anchor="e", padx=2)

        dl_frame = ttk.Frame(tab_trader)
        dl_frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=5, pady=5)
        ttk.Checkbutton(dl_frame, text="Disable Drawdown Limit", variable=self.disable_dd_limit_var).pack(side="left", padx=4)

        self.trade_btn = ttk.Button(tab_trader, text="Старт трейд", command=self.toggle_trading)
        self.trade_btn.grid(row=3, column=0, columnspan=2, sticky="ew", padx=5, pady=5)
        self.usdt_label = ttk.Label(tab_trader, text="0.00 USDT", font=("Arial", 20, "bold"))
        self.usdt_label.grid(row=4, column=0, columnspan=2, sticky="ew", padx=5, pady=5)

        self.balance_tree = ttk.Treeview(tab_trader, columns=("accountType", "coin", "walletBalance", "available", "equity"), show="headings", height=7)
        for c in ("accountType", "coin", "walletBalance", "available", "equity"):
            self.balance_tree.heading(c, text=c)
            self.balance_tree.column(c, width=80, anchor="center")
        self.balance_tree.grid(row=5, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
        tab_trader.grid_columnconfigure(1, weight=1)
        tab_trader.grid_rowconfigure(5, weight=1)

        tab_ga = ttk.Frame(notebook)
        notebook.add(tab_ga, text="GA_AI")
        ttk.Label(tab_ga, text="Итераций GA (игнорируется, бесконечно до стоп):").pack(pady=(10, 0))
        ttk.Entry(tab_ga, textvariable=self.ga_iterations, width=10).pack(pady=(0, 10))
        # NEW: Поле для виртуального баланса обучения
        ttk.Label(tab_ga, text="Виртуальный баланс USDT для обучения:").pack(pady=(10, 0))
        ttk.Entry(tab_ga, textvariable=self.train_balance, width=10).pack(pady=(0, 10))
        btn_frame = ttk.Frame(tab_ga)
        btn_frame.pack(pady=5)
        ttk.Button(btn_frame, text="Загрузить BTC Историю", command=lambda: self.download_history("BTCUSDT")).grid(row=0, column=0, padx=5)
        ttk.Button(btn_frame, text="Загрузить ETH Историю", command=lambda: self.download_history("ETHUSDT")).grid(row=0, column=1, padx=5)
        ttk.Button(btn_frame, text="Загрузить XRP Историю", command=lambda: self.download_history("XRPUSDT")).grid(row=0, column=2, padx=5)
        ttk.Button(btn_frame, text="Загрузить APEX Историю", command=lambda: self.download_history("APEXUSDT")).grid(row=0, column=3, padx=5)

        train_frame = ttk.Frame(tab_ga)
        train_frame.pack(pady=5)
        self.synth_btn = ttk.Button(train_frame, text="Синтетика (старт)", command=self.toggle_train_synthetic)
        self.synth_btn.grid(row=0, column=0, padx=10)
        self.hist_btn = ttk.Button(train_frame, text="История (старт)", command=self.toggle_train_historic)
        self.hist_btn.grid(row=0, column=1, padx=10)
        self.label_best_res = ttk.Label(tab_ga, text=f"Best synthetic: {self.best_synth} | Best history: {self.best_hist}")
        self.label_best_res.pack()

        tab_logs = ttk.Frame(notebook)
        notebook.add(tab_logs, text="Логи")
        ttk.Label(tab_logs, text="Лог обучения:").pack(anchor="w", padx=5, pady=(5, 0))
        self.log_train_display = scrolledtext.ScrolledText(tab_logs, height=10)
        self.log_train_display.pack(fill="both", expand=True, padx=5, pady=5)
        ttk.Label(tab_logs, text="Лог трейда:").pack(anchor="w", padx=5, pady=(5, 0))
        self.log_trade_display = scrolledtext.ScrolledText(tab_logs, height=10)
        self.log_trade_display.pack(fill="both", expand=True, padx=5, pady=5)

        tab_sim = ttk.Frame(notebook)
        notebook.add(tab_sim, text="Симуляция")
        ttk.Label(tab_sim, text="Выберите монету:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        ttk.OptionMenu(tab_sim, self.selected_symbol, "BTCUSDT", "BTCUSDT", "ETHUSDT", "XRPUSDT", "APEXUSDT").grid(row=0, column=1, sticky="ew", padx=5, pady=5)
        ttk.Label(tab_sim, text="Стартовый баланс USDT:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
        ttk.Entry(tab_sim, textvariable=self.sim_balance).grid(row=1, column=1, sticky="ew", padx=5, pady=5)
        ttk.Label(tab_sim, text="Simulation Days:").grid(row=2, column=0, sticky="w", padx=5, pady=5)
        ttk.Entry(tab_sim, textvariable=self.sim_days).grid(row=2, column=1, sticky="ew", padx=5, pady=5)
        ttk.Label(tab_sim, text="Acceleration (sim hours per real sec):").grid(row=3, column=0, sticky="w", padx=5, pady=5)
        ttk.Entry(tab_sim, textvariable=self.sim_accel).grid(row=3, column=1, sticky="ew", padx=5, pady=5)
        ttk.Button(tab_sim, text="Запустить симуляцию", command=self.start_simulation).grid(row=4, column=0, columnspan=2, pady=10)
        self.sim_canvas = tk.Canvas(tab_sim, bg="white", height=300)
        self.sim_canvas.grid(row=5, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
        tab_sim.grid_columnconfigure(1, weight=1)
        tab_sim.grid_rowconfigure(5, weight=1)
        ttk.Label(tab_sim, text="Последние 10 результатов симуляций:").grid(row=6, column=0, columnspan=2, sticky="w", padx=5)
        self.sim_results_text = tk.Text(tab_sim, height=8, width=58, state="disabled")
        self.sim_results_text.grid(row=7, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
        tab_sim.grid_rowconfigure(7, weight=0)

        notebook.pack(expand=True, fill="both")

    def _on_risk_scale_change(self, _=None):
        v = int(round(self.risk_mode_var.get()))
        self.risk_mode_var.set(v)
        # Reload genome/agent on risk change
        from ai_core import load_learning_entry
        risk_mode_name = self._risk_mode_name()
        self.genome, self.agent = load_learning_entry(self.selected_symbol.get(), risk_mode_name)
        if self.genome is None:
            from ai_core import Genome
            self.genome = Genome.random_genome(risk_mode_name)
            self.agent = QAgent(self.genome.alpha, self.genome.gamma, self.genome.epsilon)

    def append_log(self, widget, text):
        widget.insert(tk.END, text + "\n")
        widget.see(tk.END)

    def connect(self):
        self.append_log(self.log_train_display, "Проверка подключения…")
        rows = fetch_balance(self.api_key.get(), self.api_secret.get(), self.base_url.get())
        if isinstance(rows, list) and len(rows) > 0:
            self.conn_status.config(text="(Подключено)", foreground="green")
            self.status_connected.set(True)
            self.append_log(self.log_train_display, "Подключение успешно.")
        else:
            self.conn_status.config(text="(Отключено)", foreground="red")
            self.status_connected.set(False)
            self.append_log(self.log_train_display, "Ошибка подключения.")

    def save_keys(self):
        self.cfg['api_key'] = self.api_key.get()
        self.cfg['api_secret'] = self.api_secret.get()
        self.cfg['base_url'] = self.base_url.get()
        save_config(self.cfg)
        messagebox.showinfo("Info", "Ключи сохранены")

    def update_balance(self):
        rows = fetch_balance(self.api_key.get(), self.api_secret.get(), self.base_url.get())
        self.balance_tree.delete(*self.balance_tree.get_children())
        for r in rows:
            self.balance_tree.insert("", "end", values=(r.get("accountType", ""), r.get("coin", ""), r.get("walletBalance", ""), r.get("available", ""), r.get("equity", "")))
        usdt = next((float(b['available']) for b in rows if b['coin'] == 'USDT'), 0.0)
        self.usdt_label.config(text=f"{usdt:.2f} USDT")
        self.after(5000, self.update_balance)

    def toggle_trading(self):
        if self.trading_running:
            self.trading_running = False
            self.trade_btn.config(text="Старт трейд")
            self.append_log(self.log_trade_display, "Трейдинг остановлен")
        else:
            if not self.status_connected.get():
                messagebox.showerror("Error", "Подключитесь к бирже")
                return
            self.trading_running = True
            self.trade_btn.config(text="Стоп трейд")
            self.append_log(self.log_trade_display, "Трейдинг запущен")
            self.update_balance()
            # Load fresh genome/agent
            from ai_core import load_learning_entry
            risk_mode_name = self._risk_mode_name()
            self.genome, self.agent = load_learning_entry(self.selected_symbol.get(), risk_mode_name)
            if self.genome is None:
                from ai_core import Genome
                self.genome = Genome.random_genome(risk_mode_name)
                self.agent = QAgent(self.genome.alpha, self.genome.gamma, self.genome.epsilon)
            threading.Thread(target=trading_loop, args=(self, self.selected_symbol.get(), self.genome, self.agent, self.api_key.get(), self.api_secret.get(), self.base_url.get(), self.disable_dd_limit_var.get(), risk_mode_name), daemon=True).start()

    def toggle_train_synthetic(self):
        if self.training_synth_flag:
            self.training_synth_flag = False
            self.synth_btn.config(text="Синтетика (старт)")
            if self.train_stop_event_synth is not None:
                try:
                    self.train_stop_event_synth.set()
                except Exception:
                    pass
            try:
                if self.train_process_synth is not None:
                    self.train_process_synth.join(timeout=1)
                    if self.train_process_synth.is_alive():
                        self.train_process_synth.terminate()
            except Exception:
                pass
            self.append_log(self.log_train_display, "Обучение на синтетике остановлено")
        else:
            self.training_synth_flag = True
            self.synth_btn.config(text="Синтетика (стоп)")
            self.append_log(self.log_train_display, "Обучение на синтетике запущено (бесконечно до стоп)")
            ctx = mp.get_context()
            self.train_queue_synth = ctx.Queue()
            self.train_stop_event_synth = ctx.Event()
            population_size = 12
            risk_mode_name = self._risk_mode_name()
            args = (population_size, self.train_balance.get(), self.reward_mode, risk_mode_name, self.agent.q_table, self.train_queue_synth, self.train_stop_event_synth, self.selected_symbol.get())
            from ai_core import training_worker_synth
            self.train_process_synth = ctx.Process(target=training_worker_synth, args=args)
            self.train_process_synth.start()
            self.after(500, self.poll_train_queues)

    def toggle_train_historic(self):
        if self.training_hist_flag:
            self.training_hist_flag = False
            self.hist_btn.config(text="История (старт)")
            if self.train_stop_event_hist is not None:
                try:
                    self.train_stop_event_hist.set()
                except Exception:
                    pass
            try:
                if self.train_process_hist is not None:
                    self.train_process_hist.join(timeout=1)
                    if self.train_process_hist.is_alive():
                        self.train_process_hist.terminate()
            except Exception:
                pass
            self.append_log(self.log_train_display, "Обучение на истории остановлено")
        else:
            self.training_hist_flag = True
            self.hist_btn.config(text="История (стоп)")
            self.append_log(self.log_train_display, "Обучение на истории запущено (бесконечно до стоп)")
            ctx = mp.get_context()
            self.train_queue_hist = ctx.Queue()
            self.train_stop_event_hist = ctx.Event()
            population_size = 12
            risk_mode_name = self._risk_mode_name()
            symbol = self.selected_symbol.get()
            args = (symbol, population_size, self.train_balance.get(), self.reward_mode, risk_mode_name, self.agent.q_table, self.train_queue_hist, self.train_stop_event_hist)
            from ai_core import training_worker_hist
            self.train_process_hist = ctx.Process(target=training_worker_hist, args=args)
            self.train_process_hist.start()
            self.after(500, self.poll_train_queues)

    def poll_train_queues(self):
        updated = False
        if getattr(self, 'train_queue_synth', None) is not None:
            try:
                while True:
                    msg = self.train_queue_synth.get_nowait()
                    updated = True
                    if msg.get('type') == 'log':
                        self.append_log(self.log_train_display, msg.get('text', ''))
                    elif msg.get('type') == 'best' and msg.get('which') == 'synth':
                        self.best_synth = msg.get('best_value', self.best_synth)
                        self.label_best_res.config(text=f"Best synthetic: {self.best_synth:.2f} | Best history: {self.best_hist:.2f}")
                    elif msg.get('type') == 'done' and msg.get('which') == 'synth':
                        self.training_synth_flag = False
                        self.synth_btn.config(text="Синтетика (старт)")
                        self.append_log(self.log_train_display, "Обучение на синтетике завершено")
            except Exception:
                pass
        if getattr(self, 'train_queue_hist', None) is not None:
            try:
                while True:
                    msg = self.train_queue_hist.get_nowait()
                    updated = True
                    if msg.get('type') == 'log':
                        self.append_log(self.log_train_display, msg.get('text', ''))
                    elif msg.get('type') == 'best' and msg.get('which') == 'hist':
                        self.best_hist = msg.get('best_value', self.best_hist)
                        self.label_best_res.config(text=f"Best synthetic: {self.best_synth:.2f} | Best history: {self.best_hist:.2f}")
                    elif msg.get('type') == 'done' and msg.get('which') == 'hist':
                        self.training_hist_flag = False
                        self.hist_btn.config(text="История (старт)")
                        self.append_log(self.log_train_display, "Обучение на истории завершено")
            except Exception:
                pass

        if self.training_synth_flag or self.training_hist_flag:
            self.after(500, self.poll_train_queues)
        elif updated:
            self.after(1000, self.poll_train_queues)

    # NEW: Реализация download_history
    def download_history(self, symbol):
        def worker():
            self.append_log(self.log_train_display, f"Скачивание истории для {symbol}...")
            if symbol in ["BTCUSDT", "ETHUSDT", "XRPUSDT"]:
                data = download_bybit_history(symbol, self.base_url.get())
            else:  # APEXUSDT
                data = download_cryptocompare_history(symbol)
            if data:
                self.append_log(self.log_train_display, f"История {symbol} загружена, {len(data)} точек.")
            else:
                self.append_log(self.log_train_display, f"Ошибка загрузки истории {symbol}.")
        threading.Thread(target=worker, daemon=True).start()

    def start_simulation(self):
        if self.sim_thread and self.sim_thread.is_alive():
            messagebox.showinfo("Info", "Симуляция уже запущена")
            return
        self.sim_thread = threading.Thread(target=run_simulation, args=(self, self.selected_symbol.get(), self.sim_balance.get(), self.sim_days.get(), self.sim_accel.get(), self._risk_mode_name(), self.train_balance.get()), daemon=True)
        self.sim_thread.start()

    # Methods for simulation (called from simulation.py)
    def draw_equity_curve(self, equity_curve):
        from simulation import draw_equity_curve
        draw_equity_curve(self, equity_curve)

    def add_simulation_result(self, steps, balance, change_percent):
        from simulation import add_simulation_result
        add_simulation_result(self, steps, balance, change_percent)

# Future: Add fields for stop_loss_pct, cooldown_steps, etc., in create_widgets and load into genome.

# -----------------------
# Module Connections
# -----------------------
# Imports: All other modules.
# This is the UI. Run via main.py.
# Logs via append_log (to displays; files handled in modules).
# Future: More settings (stop_loss, cooldowns) to override genome.