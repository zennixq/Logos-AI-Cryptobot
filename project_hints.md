# File: project_hints.md
# Description: Hints for AI assistants editing this project to reduce errors.
# Project Overview: Cryptocurrency trading bot with AI (Q-learning, genetic algo) for strategy optimization.
# - GUI (Tkinter) for control: trading, training (synth/hist), simulation.
# - Risk modes: turtle (conservative), balanced, berserk (aggressive).
# - Persistence: config.json for API/settings, learning.json for learned strategies.
# - Logging: Separate logs for training, trading, simulation, errors.
# Key Rules:
# - load/save_symbol_config are in trading_logic.py, not api_handler.py.
# - Genome overrides from config in trading/simulation for consistency.
# - Methods must be defined before called (e.g., create_widgets in gui.py).
# - Stubs for incomplete methods; ensure indentation.
# - No external installs; use built-in libs.
# - Seeds for reproducibility in main.py.
# Common Errors:
# - Import mismatches: Verify module for functions.
# - Missing methods: Check __init__ calls all defined methods.
# - Tkinter issues: Ensure widgets created in create_widgets.
# - Truncated code: Always provide full files when updating.