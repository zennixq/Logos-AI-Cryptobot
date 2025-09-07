import os
import logging
import random
import numpy as np

# Setup global logging (files already in modules, but ensure)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
random.seed(42)
np.random.seed(42)

# Imports
from gui import TraderApp

if __name__ == "__main__":
    # Ensure config exists
    from api_handler import load_config
    if not os.path.exists("config.json"):
        load_config()  # Creates empty
    app = TraderApp()
    app.mainloop()

# -----------------------
# Module Connections
# -----------------------
# Ties all: Starts GUI, which uses others.
# Global: Seeds.
# Files: config.json, learning.json auto-managed.
# Run: python main.py