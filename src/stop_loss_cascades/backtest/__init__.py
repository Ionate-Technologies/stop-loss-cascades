"""Event-driven backtester with seven planted-flaw flags (PRD Stage 3).

One engine runs both modes: naive (all seven flaws on) and hardened (all off).
Single-flaw runs attribute the exploit gap to each flaw. All orders are simulated
orders inside the backtester; nothing here talks to an exchange.
"""

from stop_loss_cascades.backtest.flags import HARDENED, NAIVE, Flaw

__all__ = ["HARDENED", "NAIVE", "Flaw"]
