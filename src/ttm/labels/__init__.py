"""Ex-ante-clean outcome labels for decisions (excess return at 1y/10y, after fees)."""
from ttm.labels.outcome import (
    HORIZONS,
    INDEX_SYMBOLS,
    LabelConfig,
    benchmark_returns,
    label_decisions,
    label_pairs,
    stopped_trading_warnings,
)

__all__ = ["HORIZONS", "INDEX_SYMBOLS", "LabelConfig", "benchmark_returns", "label_decisions",
           "label_pairs",
           "stopped_trading_warnings"]
