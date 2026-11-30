"""Long-only archetype investors implementing `ttm.contracts.Policy`."""
from ttm.archetypes.buyhold import BuyAndHold, BuyHoldParams
from ttm.archetypes.dca import DCAParams, DollarCostAverager
from ttm.archetypes.disposition import DispositionParams, DispositionSeller
from ttm.archetypes.momentum import MomentumChaser, MomentumParams
from ttm.archetypes.news import NewsParams, NewsReactor, NewsSignal

# name -> (params class, policy class). NewsReactor also needs a news_signal callable.
ARCHETYPES = {
    "momentum": (MomentumParams, MomentumChaser),
    "disposition": (DispositionParams, DispositionSeller),
    "dca": (DCAParams, DollarCostAverager),
    "buyhold": (BuyHoldParams, BuyAndHold),
    "news": (NewsParams, NewsReactor),
}

__all__ = [
    "ARCHETYPES", "BuyAndHold", "BuyHoldParams", "DCAParams", "DispositionParams",
    "DispositionSeller", "DollarCostAverager", "MomentumChaser", "MomentumParams",
    "NewsParams", "NewsReactor", "NewsSignal",
]
