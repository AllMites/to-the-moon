"""Point-in-time news loader. See docs/news-coverage.md for usable years."""
from ttm.news.loader import SCHEMA, NewsUnavailable, load_news

__all__ = ["SCHEMA", "NewsUnavailable", "load_news"]
