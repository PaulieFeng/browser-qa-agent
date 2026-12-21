"""Token prices, used to turn a run's token counts into an estimated cost.

USD per 1M tokens, standard (non-batch) rates. Prices change: check the sources and edit
this table. Thinking tokens are billed as output. Models not listed show no cost.

Sources (checked 2026-12-20):
  Gemini: https://aistudio.google.com/docs/pricing
  Claude: https://platform.claude.com/docs/en/about-claude/pricing
"""

PRICES = {
    # model id prefix: (input, output)
    "gemini-3.8-flash": (1.50, 7.50),        # from 2027-01-01 ($0.75 / $3.75 until 2026-12-31)
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "claude-haiku-5-5": (0.10, 0.50),        # prompts up to 100K tokens
    "claude-sonnet-5-5": (2.00, 10.00),
}


def price_for(model):
    for prefix, p in PRICES.items():
        if model and model.startswith(prefix):
            return p
    return None


# Prompt-cache multipliers on the input price (Claude, 5-minute cache):
# writing to the cache costs 1.25x, reading from it 0.1x.
CACHE_WRITE, CACHE_READ = 1.25, 0.10


def total_input(usage):
    """All input tokens the model read, cached or not."""
    return sum(usage.get(k, 0) for k in ("input_tokens", "cache_write_tokens", "cache_read_tokens"))


def estimate_cost(model, usage):
    """Estimated USD for a usage dict, or None when the model's price is unknown."""
    p = price_for(model)
    if p is None or not usage:
        return None
    inp = (usage.get("input_tokens", 0) + CACHE_WRITE * usage.get("cache_write_tokens", 0)
           + CACHE_READ * usage.get("cache_read_tokens", 0))
    return (inp * p[0] + usage.get("output_tokens", 0) * p[1]) / 1_000_000
