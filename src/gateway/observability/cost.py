"""Token cost model (Task 6).

Private list prices per 1M tokens as (input, output) USD.

OpenAI list prices: https://openai.com/api/pricing (fetched 2026-12-10)
  gpt-4o-mini (0.15, 0.60), gpt-4o (2.50, 10.00) — per PRD section 13.8.
Qwen open-weight list prices via third-party aggregator
  (Alibaba Model Studio publisher), fetched 2026-12-10:
  qwen3:4b (0.42, 0.84) — https://trustedrouter.com/models/qwen/qwen3-4b
  qwen3:8b (0.0633, 0.0633) — https://trustedrouter.com/models/qwen/qwen3-8b
"""

PRICES: dict[str, tuple[float, float]] = {
    # per 1M tokens: (input, output)
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "qwen3:4b": (0.42, 0.84),
    "qwen3:8b": (0.0633, 0.0633),
}


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Cost in USD; 0.0 for models not in PRICES."""
    if model not in PRICES:
        return 0.0
    price_input, price_output = PRICES[model]
    return (input_tokens * price_input + output_tokens * price_output) / 1_000_000
