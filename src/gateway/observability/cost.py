"""Token cost model (Task 6).

Private list prices per 1M tokens as (input, output) USD.

OpenAI list prices: https://openai.com/api/pricing (fetched 2026-12-10)
  gpt-4o-mini (0.15, 0.60), gpt-4o (2.50, 10.00) — per PRD section 13.8.
Qwen open-weight list prices: Alibaba Cloud Model Studio, token pay-as-you-go
  deployment, non-thinking mode, Beijing region (fetched 2026-12-10):
  https://help.aliyun.com/zh/model-studio/model-deployment-token
    qwen3-8b               input CNY 0.5/M, output CNY 2/M
    qwen3-4b-instruct-2507 input CNY 0.3/M, output CNY 1.2/M
  CNY->USD at the 7.2727 rate Alibaba's own pages imply (CNY 0.006/1K training
  price == USD 0.000825/1K on
  https://www.alibabacloud.com/help/en/model-studio/model-training-and-deployment-billing).
    qwen3:8b -> (0.0688, 0.2750)   qwen3:4b -> (0.0413, 0.1650)
  Local Ollama serves these models; the prices are the managed-API equivalent
  used to put routing savings in money terms.
"""

PRICES: dict[str, tuple[float, float]] = {
    # per 1M tokens: (input, output)
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "qwen3:4b": (0.0413, 0.1650),
    "qwen3:8b": (0.0688, 0.2750),
}


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Cost in USD; 0.0 for models not in PRICES."""
    if model not in PRICES:
        return 0.0
    price_input, price_output = PRICES[model]
    return (input_tokens * price_input + output_tokens * price_output) / 1_000_000
