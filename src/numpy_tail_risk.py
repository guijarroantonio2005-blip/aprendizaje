import numpy as np

rng = np.random.default_rng(seed=1234)
returns = rng.normal(loc=0.0004, scale=0.015, size=(252, 100))

# Filter extreme daily drops greater than 2% (tail risk events)
crash_mask = returns < -0.02
tail_losses = returns[crash_mask]
tail_incidence = (tail_losses.size / returns.size) * 100

print(
    f"Tail events (>2% drop): {tail_losses.size:,} ({tail_incidence:.2f}% of total) | "
    f"Mean tail loss: {tail_losses.mean() * 100:.2f}% | "
    f"Worst drop: {tail_losses.min() * 100:.2f}%"
)
