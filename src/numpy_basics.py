import numpy as np

# Initialize reproducible random generator
rng = np.random.default_rng(seed=1234)

# Simulate daily returns for 252 trading days across 100 assets
# loc = daily mean return, scale = daily volatility
returns = rng.normal(loc=0.0004, scale=0.015, size=(252, 100))

print(f"Shape: {returns.shape}")
print(f"Default dtype: {returns.dtype} | Memory: {returns.nbytes:,} bytes")

# Downcast to 32-bit float to halve memory footprint
returns_f32 = returns.astype(np.float32)
print(f"Optimized dtype: {returns_f32.dtype} | Memory: {returns_f32.nbytes:,} bytes")