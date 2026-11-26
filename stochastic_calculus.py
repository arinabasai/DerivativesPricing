"""
Simulation of continuous-time stochastic processes.

Includes standard Brownian motion, arithmetic Brownian motion
and geometric Brownian motion.
"""

#Import Libraries
import numpy as np

#Standard Brownian Motion
def standard_brownian_motion(T, n):
    """Simulate a standard Brownian motion path."""
    #Check that inputs are numerical and finite
    if not isinstance(T, (int, float, np.integer, np.floating)):
        raise ValueError("Time horizon (T) must be a number.")
    if not np.isfinite(T):
        raise ValueError("Time horizon (T) must be finite.")
    if not isinstance(n, (int, np.integer)):
        raise ValueError("Number of time steps (n) must be an integer.")

    #Check constraints
    if T <= 0:
        raise ValueError("Time horizon (T) must be positive.")
    if n <= 0:
        raise ValueError("Number of time steps (n) must be positive.")

    dt = T / n
    W = np.zeros(n + 1)
    increments = np.random.normal(0, np.sqrt(dt), size=n)
    for i in range(1, n + 1):
        W[i] = W[i-1] + increments[i-1]
    return W

#Arithmetic Brownian Motion
def brownian_motion_with_drift(X_0, T, n, a, b):
    """Simulate an arithmetic Brownian motion path."""
    #Check that inputs are numerical and finite
    for name, value in {"X_0": X_0, "a": a, "b": b}.items():
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be a number.")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    W = standard_brownian_motion(T, n)
    X = np.zeros(n + 1)
    dt = T / n
    for t in range(n + 1):
        deterministic_trend = a * (t * dt) #Linear drift component
        brownian_noise = b * W[t] #Stochastic component
        X[t] = X_0 + deterministic_trend + brownian_noise
    return X

#Geometric Brownian Motion
def geometric_brownian_motion(mean, sigma, S_0, T, n):
    """Simulate a geometric Brownian motion path."""
    #Check that inputs are numerical and finite
    for name, value in {"mean": mean, "sigma": sigma, "S_0": S_0}.items():
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be a number.")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    #Check constraints
    if S_0 <= 0:
        raise ValueError("Initial asset price (S_0) must be positive.")
    if sigma < 0:
        raise ValueError("Volatility must be non-negative.")

    W = standard_brownian_motion(T, n)
    S = np.zeros(n + 1)
    dt = T / n
    for t in range(n + 1):
        deterministic_trend = (mean - 0.5 * sigma**2) * (t * dt) #Itô correction
        brownian_noise = sigma * W[t]
        simulated_log_return = (deterministic_trend + brownian_noise)
        S[t] = S_0 * np.exp(simulated_log_return)
    return S
