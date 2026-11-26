"""
Pricing functions for financial derivatives.

Includes analytical Black-Scholes pricing for European options
and discounted expected payoff pricing under the risk-neutral measure.

Interest rates and dividend yields are continuously compounded.
"""

#Import Libraries
import numpy as np
from scipy.stats import norm

#Input Validation Function
def validate_inputs(S, K, r, sigma, time_to_maturity, q, call):
    """Validate scalar inputs for Black-Scholes pricing."""
    #Check that inputs are numerical and finite
    for name, value in {"S": S, "K": K, "r": r, "sigma": sigma, "time_to_maturity": time_to_maturity, "q": q}.items():
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be a number.")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")
    #Check constraints
    if S <= 0:
        raise ValueError("Spot price (S) must be positive.")
    if K <= 0:
        raise ValueError("Strike price (K) must be positive.")
    if sigma <= 0:
        raise ValueError("Volatility must be positive.")
    if time_to_maturity <= 0:
        raise ValueError("Time to maturity must be positive.")
    #Check option type
    if not isinstance(call, (int, np.integer)) or call not in (0, 1):
        raise ValueError("Option type must be 1 (call) or 0 (put).")

#Black-Scholes Pricing
def black_scholes(S, K, r, sigma, time_to_maturity, call = 1, q=0):
    """Calculate the Black-Scholes price of a European call or put."""
    validate_inputs(S, K, r, sigma, time_to_maturity, q, call)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * time_to_maturity) / (sigma * np.sqrt(time_to_maturity))
    d2 = d1 - sigma * np.sqrt(time_to_maturity)
    if call == 1:
        return S * np.exp(-q * time_to_maturity) * norm.cdf(d1) - np.exp(-r * time_to_maturity) * K * norm.cdf(d2)
    else:
        return np.exp(-r * time_to_maturity) * K * norm.cdf(-d2) - S * np.exp(-q * time_to_maturity) * norm.cdf(-d1)

#Risk-Neutral Pricing
def ftap_price(payoffs, r, time_to_maturity):
    """Calculate the discounted expected payoff under the risk-neutral measure."""
    #Check that inputs are numerical and finite
    for name, value in {"r": r, "time_to_maturity": time_to_maturity}.items():
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be a number.")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")
    #Check constraints
    if time_to_maturity < 0:
        raise ValueError("Time to maturity must be non-negative.")
    #Check payoffs
    payoffs = np.asarray(payoffs)
    if payoffs.size == 0:
        raise ValueError("Payoffs must not be empty.")
    if payoffs.dtype.kind not in ("i", "u", "f"):
        raise ValueError("Payoffs must be numerical.")
    if not np.all(np.isfinite(payoffs)):
        raise ValueError("Payoffs must be finite.")

    return np.exp(-r * time_to_maturity) * np.mean(payoffs)