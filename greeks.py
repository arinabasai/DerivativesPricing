"""
Analytical Black-Scholes Greeks for European options.

The model assumes constant volatility, a constant risk-free interest rate,
and a constant continuous dividend yield.

Theta is expressed as sensitivity to calendar time.
"""

#Import Libraries
import numpy as np
from scipy.stats import norm

#Input Validation Function
def validate_inputs(S, K, r, sigma, time_to_maturity, q, call = None):
    """Validate scalar inputs for the Black-Scholes Greeks."""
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
        raise ValueError("Volatility must be positive for analytical Greeks implemented here.")
    if time_to_maturity <= 0:
        raise ValueError("Time to maturity must be positive for the analytical Greeks implemented here.")
    #Check option type when applicable
    if call is not None and (
        not isinstance(call, (int, np.integer)) or call not in (0, 1)
    ):
        raise ValueError("Option type must be 1 (call) or 0 (put).")

#Delta
def get_delta(S, K, r, sigma, time_to_maturity, q, call):
    """Calculate the Black-Scholes delta of a European call or put."""
    validate_inputs(S, K, r, sigma, time_to_maturity, q, call)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * time_to_maturity) / (sigma * np.sqrt(time_to_maturity))
    if call == 1:
        delta = np.exp(-q * time_to_maturity) * norm.cdf(d1)
    else:
        delta = np.exp(-q * time_to_maturity) * (norm.cdf(d1) - 1)
    return delta

#Gamma
def get_gamma(S, K, r, sigma, time_to_maturity, q):
    """Calculate the Black-Scholes gamma of a European option."""
    validate_inputs(S, K, r, sigma, time_to_maturity, q)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * time_to_maturity) / (sigma * np.sqrt(time_to_maturity))
    gamma = (np.exp(-q * time_to_maturity) * norm.pdf(d1) / (S * sigma * np.sqrt(time_to_maturity)))
    return gamma

#Vega
def get_vega(S, K, r, sigma, time_to_maturity, q):
    """Calculate the Black-Scholes vega of a European option."""
    validate_inputs(S, K, r, sigma, time_to_maturity, q)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * time_to_maturity) / (sigma * np.sqrt(time_to_maturity))
    vega = (S * np.exp(-q * time_to_maturity) * norm.pdf(d1) * np.sqrt(time_to_maturity))
    return vega

#Theta
def get_theta(S, K, r, sigma, time_to_maturity, q, call):
    """Calculate the calendar-time theta of a European call or put."""
    validate_inputs(S, K, r, sigma, time_to_maturity, q, call)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * time_to_maturity) / (sigma * np.sqrt(time_to_maturity))
    d2 = d1 - sigma * np.sqrt(time_to_maturity)
    if call == 1:
        theta = (-S * np.exp(-q * time_to_maturity) * norm.pdf(d1) * sigma / (2 * np.sqrt(time_to_maturity))
            - r * K * np.exp(-r * time_to_maturity) * norm.cdf(d2)
            + q * S * np.exp(-q * time_to_maturity) * norm.cdf(d1))
    else:
        theta = (-S * np.exp(-q * time_to_maturity) * norm.pdf(d1) * sigma / (2 * np.sqrt(time_to_maturity))
            + r * K * np.exp(-r * time_to_maturity) * norm.cdf(-d2)
            - q * S * np.exp(-q * time_to_maturity) * norm.cdf(-d1))
    return theta

#Rho
def get_rho(S, K, r, sigma, time_to_maturity, q, call):
    """Calculate the Black-Scholes rho of a European call or put."""
    validate_inputs(S, K, r, sigma, time_to_maturity, q, call)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * time_to_maturity) / (sigma * np.sqrt(time_to_maturity))
    d2 = d1 - sigma * np.sqrt(time_to_maturity)
    if call == 1:
        rho = (K * time_to_maturity * np.exp(-r * time_to_maturity) * norm.cdf(d2))
    else:
        rho = (-K * time_to_maturity * np.exp(-r * time_to_maturity) * norm.cdf(-d2))
    return rho