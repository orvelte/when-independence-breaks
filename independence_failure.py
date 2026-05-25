"""
When the presumption of independence fails: a neural population stress-test
===========================================================================
Maps the ARC failure condition for mean propagation onto a canonical neural
population model (Abbott & Dayan 1999), providing an empirically grounded
picture of when and how independence breaks down.

THEORETICAL BACKGROUND
-----------------------
ARC's 2022 paper "Formalizing the presumption of independence" establishes
mean propagation as a mechanistic baseline estimator. The core assumption is:

    E[XY] ≈ E[X] * E[Y]   (presumption of independence)

The paper shows this fails when two circuit nodes share upstream inputs.
Their canonical example: two AND gates both reading input z₁.
    - Mean propagation estimates: E[C] = 30/64
    - True value: P(C) = 2/8 = 8/32
    - Error source: positive correlation induced by shared z₁

THE NEURAL POPULATION ANALOGY
------------------------------
Abbott & Dayan (1999) study exactly this failure in a biological setting.
A population of N neurons encodes a stimulus variable x. Each neuron i has:
    - A tuning curve fᵢ(x): its mean firing rate as a function of stimulus
    - Noise: rᵢ = fᵢ(x) + ηᵢ, where ηᵢ is the trial-to-trial variability

The key parameter is the noise correlation ρ: the pairwise correlation
between the noise of any two neurons. This arises from shared upstream input
— exactly the ARC failure condition. When ρ = 0, neurons are independent
and mean propagation is exact. As ρ → 1, correlations increase and
mean propagation systematically errors.

THE MAPPING
-----------
ARC circuit concept          ↔   Neural population concept
-------------------------------------------------------------
Circuit node                 ↔   Neuron i
Node output                  ↔   Firing rate rᵢ
Shared input wire             ↔   Common upstream noise source η_shared
Independence assumption       ↔   E[rᵢ rⱼ] = E[rᵢ] E[rⱼ]
Gram matrix off-diagonal Cᵢⱼ  ↔   Noise correlation ρᵢⱼ
Mean propagation error        ↔   Estimation error in population readout

WHAT WE MEASURE
---------------
For a two-neuron circuit computing AND(r₁ ≥ θ, r₂ ≥ θ):

  Truth:             P(r₁ ≥ θ AND r₂ ≥ θ)  [evaluated by simulation]
  Mean propagation:  P(r₁ ≥ θ) × P(r₂ ≥ θ)  [independence assumption]
  Error:             |truth - mean_prop|

As ρ increases from 0 → 1, truth and mean_prop diverge — tracing out
the ARC failure landscape in a biologically interpretable parameter space.

We run three circuits to show the failure is general:
  1. AND gate: output = 1 iff BOTH neurons fire above threshold
  2. OR gate:  output = 1 iff AT LEAST ONE neuron fires above threshold
  3. Linear readout: output = weighted sum of firing rates

And we show how the error scales with:
  - ρ (noise correlation) — the main variable
  - N (population size) — shared noise doesn't average out
  - Δμ (signal-to-noise ratio) — failure worse when outputs are anti-correlated
  - k (number of conjunctive conditions) — generalises the AND case
"""

import numpy as np
from dataclasses import dataclass, field


# =============================================================================
# PART 1: NEURAL POPULATION MODEL
# =============================================================================

@dataclass
class NeuralPopulation:
    """
    A synthetic population of N neurons encoding a binary stimulus.

    Noise model (Abbott & Dayan 1999, additive noise):
        rᵢ = μᵢ(x) + ηᵢ

    where ηᵢ ~ N(0, σ²) with pairwise covariance:
        Cov(ηᵢ, ηⱼ) = ρ σ²  for i ≠ j  (noise correlation)
        Cov(ηᵢ, ηᵢ) = σ²              (variance)

    This shared noise structure arises from a common upstream input.
    It is the neural analogue of ARC's "shared input wire" — the circuit
    structure that causes the presumption of independence to fail.

    The covariance matrix of the noise vector is:
        Q = σ² * [(1-ρ)I + ρ 11ᵀ]

    This is the standard uniform-correlation model. It is positive
    semi-definite for ρ ∈ [-1/(N-1), 1], becoming rank-1 at ρ = 1
    (all neurons share identical noise → maximum correlation).

    ARC connection: the off-diagonal entries of Q correspond exactly to
    the off-diagonal entries of the Gram matrix C in ARC's halfspace
    problem. When ρ > 0, E[rᵢ rⱼ] ≠ E[rᵢ] E[rⱼ], violating the
    presumption of independence.
    """
    N: int          # number of neurons
    rho: float      # noise correlation (0 = independent, 1 = identical noise)
    sigma: float    # noise standard deviation
    mu: np.ndarray  # mean firing rates for each neuron, shape (N,)

    def __post_init__(self):
        assert 0.0 <= self.rho <= 1.0, f"rho must be in [0, 1], got {self.rho}"
        assert len(self.mu) == self.N

    @property
    def covariance_matrix(self) -> np.ndarray:
        """
        Noise covariance matrix Q of shape (N, N).

        Q_ij = σ² * ρ  for i ≠ j
        Q_ii = σ²

        This is the uniform-correlation model. It directly encodes how
        much pairwise independence is violated: when ρ = 0, Q is diagonal
        (neurons are independent); when ρ = 1, all neurons share the same
        noise realisation.

        ARC framing: Q/σ² is the "Gram matrix" of the shared-input
        correlation structure. Its off-diagonal entries are exactly the
        quantity that mean propagation ignores.
        """
        Q = self.sigma ** 2 * (
            (1 - self.rho) * np.eye(self.N)
            + self.rho * np.ones((self.N, self.N))
        )
        return Q

    def sample(self, n_trials: int, rng: np.random.Generator) -> np.ndarray:
        """
        Sample n_trials firing rate vectors.

        Returns array of shape (n_trials, N).
        Each row is a noisy firing rate vector r = μ + η,
        where η ~ N(0, Q).
        """
        Q = self.covariance_matrix
        noise = rng.multivariate_normal(
            mean=np.zeros(self.N),
            cov=Q,
            size=n_trials,
        )
        return self.mu[None, :] + noise  # (n_trials, N)


# =============================================================================
# PART 2: CIRCUITS
# =============================================================================

def and_gate(rates: np.ndarray, threshold: float) -> np.ndarray:
    """Output 1 iff ALL neurons fire above threshold. Shape: (n_trials,)"""
    return np.all(rates >= threshold, axis=1).astype(float)


def or_gate(rates: np.ndarray, threshold: float) -> np.ndarray:
    """Output 1 iff ANY neuron fires above threshold."""
    return np.any(rates >= threshold, axis=1).astype(float)


def linear_readout(rates: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted sum of firing rates. Shape: (n_trials,)"""
    return rates @ weights


# =============================================================================
# PART 3: MEAN PROPAGATION (THE ESTIMATOR BEING TESTED)
# =============================================================================

class MeanPropagation:
    """
    Mean propagation: estimate circuit output assuming all neurons are
    independent.

    Core assumption:
        E[f(r₁, r₂, ..., rₙ)] ≈ f(E[r₁], E[r₂], ..., E[rₙ])

    For threshold gates, this becomes:
        P(r₁ ≥ θ AND r₂ ≥ θ) ≈ P(r₁ ≥ θ) × P(r₂ ≥ θ)

    Each marginal probability P(rᵢ ≥ θ) can be computed from the
    marginal distribution of rᵢ: rᵢ ~ N(μᵢ, σ²), so:
        P(rᵢ ≥ θ) = Φ((μᵢ - θ) / σ)

    where Φ is the standard normal CDF.

    This is MECHANISTIC: it uses the structure of the circuit (the μᵢ
    and σ) to estimate the output without sampling. It assumes the
    presumption of independence holds — i.e., the noise is uncorrelated.

    The ERROR of mean propagation measures exactly how much the
    presumption of independence is violated by the actual noise structure.
    """

    def __init__(self, pop: NeuralPopulation):
        self.pop = pop

    def marginal_fire_prob(self, threshold: float) -> np.ndarray:
        """
        P(rᵢ ≥ threshold) for each neuron i, ignoring correlations.

        Uses the marginal distribution rᵢ ~ N(μᵢ, σ²).
        This is the fundamental computation of mean propagation:
        propagate the mean through the threshold nonlinearity, treating
        each neuron as if its noise were independent.
        """
        from scipy.stats import norm
        z = (self.pop.mu - threshold) / self.pop.sigma
        return norm.cdf(z)  # shape (N,)

    def and_estimate(self, threshold: float) -> float:
        """
        Mean propagation estimate of P(all neurons fire ≥ threshold).

        Under independence:
            P(AND) = ∏ᵢ P(rᵢ ≥ θ)

        This is exact when ρ = 0. Its error grows with ρ.
        """
        probs = self.marginal_fire_prob(threshold)
        return float(np.prod(probs))

    def or_estimate(self, threshold: float) -> float:
        """
        Mean propagation estimate of P(at least one neuron fires ≥ threshold).

        Under independence:
            P(OR) = 1 - ∏ᵢ P(rᵢ < θ) = 1 - ∏ᵢ (1 - P(rᵢ ≥ θ))
        """
        probs = self.marginal_fire_prob(threshold)
        return float(1.0 - np.prod(1.0 - probs))

    def linear_estimate(self, weights: np.ndarray) -> float:
        """
        Mean propagation estimate of E[w · r].

        For linear readouts, mean propagation is EXACT regardless of ρ:
            E[w · r] = w · μ

        This is an important control: mean propagation only fails for
        NONLINEAR gates (AND, OR, products). For linear circuits,
        E[f(r)] = f(E[r]) exactly, so ρ has no effect on the estimate.
        This maps onto ARC's observation that independence errors arise
        specifically from shared inputs feeding into nonlinear gates.
        """
        return float(weights @ self.pop.mu)


# =============================================================================
# PART 4: ERROR LANDSCAPE COMPUTATION
# =============================================================================

def compute_error_landscape(
    rho_values: np.ndarray,
    N: int = 2,
    mu_value: float = 0.5,
    sigma: float = 1.0,
    threshold: float = 0.0,
    n_trials: int = 100_000,
    rng: np.random.Generator = None,
) -> dict:
    """
    Compute mean propagation error as a function of ρ.

    For each ρ:
      1. Build a population with uniform correlations ρ
      2. Simulate n_trials firing rate vectors (ground truth)
      3. Compute truth = mean over trials of circuit output
      4. Compute mean_prop = estimate assuming independence
      5. Record absolute error and relative error

    Parameters
    ----------
    rho_values : array
        Noise correlation values to sweep over.
    N : int
        Number of neurons in the population.
    mu_value : float
        Mean firing rate for all neurons (uniform).
    sigma : float
        Noise standard deviation.
    threshold : float
        Threshold for AND/OR gates.
    n_trials : int
        Simulation trials for ground truth.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    results = {
        "rho": rho_values,
        "and_truth": [],
        "and_mp": [],
        "and_error": [],
        "and_rel_error": [],
        "or_truth": [],
        "or_mp": [],
        "or_error": [],
        "linear_truth": [],
        "linear_mp": [],
        "linear_error": [],
        # ARC framing: off-diagonal Gram entry = ρ (normalised)
        "gram_off_diagonal": [],
        # Independence violation: E[r₁r₂] - E[r₁]E[r₂]
        "independence_violation": [],
    }

    mu = np.full(N, mu_value)
    weights = np.ones(N) / N  # uniform linear readout

    for rho in rho_values:
        pop = NeuralPopulation(N=N, rho=rho, sigma=sigma, mu=mu)
        mp = MeanPropagation(pop)

        # Ground truth (simulation)
        rates = pop.sample(n_trials, rng)
        and_truth = float(and_gate(rates, threshold).mean())
        or_truth = float(or_gate(rates, threshold).mean())
        linear_truth = float(linear_readout(rates, weights).mean())

        # Mean propagation estimates
        and_mp = mp.and_estimate(threshold)
        or_mp = mp.or_estimate(threshold)
        linear_mp = mp.linear_estimate(weights)

        # Errors
        and_err = abs(and_truth - and_mp)
        or_err = abs(or_truth - or_mp)
        lin_err = abs(linear_truth - linear_mp)

        # Independence violation: E[r₁r₂] - E[r₁]E[r₂]
        # True: Cov(r₁, r₂) + E[r₁]E[r₂] = ρσ² + μ²
        # Mean prop assumes: E[r₁]E[r₂] = μ²
        # Violation = ρσ²
        indep_violation = rho * sigma ** 2

        results["and_truth"].append(and_truth)
        results["and_mp"].append(and_mp)
        results["and_error"].append(and_err)
        results["and_rel_error"].append(and_err / max(and_truth, 1e-9))
        results["or_truth"].append(or_truth)
        results["or_mp"].append(or_mp)
        results["or_error"].append(or_err)
        results["linear_truth"].append(linear_truth)
        results["linear_mp"].append(linear_mp)
        results["linear_error"].append(lin_err)
        results["gram_off_diagonal"].append(rho)  # = normalised Cov / σ²
        results["independence_violation"].append(indep_violation)

    # Convert to arrays
    for k, v in results.items():
        if isinstance(v, list):
            results[k] = np.array(v)

    return results


def compute_n_scaling(
    rho_fixed: float = 0.3,
    N_values: np.ndarray = None,
    mu_value: float = 0.5,
    sigma: float = 1.0,
    threshold: float = 0.0,
    n_trials: int = 100_000,
    rng: np.random.Generator = None,
) -> dict:
    """
    Compute mean propagation error as a function of population size N,
    at fixed ρ.

    KEY INSIGHT (Abbott & Dayan 1999):
    For independent noise, averaging over N neurons reduces error ~ 1/N.
    For correlated noise (ρ > 0), the shared component does NOT average out.
    Mean propagation error grows with N because it accumulates the
    independence violation across all N(N-1)/2 pairs.

    This maps onto ARC's observation that circuits with more shared inputs
    (more off-diagonal Gram entries) have worse mean propagation errors.
    """
    if N_values is None:
        N_values = np.array([2, 3, 5, 8, 10, 15, 20])
    if rng is None:
        rng = np.random.default_rng(42)

    results = {"N": N_values, "and_error": [], "or_error": [], "linear_error": []}

    for N in N_values:
        mu = np.full(N, mu_value)
        pop = NeuralPopulation(N=N, rho=rho_fixed, sigma=sigma, mu=mu)
        mp = MeanPropagation(pop)

        rates = pop.sample(n_trials, rng)
        and_truth = float(and_gate(rates, threshold).mean())
        or_truth = float(or_gate(rates, threshold).mean())
        weights = np.ones(N) / N
        lin_truth = float(linear_readout(rates, weights).mean())

        results["and_error"].append(abs(and_truth - mp.and_estimate(threshold)))
        results["or_error"].append(abs(or_truth - mp.or_estimate(threshold)))
        results["linear_error"].append(abs(lin_truth - mp.linear_estimate(weights)))

    for k, v in results.items():
        if isinstance(v, list):
            results[k] = np.array(v)
    return results


def compute_snr_landscape(
    rho_values: np.ndarray,
    mu_values: list[float] = None,
    sigma: float = 1.0,
    threshold: float = 0.0,
    n_trials: int = 100_000,
    rng: np.random.Generator = None,
) -> dict:
    """
    Compute AND gate error across ρ for different mean firing rates μ.

    Signal-to-noise ratio SNR = μ/σ. The regime matters:
    - High SNR (μ >> σ): both neurons almost always fire; AND ≈ 1; small error
    - Low SNR (μ ≈ 0): neurons fire ~50% independently; large conjunctive error
    - Anti-signal (μ << 0): neurons rarely fire; AND ≈ 0; error small but ratio large

    This shows that the ARC failure condition is REGIME-DEPENDENT:
    mean propagation errors are largest near the threshold decision boundary,
    where shared noise most changes whether a gate fires.
    """
    if mu_values is None:
        mu_values = [-1.0, 0.0, 0.5, 1.0, 2.0]
    if rng is None:
        rng = np.random.default_rng(42)

    results = {}
    for mu_val in mu_values:
        errors = []
        for rho in rho_values:
            pop = NeuralPopulation(N=2, rho=rho, sigma=sigma,
                                   mu=np.array([mu_val, mu_val]))
            mp = MeanPropagation(pop)
            rates = pop.sample(n_trials, rng)
            truth = float(and_gate(rates, threshold).mean())
            err = abs(truth - mp.and_estimate(threshold))
            errors.append(err)
        results[f"mu={mu_val:.1f}"] = np.array(errors)

    results["rho"] = rho_values
    return results


# =============================================================================
# PART 5: THE ARC CONNECTION — ANALYTIC
# =============================================================================

def arc_failure_condition_analytic(
    rho: float,
    mu: float,
    sigma: float,
    theta: float,
) -> dict:
    """
    Compute the ARC independence failure analytically for a 2-neuron AND gate.

    ARC framing:
    -----------
    For two gates X = 1[r₁ ≥ θ] and Y = 1[r₂ ≥ θ], mean propagation
    uses E[XY] ≈ E[X]E[Y].

    The TRUE value is:
        E[XY] = P(r₁ ≥ θ AND r₂ ≥ θ) = orthant prob of bivariate N(μ·1, Q)

    The MEAN PROPAGATION value is:
        E[X]E[Y] = P(r₁ ≥ θ)² = Φ((μ-θ)/σ)²

    The ARC FAILURE MEASURE is:
        Cov(X, Y) = E[XY] - E[X]E[Y]
        (analogous to the off-diagonal entry of the "output Gram matrix")

    The GRAM MATRIX CONNECTION:
        The noise covariance Q has off-diagonal entries ρσ².
        Normalised: Q_norm_ij = ρ (for i≠j).
        This is the "structural description" that mean propagation ignores.
        A richer estimator (e.g., cumulant propagation, Hermite expansion)
        would use ρ to correct the estimate — which is exactly what the
        halfspace algorithm does.

    Returns a dict with all relevant quantities for reporting.
    """
    from scipy.stats import norm, multivariate_normal

    p_marginal = norm.cdf((mu - theta) / sigma)
    mp_estimate = p_marginal ** 2

    # True P(AND) via bivariate normal orthant probability
    cov_matrix = sigma ** 2 * np.array([[1, rho], [rho, 1]])
    mv = multivariate_normal(mean=[mu, mu], cov=cov_matrix)

    # P(r1 >= theta AND r2 >= theta) by integrating the bivariate normal
    # We approximate via the relationship: for bivariate N(μ, Q),
    # P(z >= θ, z >= θ) can be expressed using the correlation formula.
    # For uniform thresholds and means, use Drezner (1978) or numerical.
    # Here we use the fact that the bivariate normal CDF has a known form
    # using Owen's T function for the two-sided case.
    # Practical: use numerical integration via scipy.
    from scipy import integrate

    def integrand(x2, x1):
        return mv.pdf([x1, x2])

    # Integrate over [θ, ∞) × [θ, ∞)
    # Truncate at μ + 6σ for numerical stability
    upper = mu + 6 * sigma
    result, _ = integrate.dblquad(
        integrand,
        theta, upper,
        theta, upper,
        epsabs=1e-6, epsrel=1e-4,
    )
    true_and = result

    independence_violation = true_and - mp_estimate
    gram_off_diagonal = rho  # normalised

    return {
        "rho": rho,
        "gram_off_diagonal": gram_off_diagonal,
        "p_marginal": p_marginal,
        "mp_estimate": mp_estimate,
        "true_and": true_and,
        "independence_violation": independence_violation,
        "abs_error": abs(true_and - mp_estimate),
        "relative_error": abs(true_and - mp_estimate) / max(true_and, 1e-9),
    }
