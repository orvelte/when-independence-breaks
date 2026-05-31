# A neural population stress-test of ARC’s presumption of independence

READ [PAPER](mapping_mean_prop_failure.pdf)

Maps ARC's mean propagation failure condition (Christiano, Neyman & Xu 2022)
onto a neural population model, providing an empirically
grounded picture of when and how independence breaks down.

## Question

Mean propagation fails when circuit nodes share inputs, the off-diagonal Gram entries are non-zero. But *how badly* does it fail, and under
what conditions?

The neural population model answers this precisely. Noise correlation ρ (caused
by shared upstream input) IS the Gram off-diagonal entry. This gives a continuous
parameter to sweep over, a biological interpretation, and 25 years of empirical
literature about typical values (ρ ~ 0.1–0.3 in cortex).

## Results

| ρ (noise correlation) | AND gate error | OR gate error | Linear error |
|---|---|---|---|
| 0.0 | ~0 | ~0 | ~0 |
| 0.3 | 0.039 | 0.043 | ~0 |
| 0.7 | 0.102 | 0.097 | ~0 |
| 0.9 | 0.150 | 0.151 | ~0 |

**Linear readouts are immune.** Only nonlinear gates (AND, OR) fail — confirming
ARC's theoretical prediction that independence errors arise specifically at
nonlinear circuit elements.

**Error grows with N** at fixed ρ: correlated noise doesn't average out.

**Error peaks at the threshold boundary** (SNR ≈ 0): where shared noise most
determines gate activation — the most safety-critical regime.

## Formal mapping

| ARC concept | Neural analogue |
|---|---|
| Shared input wire | Common upstream noise source |
| Gram off-diagonal Cᵢⱼ | Noise correlation ρᵢⱼ |
| E[XY] - E[X]E[Y] | Cov(rᵢ, rⱼ) = ρσ² |
| Mean propagation error | Population readout error |
| Cumulant propagation correction | Abbott & Dayan Fisher information correction |

## Setup

```bash
pip install numpy scipy matplotlib
python demo.py          # full demo with figures
python demo.py --no-plot  # text only
```

No GPU. Runs in ~30 seconds.

## Output

```
figures/
  error_landscape.png    # Error vs ρ for AND, OR, linear
  n_scaling.png          # Error vs N at fixed ρ
  snr_regime.png         # Error across SNR regimes
  mapping_diagram.png    # Truth vs MP across SNR and ρ

paper/
  independence_failure_paper.md  # Short paper (fill in [INSERT TABLE] placeholders)
```

## Repository structure

```
independence_failure.py   Core: population model, mean propagation, experiments
demo.py                   Main walkthrough + figures (run this)
paper/                    Paper template
```

## Citations

```

Based on:
Christiano, P., Neyman, E., & Xu, M. (2022).
Formalizing the presumption of independence. arXiv:2211.06738.

Abbott, L. F., & Dayan, P. (1999).
The effect of correlated variability on the accuracy of a population code.
Neural Computation, 11(1), 91–101.
```
