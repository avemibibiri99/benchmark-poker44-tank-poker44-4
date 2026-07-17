"""rocket-r5 — weighted HÖLDER POWER-MEAN fusion of four decorrelated components.

    r5 = ( sum_c w_c * p_c**q  /  sum_c w_c ) ** (1/q)        # per chunk, q = variant.POWER_Q

Components (unchanged from the dragon-0 recipe — this is a fine-tune, not a rewrite):
  stack  StackingClassifier(LGBM+XGB+CatBoost+ET+RF -> LR meta) on the phasberg view
  mono   sign-constrained XGBoost vote on the phasberg view (drift-stable)
  mlp    PCA -> MLP vote on the v2+phasberg UNION (a non-tree family; decorrelated)
  drse   drift-robust subspace ensemble on the v2 view (a feature space no other
         component sees)

Why a power-mean with q>1 (r2 averages log-odds, r3 takes the median, r4 trims):
  The generalised (Hölder) mean interpolates the whole family of means with one exponent:
  q=1 is the arithmetic mean of probabilities, q->0 the geometric mean, q->inf the maximum.
  With q above 1 the mean is pulled toward the largest component probability, so a chunk
  that any one well-weighted component flags confidently is carried toward the top even
  when the others are lukewarm. The reward's 0.25*recall@fpr<=0.05 term is settled at the
  very top of the ranking, and this fusion is built to sharpen exactly that region — the
  opposite bet to r3, which suppresses a confident minority instead of amplifying it.

  q is kept modest (variant.POWER_Q = 1.6) so the mean stays well short of a hard max and
  a single spurious component cannot run away with the score; the human-safety behaviour
  in the reward and infer.py's batch positive-rate budget remain the backstops.

Operating on probabilities (not log-odds) keeps the result in [0, 1] with no sigmoid
needed, and the mean is monotone increasing in every p_c, so raising any component's
probability can only raise the fused score — the ordering the reward reads stays coherent.

Defined PER SAMPLE, like the mean/median/trim and unlike rank fusion — a one-chunk probe
fuses the same way a full validator batch does, and train == serve exactly.

blend() is the ONE definition of the aggregation. train_rocket.py's walk-forward calls
this exact function to score candidate weights, and RocketEnsemble.score() calls it to
serve. A drift between a trainer copy and a serving copy silently invalidates the whole
walk-forward, so there is exactly one.

Picklable. stack/mono take phasberg; mlp takes hstack([v2, phasberg]); drse takes v2.
"""

import numpy as np

from variant import POWER_Q, W_PRIOR

PARTS = ("stack", "mono", "mlp", "drse")

# Clip the probabilities off the hard 0/1 boundary. It keeps p**q finite and strictly
# positive so the (1/q) root is always well defined, and stops a single hard 0.0 from
# collapsing the geometric side of the family if q is ever set below 1.
_EPS = 1e-6


def blend(parts, weights=None, q=None):
    """Weighted Hölder power-mean of the component bot-probabilities.

    parts: {component name -> P(bot) array}, all the same length.
    q defaults to variant.POWER_Q; q>1 leans toward the max, q=1 is the arithmetic mean.
    """
    w = dict(weights or W_PRIOR)
    total = float(sum(w[k] for k in PARTS))
    if total <= 0:
        raise ValueError(f"blend weights must sum > 0, got {w}")
    q = float(POWER_Q if q is None else q)
    if q == 0.0:
        raise ValueError("power-mean exponent q must be non-zero")

    acc = np.zeros(np.asarray(parts[PARTS[0]], dtype=float).size, dtype=float)
    for name in PARTS:
        p = np.clip(np.asarray(parts[name], dtype=float), _EPS, 1.0 - _EPS)
        acc += w[name] * np.power(p, q)
    return np.clip(np.power(acc / total, 1.0 / q), 0.0, 1.0)


class RocketEnsemble:
    """The served rocket-r5 model. Holds its four fitted components + column order."""

    variant = "r5"
    fusion = "weighted-power-mean"

    def __init__(self, stack, mono, mlp, drse, cols_ph, cols_v2, weights=None):
        self.stack = stack
        self.mono = mono
        self.mlp = mlp
        self.drse = drse
        self.cols_ph = cols_ph
        self.cols_v2 = cols_v2
        self.weights = dict(weights) if weights else dict(W_PRIOR)

    def components(self, Xph, Xv2):
        """Per-component P(bot). Kept separate from blend() so the trainer can fit
        once per walk-forward date and then score every candidate weighting off the
        same predictions."""
        Xph = np.asarray(Xph, dtype=float)
        Xv2 = np.asarray(Xv2, dtype=float)
        Xun = np.hstack([Xv2, Xph])
        return {
            "stack": self.stack.predict_proba(Xph)[:, 1],
            "mono": self.mono.predict_proba(Xph)[:, 1],
            "mlp": self.mlp.predict_proba(Xun)[:, 1],
            "drse": self.drse.predict_proba(Xv2)[:, 1],
        }

    def score(self, Xph, Xv2):
        """Xph: phasberg matrix in cols_ph order; Xv2: v2 matrix in cols_v2 order."""
        return blend(self.components(Xph, Xv2), self.weights)
