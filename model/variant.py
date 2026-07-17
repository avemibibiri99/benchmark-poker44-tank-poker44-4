"""rocket-r5 "power" — this miner's identity and tuned hyper-parameters.

Everything that separates this miner from its siblings (r1 rank-fusion,
r3 consensus-fusion, r4 trimmed-fusion) lives in this file and in rocket_ensemble.py.
The feature views, the data loader and the promotion guards are shared — the
*model* is not.

r5 in one line: the dragon-0 four components, fused by a WEIGHTED HÖLDER POWER-MEAN of
their bot-probabilities with exponent q>1 — a mean that leans toward the maximum — with
the blend weights fitted by walk-forward.

Why a power-mean with q>1 rather than an average of log-odds (r2):
  The generalised (Hölder) mean M_q = (sum w_i p_i^q / sum w_i)^(1/q) interpolates the
  whole family of means with one dial: q=1 is the arithmetic mean of probabilities,
  q->0 the geometric mean, and q->inf the maximum. Setting q above 1 pulls the fused
  score toward the largest component probability, so a chunk that ANY one well-weighted
  component flags with high confidence is carried upward even if the others are lukewarm.
  That is aimed squarely at the reward's 0.25*recall@fpr<=0.05 term, which is decided at
  the very top of the ranking: r5's bet is that at the top, a single strong detector
  should be trusted rather than diluted by three quiet ones.

  The cost, stated plainly: leaning toward the max raises the false-positive risk on
  humans that happen to trip one component. q is kept modest (1.6, not 3) so the mean
  stays well short of a hard max, and the reward's human-safety behaviour plus infer.py's
  batch positive-rate budget both still apply. This is the deliberate opposite of r3's
  consensus: r5 amplifies a confident minority, r3 suppresses it.

This prior is a hypothesis, not a result. train_rocket.py walk-forward-scores every
candidate in W_GRID on held-out dates and only moves off the prior when the data
pays for it by more than W_SELECT_MARGIN.
"""

# --- published identity (mirrored into the manifest) ------------------------ #
SLUG = "r5"
FAMILY = "power-fusion"
VERSION = "5.5"
FRAMEWORK = "sklearn-stack+monotone-xgb+pca-mlp+drse/weighted-power-mean-fusion"
SUMMARY = (
    "Weighted Hölder power-mean (q=1.6) of four components' bot-probabilities, leaning "
    "toward the strongest detector to sharpen the top of the ranking, over three feature "
    "views (phasberg / union / v2). Blend weights selected by walk-forward."
)

# --- fusion exponent -------------------------------------------------------- #
# q>1 leans the mean toward the maximum (recall-oriented at the top of the ranking);
# q=1 would be the plain arithmetic mean of probabilities. rocket_ensemble.blend() reads
# this. It is a genuine model hyper-parameter, not a knob to tune live — change it only
# with a retrain, since the deploy threshold is fitted to this fusion's output.
POWER_Q = 1.6

# --- blend weights --------------------------------------------------------- #
# Prior = where this variant believes the optimum sits. W_GRID[0] MUST be the prior
# (train_rocket.py falls back to it when nothing beats it convincingly). Because the
# power-mean already amplifies whichever component is most confident, the weights stay
# close to the well-calibrated stack/mlp and give the under-confident DRSE a moderate
# share — enough to contribute its distinct feature space, not enough to spike the max.
W_PRIOR = {"stack": 0.30, "mono": 0.22, "mlp": 0.28, "drse": 0.20}
W_GRID = [
    W_PRIOR,
    {"stack": 0.30, "mono": 0.20, "mlp": 0.30, "drse": 0.20},
    {"stack": 0.32, "mono": 0.22, "mlp": 0.28, "drse": 0.18},
    {"stack": 0.28, "mono": 0.22, "mlp": 0.30, "drse": 0.20},
    {"stack": 0.30, "mono": 0.24, "mlp": 0.26, "drse": 0.20},
    {"stack": 0.34, "mono": 0.20, "mlp": 0.28, "drse": 0.18},
    {"stack": 0.26, "mono": 0.22, "mlp": 0.30, "drse": 0.22},
]
# Reward gain required before abandoning the prior. The walk-forward pool is only a
# few dates deep, so a hair's-breadth win is noise, not evidence.
W_SELECT_MARGIN = 0.002

# --- component hyper-parameters -------------------------------------------- #
# A power-mean that leans on the strongest component wants that component to be sharp when
# it is right and quiet when it is not — precision at the top matters more than average
# calibration — so r5 tunes for clean high-confidence tails: a slightly larger LGBM/ET,
# a modestly wider MLP (hidden 104) with lighter weight decay (alpha 0.9) to let it
# express confidence, and a meta_c of 0.55.
SEED = 15

STACK = dict(
    lgb_n=680, lgb_lr=0.024, lgb_leaves=95,
    xgb_n=580, xgb_lr=0.038, xgb_depth=5,
    cat_n=660, cat_lr=0.034, cat_depth=7,
    et_n=620, et_depth=16,
    rf_n=540, rf_depth=16,
    meta_c=0.55, cv=5,
)
MONO = dict(k=3, n=520, lr=0.030, depth=5, min_child_weight=3,
            subsample=0.85, colsample=0.76, reg_lambda=2.0, gamma=0.30)
MLP = dict(k=3, pca=62, hidden=(104,), alpha=0.9, max_iter=800)
DRSE = dict(n=11, ff=0.74, seed=25)

# --- monotone-constraint mining -------------------------------------------- #
# Standard thresholds. The constraints keep the components sane off-distribution, which
# matters for a fusion that will happily amplify a confident one — but there is no reason
# to be stricter than the reference.
MONO_MIN_DATES = 4
MONO_MIN_AGREE = 0.70
MONO_MIN_RHO = 0.04
