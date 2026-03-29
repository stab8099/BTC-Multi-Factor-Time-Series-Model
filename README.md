# BTC Multi-Factor Time-Series Model

This repository contains the code and representative figures for a BTC multi-factor time-series modeling project built on 1-minute data.

The project does not start from a fixed trading rule. It first studies BTC return structure, builds a large factor library, filters factors separately for direction prediction and volatility prediction, trains two models, and then combines the two model outputs into final trading signals.

Only code files and image files are included here. Raw datasets and intermediate data files such as `.csv` and `.parquet` are intentionally excluded.

## Project Goal

The goal of the project is to build a factor-driven BTC trading signal pipeline that:

- predicts future direction over a medium horizon
- predicts whether future volatility will be high
- uses both predictions together instead of relying on direction alone

The final signal logic is:

- go long when the direction model is strongly bullish and the volatility model also expects a high-volatility regime
- go short when the direction model is strongly bearish and the volatility model also expects a high-volatility regime
- otherwise stay out

## End-to-End Pipeline

### Step0: Horizon diagnostics

Files:

- `step0_signature_plot.py`
- `step0_return_acf.py`
- `step0_qq_plot.py`

This stage studies BTC return structure before any factor modeling.

Main tasks:

- build the variance signature plot
- build the return signature plot
- examine return/sign/absolute-return autocorrelation
- inspect 4-hour return distribution and QQ behavior

Main outcome:

- the project selects `h_dir = 240 minutes`
- the project selects `h_vol = 360 minutes`

Representative figures:

- `step0_vsp.png`
- `step0_rsp.png`
- `step0_return_acf.png`
- `step0_ret_dist_qq_h240m.png`

### Step1: Multi-source factor construction

Files:

- `step1_config.py`
- `step1_factor_utils.py`
- `step1_technical_indicators.py`
- `step1_feature.py`
- `step1_data_preprocess.py`

This stage builds the factor library.

Data sources used in the original project include:

- BTC 1-minute OHLCV
- premium / mark / index price
- funding rate and MVRV
- M2 and Fed Funds
- gold and US dollar index
- stablecoin supply, address activity, and BTC flow data

Main engineering logic:

- low-frequency data are aligned to the minute timeline using as-of joins plus exponential decay
- continuous factors are standardized with rolling z-score and clipped
- categorical factors are encoded with time-series-safe out-of-sample target encoding
- each factor is split into:
  - a direction version: `_dir`
  - a volatility version: `_vol`

The original project reports 968 factors in total.

### Step2: Sample alignment

Files:

- `step2_data_preprocess.py`

This stage trims the full factor panels to a common research sample window so the later modeling stages operate on a unified timeline.

### Step3: Final feature-table construction

Files:

- `step3_factor_classify.py`
- `step3_data_fix.py`
- `step3_build_categorical_factors.py`
- `step3_data_continuous_compress.py`

This stage turns the factor library into the final modeling inputs.

Main tasks:

- split factors into continuous and categorical groups
- remove problematic categorical content from old continuous tables
- rebuild categorical factors in a leakage-safe way
- compress the final factor tables

This is also the main data-leakage repair stage for categorical factors.

### Step4: Label construction

Files:

- `step4_label.py`

This stage creates the supervised targets.

Direction labels:

- future return direction after a `t+1` execution delay

Volatility labels:

- future realized volatility after a `t+1` execution delay

The project creates multiple horizons, but the main modeling horizons are:

- direction: 240 minutes
- volatility: 360 minutes

### Step5: First-round factor filtering

Files:

- `step5_feature_filtering.py`

This is the first formal factor-screening stage. Direction and volatility are screened separately.

#### Direction predictive ability screening

Direction factors are evaluated against `y_dir_h240_s1`.

The project keeps a direction factor only if it passes a joint set of tests built from:

- Spearman IC
- AUC
- monotonicity across factor buckets
- Top-Bottom spread
- median 10-fold IC
- same-sign ratio across folds

In the code, the main Step5 thresholds are:

- `IC >= 0.015` for positive direction factors, or `IC <= -0.015` for negative direction factors
- `AUC >= 0.500` for positive factors, or `AUC <= 0.500` for negative factors
- `Monotonicity >= 0.70`
- `TopBottom >= 2e-5` for positive factors, or `<= -2e-5` for negative factors
- `Median_IC_10folds >= 0.005` for positive factors, or `<= -0.005` for negative factors
- `Same_sign_10folds >= 0.7`

This means a direction factor is not selected just because it has a decent IC. It also has to show ranking ability, economic spread, and time-series stability.

#### Volatility predictive ability screening

Volatility factors are evaluated against `y_vol_h360_s1`.

The volatility screen is simpler and focuses on:

- Spearman IC
- median 10-fold IC
- same-sign ratio across folds

In the code, the main Step5 thresholds are:

- `IC_vol >= 0.015` for positive volatility factors, or `IC_vol <= -0.015` for negative volatility factors
- `Median_IC_10folds >= 0.005` for positive factors, or `<= -0.005` for negative factors
- `Same_sign_10folds >= 0.7`

So the project explicitly screens factors for volatility predictive power, not only for direction.

#### Step5 outputs

The selected factors are grouped into:

- `dual_pos`
- `dual_neg`
- `dir_only_pos`
- `dir_only_neg`
- `vol_only`

Interpretation:

- `dual` means the same base idea has both direction and volatility predictive value
- `dir_only` means the factor is kept only for direction prediction
- `vol_only` means the factor is kept only for volatility prediction

### Step6: Visualization of the Step5 factor pool

Files:

- `step6_visualisation_plot.py`

Representative figures:

- `step6_dir_auc.png`
- `step6_dir_ic.png`
- `step6_dir_topbottom.png`
- `step6_vol_ic.png`

This stage visualizes the factor pool selected in Step5 across different horizons.

### Step7: Multi-horizon stability filter

Files:

- `step7_horizon_analysis.py`

This is the stricter second-round filter.

#### Direction side

Direction factors are re-evaluated across horizons:

- `15, 60, 240, 720` minutes

They must satisfy:

- `IC >= 0.005` at all checked horizons
- `AUC >= 0.500` at all checked horizons
- `TopBottom >= 3e-5` at all checked horizons
- direction `IC` must decrease monotonically with horizon
- direction `AUC` must decrease monotonically with horizon

#### Volatility side

Volatility factors are re-evaluated across horizons:

- `30, 60, 360, 720` minutes

They must satisfy:

- `IC >= 0.03` at all checked horizons
- volatility `IC` must decrease monotonically with horizon

#### Classification downgrade logic

Step7 also downgrades factor groups:

- if both direction and volatility sides pass, keep `dual`
- if only direction passes, downgrade to `dir_only`
- if only volatility passes, downgrade to `vol_only`
- if neither passes, drop the factor

The reported final result in the original project is:

- `dual = 0`
- `dir_only = 17`
- `vol_only = 110`

This means the later modeling stages are effectively based on separate direction and volatility factor blocks.

### Step8: Baseline plots and IPCA-style reduction

Files:

- `step8_baseline_horizon_plot.py`
- `step8_ipca_and_k_selection.py`

This stage does two things:

- redraw the post-Step7 factor performance
- reduce the direction and volatility blocks separately using PCA/IPCA-style factors

The reported best dimensions are:

- `k_dir = 4`
- `k_vol = 10`

Representative figures:

- `step8_dir_auc.png`
- `step8_dir_ic.png`
- `step8_dir_topbottom.png`
- `step8_vol_ic.png`
- `step8_dir_scree_cev.png`
- `step8_vol_scree_cev.png`
- `step8_dir_k_auc.png`
- `step8_vol_k_auc.png`

### Step9: Two-model signal construction

Files:

- `step9_signal_models.py`
- `step9_signal_models_dir_only.py`

This stage contains the actual strategy logic.

Two separate logistic-regression models are trained:

#### Direction model

- input: directional factor block
- target: `y_dir_h240_s1 > 0`
- output: `p_dir = P(up)`

#### Volatility model

- input: volatility factor block
- target: whether future volatility is high
- output: `p_vol = P(high volatility)`

#### Signal combination logic

The final signal is built from both model outputs instead of direction alone.

In the code:

- long candidates are identified when `p_dir` is in the upper tail and `p_vol` is also high
- short candidates are identified when `p_dir` is in the lower tail and `p_vol` is also high
- the signal therefore uses an AND-type gating rule

Conceptually:

- strong direction without expected volatility is not enough
- high expected volatility without directional conviction is also not enough
- only when both are present does the model trade

This is the core strategy logic of the project.

The repository includes both:

- an IPCA-factor signal pipeline
- a RAW-factor signal pipeline
- a direction-only branch for comparison

### Step10: Final evaluation

Files:

- `step10_evaluate_ipca_vs_raw.py`
- `step10_evaluate_ipca_vs_raw_dir_only.py`

This stage compares:

- IPCA-reduced factors -> models -> final signal
- RAW selected factors -> models -> final signal

The evaluation covers:

- AUC
- IC
- rolling AUC / rolling IC
- ROC comparison
- strategy PnL
- direction-only long-only and short-only decomposition

Representative figures:

- `step10_dir_auc_bar.png`
- `step10_vol_auc_bar.png`
- `step10_dir_roc_ipca_vs_raw.png`
- `step10_vol_roc_ipca_vs_raw.png`
- `step10_pnl_ipca_vs_raw_no_threshold.png`
- `step10_dir_only_dir_auc_bar.png`
- `step10_dir_only_dir_roc_ipca_vs_raw.png`
- `step10_dir_only_dir_rolling_auc.png`
- `step10_dir_only_dir_rolling_ic.png`
- `step10_dir_only_pnl_ipca_vs_raw.png`
- `step10_dir_only_pnl_long_only_ipca_vs_raw.png`
- `step10_dir_only_pnl_short_only_ipca_vs_raw.png`

## Main Research Conclusions

The project’s main conclusions are:

- BTC direction is predictable only weakly
- BTC future volatility is much easier to predict than BTC future direction
- factor screening must be done separately for direction and volatility
- the best final strategy is built from two separate model outputs, not from a single direction model
- in the direction-only evaluation, the long-only side is materially better than the short-only side

## Repository Contents

Included:

- code files (`.py`)
- representative research and evaluation figures (`.png`)
- this README

Excluded:

- raw `.csv` data
- `.parquet` intermediate data
- local notes, reports, and dissertation files

