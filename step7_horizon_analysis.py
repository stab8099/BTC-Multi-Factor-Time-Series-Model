#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step7_horizon_analysis.py

Multi-Horizon Factor Filtering Analysis
- Validate factor performance across reduced horizon ranges:
  h_dir in {15,60,240,720}, h_vol in {30,60,360,720}
- Require monotonic trends: AUC and IC strictly decrease with horizon
  （TopBottom 不再要求单调，只做阈值过滤）
- Set strict thresholds: directional factors IC>=0.005, AUC>=0.500,
  TopBottom>=3e-05; volatility factors IC>=0.02
- Implement classification downgrade mechanism:
    * dual 且 dir & vol 都通过     -> 保持 dual
    * dual 中只有 dir 通过        -> 降级为 dir_only
    * dual 中只有 vol 通过        -> 降级为 vol_only
    * dual 中 dir 和 vol 都不通过  -> 剔除
- Handle neg factors: multiply by (-1) and add (neg) marker
"""

import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

    def tqdm(iterable, **kwargs):
        desc = kwargs.get('desc', '')
        total = kwargs.get('total',
                           len(iterable) if hasattr(iterable, '__len__')
                           else None)
        for i, item in enumerate(iterable):
            if i % 50 == 0 or (total and i == total - 1):
                print(f"{desc}: {i+1}/{total if total else '?'}")
            yield item

warnings.filterwarnings("ignore")

# ===================== Configuration =====================
BASE_DIR = "/Users/liuqinyu/Desktop/crypto/Capstone"

# Input files
STEP5_FILES = {
    'dual_pos': 'step5_data_dual_pos.parquet',
    'dual_neg': 'step5_data_dual_neg.parquet',
    'dir_only_pos': 'step5_data_dir_only_pos.parquet',
    'dir_only_neg': 'step5_data_dir_only_neg.parquet',
    'vol_only': 'step5_data_vol_only.parquet'
}
LABEL_FILE = 'step4_label.parquet'

# Output files
OUTPUT_DUAL = 'step7_dual.parquet'
OUTPUT_DIR_ONLY = 'step7_dir_only.parquet'
OUTPUT_VOL_ONLY = 'step7_vol_only.parquet'
OUTPUT_REPORT = 'step7_horizon_analysis_report.txt'
OUTPUT_METRICS = 'step7_factor_horizon_metrics.csv'
OUTPUT_SUMMARY = 'step7_factor_summary_counts.parquet'

# Horizon configuration (reduced ranges)
H_DIR_LIST = [15, 60, 240, 720]  # Direction label horizons (minutes)
H_VOL_LIST = [30, 60, 360, 720]  # Volatility label horizons (minutes)

# Threshold configuration
THRESHOLDS = {
    'dir_ic_min': 0.005,     # Direction IC minimum threshold
    'dir_auc_min': 0.500,    # Direction AUC minimum threshold
    'dir_topbot_min': 3e-05,  # Direction TopBottom minimum threshold
    'vol_ic_min': 0.03       # Volatility IC minimum threshold
}


class HorizonAnalyzer:
    """Multi-horizon factor analyzer"""

    def __init__(self):
        self.labels = None
        self.factor_data = {}  # {category: DataFrame}
        self.results = {}
        self.metrics_list = []  # Detailed metrics records
        self.condition_counts = {
            'dir_ic_pass': 0,
            'dir_auc_pass': 0,
            'dir_topbot_pass': 0,
            'vol_ic_pass': 0,
            'total_dir_factors': 0,
            'total_vol_factors': 0,
            # 新增：记录满足 IC / AUC 单调性的方向因子个数
            'dir_ic_mono_pass': 0,
            'dir_auc_mono_pass': 0,
        }
        self.final_counts = {'dual': 0, 'dir_only': 0, 'vol_only': 0}

    def load_data(self):
        """Load label data and factor data"""
        print("[INFO] Loading data...")

        # Load labels
        label_path = os.path.join(BASE_DIR, LABEL_FILE)
        self.labels = pd.read_parquet(label_path)
        self.labels['datetime'] = pd.to_datetime(
            self.labels['datetime'], utc=True).dt.tz_localize(None)
        self.labels = self.labels.set_index('datetime').sort_index()
        print(f"[OK] Label data loaded: {self.labels.shape}")

        # Load factor data
        for category, filename in STEP5_FILES.items():
            filepath = os.path.join(BASE_DIR, filename)
            if os.path.exists(filepath):
                df = pd.read_parquet(filepath)
                df['datetime'] = pd.to_datetime(
                    df['datetime'], utc=True).dt.tz_localize(None)
                df = df.set_index('datetime').sort_index()
                self.factor_data[category] = df
                factor_cols = [c for c in df.columns if c != 'datetime']
                print(f"[OK] {category}: {len(factor_cols)} factors")
            else:
                print(f"[WARN] File not found: {filename}")

    @staticmethod
    def robust_auc(y_true, y_score):
        """Calculate AUC (rank-based)"""
        y = y_true.astype(int)
        n = len(y)
        if n < 10:
            return np.nan
        m = y.sum()
        if m == 0 or m == n:
            return np.nan

        # Average ranks (handle ties)
        _, inv, counts = np.unique(y_score, return_inverse=True,
                                   return_counts=True)
        cs = np.cumsum(counts)
        starts = np.concatenate(([0], cs[:-1]))
        avg_rank = (starts + cs + 1) / 2.0
        ranks = avg_rank[inv]
        R1 = ranks[y == 1].sum()
        auc = (R1 - m * (m + 1) / 2.0) / (m * (n - m))
        return float(auc)

    @staticmethod
    def spearman_ic(x, y):
        """Calculate Spearman IC"""
        if len(x) < 10:
            return np.nan
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < 10:
            return np.nan
        x_, y_ = x[mask], y[mask]
        if np.std(x_) == 0 or np.std(y_) == 0:
            return np.nan
        corr, _ = spearmanr(x_, y_)
        return float(corr) if not np.isnan(corr) else np.nan

    @staticmethod
    def topbottom_return(factor, ret, q=0.1):
        """Calculate TopBottom return difference"""
        if len(factor) < 100:
            return np.nan
        mask = ~(np.isnan(factor) | np.isnan(ret))
        if mask.sum() < 100:
            return np.nan

        f, r = factor[mask], ret[mask]
        try:
            lo = np.quantile(f, q)
            hi = np.quantile(f, 1 - q)
            top_ret = r[f >= hi].mean()
            bot_ret = r[f <= lo].mean()
            if np.isnan(top_ret) or np.isnan(bot_ret):
                return np.nan
            return float(top_ret - bot_ret)
        except Exception:
            return np.nan

    def evaluate_factor_at_horizon(self, factor_series, label_col,
                                   factor_type):
        """Evaluate single factor at specific horizon"""
        # Fast alignment using indices
        common_idx = factor_series.index.intersection(self.labels.index)
        if len(common_idx) < 100:
            return {
                'ic': np.nan,
                'auc': np.nan,
                'topbottom': np.nan,
                'samples': len(common_idx)
            }

        factor_vals = factor_series.loc[common_idx].values
        label_vals = self.labels.loc[common_idx, label_col].values

        # Remove NaN values
        mask = ~(np.isnan(factor_vals) | np.isnan(label_vals))
        if mask.sum() < 100:
            return {
                'ic': np.nan,
                'auc': np.nan,
                'topbottom': np.nan,
                'samples': mask.sum()
            }

        factor_clean = factor_vals[mask]
        label_clean = label_vals[mask]

        # Calculate metrics
        ic = self.spearman_ic(factor_clean, label_clean)

        auc = np.nan
        if factor_type == 'directional':
            y_bin = (label_clean > 0).astype(int)
            auc = self.robust_auc(y_bin, factor_clean)

        topbottom = self.topbottom_return(factor_clean, label_clean)

        return {
            'ic': ic,
            'auc': auc,
            'topbottom': topbottom,
            'samples': len(factor_clean)
        }

    def check_monotonicity(self, values, increasing=True):
        """Check monotonicity: increasing=True means strictly increasing,
        False means strictly decreasing"""
        if any(np.isnan(v) for v in values):
            return False

        if increasing:
            return all(values[i] < values[i+1]
                       for i in range(len(values)-1))
        else:
            return all(values[i] > values[i+1]
                       for i in range(len(values)-1))

    def analyze_factor_across_horizons(self, factor_series, factor_name,
                                       factor_type):
        """Analyze single factor across horizons"""
        results = {}

        if factor_type in ['directional', 'dual_dir']:
            # Direction factor analysis
            dir_results = {}
            for h in H_DIR_LIST:
                label_col = f'y_dir_h{h}_s1'
                if label_col in self.labels.columns:
                    res = self.evaluate_factor_at_horizon(
                        factor_series, label_col, 'directional')
                    dir_results[h] = res

                    # Record detailed metrics
                    self.metrics_list.append({
                        'factor': factor_name,
                        'type': factor_type,
                        'horizon': h,
                        'horizon_type': 'dir',
                        'ic': res['ic'],
                        'auc': res['auc'],
                        'topbottom': res['topbottom'],
                        'samples': res['samples']
                    })

            # Check direction factor conditions
            if dir_results:
                ics = [dir_results[h]['ic'] for h in H_DIR_LIST
                       if h in dir_results and
                       not np.isnan(dir_results[h]['ic'])]
                aucs = [dir_results[h]['auc'] for h in H_DIR_LIST
                        if h in dir_results and
                        not np.isnan(dir_results[h]['auc'])]
                topbots = [dir_results[h]['topbottom'] for h in H_DIR_LIST
                           if h in dir_results and
                           not np.isnan(dir_results[h]['topbottom'])]

                # Count total directional factors
                self.condition_counts['total_dir_factors'] += 1

                # Threshold check
                ic_pass = all(ic >= THRESHOLDS['dir_ic_min'] for ic in ics)
                auc_pass = all(auc >= THRESHOLDS['dir_auc_min']
                               for auc in aucs)
                topbot_pass = all(tb >= THRESHOLDS['dir_topbot_min']
                                  for tb in topbots)

                # Count individual condition passes
                if ic_pass:
                    self.condition_counts['dir_ic_pass'] += 1
                if auc_pass:
                    self.condition_counts['dir_auc_pass'] += 1
                if topbot_pass:
                    self.condition_counts['dir_topbot_pass'] += 1

                # Monotonicity check（只保留 IC 与 AUC 的单调性）
                ic_mono = (self.check_monotonicity(ics, increasing=False)
                           if len(ics) >= 2 else True)
                auc_mono = (self.check_monotonicity(aucs, increasing=False)
                            if len(aucs) >= 2 else True)

                # 记录单调性通过的因子数
                if ic_mono:
                    self.condition_counts['dir_ic_mono_pass'] += 1
                if auc_mono:
                    self.condition_counts['dir_auc_mono_pass'] += 1

                # 最终方向因子 pass 条件：阈值 + IC/AUC 单调性
                dir_pass = (ic_pass and auc_pass and topbot_pass and
                            ic_mono and auc_mono)

                results['directional'] = {
                    'results': dir_results,
                    'pass': dir_pass,
                    'ic_pass': ic_pass,
                    'auc_pass': auc_pass,
                    'topbot_pass': topbot_pass,
                    'ic_mono': ic_mono,
                    'auc_mono': auc_mono,
                }
            else:
                results['directional'] = {'results': {}, 'pass': False}

        if factor_type in ['volatility', 'dual_vol']:
            # Volatility factor analysis
            vol_results = {}
            for h in H_VOL_LIST:
                label_col = f'y_vol_h{h}_s1'
                if label_col in self.labels.columns:
                    res = self.evaluate_factor_at_horizon(
                        factor_series, label_col, 'volatility')
                    vol_results[h] = res

                    # Record detailed metrics
                    self.metrics_list.append({
                        'factor': factor_name,
                        'type': factor_type,
                        'horizon': h,
                        'horizon_type': 'vol',
                        'ic': res['ic'],
                        'auc': res['auc'],
                        'topbottom': res['topbottom'],
                        'samples': res['samples']
                    })

            # Check volatility factor conditions
            if vol_results:
                ics = [vol_results[h]['ic'] for h in H_VOL_LIST
                       if h in vol_results and
                       not np.isnan(vol_results[h]['ic'])]

                # Count total volatility factors
                self.condition_counts['total_vol_factors'] += 1

                # Threshold check
                ic_pass = all(ic >= THRESHOLDS['vol_ic_min'] for ic in ics)

                # Count individual condition passes
                if ic_pass:
                    self.condition_counts['vol_ic_pass'] += 1

                # Monotonicity check
                ic_mono = (self.check_monotonicity(ics, increasing=False)
                           if len(ics) >= 2 else True)

                vol_pass = ic_pass and ic_mono

                results['volatility'] = {
                    'results': vol_results,
                    'pass': vol_pass,
                    'ic_pass': ic_pass,
                    'ic_mono': ic_mono
                }
            else:
                results['volatility'] = {'results': {}, 'pass': False}

        return results

    def process_all_factors(self):
        """Process all factors"""
        print("[INFO] Starting analysis of all factors...")

        self.results = {
            'dual_pos': {},
            'dual_neg': {},
            'dir_only_pos': {},
            'dir_only_neg': {},
            'vol_only': {}
        }

        # Process each category of factors
        for category, df in self.factor_data.items():
            factor_cols = [c for c in df.columns if c != 'datetime']
            print(f"[INFO] Processing {category}: {len(factor_cols)} factors")

            for factor_name in tqdm(factor_cols, desc=f"Analyzing {category}"):
                factor_series = df[factor_name]

                # Determine factor type
                if category.startswith('dual'):
                    if factor_name.endswith('_dir'):
                        factor_type = 'dual_dir'
                    elif factor_name.endswith('_vol'):
                        factor_type = 'dual_vol'
                    else:
                        factor_type = 'dual_dir'  # default
                elif 'dir' in category:
                    factor_type = 'directional'
                elif 'vol' in category:
                    factor_type = 'volatility'
                else:
                    factor_type = 'unknown'

                # If neg category, need to reverse factor values
                if 'neg' in category:
                    factor_series = -factor_series

                # Analyze factor
                result = self.analyze_factor_across_horizons(
                    factor_series, factor_name, factor_type)
                self.results[category][factor_name] = result

    def apply_classification_rules(self):
        """Apply classification downgrade rules"""
        print("[INFO] Applying classification downgrade rules...")

        final_dual = {}      # Final dual factors
        final_dir_only = {}  # Final pure direction factors
        final_vol_only = {}  # Final volatility factors (including downgrades)

        # ---------- Process dual_pos ----------
        if 'dual_pos' in self.results:
            dual_pos_factors = list(self.results['dual_pos'].keys())
            # Group by base name (去掉 _dir/_vol 之后的部分)
            base_groups = {}
            for factor_name in dual_pos_factors:
                if factor_name.endswith('_dir'):
                    base = factor_name[:-4]
                    base_groups.setdefault(base, {})['dir'] = factor_name
                elif factor_name.endswith('_vol'):
                    base = factor_name[:-4]
                    base_groups.setdefault(base, {})['vol'] = factor_name

            for base, factors in base_groups.items():
                dir_factor = factors.get('dir')
                vol_factor = factors.get('vol')

                dir_pass = False
                vol_pass = False

                if dir_factor and dir_factor in self.results['dual_pos']:
                    dir_result = self.results['dual_pos'][dir_factor]
                    dir_pass = dir_result.get('directional', {}).get(
                        'pass', False)

                if vol_factor and vol_factor in self.results['dual_pos']:
                    vol_result = self.results['dual_pos'][vol_factor]
                    vol_pass = vol_result.get('volatility', {}).get(
                        'pass', False)

                if dir_pass and vol_pass:
                    # Both pass, keep as dual
                    if dir_factor:
                        final_dual[dir_factor] = \
                            self.results['dual_pos'][dir_factor]
                    if vol_factor:
                        final_dual[vol_factor] = \
                            self.results['dual_pos'][vol_factor]
                elif dir_pass and not vol_pass:
                    # Only dir passes -> downgrade to dir_only
                    if dir_factor:
                        final_dir_only[dir_factor] = \
                            self.results['dual_pos'][dir_factor]
                elif vol_pass and not dir_pass:
                    # Only vol passes -> downgrade to vol_only
                    if vol_factor:
                        final_vol_only[vol_factor] = \
                            self.results['dual_pos'][vol_factor]
                # Both fail -> remove completely (do nothing)

        # ---------- Process dual_neg ----------
        if 'dual_neg' in self.results:
            dual_neg_factors = list(self.results['dual_neg'].keys())
            base_groups = {}
            for factor_name in dual_neg_factors:
                if factor_name.endswith('_dir'):
                    base = factor_name[:-4]
                    base_groups.setdefault(base, {})['dir'] = factor_name
                elif factor_name.endswith('_vol'):
                    base = factor_name[:-4]
                    base_groups.setdefault(base, {})['vol'] = factor_name

            for base, factors in base_groups.items():
                dir_factor = factors.get('dir')
                vol_factor = factors.get('vol')

                dir_pass = False
                vol_pass = False

                if dir_factor and dir_factor in self.results['dual_neg']:
                    dir_result = self.results['dual_neg'][dir_factor]
                    dir_pass = dir_result.get('directional', {}).get(
                        'pass', False)

                if vol_factor and vol_factor in self.results['dual_neg']:
                    vol_result = self.results['dual_neg'][vol_factor]
                    vol_pass = vol_result.get('volatility', {}).get(
                        'pass', False)

                if dir_pass and vol_pass:
                    # Both pass, keep as dual (add neg marker)
                    if dir_factor:
                        new_name = dir_factor + '(neg)'
                        final_dual[new_name] = \
                            self.results['dual_neg'][dir_factor]
                    if vol_factor:
                        new_name = vol_factor + '(neg)'
                        final_dual[new_name] = \
                            self.results['dual_neg'][vol_factor]
                elif dir_pass and not vol_pass:
                    # Only dir passes -> downgrade to dir_only (add neg)
                    if dir_factor:
                        new_name = dir_factor + '(neg)'
                        final_dir_only[new_name] = \
                            self.results['dual_neg'][dir_factor]
                elif vol_pass and not dir_pass:
                    # Only vol passes -> downgrade to vol_only (add neg)
                    if vol_factor:
                        new_name = vol_factor + '(neg)'
                        final_vol_only[new_name] = \
                            self.results['dual_neg'][vol_factor]
                # Both fail -> remove completely

        # ---------- Process dir_only_pos ----------
        if 'dir_only_pos' in self.results:
            for factor_name, result in self.results['dir_only_pos'].items():
                if result.get('directional', {}).get('pass', False):
                    final_dir_only[factor_name] = result

        # ---------- Process dir_only_neg ----------
        if 'dir_only_neg' in self.results:
            for factor_name, result in self.results['dir_only_neg'].items():
                if result.get('directional', {}).get('pass', False):
                    new_name = factor_name + '(neg)'
                    final_dir_only[new_name] = result

        # ---------- Process vol_only ----------
        if 'vol_only' in self.results:
            for factor_name, result in self.results['vol_only'].items():
                if result.get('volatility', {}).get('pass', False):
                    final_vol_only[factor_name] = result

        # Save final results
        self.final_results = {
            'dual': final_dual,
            'dir_only': final_dir_only,
            'vol_only': final_vol_only
        }

        # Update final counts
        self.final_counts = {
            'dual': len(final_dual),
            'dir_only': len(final_dir_only),
            'vol_only': len(final_vol_only)
        }

        print("[OK] Classification completed:")
        print(f"  Dual: {len(final_dual)} factors")
        print(f"  Dir Only: {len(final_dir_only)} factors")
        print(f"  Vol Only: {len(final_vol_only)} factors")

        print("[INFO] Individual condition statistics:")
        print(f"  Direction IC >= {THRESHOLDS['dir_ic_min']}: "
              f"{self.condition_counts['dir_ic_pass']}/"
              f"{self.condition_counts['total_dir_factors']} factors")
        print(f"  Direction AUC >= {THRESHOLDS['dir_auc_min']}: "
              f"{self.condition_counts['dir_auc_pass']}/"
              f"{self.condition_counts['total_dir_factors']} factors")
        print(f"  Direction TopBottom >= {THRESHOLDS['dir_topbot_min']}: "
              f"{self.condition_counts['dir_topbot_pass']}/"
              f"{self.condition_counts['total_dir_factors']} factors")
        print(f"  Direction IC strictly decreasing over horizons: "
              f"{self.condition_counts['dir_ic_mono_pass']}/"
              f"{self.condition_counts['total_dir_factors']} factors")
        print(f"  Direction AUC strictly decreasing over horizons: "
              f"{self.condition_counts['dir_auc_mono_pass']}/"
              f"{self.condition_counts['total_dir_factors']} factors")
        print(f"  Volatility IC >= {THRESHOLDS['vol_ic_min']}: "
              f"{self.condition_counts['vol_ic_pass']}/"
              f"{self.condition_counts['total_vol_factors']} factors")

    def export_final_data(self):
        """Export final filtered factor data"""
        print("[INFO] Exporting final data...")

        # Prepare DataFrame frame (based on label time index)
        base_df = pd.DataFrame(index=self.labels.index)

        # Export dual factors
        if self.final_results['dual']:
            dual_df = base_df.copy()
            for factor_name in self.final_results['dual'].keys():
                # Remove (neg) marker to get original name
                original_name = factor_name.replace('(neg)', '')

                # Determine source data
                found = False
                for df in self.factor_data.values():
                    if original_name in df.columns:
                        factor_series = df[original_name]
                        # If neg factor, need to multiply by -1
                        if '(neg)' in factor_name:
                            factor_series = -factor_series
                        dual_df[factor_name] = factor_series
                        found = True
                        break

                if not found:
                    print(f"[WARN] Factor not found: {original_name}")

            dual_df = dual_df.dropna(how='all', axis=0)
            dual_df.reset_index().to_parquet(
                os.path.join(BASE_DIR, OUTPUT_DUAL), index=False
            )
            print(f"[OK] Dual factor data saved: {dual_df.shape}")

        # Export dir_only factors
        if self.final_results['dir_only']:
            dir_df = base_df.copy()
            for factor_name in self.final_results['dir_only'].keys():
                original_name = factor_name.replace('(neg)', '')

                found = False
                for df in self.factor_data.values():
                    if original_name in df.columns:
                        factor_series = df[original_name]
                        if '(neg)' in factor_name:
                            factor_series = -factor_series
                        dir_df[factor_name] = factor_series
                        found = True
                        break

                if not found:
                    print(f"[WARN] Factor not found: {original_name}")

            dir_df = dir_df.dropna(how='all', axis=0)
            dir_df.reset_index().to_parquet(
                os.path.join(BASE_DIR, OUTPUT_DIR_ONLY), index=False
            )
            print(f"[OK] Dir Only factor data saved: {dir_df.shape}")

        # Export vol_only factors
        if self.final_results['vol_only']:
            vol_df = base_df.copy()
            for factor_name in self.final_results['vol_only'].keys():
                original_name = factor_name.replace('(neg)', '')

                found = False
                for df in self.factor_data.values():
                    if original_name in df.columns:
                        factor_series = df[original_name]
                        if '(neg)' in factor_name:
                            factor_series = -factor_series
                        vol_df[factor_name] = factor_series
                        found = True
                        break

                if not found:
                    print(f"[WARN] Factor not found: {original_name}")

            vol_df = vol_df.dropna(how='all', axis=0)
            vol_df.reset_index().to_parquet(
                os.path.join(BASE_DIR, OUTPUT_VOL_ONLY), index=False
            )
            print(f"[OK] Vol Only factor data saved: {vol_df.shape}")

    def generate_report(self):
        """Generate analysis report"""
        print("[INFO] Generating analysis report...")

        # Save detailed metrics
        if self.metrics_list:
            metrics_df = pd.DataFrame(self.metrics_list)
            metrics_path = os.path.join(BASE_DIR, OUTPUT_METRICS)
            metrics_df.to_csv(metrics_path, index=False)
            print(f"[OK] Detailed metrics saved: {metrics_path}")

        # Save factor summary counts
        summary_data = {
            'condition_type': [
                'total_directional_factors',
                'dir_ic_pass',
                'dir_auc_pass',
                'dir_topbottom_pass',
                'dir_ic_mono_pass',
                'dir_auc_mono_pass',
                'total_volatility_factors',
                'vol_ic_pass',
                'final_dual',
                'final_dir_only',
                'final_vol_only'
            ],
            'count': [
                self.condition_counts['total_dir_factors'],
                self.condition_counts['dir_ic_pass'],
                self.condition_counts['dir_auc_pass'],
                self.condition_counts['dir_topbot_pass'],
                self.condition_counts['dir_ic_mono_pass'],
                self.condition_counts['dir_auc_mono_pass'],
                self.condition_counts['total_vol_factors'],
                self.condition_counts['vol_ic_pass'],
                self.final_counts['dual'],
                self.final_counts['dir_only'],
                self.final_counts['vol_only']
            ],
            'threshold_description': [
                'Total directional factors analyzed',
                f'IC >= {THRESHOLDS["dir_ic_min"]}',
                f'AUC >= {THRESHOLDS["dir_auc_min"]}',
                f'TopBottom >= {THRESHOLDS["dir_topbot_min"]}',
                'Directional IC strictly decreasing over horizons',
                'Directional AUC strictly decreasing over horizons',
                'Total volatility factors analyzed',
                f'IC >= {THRESHOLDS["vol_ic_min"]}',
                'Final dual factors (pass all conditions)',
                'Final dir_only factors (pass all conditions)',
                'Final vol_only factors (pass all conditions)'
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        summary_path = os.path.join(BASE_DIR, OUTPUT_SUMMARY)
        summary_df.to_parquet(summary_path, index=False)
        print(f"[OK] Factor summary counts saved: {summary_path}")

        # Generate text report
        report_path = os.path.join(BASE_DIR, OUTPUT_REPORT)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("STEP7 Multi-Horizon Factor Filtering Analysis Report\n")
            f.write(f"Generated at: {datetime.now().isoformat()}\n")
            f.write("=" * 80 + "\n\n")

            f.write("Analysis Configuration:\n")
            f.write(f"  Direction Horizons: {H_DIR_LIST}\n")
            f.write(f"  Volatility Horizons: {H_VOL_LIST}\n")
            f.write(f"  Direction Thresholds: IC>={THRESHOLDS['dir_ic_min']}, "
                    f"AUC>={THRESHOLDS['dir_auc_min']}, "
                    f"TopBottom>={THRESHOLDS['dir_topbot_min']}\n")
            f.write(f"  Volatility Thresholds: IC>={THRESHOLDS['vol_ic_min']}\n")
            f.write("  Monotonicity Requirements: AUC and IC strictly "
                    "decreasing (TopBottom no monotonic constraint)\n\n")

            f.write("Input Data Statistics:\n")
            for category, df in self.factor_data.items():
                factor_count = len([c for c in df.columns
                                    if c != 'datetime'])
                f.write(f"  {category}: {factor_count} factors\n")
            f.write("\n")

            f.write("Individual Condition Statistics:\n")
            f.write(f"  Total directional factors: "
                    f"{self.condition_counts['total_dir_factors']}\n")
            dir_total = max(1, self.condition_counts['total_dir_factors'])
            f.write(f"  Direction IC >= {THRESHOLDS['dir_ic_min']}: "
                    f"{self.condition_counts['dir_ic_pass']}/{dir_total} "
                    f"({self.condition_counts['dir_ic_pass'] / dir_total * 100:.1f}%)\n")
            f.write(f"  Direction AUC >= {THRESHOLDS['dir_auc_min']}: "
                    f"{self.condition_counts['dir_auc_pass']}/{dir_total} "
                    f"({self.condition_counts['dir_auc_pass'] / dir_total * 100:.1f}%)\n")
            f.write(f"  Direction TopBottom >= {THRESHOLDS['dir_topbot_min']}: "
                    f"{self.condition_counts['dir_topbot_pass']}/{dir_total} "
                    f"({self.condition_counts['dir_topbot_pass'] / dir_total * 100:.1f}%)\n")
            f.write(f"  Direction IC strictly decreasing over horizons: "
                    f"{self.condition_counts['dir_ic_mono_pass']}/{dir_total} "
                    f"({self.condition_counts['dir_ic_mono_pass'] / dir_total * 100:.1f}%)\n")
            f.write(f"  Direction AUC strictly decreasing over horizons: "
                    f"{self.condition_counts['dir_auc_mono_pass']}/{dir_total} "
                    f"({self.condition_counts['dir_auc_mono_pass'] / dir_total * 100:.1f}%)\n")
            f.write(f"  Total volatility factors: "
                    f"{self.condition_counts['total_vol_factors']}\n")
            vol_total = max(1, self.condition_counts['total_vol_factors'])
            f.write(f"  Volatility IC >= {THRESHOLDS['vol_ic_min']}: "
                    f"{self.condition_counts['vol_ic_pass']}/{vol_total} "
                    f"({self.condition_counts['vol_ic_pass'] / vol_total * 100:.1f}%)\n\n")

            f.write("Final Filtering Results:\n")
            f.write(f"  Dual factors: {len(self.final_results['dual'])} \n")
            f.write(f"  Dir Only factors: {len(self.final_results['dir_only'])} \n")
            f.write(f"  Vol Only factors: {len(self.final_results['vol_only'])} \n")
            total_final = sum(len(v) for v in self.final_results.values())
            f.write(f"  Total: {total_final} \n\n")

            # Detailed lists
            for result_type, factors in self.final_results.items():
                f.write(f"{result_type.upper()} Factor List:\n")
                for factor_name in sorted(factors.keys()):
                    f.write(f"  - {factor_name}\n")
                f.write("\n")

        print(f"[OK] Analysis report saved: {report_path}")

    def run(self):
        """Run complete analysis pipeline"""
        print("[INFO] Starting Step7 Multi-Horizon Factor Filtering Analysis")
        print(f"[INFO] TQDM available: {HAS_TQDM}")

        try:
            # 1. Load data
            self.load_data()

            # 2. Analyze all factors
            self.process_all_factors()

            # 3. Apply classification rules
            self.apply_classification_rules()

            # 4. Export data
            self.export_final_data()

            # 5. Generate report
            self.generate_report()

            print("[SUCCESS] Step7 analysis completed!")
            print("Final results:")
            for result_type, factors in self.final_results.items():
                print(f"  {result_type}: {len(factors)} factors")

        except Exception as e:
            print(f"[ERROR] Error occurred during analysis: {e}")
            raise


if __name__ == "__main__":
    analyzer = HorizonAnalyzer()
    analyzer.run()