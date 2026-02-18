import io
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import time
import shap 
from typing import Dict, List, Tuple, Any, Optional
# No need to import streamlit_components.v1 explicitly here unless using HTML/JS plots
# The helper function uses st.pyplot() which is the robust method for Matplotlib SHAP.

from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_regression, mutual_info_regression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.inspection import permutation_importance
from sklearn.exceptions import NotFittedError 
import seaborn as sns 
from scipy.stats import pearsonr

# Optional libraries
try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None
try:
    from lightgbm import LGBMRegressor
except Exception:
    LGBMRegressor = None
    
# --- SHAP Initialization (FINAL ROBUST FIX) ---
try:
    import shap
    # CRITICAL: We avoid calling any initialization functions (like initjs) at startup,
    # as these are the main source of Streamlit import errors.
    st.set_option('deprecation.showPyplotGlobalUse', False) 
    try:
        shap.plots.initjs()
    except Exception as e:
        # We log the actual error to the console, but ensure 'shap' is None only if the import fails.
        # print(f"SHAP import failed: {e}")
        # Pass if the version is too old or too new and doesn't need plots.initjs
        shap = None
        pass 
        
    st.set_option('deprecation.showPyplotGlobalUse', False)
except Exception:
    # Only set shap to None if the import itself fails.
    shap = None

# --- Streamlit Configuration and Session State Initialization ---
st.set_page_config(page_title="Ultimate XAI Predictive Genomics Dashboard", layout="wide")# We log the actual error to the console, but ensure 'shap' is None only if the import fails.
st.title("🌽Explainable AI–Driven Predictive Genomics-CO(H)M 8 × CO(H)M9")
st.caption("Maximized Features: Automatic Trait Direction, Calibration, SHAP, Distribution Plots, and Efficient Caching.")

if 'analysis_results' not in st.session_state: st.session_state['analysis_results'] = None
if 'analysis_ran' not in st.session_state: st.session_state['analysis_ran'] = False
if 'log_messages' not in st.session_state: st.session_state['log_messages'] = []

RNG = np.random.default_rng(42)

# =============================================================
# --- LOGGING & UTILITY FUNCTIONS (CODE 1) ---
# =============================================================

def log_message(message: str, level: str = "INFO"):
    """Adds a timestamped message to the session state log."""
    timestamp = time.strftime("%H:%M:%S")
    st.session_state['log_messages'].append(f"[{timestamp}] [{level}] {message}")

def display_log():
    """Displays the execution log in an expander."""
    with st.expander("📝 Execution and Debug Log"):
        st.code('\n'.join(st.session_state['log_messages'][-50:]), language='log')

# --- SHAP PLOTTING HELPER (NEW ROBUST FUNCTION) ---
def st_shap_plot(fig=None):
    """Renders a Matplotlib figure (or the current figure) and closes it."""
    if fig is None:
        fig = plt.gcf()
    
    # Check if the figure has content before plotting
    if fig.axes:
        st.pyplot(fig)
    
    # Crucial: Close the figure handle to prevent resource/memory issues in Streamlit
    plt.close(fig)

def get_cv_splits(X: pd.DataFrame, y: pd.Series, cv_type: str, n_splits: int) -> List[Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]:
    """Handles KFold or ShuffleSplit CV based on user choice, with LOOCV fallback."""
    num_samples = len(X)
    
    if num_samples <= 1: 
        log_message(f"Sample size {num_samples}: not enough data for CV.", "ERROR")
        return []
    
    if num_samples <= 4:
        log_message("Small sample size (N<=4): using Leave-One-Out CV.", "WARNING")
        return [(X.drop(idx), X.loc[[idx]], y.drop(idx), y.loc[[idx]]) for idx in X.index]
    
    if cv_type == 'KFold':
        n_splits_actual = min(n_splits, num_samples)
        kf = KFold(n_splits=n_splits_actual, shuffle=True, random_state=42)
        log_message(f"Using {n_splits_actual}-Fold Cross-Validation (KFold).")
        return [(X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]) for tr, te in kf.split(X)]
    else: # ShuffleSplit
        ss = ShuffleSplit(n_splits=n_splits, test_size=0.25, random_state=42)
        log_message(f"Using ShuffleSplit with {n_splits} iterations (test_size=0.25).")
        return [(X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]) for tr, te in ss.split(X)]
        
def detect_trait_direction(trait_name: str) -> str:
    """Automatically determines if a trait should be MAXIMIZED or MINIMIZED."""
    lower_name = trait_name.lower()
    if 'yield' in lower_name or 'resistance' in lower_name or 'tolerance' in lower_name or 'height' in lower_name: 
        return "maximize"
    if 'score' in lower_name or 'disease' in lower_name or 'time' in lower_name or 'days' in lower_name or 'susceptibility' in lower_name: 
        return "minimize"
    return "maximize"

# =============================================================
# --- CACHED DATA PROCESSING AND PLOTTING FUNCTIONS (CODE 1) ---
# =============================================================

@st.cache_data(show_spinner=False)
def demo_data(n_snps: int = 800) -> Tuple[pd.DataFrame, pd.DataFrame]:
    samples = ["COHM8A", "COHM8B", "COHM9A", "COHM9B"]; snp_cols = [f"SNP{i:04d}" for i in range(1, n_snps + 1)]
    mapping = {0: "AA", 1: "AB", 2: "BB"}
    G = pd.DataFrame(RNG.integers(0, 3, size=(len(samples), n_snps)), columns=snp_cols, index=samples).applymap(lambda x: mapping[int(x)])
    G.insert(0, "sample_id", samples)
    base = {"COHM8A": (8.4, 0.70, 0.86), "COHM8B": (8.1, 0.68, 0.83), "COHM9A": (9.2, 0.80, 0.90), "COHM9B": (8.9, 0.78, 0.88)}
    P = pd.DataFrame([{"sample_id": k, "yield_t_ha": v[0], "drought_tolerance": v[1], "disease_resistance": v[2]} for k, v in base.items()])
    log_message("Generated mock data with 800 SNPs for 4 parental lines.")
    return G, P

@st.cache_data(show_spinner=False)
def encode_genotypes(geno: pd.DataFrame) -> pd.DataFrame:
    def enc_col(col):
        if np.issubdtype(col.dtype, np.number): return col.astype(float)
        s = (col.astype(str).str.upper().str.replace('/', '', regex=False).str.replace('|', '', regex=False).str.replace('-', '', regex=False))
        mp = {"AA": 0.0, "AB": 1.0, "BA": 1.0, "BB": 2.0, "NA": np.nan}; 
        return s.map(lambda x: mp.get(x, np.nan)).astype(float)
    snp_cols = [c for c, dtype in geno.dtypes.items() if c != 'sample_id']
    log_message("Genotypes encoded (AA->0, AB->1, BB->2).")
    return geno[snp_cols].apply(enc_col)

@st.cache_data(show_spinner=False)
def build_genetic_features(G: pd.DataFrame, epi_pairs: int = 150) -> pd.DataFrame:
    H = (G == 1.0).astype(float); inter = {}; cols = list(G.columns)
    if epi_pairs > 0 and len(cols) >= 2:
        step = max(1, len(cols)//(epi_pairs*2)); picked = cols[::step][:epi_pairs*2]
        for i in range(0, len(picked)-1, 2):
            a, b = picked[i], picked[i+1]; inter[f"EPI_{a}_{b}"] = (G[a]-1.0) * (G[b]-1.0)
    I = pd.DataFrame(inter, index=G.index) if inter else pd.DataFrame(index=G.index)
    X = pd.concat([G.add_prefix("ADD_"), H.add_prefix("DOM_"), I], axis=1)
    log_message(f"Feature engineering complete. Total features: {X.shape[1]} (including {len(I.columns)} epistasis pairs).")
    return X

@st.cache_data(show_spinner=False)
def prep_matrix(X: pd.DataFrame) -> Tuple[pd.DataFrame, SimpleImputer, StandardScaler]:
    imp = SimpleImputer(strategy='mean'); scl = StandardScaler()
    Ximp = pd.DataFrame(imp.fit_transform(X), index=X.index, columns=X.columns)
    Xs = pd.DataFrame(scl.fit_transform(Ximp), index=X.index, columns=X.columns)
    log_message(f"Data matrix prep: Imputed missing values and scaled features.")
    return Xs, imp, scl

@st.cache_data(show_spinner=True)
def simulate_offspring(G: pd.DataFrame, females: List[str], males: List[str], n: int) -> pd.DataFrame:
    rng = np.random.default_rng(7); snps = G.columns.to_numpy(); blocks = []
    try: 
        f_geno = G.loc[females].to_numpy(dtype=float); 
        m_geno = G.loc[males].to_numpy(dtype=float)
    except KeyError as e: 
        st.error(f"Simulation Error: Parent {e} not found."); 
        log_message(f"Parent {e} not found for simulation.", "ERROR")
        return pd.DataFrame(columns=snps)
    
    for i, f in enumerate(females):
        for j, m in enumerate(males):
            pB = (f_geno[i]/2 + m_geno[j]/2) 
            pAA = (1 - pB)**2; pBB = pB**2; pAB = 1.0 - pAA - pBB
            probs = np.stack([pAA, pAB, pBB], axis=-1); 
            rand = rng.random((n, len(snps))); 
            cdf = np.cumsum(probs, axis=-1)
            gmat = (rand[..., None] > cdf).sum(axis=-1).astype(float) 
            
            df = pd.DataFrame(gmat, columns=snps); df["female"], df["male"] = f, m
            df.index = [f"{f}x{m}_sim{k:04d}" for k in range(n)]; blocks.append(df)
            
    total_offspring = n * len(females) * len(males)
    log_message(f"In silico simulation complete: {total_offspring} F1xT1 offspring generated.")
    return pd.concat(blocks, axis=0) if blocks else pd.DataFrame(columns=snps)

# --- PLOTTING FUNCTIONS ---

@st.cache_data(show_spinner=False)
def plot_parental_comparison(P_df: pd.DataFrame, traits: List[str]):
    fig, ax = plt.subplots(figsize=(8, 4))
    P_df[traits].T.plot(kind='bar', ax=ax, rot=0)
    ax.set_title('Parental Trait Comparison'); ax.set_ylabel('Trait Value')
    ax.legend(title='Parent', bbox_to_anchor=(1.05, 1), loc='upper left'); plt.tight_layout()
    return fig

@st.cache_data(show_spinner=False)
def plot_residual_analysis(y_true, y_pred, trait: str):
    residuals = y_true - y_pred; fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.scatter(y_pred, residuals, s=18)
    min_val, max_val = np.nanmin(y_pred), np.nanmax(y_pred)
    ax.hlines(0, min_val, max_val, color='red', linestyle='--')
    ax.set_xlabel('Predicted Value (Ensemble)'); ax.set_ylabel('Residuals (True - Predicted)'); ax.set_title(f'Residual Plot — {trait}'); plt.tight_layout()
    return fig

@st.cache_data(show_spinner=False)
def plot_calibration(y_true, y_pred, trait: str):
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    df = pd.DataFrame({'true': y_true, 'pred': y_pred}).sort_values('pred').dropna()
    if df.empty: return plt.figure()
        
    n_bins = max(4, min(10, len(df)//2)) 
    df['bin'] = pd.cut(df['pred'], bins=n_bins, labels=False, include_lowest=True)
    cal_df = df.groupby('bin').agg(mean_pred=('pred', 'mean'), mean_true=('true', 'mean')).dropna()
    
    if cal_df.empty: return plt.figure()

    ax.plot(cal_df['mean_pred'], cal_df['mean_true'], marker='o', linestyle='-', label='Model Calibration')
    min_val = min(y_true.min(), y_pred.min()); max_val = max(y_true.max(), y_pred.max())
    if min_val < max_val:
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Calibration')
    ax.set_title(f'Calibration Plot — {trait}'); ax.set_xlabel('Mean Predicted Value'); ax.set_ylabel('Mean True Value'); ax.legend(fontsize=8); plt.tight_layout()
    return fig

@st.cache_data(show_spinner=False)
def plot_feature_correlation(X_p_s: pd.DataFrame, P_df: pd.DataFrame, kept_cols: List[str]):
    plot_cols = kept_cols[:40] 
    data_for_corr = pd.concat([X_p_s[plot_cols], P_df], axis=1).dropna()
    if data_for_corr.empty:
        log_message("Feature correlation failed: No common, non-NA data points.", "ERROR")
        return plt.figure()
        
    corr_matrix = data_for_corr[plot_cols + P_df.columns.tolist()].corr()
    trait_corr = corr_matrix.loc[plot_cols, P_df.columns.tolist()]
    
    fig_height = max(5, len(plot_cols) * 0.25 + 1.5)
    fig_width = max(5, len(P_df.columns) * 1.5 + 1)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    sns.heatmap(trait_corr, annot=True, fmt=".2f", cmap='vlag', center=0, linewidths=.5, linecolor='black', cbar_kws={'label': 'Pearson Correlation (r)'}, ax=ax)
    ax.set_title(f"Correlation: Selected Features vs. Phenotypic Traits (Top {len(plot_cols)})"); 
    ax.tick_params(axis='x', rotation=45); ax.tick_params(axis='y', rotation=0); plt.tight_layout()
    return fig

@st.cache_data(show_spinner=False)
def plot_offspring_distribution(off_scores: pd.DataFrame, successful_traits: List[str]):
    n_plots = len(successful_traits); cols = min(n_plots, 4); rows = (n_plots + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows)); 
    axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]
    
    for i, trait in enumerate(successful_traits):
        sns.histplot(off_scores[trait].dropna(), kde=True, ax=axes[i], bins=20, color='skyblue'); 
        axes[i].axvline(off_scores[trait].mean(), color='red', linestyle='--', label='Mean'); 
        axes[i].set_title(f'Distribution: Predicted {trait}', fontsize=10); 
        axes[i].legend(fontsize=8)
    
    for j in range(i + 1, len(axes)): 
        fig.delaxes(axes[j]); 
    
    plt.tight_layout()
    return fig


# -------------------------------------------------------------
# Models Configuration
# -------------------------------------------------------------
def get_models_config(use_xgb: bool, use_lgbm: bool, use_mlp: bool, gpu: bool) -> Tuple[Dict[str, object], Dict[str, dict]]:
    models = {"RandomForest": RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=42)}
    params_config = {"RandomForest": {"n_estimators": 500, "n_jobs": -1, "random_state": 42}}
    
    if use_mlp: 
        mlp_params = dict(hidden_layer_sizes=(384, 192), learning_rate_init=2e-3, max_iter=350, random_state=42)
        models["MLP"] = MLPRegressor(**mlp_params)
        params_config["MLP"] = mlp_params
        
    if use_xgb and XGBRegressor is not None:
        xgb_params = dict(n_estimators=500, max_depth=6, subsample=0.8, colsample_bytree=0.8, learning_rate=0.05, random_state=42, n_jobs=-1)
        xgb_params.update(tree_method='gpu_hist' if gpu else 'hist'); 
        models["XGBoost"] = XGBRegressor(**xgb_params)
        params_config["XGBoost"] = xgb_params
        
    if use_lgbm and LGBMRegressor is not None:
        lgbm_params = dict(n_estimators=600, learning_rate=0.05, num_leaves=64, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
        if gpu: lgbm_params.update(device_type='gpu'); 
        models["LightGBM"] = LGBMRegressor(**lgbm_params)
        params_config["LightGBM"] = lgbm_params
        
    log_message(f"Model ensemble configured: {list(models.keys())}.", "SETUP")
    return models, params_config


# =============================================================
# --- CORE LOGIC (RUN FUNCTION) (CODE 1 w/ CODE 2 metrics) ---
# =============================================================

@st.cache_data(show_spinner=False)
def run_full_analysis(G_raw: pd.DataFrame, P: pd.DataFrame, parents: List[str], traits: List[str], _config: Dict[str, Any]):
    """The main analysis pipeline."""
    
    # Unpack config
    offspring_n, epi_pairs = _config['sim']['offspring_n'], _config['sim']['epi_pairs']
    var_thresh, kb_best = _config['feat']['var_thresh'], _config['feat']['kb_best']
    cv_type, n_splits = _config['cv']['cv_type'], _config['cv']['n_splits']
    w_yield, w_drought, w_disease = _config['weights']['yield'], _config['weights']['drought'], _config['weights']['disease']
    all_models, all_params = _config['models']['all_models'], _config['models']['all_params']
    
    # --- 1. Data Prep & Feature Engineering ---
    G = encode_genotypes(G_raw); G_par = G.loc[parents]
    
    females = ["COHM8A","COHM8B"] if all(p in parents for p in ["COHM8A", "COHM8B"]) else [parents[0]]
    males = ["COHM9A","COHM9B"] if all(p in parents for p in ["COHM9A", "COHM9B"]) else [parents[1]]
    
    off = simulate_offspring(G_par, females, males, n=offspring_n)
    if off.empty: return {"error": "Offspring simulation failed."}

    X_all = build_genetic_features(pd.concat([G_par, off[G_par.columns]]), epi_pairs=epi_pairs)
    Xp, Xo = X_all.loc[G_par.index], X_all.loc[off.index]
    if Xp.shape[1] == 0: return {"error": "No genetic features could be generated."}
        
    Xp_s, imp, scl = prep_matrix(Xp)
    Xo_s = pd.DataFrame(scl.transform(imp.transform(Xo)), index=Xo.index, columns=Xp_s.columns)

    results = {}; feature_stats = {};

    # --- 2. Train + Predict Loop ---
    for trait in traits:
        log_message(f"Starting pipeline for TRAIT: {trait}", "PROCESS")
        y = P[trait].loc[Xp_s.index].astype(float)
        
        # Feature Selection (Variance Threshold & SelectKBest)
        sel_var = VarianceThreshold(threshold=var_thresh); Xv = pd.DataFrame(sel_var.fit_transform(Xp_s), index=Xp_s.index)
        kept_cols_var = Xp_s.columns[sel_var.get_support(indices=True)]

        try:
            score_func, score_name = f_regression, "F-Regression"; skb = SelectKBest(score_func=score_func, k=min(kb_best, Xv.shape[1])); skb.fit(Xv, y)
        except ValueError: 
            score_func, score_name = mutual_info_regression, "Mutual Info Regression"; skb = SelectKBest(score_func=score_func, k=min(kb_best, Xv.shape[1])); skb.fit(Xv, y)
        except Exception as e: 
            log_message(f"Feature selection failed for {trait}: {e}", "WARNING")
            continue
            
        kept_cols = kept_cols_var[skb.get_support(indices=True)]
        if len(kept_cols) == 0: 
            log_message(f"No features selected for {trait}.", "WARNING")
            continue
            
        Xp_sel, Xo_sel = Xp_s[kept_cols], Xo_s[kept_cols]
        feature_stats[trait] = {"Final Features (k)": len(kept_cols), "Selection Method": score_name}
        log_message(f"Selected {len(kept_cols)} features for {trait} using {score_name}.")

        # CV loop for metrics
        splits = get_cv_splits(Xp_sel, y, cv_type, n_splits)
        if not splits: continue 
        oof_true = []; oof_pred = {name: [] for name in all_models}; metrics = {}
        
        for Xtr, Xte, ytr, yte in splits:
            for name, model in all_models.items():
                try: 
                    model.fit(Xtr, ytr); 
                    oof_pred[name].extend(model.predict(Xte))
                except Exception: 
                    oof_pred[name].extend(np.full(len(Xte), np.nan))
            oof_true.extend(yte.values)

        # Metrics Calculation & Ensemble (Improved with Pearson r and MSE)
        oof_true = np.array(oof_true); ens_stack = []
        for name, preds in oof_pred.items():
            preds = np.array(preds); valid_idx = ~np.isnan(preds) 
            if np.sum(valid_idx) > 1 and np.std(oof_true[valid_idx]) > 1e-9: 
                r2 = float(r2_score(oof_true[valid_idx], preds[valid_idx]))
                pearson = float(np.corrcoef(oof_true[valid_idx], preds[valid_idx])[0,1])
                metrics[name] = {"r2": r2, "pearson_r": pearson}
                ens_stack.append(preds)
            else:
                metrics[name] = {"r2": np.nan, "pearson_r": np.nan}
        
        # Ensemble Calculation
        ens = np.full_like(oof_true, np.nan)
        if ens_stack:
            stacked_preds = np.column_stack([p for p in ens_stack if not np.all(np.isnan(p))])
            ens = np.nanmean(stacked_preds, axis=1) 
            valid_ens_idx = ~np.isnan(ens)
            if np.sum(valid_ens_idx) > 1 and np.std(oof_true[valid_ens_idx]) > 1e-9:
                r2 = float(r2_score(oof_true[valid_ens_idx], ens[valid_ens_idx]))
                pearson = float(np.corrcoef(oof_true[valid_ens_idx], ens[valid_ens_idx])[0,1])
                mse = float(mean_squared_error(oof_true[valid_ens_idx], ens[valid_ens_idx]))
                metrics["Ensemble"] = {"r2": r2, "pearson_r": pearson, "mse": mse}
                log_message(f"Ensemble CV complete: R2={r2:.3f}, Pearson_r={pearson:.3f}, MSE={mse:.3f}")
            else: 
                metrics["Ensemble"] = {"r2": np.nan, "pearson_r": np.nan, "mse": np.nan}
        else: 
            metrics["Ensemble"] = {"r2": np.nan, "pearson_r": np.nan, "mse": np.nan}


        # Final fit on all parents & Offspring Prediction (FIXED)
        final_models_for_pred = {}
        for name, model in all_models.items(): 
            try: 
                model.fit(Xp_sel, y)
                final_models_for_pred[name] = model # Only store if fit succeeds
                log_message(f"Model {name} successfully fitted on all parental data for {trait}.", "INFO")
            except Exception as e: 
                # Log failure and skip this model for final prediction
                log_message(f"Final fit failed for model {name} on trait {trait}: {e}", "ERROR")

        off_pred = {}
        for name, model in final_models_for_pred.items():
            if hasattr(model, 'predict'):
                try:
                    off_pred[name] = model.predict(Xo_sel)
                except Exception as e:
                    # Catch prediction errors
                    log_message(f"Prediction failed for fitted model {name} on trait {trait}: {e}", "ERROR")

        # off_pred is now a dictionary of successful predictions
        if off_pred:
             off_ens = np.nanmean(np.column_stack(list(off_pred.values())), axis=1)
        else:
             off_ens = np.full(len(Xo_sel), np.nan) # Ensure size matches offspring if no models fit
             
        log_message("Final models trained and offspring predictions generated.", "INFO")


        # Visuals Generation (Scatter, Residual, Calibration, Permutation)
        fig1 = plt.figure(figsize=(4.4,4.4)); plt.scatter(oof_true, ens, s=18)
        
        # Ensure we check for valid indices for plotting diagnostics too
        if 'valid_ens_idx' not in locals():
            valid_ens_idx = ~np.isnan(ens)
        
        non_nan_ens = ens[valid_ens_idx]; non_nan_true = oof_true[valid_ens_idx]
        if len(non_nan_ens) > 0:
            lims = [min(non_nan_true.min(), non_nan_ens.min()), max(non_nan_true.max(), non_nan_ens.max())]
            if lims[0] < lims[1]: plt.plot(lims, lims, 'r--'); 
        plt.xlabel("True"); plt.ylabel("Predicted")
        r2_val = metrics['Ensemble'].get('r2')
        plt.title(f"{trait} — Ens. (R²: {r2_val:.2f})" if not np.isnan(r2_val) else f"{trait} — Ens. (R²: N/A)")
        
        # Only plot diagnostics if we have valid ensemble CV data points
        if np.sum(valid_ens_idx) > 1:
            fig_res = plot_residual_analysis(oof_true[valid_ens_idx], ens[valid_ens_idx], trait)
            fig_cal = plot_calibration(oof_true[valid_ens_idx], ens[valid_ens_idx], trait)
        else:
            fig_res = plt.figure(); fig_cal = plt.figure() # Empty figures to prevent errors

        fig2 = None
        try: 
            # Use the successfully fitted RF model from the current trait run
            rf = final_models_for_pred.get("RandomForest")
            r2_rf = metrics.get("RandomForest", {}).get("r2", -2.0)
            if rf and r2_rf > -1.0: 
                r = permutation_importance(rf, Xp_sel, y, n_repeats=6, random_state=42, n_jobs=-1)
                idx = np.argsort(r.importances_mean)[-20:]
                fig2 = plt.figure(figsize=(5,5))
                plt.barh(range(len(idx)), r.importances_mean[idx])
                plt.yticks(range(len(idx)), Xp_sel.columns[idx])
                plt.xlabel("Importance Mean")
                plt.title(f"Permutation importance — {trait}")
        except Exception as e: 
            log_message(f"Permutation importance failed for {trait}: {e}", "WARNING")
            pass
        
        results[trait] = {"metrics": metrics, "figs": {"scatter": fig1, "perm": fig2, "residual": fig_res, "calibration": fig_cal},
                          "offspring_pred": off_ens, "kept_cols": kept_cols, "Xp_sel": Xp_sel}

    # --- 3. Optimization & Ranking ---
    successful_traits = [t for t in traits if t in results and not np.all(np.isnan(results[t]["offspring_pred"]))]
    off_scores = pd.DataFrame(index=off.index); pareto_fig = None
    
    if successful_traits:
        for trait in successful_traits: off_scores[trait] = results[trait]["offspring_pred"] 
        
        weights = {"yield_t_ha": w_yield, "yield": w_yield, "drought_tolerance": w_drought, "disease_resistance": w_disease}
        wvec = np.array([weights.get(t, 0.0) for t in successful_traits], dtype=float)
        wvec = wvec / (wvec.sum() if wvec.sum() != 0 else 1.0)
        
        for t in successful_traits:
            v = off_scores[t].values
            v_min = np.nanmin(v); v_max = np.nanmax(v)
            v_norm = (v - v_min) / (v_max - v_min + 1e-9)
            if detect_trait_direction(t) == "minimize": v_norm = 1.0 - v_norm 
            
            off_scores[f"D_{t}"] = v_norm
            off_scores[f"Direction_{t}"] = detect_trait_direction(t)
        
        off_scores["Composite"] = (off_scores[[f"D_{t}" for t in successful_traits]].values @ wvec)
        off_scores.sort_values(by="Composite", ascending=False, inplace=True)
        
        # CODE 2 Fix: Insert parent columns *before* using off_scores for downstream ranking/display
        off_scores.insert(0, "female", off.loc[off_scores.index, "female"])
        off_scores.insert(1, "male", off.loc[off_scores.index, "male"])

        log_message(f"Multi-objective optimization complete. Top hybrid: {off_scores.iloc[0]['female']} x {off_scores.iloc[0]['male']}.", "END")

        if len(successful_traits) >= 2:
            trait1, trait2 = successful_traits[:2]; A = off_scores[[trait1, trait2]].values
            is_pareto_final = np.ones(A.shape[0], dtype=bool)
            for i in range(A.shape[0]):
                if np.any(np.all(A >= A[i], axis=1) & np.any(A > A[i], axis=1)): is_pareto_final[i] = False
            
            pareto_fig = plt.figure(figsize=(5,4))
            plt.scatter(A[:,0], A[:,1], s=8, label="All Offspring", alpha=0.6)
            plt.scatter(A[is_pareto_final,0], A[is_pareto_final,1], s=30, c='red', label="Pareto Front", alpha=0.9)
            plt.xlabel(trait1); plt.ylabel(trait2); plt.title(f"Pareto Front: {trait1} vs. {trait2}"); plt.legend()

    return {
        "results": results, "off_scores": off_scores, "feature_stats": feature_stats,
        "pareto_fig": pareto_fig, "Xp_s": Xp_s, "P": P, "G_par": G_par, "off": off
    }

# =============================================================
# --- STREAMLIT UI (CONTROL FLOW AND DISPLAY) ---
# =============================================================

# --- Sidebar Inputs ---
st.sidebar.header("1. Data & Simulation Setup")
mode = st.sidebar.radio("Load data", ["Demo CO(H)M 8 & 9", "Upload CSVs"], index=0)
offspring_n = st.sidebar.slider("Offspring per cross (N)", 100, 5000, 500, step=100)
epi_pairs = st.sidebar.slider("Epistasis pairs (K)", 0, 500, 200, step=50)

st.sidebar.header("2. Model & Feature Selection")
use_xgb = st.sidebar.checkbox("XGBoost", True); use_lgbm = st.sidebar.checkbox("LightGBM", True)
use_mlp = st.sidebar.checkbox("MLP (DNN)", True); use_gpu = st.sidebar.checkbox("Try GPU (if available)", False)

st.sidebar.subheader("Advanced CV Settings")
cv_type = st.sidebar.selectbox("CV Strategy", ['KFold', 'ShuffleSplit'])
n_splits = st.sidebar.slider("CV Folds/Repeats", 2, 10, 5)

st.sidebar.subheader("Feature Filtering")
var_thresh = st.sidebar.slider("Variance threshold", 0.0, 0.5, 0.05, 0.01)
kb_best = st.sidebar.slider("SelectKBest per trait", 20, 500, 150, step=25)

st.sidebar.header("3. Optimization Weights")
w_yield = st.sidebar.slider("Yield", 0.0, 1.0, 0.5, 0.05)
w_drought = st.sidebar.slider("Drought tol.", 0.0, 1.0, 0.25, 0.05)
w_disease = st.sidebar.slider("Disease res.", 0.0, 1.0, 0.25, 0.05)

# --- Data Loading and Filtering ---
gfile = st.sidebar.file_uploader("Upload parental_genotypes.csv", type=["csv"]) if mode == "Upload CSVs" else None
pfile = st.sidebar.file_uploader("Upload phenotypes.csv", type=["csv"]) if mode == "Upload CSVs" else None

P, G_raw, parents, available_traits = None, None, [], []
if mode == "Demo CO(H)M 8 & 9" or (gfile and pfile):
    try:
        st.session_state['log_messages'] = []
        log_message("Attempting to load data...", "START")
        
        if mode == "Demo CO(H)M 8 & 9": geno_df, pheno_df = demo_data(n_snps=800)
        else: geno_df = pd.read_csv(gfile); pheno_df = pd.read_csv(pfile)
            
        G_raw = geno_df.set_index("sample_id"); P = pheno_df.set_index("sample_id")
        all_parents = list(set(G_raw.index) & set(P.index))
        
        parents = [p for p in ["COHM8A", "COHM8B", "COHM9A", "COHM9B"] if p in all_parents] if mode == "Demo CO(H)M 8 & 9" else all_parents
        if len(parents) < 2: st.error(f"Need $\ge 2$ common parents. Found {len(parents)}."); st.stop()
            
        G_raw = G_raw.loc[parents]; P = P.loc[parents]; available_traits = P.columns.tolist()
        log_message(f"Data loaded successfully for {len(parents)} parents.", "INFO")
        
    except Exception as e: 
        log_message(f"Data loading error: {e}", "FATAL")
        st.error(f"Data loading error: {e}"); st.stop()
else: st.info("Please select data source or upload both CSVs."); st.stop()

default_traits = [t for t in ["yield_t_ha", "yield", "drought_tolerance", "disease_resistance"] if t in available_traits]
traits = st.multiselect("Traits to model", options=available_traits, default=default_traits)
if not traits: st.warning("Select at least one trait."); st.stop()

# --- RUN CONTROL BUTTON (Applying the Hashing Fix) ---
current_config = {
    'sim': {'offspring_n': offspring_n, 'epi_pairs': epi_pairs}, 
    'feat': {'var_thresh': var_thresh, 'kb_best': kb_best},
    'cv': {'cv_type': cv_type, 'n_splits': n_splits},
    'weights': {'yield': w_yield, 'drought': w_drought, 'disease': w_disease},
    'models': {'all_models': get_models_config(use_xgb, use_lgbm, use_mlp, use_gpu)[0],
               'all_params': get_models_config(use_xgb, use_lgbm, use_mlp, use_gpu)[1]}, 
    'traits': tuple(traits)
}

if st.button("▶️ RUN FULL ANALYSIS PIPELINE", type="primary"):
    st.session_state['log_messages'] = []
    log_message("Starting analysis...", "START")
    with st.spinner("Executing Model Training, Simulation, and Optimization..."):
        st.session_state['analysis_results'] = run_full_analysis(G_raw, P, parents, traits, current_config)
        st.session_state['analysis_ran'] = "error" not in st.session_state['analysis_results']
        if not st.session_state['analysis_ran']: 
            log_message(f"Analysis failed: {st.session_state['analysis_results']['error']}", "FATAL")
            st.error(f"Analysis Failed: {st.session_state['analysis_results']['error']}")
        else: 
            st.success("✅ Analysis Complete! Switch to the tabs below.")

if not st.session_state['analysis_ran']: display_log(); st.info("Configure parameters and click the button to begin the analysis."); st.stop()

# --- Assign Results ---
try:
    results = st.session_state['analysis_results']['results']
    off_scores = st.session_state['analysis_results']['off_scores']
    feature_stats = st.session_state['analysis_results']['feature_stats']
    pareto_fig = st.session_state['analysis_results']['pareto_fig']
    Xp_s = st.session_state['analysis_results']['Xp_s']
    P_data = st.session_state['analysis_results']['P']
    G_par = st.session_state['analysis_results']['G_par']
    off = st.session_state['analysis_results']['off']
    successful_traits = [t for t in traits if t in results and not np.all(np.isnan(results[t]["offspring_pred"]))]
except KeyError:
    st.error("Incomplete analysis results. Please re-run the pipeline.")
    st.stop()


# =============================================================
# --- TABBED DASHBOARD LAYOUT (MERGED LOGIC) ---
# =============================================================

st.markdown("---")
st.header("Results Dashboard")

tab_metrics, tab_xai, tab_ranking, tab_data = st.tabs([
    "📊 Metrics & Distribution", "💡 Explainability (XAI)", "🏆 Hybrid Ranking", "📚 Raw Data & Config"
])

# --- TAB 1: Metrics & Distribution ---
with tab_metrics:
    st.subheader("1. Ensemble Model Performance & Offspring Distribution")
    display_log() 
    
    col_metrics, col_dist = st.columns([1.5, 2.5])
    
    with col_metrics:
        st.markdown("#### Cross-Validation Metrics (Out-Of-Fold Ensemble)")
        if successful_traits:
            mtable = {}
            for t in successful_traits:
                m = results[t]["metrics"]["Ensemble"]
                mse = m.get('mse', np.nan) 
                mtable[t] = [f"{m.get('r2', np.nan):.3f}", f"{m.get('pearson_r', np.nan):.3f}", f"{mse:.3f}"]
            df_metrics_display = pd.DataFrame(mtable, index=["CV R²", "Pearson r", "CV MSE"]).T
            st.dataframe(df_metrics_display, use_container_width=True)
            
            st.markdown("#### Feature Reduction Summary")
            if feature_stats:
                df_feat_stats = pd.DataFrame.from_dict(feature_stats, orient='index')
                st.dataframe(df_feat_stats[['Final Features (k)', 'Selection Method']], use_container_width=True)
        else:
            st.warning("No successful ensemble metrics.")
    
    with col_dist:
        st.markdown("#### Predicted Offspring Distribution")
        if successful_traits:
            fig_dist = plot_offspring_distribution(off_scores, successful_traits)
            st.pyplot(fig_dist); plt.close(fig_dist)
        else:
            st.info("No successful predictions for distribution plot.")
    
    st.markdown("---")
    st.subheader("2. Model Diagnostics: Scatter, Residuals, and Calibration")
    
    for plot_type in ["scatter", "residual", "calibration"]:
        st.markdown(f"##### {plot_type.capitalize()} Plots")
        cols = st.columns(len(successful_traits))
        for t, col in zip(successful_traits, cols):
            with col: 
                fig = results[t]["figs"].get(plot_type)
                if fig: st.pyplot(fig); plt.close(fig)
                else: st.warning(f"Plot missing for {t}")

# --- TAB 2: Explainability (XAI) ---
with tab_xai:
    st.subheader("Feature Importance and SHAP Analysis")

    col_perm, col_corr = st.columns([1.2, 1.8])

    with col_perm:
        st.markdown("#### Permutation Importance (Random Forest)")
        if successful_traits:
            xai_trait = st.selectbox("Select Trait for Permutation Plot:", successful_traits, key='perm_select')
            fig = results[xai_trait]["figs"].get("perm")
            if fig: st.pyplot(fig); plt.close(fig)
            else: st.info("Permutation importance unavailable (RF model may have failed).")
        else:
            st.info("No traits successfully modeled.")

    with col_corr:
        st.markdown("#### Feature-Trait Correlation Heatmap")
        if successful_traits:
            all_kept_cols = sorted(list(set(col for t in successful_traits for col in results[t]["kept_cols"])))
            if all_kept_cols:
                st.info(f"Showing correlation for {len(all_kept_cols)} unique selected features (limited to top 40 for display).")
                fig_corr = plot_feature_correlation(Xp_s, P_data, all_kept_cols); 
                st.pyplot(fig_corr); plt.close(fig_corr)
            else: st.info("No features selected across any trait.")
        else: 
            st.info("No traits successfully modeled.")

    st.markdown("---")
    st.markdown("#### SHAP Analysis (Deep Feature Contribution)")
    if not successful_traits: 
        st.info("No traits modeled successfully.")
    else:
        target_trait = st.selectbox("Trait to Explain with SHAP:", successful_traits, key='shap_select')
        is_shap_ready = 'RandomForest' in current_config['models']['all_models'] and target_trait in results
        
        if st.button("Run SHAP Visualization (Warning: Can be very slow)", key='run_shap_button'):
            if shap is None:
                st.error("Install shap first: `pip install shap`")
            elif not is_shap_ready:
                st.error("RF model not available or trait failed to model.")
            elif not results[target_trait]["kept_cols"].size:
                st.error("No features selected for this trait.")
            else:
                with st.spinner(f"Running SHAP for {target_trait}..."):
                    try:
                        kept_cols = results[target_trait]["kept_cols"]
                        X_small = Xp_s[kept_cols]
                        
                        # SHAP FIX: Re-instantiate and fit a fresh model on X_small
                        rf_params = current_config['models']['all_params']['RandomForest']
                        model_for_shap = RandomForestRegressor(**rf_params) # Fresh instance
                        
                        y_train_shap = P_data[target_trait].loc[X_small.index].astype(float).dropna()
                        X_small = X_small.loc[y_train_shap.index] # Align X and y indices
                        
                        # --- FIX: Use conditional logic instead of 'return' ---
                        if len(X_small) == 0:
                            st.error("No valid data points available for SHAP analysis after alignment.")
                            log_message("No valid data points available for SHAP analysis.", "ERROR")
                        else: # Only proceed if data is valid
                            model_for_shap.fit(X_small, y_train_shap)
                            
                            explainer = shap.TreeExplainer(model_for_shap, X_small); 
                            sv = explainer.shap_values(X_small)
                            
                            if isinstance(sv, list): sv = sv[0]
                            
                            # 1. SUMMARY PLOT (Bar type is often clearer)
                            st.markdown("##### Feature Importance (Mean Absolute SHAP Value)")
                            plt.figure(figsize=(8,6)) 
                            shap.summary_plot(sv, X_small, plot_type="bar", show=False)
                            st_shap_plot(plt.gcf())
                            
                            # 2. BEESWARM PLOT (Detailed Feature Impact)
                            st.markdown("##### Detailed Feature Impact (Beeswarm Plot)")
                            plt.figure(figsize=(8,6)) 
                            shap.summary_plot(sv, X_small, show=False)
                            st_shap_plot(plt.gcf())

                            log_message(f"SHAP computation complete for {target_trait}.", "INFO")
                            st.success("SHAP computation complete.")
                        # --- FIX END ---
                        
                    except Exception as e: 
                        log_message(f"SHAP failed: {e}", "ERROR")
                        st.error(f"SHAP failed: {e}")

# --- TAB 3: Hybrid Ranking ---
with tab_ranking:
    st.subheader("1. Optimal Hybrid Cross Recommendation")
    if not off_scores.empty and "Composite" in off_scores.columns:
        best_cross = off_scores.iloc[0]
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.success(f"The recommended cross is: **{best_cross['female']} x {best_cross['male']}**")
            st.metric("Composite Score (Maximized)", f"{best_cross['Composite']:.4f}")
        
        with col2:
            st.markdown(f"**Predicted Trait Values:**")
            trait_rows = {}
            for t in successful_traits:
                val = best_cross.get(t, np.nan)
                direction = best_cross.get(f'Direction_{t}', 'Max').capitalize()
                desirability = best_cross.get(f'D_{t}', np.nan)
                trait_rows[t] = [f"{val:.3f}", direction, f"{desirability:.3f}"]

            st.dataframe(pd.DataFrame(trait_rows, index=["Value", "Goal", "D_Score"]).T, use_container_width=True)

    st.markdown("---")
    st.subheader("2. Full Ranking Table & Pareto Front")
    
    if pareto_fig:
        st.markdown("##### Trade-off Visualization (Pareto Front)")
        st.pyplot(pareto_fig); plt.close(pareto_fig)
    
    st.markdown("##### Full Hybrid Prediction Table")
    if not off_scores.empty:
        topk = st.slider("Show top K hybrids", 5, min(100, len(off_scores)), 20, key='ranking_slider_tab')
        view = off_scores.copy()
        score_cols = successful_traits + ["Composite"]; 
        display_cols = ["female", "male"] + score_cols
        
        format_dict = {t: "{:.3f}" for t in successful_traits}
        format_dict["Composite"] = "{:.4f}"
        
        st.dataframe(view[display_cols].head(topk).style.format(format_dict), use_container_width=True)
        
        csv_buf = io.StringIO(); view.to_csv(csv_buf); 
        st.download_button("⬇️ Download offspring_predictions.csv", csv_buf.getvalue(), "offspring_predictions.csv")
    else: st.info("No offspring data to display.")

# --- TAB 4: Raw Data & Config ---
with tab_data:
    st.subheader("Parental Phenotypes"); 
    st.dataframe(P_data, use_container_width=True)
    
    st.markdown("##### Parental Trait Distribution & Comparison")
    if available_traits: 
        fig_parent_comp = plot_parental_comparison(P_data, available_traits); 
        st.pyplot(fig_parent_comp); plt.close(fig_parent_comp)
        
    st.markdown("---")
    st.subheader("Parental Encoded Genotypes (G_par) Head")
    st.dataframe(G_par.head(), use_container_width=True)
    st.subheader("Simulated Offspring Genotypes (off) Head")
    st.dataframe(off.head(10), use_container_width=True)
    
    st.markdown("---")
    st.subheader("Model Configuration Parameters")
    st.json(current_config['models']['all_params'])
    
    st.markdown("---")
    st.subheader("Selected Features per Trait")
    if feature_stats:
        selected_trait = st.selectbox("View Final Features for Trait:", list(feature_stats.keys()), key='feature_list_select')
        if selected_trait in results:
            st.markdown(f"**{len(results[selected_trait]['kept_cols'])} Features used in final models:**")
            st.code(json.dumps(results[selected_trait]['kept_cols'].tolist(), indent=2))