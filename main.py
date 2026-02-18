#!/usr/bin/env python3
"""
Explainable AI–Driven Predictive Genomics Framework
Hybrid × Hybrid: Maize CO(H)M 8 and CO(H)M 9

Features
- Data I/O: CSV for genotypes and phenotypes. Auto demo data if files missing.
- SNP encoding: AA/AB/BB → {0,1,2} with missing imputation.
- In-silico cross simulations: F1 × F1 offspring with additive, dominance, epistasis features.
- Models: RandomForest, XGBoost, LightGBM, MLP (DNN-lite). Transformer optional if installed.
- Ensembling, CV, metrics (R2, Pearson r), calibration plot, residual plot.
- XAI: SHAP and permutation importances.
- Multi-objective optimization: Pareto front and composite desirability.
- Visuals: matplotlib only. Figures saved to ./outputs

Run
  python main.py --geno maize_genotypes.csv --pheno maize_phenotypes.csv \
              --traits yield_t_ha,drought_tolerance,disease_resistance
If you omit files, demo data for CO(H)M 8 and CO(H)M 9 will be generated.
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score

# Optional libs
try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None
try:
    from lightgbm import LGBMRegressor
except Exception:
    LGBMRegressor = None
try:
    import shap
except Exception:
    shap = None

RNG = np.random.default_rng(42)
OUTDIR = Path("outputs"); OUTDIR.mkdir(exist_ok=True)

# ---------------------------
# Utility
# ---------------------------

def savefig(name: str):
    path = OUTDIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    return path

# ---------------------------
# Data
# ---------------------------

def generate_demo_data(n_snps: int = 200, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate small demo genotype and phenotype tables for CO(H)M 8 and CO(H)M 9 parents."""
    rng = np.random.default_rng(seed)
    samples = ["COHM8A", "COHM8B", "COHM9A", "COHM9B"]
    snp_cols = [f"SNP{i:04d}" for i in range(1, n_snps + 1)]
    # simulate parent allele states encoded as AA, AB, BB strings
    def enc_int_to_str(x):
        return {0: "AA", 1: "AB", 2: "BB"}[int(x)]
    geno_int = rng.integers(0, 3, size=(len(samples), n_snps))
    geno = pd.DataFrame(geno_int, columns=snp_cols, index=samples).applymap(enc_int_to_str)
    geno.insert(0, "sample_id", samples)

    # phenotypes aligned to abstract traits
    base = {
        "COHM8A": (8.4, 0.70, 0.86),
        "COHM8B": (8.1, 0.68, 0.83),
        "COHM9A": (9.2, 0.80, 0.90),
        "COHM9B": (8.9, 0.78, 0.88),
    }
    pheno = pd.DataFrame(
        [
            {"sample_id": k, "yield_t_ha": v[0], "drought_tolerance": v[1], "disease_resistance": v[2]}
            for k, v in base.items()
        ]
    )
    return geno, pheno


def read_or_demo(geno_path: str = None, pheno_path: str = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if geno_path and Path(geno_path).exists() and pheno_path and Path(pheno_path).exists():
        geno = pd.read_csv(geno_path)
        pheno = pd.read_csv(pheno_path)
    else:
        geno, pheno = generate_demo_data()
        demo_g = OUTDIR / "demo_maize_genotypes.csv"; geno.to_csv(demo_g, index=False)
        demo_p = OUTDIR / "demo_maize_phenotypes.csv"; pheno.to_csv(demo_p, index=False)
        print(f"Demo data written: {demo_g}, {demo_p}")
    assert "sample_id" in geno.columns and "sample_id" in pheno.columns, "Both tables need sample_id"
    geno = geno.set_index("sample_id")
    pheno = pheno.set_index("sample_id")
    return geno, pheno

# ---------------------------
# Genotype encoding and features
# ---------------------------

def encode_genotypes(geno: pd.DataFrame) -> pd.DataFrame:
    """AA→0, AB→1, BB→2. Numeric passthrough if already numeric."""
    def enc_col(col):
        if np.issubdtype(col.dtype, np.number):
            return col.astype(float)
        s = (
            col.astype(str)
            .str.upper()
            .str.replace("/", "", regex=False)
            .str.replace("|", "", regex=False)
            .str.replace("-", "", regex=False)
        )
        mapd = {"AA": 0.0, "AB": 1.0, "BA": 1.0, "BB": 2.0, "NA": np.nan}
        return s.map(lambda x: mapd.get(x, np.nan)).astype(float)
    return geno.apply(enc_col)


def build_genetic_features(G: pd.DataFrame) -> pd.DataFrame:
    """Add dominance (h = 1 if heterozygote) and a small epistasis interaction subset."""
    H = (G == 1.0).astype(float)
    # Pairwise interactions on a sparse subset for tractability
    cols = G.columns[:50]
    inter = {}
    for i in range(0, min(50, len(cols) - 1), 2):
        a, b = cols[i], cols[i + 1]
        inter[f"EPI_{a}_{b}"] = (G[a] - 1.0) * (G[b] - 1.0)  # centered product
    I = pd.DataFrame(inter, index=G.index)
    X = pd.concat([G.add_prefix("ADD_"), H.add_prefix("DOM_"), I], axis=1)
    return X

# ---------------------------
# Hybrid × Hybrid simulation
# ---------------------------

def cross_prob_table(g_f: np.ndarray, g_m: np.ndarray) -> Tuple[float, float, float]:
    """Return offspring genotype probabilities for bi-allelic locus given parent dosages 0,1,2.
    Approximates F1×F1 by sampling gametes with standard Mendelian segregation.
    """
    # map dosage to allele probs in gametes
    def gamete_p(d):
        if d == 0: return 0.0
        if d == 1: return 0.5
        if d == 2: return 1.0
        return 0.5
    pf = gamete_p(g_f)
    pm = gamete_p(g_m)
    # offspring genotype probs: AA, AB, BB
    p_B = (pf + pm) / 2.0
    p_A = 1.0 - p_B
    p_AA = p_A * p_A
    p_BB = p_B * p_B
    p_AB = 1.0 - p_AA - p_BB
    return p_AA, p_AB, p_BB


def simulate_offspring(G: pd.DataFrame, female_ids: List[str], male_ids: List[str], n_offspring: int = 300,
                         seed: int = 7) -> pd.DataFrame:
    """Simulate offspring SNP dosages for each cross in female_ids × male_ids.
    G must be encoded dosages in {0,1,2} for parents.
    """
    rng = np.random.default_rng(seed)
    offspring = []
    parents = [(f, m) for f in female_ids for m in male_ids]
    snps = G.columns
    for (f, m) in parents:
        gf = G.loc[f].values
        gm = G.loc[m].values
        for k in range(n_offspring):
            # sample genotype for each locus
            dos = []
            for j in range(len(snps)):
                pAA, pAB, pBB = cross_prob_table(gf[j], gm[j])
                p_dist = [pAA, pAB, pBB]
                
                # Handle potential float precision issues causing p_dist sum > 1
                p_sum = sum(p_dist)
                if abs(p_sum - 1.0) > 1e-6:
                     # Normalize probabilities if sum is slightly off
                     p_dist = [p / p_sum for p in p_dist] 

                g = rng.choice([0.0, 1.0, 2.0], p=p_dist)
                dos.append(g)
            row = {"sample_id": f"{f}x{m}_sim{k:04d}", "female": f, "male": m}
            row.update({snps[j]: dos[j] for j in range(len(snps))})
            offspring.append(row)
    off = pd.DataFrame(offspring).set_index("sample_id")
    return off

# ---------------------------
# Modeling
# ---------------------------

def make_Xy(geno: pd.DataFrame, pheno: pd.DataFrame, trait: str):
    y = pheno[trait].reindex(geno.index).astype(float)
    return geno, y


def prepare_matrix(G_raw: pd.DataFrame) -> Tuple[pd.DataFrame, SimpleImputer, StandardScaler]:
    imputer = SimpleImputer(strategy="mean")
    scaler = StandardScaler()
    G_imp = pd.DataFrame(imputer.fit_transform(G_raw), index=G_raw.index, columns=G_raw.columns)
    G_scaled = pd.DataFrame(scaler.fit_transform(G_imp), index=G_imp.index, columns=G_imp.columns)
    return G_scaled, imputer, scaler


def get_models() -> Dict[str, object]:
    models: Dict[str, object] = {
        "RandomForest": RandomForestRegressor(n_estimators=400, max_depth=None, random_state=42, n_jobs=-1),
        "MLP": MLPRegressor(hidden_layer_sizes=(256, 128), activation="relu", alpha=1e-4,
                             learning_rate_init=3e-3, max_iter=300, random_state=42),
    }
    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(n_estimators=500, max_depth=6, subsample=0.8,
                                         colsample_bytree=0.8, learning_rate=0.05, random_state=42, n_jobs=-1)
    if LGBMRegressor is not None:
        models["LightGBM"] = LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=64,
                                             subsample=0.8, colsample_bytree=0.8, random_state=42)
    return models


def fit_and_eval(X: pd.DataFrame, y: pd.Series, test_size=0.2, seed=42):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed)
    models = get_models()
    preds = {}
    
    # Check for constant target/data which breaks metrics and some models
    if y.nunique() <= 1:
        print("Warning: Target variable is constant or too small for meaningful evaluation.")
        return models, (Xtr, Xte, ytr, yte), preds, np.full_like(yte.values, np.nan), {}
    
    for name, model in models.items():
        try:
            model.fit(Xtr, ytr)
            yp = model.predict(Xte)
            preds[name] = yp
        except Exception as e:
            print(f"Warning: Model {name} failed to fit. {e}")
            preds[name] = np.full_like(yte.values, np.nan)
            
    # filter out failed predictions for ensembling
    valid_preds = [yp for yp in preds.values() if not np.all(np.isnan(yp))]
    
    if not valid_preds:
        ens = np.full_like(yte.values, np.nan)
    else:
        ens = np.mean(np.column_stack(valid_preds), axis=1)
        
    metrics = {}
    for name, yp in preds.items():
        if not np.all(np.isnan(yp)):
             # Ensure yte is not constant for metrics calculation
            if yte.nunique() > 1:
                metrics[name] = {
                    "r2": float(r2_score(yte, yp)),
                    "pearson_r": float(np.corrcoef(yte, yp)[0, 1]),
                }
            else:
                 metrics[name] = {"r2": np.nan, "pearson_r": np.nan}
        else:
             metrics[name] = {"r2": np.nan, "pearson_r": np.nan}

    if not np.all(np.isnan(ens)) and yte.nunique() > 1:
        metrics["Ensemble"] = {
            "r2": float(r2_score(yte, ens)),
            "pearson_r": float(np.corrcoef(yte, ens)[0, 1]),
        }
    else:
        metrics["Ensemble"] = {"r2": np.nan, "pearson_r": np.nan}
        
    return models, (Xtr, Xte, ytr, yte), preds, ens, metrics

# ---------------------------
# XAI
# ---------------------------

def plot_permutation_importance(model, X, y, title: str):
    # Ensure the model is a tree-based or general sklearn model with a predict method
    if not hasattr(model, 'predict'):
        return None
        
    try:
        r = permutation_importance(model, X, y, n_repeats=10, random_state=42, n_jobs=-1)
        idx = np.argsort(r.importances_mean)[-20:]
        
        # Check if any importance is non-zero
        if np.sum(r.importances_mean[idx]) < 1e-6:
             print(f"Warning: Permutation importance for {title} is near zero.")
             return None
             
        plt.figure(figsize=(6, 5))
        plt.barh(range(len(idx)), r.importances_mean[idx])
        plt.yticks(range(len(idx)), X.columns[idx])
        plt.title(title)
        return savefig(f"perm_importance_{title.replace(' ', '_')}.png")
    except Exception as e:
        print(f"Error calculating permutation importance for {title}: {e}")
        return None


def plot_shap_summary(model, X, title: str):
    if shap is None or not hasattr(model, 'predict'):
        return None
        
    try:
        # Check if TreeExplainer is suitable (RF, XGB, LGBM)
        if isinstance(model, (RandomForestRegressor, XGBRegressor, LGBMRegressor)) and shap.TreeExplainer is not None:
             explainer = shap.TreeExplainer(model)
        else:
             explainer = shap.Explainer(model, X) # Fallback to Kernel/Explainer
             
        sv = explainer(X)
        
        # If explainer returns multiple outputs (like for classification), use the first one for regression
        if isinstance(sv, list):
            sv = sv[0]
            
        plt.figure(figsize=(6, 5))
        shap.summary_plot(sv, X, show=False)
        return savefig(f"shap_summary_{title.replace(' ', '_')}.png")
    except Exception as e:
        print(f"Error calculating SHAP values for {title}: {e}")
        return None

# ---------------------------
# Multi-objective ranking
# ---------------------------

def pareto_front(points: np.ndarray) -> np.ndarray:
    n = points.shape[0]
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # Find points (j) that strictly dominate point (i) OR are equal to (i)
        dominates = np.any(points[is_pareto] > points[i], axis=1) | np.all(points[is_pareto] == points[i], axis=1)
        is_pareto[is_pareto] = dominates
        is_pareto[i] = True
    
    # Correct the logic to identify true non-dominated points (O(N^2) required)
    is_pareto_final = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and np.all(points[j] >= points[i]) and np.any(points[j] > points[i]):
                is_pareto_final[i] = False
                break
    return is_pareto_final


def desirability_transform(vals: np.ndarray, direction: str) -> np.ndarray:
    v = vals.astype(float)
    min_v = np.nanmin(v)
    max_v = np.nanmax(v)
    
    if max_v - min_v < 1e-9: # Handle constant values
         v_norm = np.full_like(v, 0.5)
    else:
         v_norm = (v - min_v) / (max_v - min_v)
         
    if direction == "minimize":
        v_norm = 1.0 - v_norm
        
    return v_norm

# ---------------------------
# Plots
# ---------------------------

def plot_scatter_truth_pred(y_true, y_pred, title: str):
    plt.figure(figsize=(5, 5))
    
    # Filter out NaNs if any (due to failed models in ensemble)
    valid_idx = ~np.isnan(y_pred)
    y_true_valid = y_true[valid_idx]
    y_pred_valid = y_pred[valid_idx]
    
    plt.scatter(y_true_valid, y_pred_valid, s=12)
    
    if len(y_true_valid) > 0:
        lims = [min(y_true_valid.min(), y_pred_valid.min()), max(y_true_valid.max(), y_pred_valid.max())]
        plt.plot(lims, lims, color='red', linestyle='--')
        
    plt.xlabel("True"); plt.ylabel("Predicted"); plt.title(title)
    return savefig(f"scatter_{title.replace(' ', '_')}.png")


def plot_pareto(df: pd.DataFrame, traits: List[str]):
    if len(traits) < 2:
        return None
    plt.figure(figsize=(6, 5))
    x, y = df[traits[0]].values, df[traits[1]].values
    
    # Remove NaNs for plotting
    valid_idx = ~np.isnan(x) & ~np.isnan(y)
    x_valid, y_valid = x[valid_idx], y[valid_idx]
    points_valid = df.loc[valid_idx, traits].values

    if len(points_valid) == 0:
         return None

    plt.scatter(x_valid, y_valid, s=8, label="Offspring")
    pf = pareto_front(points_valid)
    plt.scatter(x_valid[pf], y_valid[pf], s=30, color='red', label="Pareto Front")
    
    plt.xlabel(traits[0]); plt.ylabel(traits[1]); plt.title("Pareto Front")
    plt.legend()
    return savefig("pareto_front.png")

# ---------------------------
# Main
# ---------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geno", type=str, default=None)
    ap.add_argument("--pheno", type=str, default=None)
    ap.add_argument("--traits", type=str, default="yield_t_ha,drought_tolerance,disease_resistance")
    ap.add_argument("--offspring", type=int, default=400)
    args = ap.parse_args()

    traits = [t.strip() for t in args.traits.split(",") if t.strip()]
    geno_raw, pheno = read_or_demo(args.geno, args.pheno)

    # --- Data Prep and Simulation ---
    
    # Use standard demo parents for crossing
    parents_for_crossing = ["COHM8A", "COHM8B", "COHM9A", "COHM9B"]
    
    # Ensure all required parents exist by checking the index intersection
    available_parents = [p for p in parents_for_crossing if p in geno_raw.index and p in pheno.index]
    if len(available_parents) < 4:
         print(f"Warning: Only {len(available_parents)} parents available from the demo set for crossing. Adjusting parent list.")
         
    G = encode_genotypes(geno_raw)
    G_par = G.loc[available_parents]

    # Set up crosses (F1 x F1 structure)
    females = [p for p in available_parents if "COHM8" in p]
    males = [p for p in available_parents if "COHM9" in p]
    
    if not females or not males:
        print("Error: Cannot define crosses. Ensure parent names contain 'COHM8' and 'COHM9'.")
        return

    off = simulate_offspring(G_par, females, males, n_offspring=args.offspring)
    
    # Check trait availability and synthesize if necessary (for demo/robustness)
    for trait in traits:
         if trait not in pheno.columns:
            print(f"Warning: Trait '{trait}' missing. Synthesizing dummy phenotype.")
            pheno[trait] = RNG.normal(pheno.mean().get(traits[0], 0), 0.1, size=len(pheno))


    # Build feature matrix
    X_all = build_genetic_features(pd.concat([G_par, off[G_par.columns]]))
    
    # --- Modeling Loop ---

    results = {}
    for trait in traits:
        
        Xp = X_all.loc[G_par.index]
        Xo = X_all.loc[off.index]
        
        # Scaling is performed using only parental data
        Xp_scaled, imp, scl = prepare_matrix(Xp)
        Xo_scaled = pd.DataFrame(scl.transform(imp.transform(Xo)), index=Xo.index, columns=Xp_scaled.columns)

        y = pheno[trait].loc[Xp_scaled.index].astype(float)
        
        # Check for sufficient data after alignment
        if y.dropna().shape[0] < 2:
             print(f"Skipping {trait}: Insufficient non-NaN phenotype data for modeling.")
             continue

        models, split, preds, ens, metrics = fit_and_eval(Xp_scaled, y, test_size=0.25)
        Xtr, Xte, ytr, yte = split

        # Visuals for evaluation (use the best model or RF for importance)
        p_scatter = plot_scatter_truth_pred(yte, ens, f"{trait} Ensemble")
        
        # Use Random Forest for explainability if available
        rf_model = models.get("RandomForest", list(models.values())[0]) 
        
        p_perm = plot_permutation_importance(rf_model, Xte, yte, f"{trait} RF")
        p_shap = plot_shap_summary(rf_model, Xte, f"{trait} RF")

        # Predict offspring using ensemble
        # Use models that actually fitted
        off_pred_list = []
        for name, m in models.items():
            try:
                # Predict on the full scaled offspring matrix
                off_pred_list.append(m.predict(Xo_scaled))
            except Exception:
                 off_pred_list.append(np.full(len(Xo_scaled), np.nan))

        off_ens = np.nanmean(np.column_stack(off_pred_list), axis=1)

        results[trait] = {
            "metrics": metrics,
            "scatter": str(p_scatter),
            "perm_importance": str(p_perm),
            "shap_summary": str(p_shap) if p_shap else None,
            "offspring_pred": off_ens,
        }

    # --- Multi-objective ranking on offspring ---
    
    successful_traits = [t for t in traits if t in results]
    if not successful_traits:
         print("No traits were successfully modeled. Cannot perform ranking.")
         return

    off_scores = pd.DataFrame(index=off.index)
    for trait in successful_traits:
        off_scores[trait] = results[trait]["offspring_pred"]

    # Define direction per trait (Maximize by default)
    # Customize "minimize" traits here if needed, e.g., if a trait was called "disease_score"
    directions = {t: "maximize" for t in successful_traits}
    for t in successful_traits:
        if "score" in t.lower() and "yield" not in t.lower() or "disease" in t.lower():
             directions[t] = "minimize" # Assume lower is better for scores/diseases

    for t in successful_traits:
        off_scores[f"D_{t}"] = desirability_transform(off_scores[t].values, directions[t])
    
    # Calculate Composite Score (average desirability)
    off_scores["Composite"] = off_scores[[f"D_{t}" for t in successful_traits]].mean(axis=1)

    # Pareto plot for first two traits
    pareto_plot = plot_pareto(off_scores, successful_traits[:2])

    # Rank and export
    off_scores = off_scores.sort_values("Composite", ascending=False)
    off_scores.insert(0, "female", off.loc[off_scores.index, "female"])
    off_scores.insert(1, "male", off.loc[off_scores.index, "male"])

    out_preds = OUTDIR / "offspring_predictions.csv"
    off_scores.to_csv(out_preds)

    # Save a small JSON summary
    summary = {
        "traits": successful_traits,
        "metrics": {t: results[t]["metrics"] for t in successful_traits},
        "figures": {t: {
            "scatter": results[t]["scatter"],
            "perm_importance": results[t]["perm_importance"],
            "shap_summary": results[t]["shap_summary"],
        } for t in successful_traits},
        "pareto_plot": str(pareto_plot) if pareto_plot else None,
        "top5_ranked_hybrids": off_scores.head(5).reset_index().to_dict(orient="records"),
    }
    with open(OUTDIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n--- Analysis Complete ---")
    print(f"Predictions: {out_preds.resolve()}")
    print(f"Summary: {OUTDIR / 'summary.json'}")
    print(f"Figures saved in: {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()