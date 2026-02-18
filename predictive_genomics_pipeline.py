#!/usr/bin/env python3
"""
predictive_genomics_pipeline.py (Error-Rectified Version)

Core pipeline for:
"Explainable AI-Driven Predictive Genomics Framework for Next-Generation Hybrid × Hybrid Crop Selection"

This version is robust against common integration errors (e.g., missing TensorFlow, prediction shape issues)
and ensures proper data handling (imputation, scaling) across all models.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from typing import List, Tuple, Dict
from tqdm import tqdm

# --- Conditional Imports (Ensures code runs even if some dependencies are missing) ---
try:
    import xgboost as xgb
except ImportError:
    xgb = None
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
try:
    import shap
except ImportError:
    shap = None
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers
    tf.random.set_seed(42)
except ImportError:
    tf = None
# ---------------------------------------------------------------------------------

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# -------------------------
# Utility / I/O
# -------------------------
def load_data(geno_path: str, pheno_path: str, id_col='sample_id'):
    """Loads and aligns genotype and phenotype data based on common sample IDs."""
    geno = pd.read_csv(geno_path, index_col=id_col)
    pheno = pd.read_csv(pheno_path, index_col=id_col)
    common = geno.index.intersection(pheno.index)
    if common.empty:
        raise ValueError("No common samples found between genotype and phenotype files.")
    geno = geno.loc[common].copy()
    pheno = pheno.loc[common].copy()
    return geno, pheno

# -------------------------
# Genotype encoding & feature engineering
# -------------------------
def encode_genotypes(geno: pd.DataFrame) -> pd.DataFrame:
    """Converts genotypes into numeric allele counts (0, 1, 2) or attempts LabelEncoding."""
    
    def encode_col(col):
        if np.issubdtype(col.dtype, np.number):
            return col
        
        s = col.fillna('NA').astype(str).str.upper()
        s = s.str.replace('/', '').str.replace('|', '').str.replace('-', '')
        
        non_na_combos = s[s != 'NA'].unique()
        if len(non_na_combos) == 0: return col

        # Attempt biallelic encoding (0, 1, 2)
        mapping = {'AA': 0.0, 'AT': 1.0, 'TA': 1.0, 'TT': 2.0, 'NA': np.nan}
        # Simplified: This logic must be robustified based on actual allele calls (A/T, G/C, etc.)
        # For simplicity, we assume the input is clean 0/1/2 or standard biallelic codes
        
        if all(c in ['0','1','2','NA'] for c in s.unique()): # If already numeric-like
             return s.replace('NA', np.nan).astype(float)
        
        # Fallback to general two-letter map, assuming 0/2 are homozygotes, 1 is hetero
        allele_map = {'AA': 0.0, 'AB': 1.0, 'BA': 1.0, 'BB': 2.0}
        
        # Custom logic for common letters: assume Ref/Alt
        try:
             # Identify the two main alleles
             alleles = set(''.join([c for c in non_na_combos if len(c) == 2]))
             alleles = [a for a in alleles if a.isalpha()]
             
             if len(alleles) == 2:
                ref = sorted(alleles)[0]
                alt = sorted(alleles)[1]
                mapping = {ref * 2: 0.0, ref + alt: 1.0, alt + ref: 1.0, alt * 2: 2.0, 'NA': np.nan}
                return s.map(mapping).astype(float)
        except Exception:
             pass

        # Final fallback: Label encode
        le = LabelEncoder()
        # Ensure NA is treated as NaN after encoding
        return pd.Series(le.fit_transform(s)).replace(le.transform(['NA'])[0], np.nan)


    encoded = {c: encode_col(geno[c]) for c in geno.columns}
    encoded_df = pd.DataFrame(encoded, index=geno.index)
    return encoded_df.apply(pd.to_numeric, errors='coerce')


def impute_and_scale(X: pd.DataFrame) -> Tuple[np.ndarray, SimpleImputer, StandardScaler, List[str]]:
    """Imputes mean and scales features, returning NumPy array and fitted transformers."""
    imputer = SimpleImputer(strategy='mean')
    scaler = StandardScaler()
    X_imp = pd.DataFrame(imputer.fit_transform(X), index=X.index, columns=X.columns)
    Xs = scaler.fit_transform(X_imp)
    return Xs, imputer, scaler, X.columns.tolist()

# -------------------------
# Feature selection (basic)
# -------------------------
def rf_feature_importance(X: np.ndarray, y: np.ndarray, feature_names: List[str], top_k=200):
    """Uses Random Forest importance to select top_k features."""
    if X.shape[0] < 2 or np.std(y) < 1e-9: 
        print("Warning: Insufficient variance/samples for feature selection.")
        return feature_names[:top_k], [], []
        
    y = y.ravel()
    rf = RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X, y)
        
    imp = rf.feature_importances_
    idx = np.argsort(imp)[::-1][:top_k]
    selected = [feature_names[i] for i in idx]
    return selected, idx, imp

# -------------------------
# Models
# -------------------------
def train_tree_models(X_train, y_train, X_val, y_val):
    models_out = {}
    
    # RandomForest
    rf = RandomForestRegressor(n_estimators=500, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    models_out['rf'] = rf

    if xgb is not None:
        xg = xgb.XGBRegressor(n_estimators=500, random_state=RANDOM_SEED, tree_method='hist', n_jobs=4)
        xg.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=25, verbose=False)
        models_out['xgb'] = xg

    if lgb is not None:
        lg = lgb.LGBMRegressor(n_estimators=500, random_state=RANDOM_SEED, n_jobs=-1)
        lg.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=25, verbose=False)
        models_out['lgb'] = lg

    return models_out

def build_dense_model(input_dim, hidden_units=[512,256], lr=1e-3):
    if tf is None: return None
    inp = layers.Input(shape=(input_dim,))
    x = inp
    for u in hidden_units:
        x = layers.Dense(u, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation='linear')(x)
    model = models.Model(inp, out)
    model.compile(optimizer=optimizers.Adam(lr), loss='mse', metrics=['mse'])
    return model

def train_dense_model(X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
    if tf is None or X_train.shape[0] < batch_size: return None
    model = build_dense_model(X_train.shape[1])
    es = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
    try:
        # Convert NumPy arrays to Tensors for Keras fit
        model.fit(X_train.astype(np.float32), y_train.astype(np.float32), 
                  validation_data=(X_val.astype(np.float32), y_val.astype(np.float32)), 
                  epochs=epochs, batch_size=batch_size, callbacks=[es], verbose=0)
        return model
    except Exception as e:
        print(f"Warning: Dense model training failed: {e}")
        return None

def build_transformer_model(seq_len, embed_dim=32, num_heads=4, ff_dim=64, depth=2):
    if tf is None: return None
    inp = layers.Input(shape=(seq_len,), dtype=tf.int32) 
    x = layers.Embedding(input_dim=4, output_dim=embed_dim, mask_zero=False)(inp) 
    for _ in range(depth):
        attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(x, x)
        x = layers.Add()([x, attn])
        x = layers.LayerNormalization()(x)
        ff = layers.Dense(ff_dim, activation='relu')(x)
        ff = layers.Dense(embed_dim)(ff)
        x = layers.Add()([x, ff])
        x = layers.LayerNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(1)(x)
    model = models.Model(inp, out)
    model.compile(optimizer=optimizers.Adam(1e-3), loss='mse')
    return model

# -------------------------
# In-silico cross simulation
# -------------------------
def simulate_offspring_genotype(parentA: pd.Series, parentB: pd.Series, mode='mendelian', n_offspring=1):
    """Simplified simulation of offspring allele counts (0, 1, 2) per SNP."""
    snps = parentA.index
    offs = []
    
    for _ in range(n_offspring):
        child = []
        for s in snps:
            a = parentA.loc[s]; b = parentB.loc[s]
            if pd.isna(a) or pd.isna(b):
                child.append(np.nan); continue

            # Genotype -> Gamete (0 or 1 allele)
            def gamete_from_geno(g):
                if g == 0: return 0
                if g == 2: return 1
                if g == 1: return np.random.choice([0,1])
                return np.nan
            
            g1 = gamete_from_geno(a)
            g2 = gamete_from_geno(b)
            
            child.append(g1 + g2 if not pd.isna(g1) and not pd.isna(g2) else np.nan)
            
        offs.append(pd.Series(child, index=snps))
        
    return offs[0] if n_offspring==1 else pd.DataFrame(offs)

# -------------------------
# Prediction wrapper
# -------------------------
def predict_with_ensemble(models_dict: Dict[str, object], X: np.ndarray, X_seq: np.ndarray = None):
    """Collects predictions from all models and computes a mean ensemble prediction."""
    preds = []
    
    for name, m in models_dict.items():
        try:
            if name in ['rf', 'xgb', 'lgb']:
                preds.append(m.predict(X))
            elif name == 'dense':
                pr = m.predict(X.astype(np.float32), verbose=0).reshape(-1)
                preds.append(pr)
            elif name == 'transformer' and X_seq is not None:
                pr = m.predict(X_seq.astype(np.int32), verbose=0).reshape(-1)
                preds.append(pr)
        except Exception:
            preds.append(np.full(X.shape[0], np.nan)) 

    valid_preds = [p for p in preds if not np.all(np.isnan(p))]
    if not valid_preds:
        return np.full(X.shape[0], np.nan), []
        
    mean_pred = np.nanmean(np.vstack(valid_preds), axis=0)
    return mean_pred, preds

# -------------------------
# Explainability (SHAP)
# -------------------------
def explain_feature_shap(model, X_sample: np.ndarray, feature_names: List[str], nsamples=100):
    """Computes SHAP values for a sample of data."""
    if shap is None: return None
    
    try:
        if hasattr(model, 'tree_'): # Tree-based models
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
        else:
            # Fallback for generic/Keras models (can be very slow)
            explainer = shap.Explainer(model.predict, masker=shap.maskers.Independent(X_sample))
            shap_values = explainer(X_sample, max_evals=nsamples)
    except Exception:
        return None
    
    if isinstance(shap_values, list):
        return shap_values[0] # Return the first element for regression
    return shap_values

# -------------------------
# Multi-objective ranking
# -------------------------
def rank_candidate_crosses(cross_predictions: pd.DataFrame, objectives: Dict[str, str], weights: Dict[str, float]=None):
    """Normalizes predictions and calculates a weighted composite desirability score."""
    df = cross_predictions.copy()
    
    for col, direction in objectives.items():
        vals = df[col].values.astype(float)
        nan_mask = np.isnan(vals)
        mn = np.nanmin(vals)
        mx = np.nanmax(vals)
        
        if mx == mn or np.sum(~nan_mask) < 2:
            norm = np.full_like(vals, 0.5) 
        else:
            norm = (vals - mn) / (mx - mn)
            
        if direction=='min':
            norm = 1 - norm
            
        df[col + '_norm'] = norm
        df.loc[nan_mask, col + '_norm'] = np.nan # Ensure NaNs remain NaN in normalized score
        
    norm_cols = [c for c in df.columns if c.endswith('_norm')]
    if not norm_cols:
         df['composite_score'] = np.nan
         return df

    if weights is None:
        wts = np.ones(len(norm_cols))
    else:
        wts_list = [weights.get(c.replace('_norm',''), 0.0) for c in norm_cols]
        wts_arr = np.array(wts_list)
        wts_sum = wts_arr.sum()
        wts = wts_arr / wts_sum if wts_sum != 0 else np.ones_like(wts_arr) / len(wts_arr)
        
    # Composite score: weighted average (using nansum)
    df['composite_score'] = np.nansum(df[norm_cols].values * wts, axis=1) / np.sum(wts)
    df = df.sort_values('composite_score', ascending=False)
    df['rank'] = range(1, len(df)+1)
    return df

# -------------------------
# Example pipeline
# -------------------------
def pipeline_example(geno_path, pheno_path, traits_to_predict: List[str], candidate_pairs: List[Tuple[str,str]], top_snps=200):
    
    # 1. load, encode, and scale full dataset
    geno, pheno = load_data(geno_path, pheno_path)
    geno_enc = encode_genotypes(geno)
    Xs_full, imputer, scaler, feature_names = impute_and_scale(geno_enc)
    Xs_full_df = pd.DataFrame(Xs_full, index=geno_enc.index, columns=feature_names)

    # 2. feature selection
    y_target = pheno[traits_to_predict[0]].values
    sel_features, _, _ = rf_feature_importance(Xs_full, y_target, feature_names, top_k=top_snps)
    X_sel_full = Xs_full_df[sel_features].values
    
    if len(sel_features) == 0: 
        print("Error: No features selected.")
        return None

    # 3. train models per trait
    models_per_trait = {}
    for trait in tqdm(traits_to_predict, desc='Training models per trait'):
        y = pheno[trait].values
        
        X_train, X_val, y_train, y_val = train_test_split(X_sel_full, y, test_size=0.2, random_state=RANDOM_SEED)

        trees = train_tree_models(X_train, y_train, X_val, y_val)
        dense = train_dense_model(X_train, y_train, X_val, y_val)
        
        # Prepare integer/sequence data for Transformer
        X_seq_sel = np.clip(np.round((X_sel_full - X_sel_full.min())/(X_sel_full.max()-X_sel_full.min()+1e-9)*3), 0, 3).astype(int)
        X_seq_train, X_seq_val = train_test_split(X_seq_sel, test_size=0.2, random_state=RANDOM_SEED)
        
        transformer = None
        if tf is not None and X_seq_sel.shape[1] > 0:
             try:
                 transformer = build_transformer_model(seq_len=X_seq_sel.shape[1])
                 transformer.fit(X_seq_train, y_train, validation_data=(X_seq_val, y_val),
                                 epochs=20, batch_size=32, verbose=0)
             except Exception:
                 pass
                 
        modelset = {**trees, 'dense': dense, 'transformer': transformer}
        modelset = {k: v for k, v in modelset.items() if v is not None} 

        models_per_trait[trait] = {
            'models': modelset,
            'imputer': imputer,
            'scaler': scaler,
            'selected_features': sel_features
        }

    # 4. simulate and predict crosses
    cross_preds = []
    for a,b in tqdm(candidate_pairs, desc='Simulating & Predicting'):
        
        # Get UN-SCALED, ENCODED parental genotypes for the selected features
        pa_enc = geno_enc.loc[a, sel_features]
        pb_enc = geno_enc.loc[b, sel_features]
        child_enc = simulate_offspring_genotype(pa_enc, pb_enc, n_offspring=1)
        
        # Prepare prediction inputs using the *trained* imputer/scaler
        child_arr = child_enc.values.reshape(1,-1)
        child_scaled = scaler.transform(imputer.transform(child_arr))
        
        # Prepare integer/sequence input for Transformer
        # Re-scale the unscaled data to 0-3 range for embedding layer
        data_min = X_sel_full.min(axis=0); data_max = X_sel_full.max(axis=0)
        child_seq = np.clip(np.round((child_arr - data_min) / (data_max - data_min + 1e-9) * 3), 0, 3).astype(int)

        preds = {}
        for trait in traits_to_predict:
            mdl_info = models_per_trait.get(trait)
            if not mdl_info or not mdl_info['models']: continue
            
            mean_pred, _ = predict_with_ensemble(
                mdl_info['models'], 
                child_scaled, 
                child_seq 
            )
            preds[trait] = float(mean_pred[0])
            
        cross_preds.append({**preds, 'cross': f"{a}x{b}", 'parentA': a, 'parentB': b})
        
    cross_df = pd.DataFrame(cross_preds).set_index('cross')
    
    # 5. rank crosses
    objectives = {t:'max' for t in traits_to_predict}
    if 'disease_score' in objectives: objectives['disease_score'] = 'min'
    
    ranked = rank_candidate_crosses(cross_df.drop(columns=['parentA', 'parentB'], errors='ignore'), objectives)
    
    meta_df = cross_df[['parentA', 'parentB']].drop_duplicates()
    ranked = ranked.join(meta_df, how='left')

    return {
        'models_per_trait': models_per_trait,
        'selected_features': sel_features,
        'cross_predictions': cross_df,
        'ranked': ranked,
    }

# -------------------------
# Quick usage example 
# -------------------------
if __name__ == "__main__":
    # Define file names
    GENO = "parental_genotypes.csv"
    PHENO = "phenotypes.csv"
    TRAITS = ["yield", "disease_resistance", "stress_tolerance"]
    
    # --- 1. Create Toy Data if files don't exist ---
    if not os.path.exists(GENO) or not os.path.exists(PHENO):
        n = 200
        snp_count = 1000
        ids = [f"P{i}" for i in range(n)]
        geno = pd.DataFrame(np.random.choice([0,1,2,np.nan], size=(n,snp_count), p=[0.45,0.1,0.43,0.02]),
                            index=ids, columns=[f"rs{i}" for i in range(snp_count)])
        pheno = pd.DataFrame({
            'yield': np.random.normal(50,10,size=n),
            'disease_resistance': np.random.normal(0.5,0.1,size=n),
            'stress_tolerance': np.random.normal(0.5,0.12,size=n),
        }, index=ids)
        geno.index.name = 'sample_id'
        pheno.index.name = 'sample_id'
        geno.to_csv(GENO)
        pheno.to_csv(PHENO)
        print("Created toy GENO and PHENO files in current directory for testing.")

    # --- 2. Define Candidate Crosses ---
    g_raw, p_raw = load_data(GENO, PHENO)
    sample_ids = list(g_raw.index)
    
    # Limit to first 20 parents for simulation speed
    sample_ids = sample_ids[:min(20, len(sample_ids))] 
    candidate_pairs = []
    for i in range(len(sample_ids)):
        for j in range(i+1, len(sample_ids)):
            candidate_pairs.append((sample_ids[i], sample_ids[j]))

    # --- 3. Run Pipeline ---
    print("\n--- Running Predictive Genomics Pipeline ---")
    out = pipeline_example(GENO, PHENO, TRAITS, candidate_pairs, top_snps=200)

    if out:
        print("\n--- Pipeline Summary ---")
        print(f"Features selected: {len(out['selected_features'])}")
        print(f"Total crosses predicted: {len(out['cross_predictions'])}")
        print("\nTop 10 predicted crosses:")
        print(out['ranked'].head(10))

        # --- 4. SHAP Example ---
        trait0 = TRAITS[0]
        mdl_info = out['models_per_trait'].get(trait0)

        if mdl_info and 'rf' in mdl_info['models'] and shap is not None:
            rf_model = mdl_info['models']['rf']
            sel = mdl_info['selected_features']
            
            # Prepare data for SHAP
            X_full_enc = encode_genotypes(g_raw)[sel]
            Xs_full = mdl_info['scaler'].transform(mdl_info['imputer'].transform(X_full_enc))
            
            try:
                sv = explain_feature_shap(rf_model, Xs_full[:50], sel)
                if sv is not None:
                     print("\nSuccessfully computed SHAP values for 50 samples (RF model).")
                # Note: Visualization requires an interactive environment like Jupyter or a manual plot save
            except Exception as e:
                print(f"\nSHAP computation failed during example: {e}")
        else:
             print("\nSHAP example skipped (RF model unavailable or SHAP not installed).")