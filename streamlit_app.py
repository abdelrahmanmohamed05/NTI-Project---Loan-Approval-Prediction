import os
import pickle
import joblib
import json
from typing import List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
try:
    import seaborn as sns
except Exception:  # seaborn optional
    sns = None


# -----------------------------
# Utilities
# -----------------------------
@st.cache_data(show_spinner=False)
def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        st.error(f"Data file not found: {csv_path}")
        st.stop()
    df = pd.read_csv(csv_path)
    return df


from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier  # optional
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False


def apply_minimal_transformations(df: pd.DataFrame) -> pd.DataFrame:
    """Replicate key preprocessing used in the notebook:
    - One-hot encode 'education' and 'self_employed' with drop_first=True
    - Do NOT touch target 'loan_status' here
    Any extra engineered columns in the original notebook will be ignored unless present.
    """
    df_transformed = df.copy()
    # Normalize likely column name variations
    lower_cols = {c.lower(): c for c in df_transformed.columns}

    # One-hot encode expected categoricals if present
    for cat_col in ["education", "self_employed"]:
        if cat_col in lower_cols:
            original_name = lower_cols[cat_col]
            df_transformed = pd.get_dummies(
                df_transformed, columns=[original_name], drop_first=True
            )
    return df_transformed


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df_en = df.copy()
    # income_to_loan_ratio
    if "income_annum" in df_en.columns and "loan_amount" in df_en.columns:
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = df_en["income_annum"] / df_en["loan_amount"].replace(0, np.nan)
        df_en["income_to_loan_ratio"] = ratio.fillna(0)
    # emi (simple: loan_amount / loan_term)
    if "loan_amount" in df_en.columns and "loan_term" in df_en.columns:
        with np.errstate(divide='ignore', invalid='ignore'):
            emi = df_en["loan_amount"] / df_en["loan_term"].replace(0, np.nan)
        df_en["emi"] = emi.fillna(0)
    # is_high_loan (above median)
    if "loan_amount" in df_en.columns:
        med = float(np.nanmedian(df_en["loan_amount"].values)) if len(df_en) else 0
        df_en["is_high_loan"] = (df_en["loan_amount"] > med).astype(int)
    return df_en


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    # Attempt to find target column by common names used in notebook
    for target_name in ["loan_status", "Loan_Status", "loanStatus"]:
        if target_name in df.columns:
            y = df[target_name]
            X = df.drop(columns=[target_name])
            return X, y
    # If no clear target, assume entire df are features (for scaling/columns only)
    return df.copy(), pd.Series([], dtype=float)


def _oversample_minority(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    # Simple random oversampling without external libs
    counts = y.value_counts()
    if len(counts) < 2:
        return X, y
    majority_class = counts.idxmax()
    minority_class = counts.idxmin()
    n_major = counts.max()
    n_min = counts.min()
    if n_min == n_major:
        return X, y
    X_min = X[y == minority_class]
    y_min = y[y == minority_class]
    reps = int(np.ceil((n_major - n_min) / len(X_min)))
    X_aug = pd.concat([X_min] * reps, axis=0).iloc[: n_major - n_min]
    y_aug = pd.concat([y_min] * reps, axis=0).iloc[: n_major - n_min]
    X_bal = pd.concat([X, X_aug], axis=0).reset_index(drop=True)
    y_bal = pd.concat([y, y_aug], axis=0).reset_index(drop=True)
    return X_bal, y_bal


@st.cache_resource(show_spinner=False)
def train_model_resource(_df_raw: pd.DataFrame, balance: bool, model_name: str) -> Tuple[object, StandardScaler, List[str], List]:
    # Preprocess
    df_proc = apply_minimal_transformations(_df_raw)
    df_proc = add_engineered_features(df_proc)
    X, y = split_features_target(df_proc)
    # Encode target if not numeric
    if y.dtype == object:
        # Make binary mapping: try common labels
        y = y.astype(str)
        unique_vals = sorted(y.unique())
        mapping = {unique_vals[0]: 0, unique_vals[-1]: 1} if len(unique_vals) == 2 else None
        if mapping is not None:
            y = y.map(mapping)
        else:
            # Fallback: try to coerce to int
            try:
                y = y.astype(int)
            except Exception:
                y = y.factorize()[0]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
    )

    if balance and len(np.unique(y_train)) == 2:
        X_train, y_train = _oversample_minority(X_train, y_train)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_test_scaled = scaler.transform(X_test.values)

    if model_name == "Logistic Regression":
        model = LogisticRegression(max_iter=1000, class_weight='balanced')
    elif model_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight='balanced',
            n_jobs=-1,
            random_state=42,
        )
    elif model_name == "XGBoost" and _HAS_XGB:
        model = XGBClassifier(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=42,
            eval_metric='logloss',
            tree_method='hist',
        )
    else:
        model = LogisticRegression(max_iter=1000, class_weight='balanced')
    model.fit(X_train_scaled, y_train)

    # Metrics (optional)
    try:
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        st.caption(f"Validation accuracy (holdout): {acc:.3f}")
    except Exception:
        pass

    feature_names = list(X.columns)
    classes_list = list(getattr(model, "classes_", [0, 1]))
    return model, scaler, feature_names, classes_list


def user_input_form(feature_names: List[str]) -> pd.DataFrame:
    st.subheader("Enter applicant details")

    # Heuristics for known fields (optional); fallback to numeric inputs for unknowns
    ui_values = {}

    # Known categorical controls (will later be expanded to dummies if present)
    education = st.selectbox("Education", options=["Graduate", "Not Graduate"], index=0)
    self_employed = st.selectbox("Self Employed", options=["No", "Yes"], index=0)

    # Common numeric fields seen in loan datasets
    ui_values["no_of_dependents"] = st.number_input("Number of Dependents", min_value=0, max_value=20, value=0)
    ui_values["income_annum"] = st.number_input("Applicant Income (per annum)", min_value=0, value=500000)
    ui_values["loan_amount"] = st.number_input("Loan Amount", min_value=0, value=100000)
    ui_values["loan_term"] = st.number_input("Loan Term (months)", min_value=1, value=180)
    ui_values["cibil_score"] = st.number_input("CIBIL Score", min_value=0, max_value=900, value=700)
    ui_values["residential_assets_value"] = st.number_input("Residential Assets Value", min_value=0, value=0)
    ui_values["commercial_assets_value"] = st.number_input("Commercial Assets Value", min_value=0, value=0)
    ui_values["luxury_assets_value"] = st.number_input("Luxury Assets Value", min_value=0, value=0)
    ui_values["bank_asset_value"] = st.number_input("Bank Asset Value", min_value=0, value=0)

    # Build a single-row DataFrame
    df_input = pd.DataFrame([ui_values])

    # Apply the same one-hot encoding logic as training
    # We inject the raw categorical columns so get_dummies creates expected columns
    df_input["education"] = education
    df_input["self_employed"] = "Yes" if self_employed == "Yes" else "No"
    df_input = apply_minimal_transformations(df_input)

    # Ensure all expected dummy columns exist
    for col in ["education_Not Graduate", "self_employed_Yes"]:
        if col not in df_input.columns:
            df_input[col] = 0
    # If education is Not Graduate
    if education == "Not Graduate":
        df_input["education_Not Graduate"] = 1
    # If self-employed is Yes
    if self_employed == "Yes":
        df_input["self_employed_Yes"] = 1

    # Keep only model feature columns (others dropped later)
    # Missing features will be added later as zeros
    # Return full df_input; alignment happens in predict()
    return df_input


def align_and_scale(df_input: pd.DataFrame, feature_names: List[str], scaler: StandardScaler | None, disable_scaling: bool = False) -> np.ndarray:
    # Add any missing columns
    for name in feature_names:
        if name not in df_input.columns:
            df_input[name] = 0
    # Drop extras and order
    X = df_input[feature_names].copy()
    X_values = X.values
    if scaler is not None and not disable_scaling:
        try:
            X_values = scaler.transform(X_values)
        except Exception as e:
            st.warning(f"Scaling failed at inference: {e}. Using unscaled inputs.")
    return X_values


def render_dashboard(df_raw: pd.DataFrame):
    st.subheader("Data Dashboard")
    st.markdown("Key insights and distributions from the dataset.")

    df = df_raw.copy()
    df = apply_minimal_transformations(df)

    # Class balance
    target_col = None
    for t in ["loan_status", "Loan_Status", "loanStatus"]:
        if t in df_raw.columns:
            target_col = t
            break

    if target_col is not None:
        st.write("Loan Status Distribution")
        st.bar_chart(df_raw[target_col].value_counts())

    # Numeric distributions
    numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        pick = st.selectbox("Select numeric feature", numeric_cols, index=0)
        st.write("Distribution")
        counts, bin_edges = np.histogram(df_raw[pick].dropna(), bins=30)
        bins_center = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        hist_df = pd.DataFrame({"count": counts}, index=pd.Index(bins_center, name=pick))
        st.bar_chart(hist_df)

    # Correlation heatmap (if feasible)
    if len(numeric_cols) >= 2:
        st.write("Correlation heatmap")
        corr = df_raw[numeric_cols].corr()
        st.dataframe(corr.style.background_gradient(cmap="RdBu"))

    st.markdown("---")
    st.subheader("Static Visualizations")

    # Static: Histograms for common numeric features
    cols = st.columns(2)
    with cols[0]:
        target_col = None
        for c in ["income_annum", "total_income", "applicant_income"]:
            if c in df_raw.columns:
                target_col = c
                break
        if target_col is None and numeric_cols:
            target_col = numeric_cols[0]
        if target_col is not None:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.hist(df_raw[target_col].dropna(), bins=30, color="#4e79a7", alpha=0.9)
            ax.set_title(f"Distribution of {target_col}")
            ax.set_xlabel(target_col)
            ax.set_ylabel("Count")
            st.pyplot(fig, clear_figure=True)

    with cols[1]:
        target_col = None
        for c in ["loan_amount", "emi"]:
            if c in df_raw.columns:
                target_col = c
                break
        if target_col is None and len(numeric_cols) > 1:
            target_col = numeric_cols[1]
        if target_col is not None:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.hist(df_raw[target_col].dropna(), bins=30, color="#f28e2b", alpha=0.9)
            ax.set_title(f"Distribution of {target_col}")
            ax.set_xlabel(target_col)
            ax.set_ylabel("Count")
            st.pyplot(fig, clear_figure=True)

    # Static: Boxplot loan_amount by a category
    cat_col = None
    for c in ["self_employed", "Education", "education", "loan_status"]:
        if c in df_raw.columns:
            cat_col = c
            break
    if cat_col is not None and "loan_amount" in df_raw.columns and sns is not None:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.boxplot(data=df_raw, x=cat_col, y="loan_amount", ax=ax)
        ax.set_title(f"Loan Amount by {cat_col}")
        st.pyplot(fig, clear_figure=True)

    # Static: Scatter income vs loan amount
    x_opt, y_opt = None, None
    for c in ["income_annum", "total_income"]:
        if c in df_raw.columns:
            x_opt = c
            break
    if "loan_amount" in df_raw.columns:
        y_opt = "loan_amount"
    if x_opt is not None and y_opt is not None:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.scatter(df_raw[x_opt], df_raw[y_opt], alpha=0.4, s=12, color="#59a14f")
        ax.set_xlabel(x_opt)
        ax.set_ylabel(y_opt)
        ax.set_title(f"{y_opt} vs {x_opt}")
        st.pyplot(fig, clear_figure=True)


def main():
    st.set_page_config(page_title="Loan Approval - ML Models", layout="wide")
    st.title("Loan Approval Prediction")

    data_path = os.path.join(os.path.dirname(__file__), "loan_approval_dataset.csv")

    with st.spinner("Loading model and data..."):
        df_raw = load_data(data_path)
        balance_data = st.sidebar.checkbox("Balance training data (oversample)", value=True)
        model_choice_options = ["Logistic Regression", "Random Forest"] + (["XGBoost"] if _HAS_XGB else [])
        model_name = st.sidebar.selectbox("Model", options=model_choice_options, index=1 if "Random Forest" in model_choice_options else 0)
        model, scaler, feature_names, classes_list = train_model_resource(df_raw, balance=balance_data, model_name=model_name)

    tabs = st.tabs(["Prediction", "Dashboard"])

    with tabs[0]:
        disable_scaling = st.checkbox("Disable scaling (debug)", value=False)
        df_input = user_input_form(feature_names)
        # Positive class selection (helps when label encoding is unknown)
        classes_for_ui = [str(c) for c in classes_list] if classes_list else ["0", "1"]
        default_pos_label = "1" if classes_for_ui and "1" in classes_for_ui else (classes_for_ui[1] if classes_for_ui and len(classes_for_ui) > 1 else (classes_for_ui[0] if classes_for_ui else "1"))
        pos_label = st.selectbox("Which label means Approval?", options=classes_for_ui or ["0","1"], index=(classes_for_ui or ["0","1"]).index(default_pos_label))
        threshold = st.slider("Decision threshold for approval (selected positive class)", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
        if st.button("Predict Approval", type="primary"):
            X_vec = align_and_scale(df_input, feature_names, scaler, disable_scaling=disable_scaling)
            try:
                proba_fn = getattr(model, "predict_proba", None)
                raw_pred = model.predict(X_vec)[0]
                # Map probabilities to class labels if available
                p1_display = None
                proba_map_str = None
                if callable(proba_fn):
                    p = proba_fn(X_vec)[0]
                    if hasattr(model, "classes_"):
                        classes = list(model.classes_)
                        proba_map = {str(c): float(p[i]) for i, c in enumerate(classes)}
                        proba_map_str = ", ".join([f"class {k}: {v:.3f}" for k, v in proba_map.items()])
                        # Use user-selected positive label
                        try:
                            # Map selected label string back to class index by string conversion
                            p1_idx = [str(c) for c in classes].index(str(pos_label))
                            p1_display = float(p[p1_idx])
                        except Exception:
                            p1_display = None
                    else:
                        if len(p) == 2:
                            p1_display = float(p[1])

                # If we have p1, apply custom threshold; otherwise show raw prediction
                if p1_display is not None:
                    pred_label = 1 if p1_display >= threshold else 0
                    st.success(f"Predicted class (by threshold {threshold:.2f}): {pred_label}")
                    st.info(f"Approval probability (mapped to positive class): {p1_display:.3f}")
                    if proba_map_str:
                        st.caption(f"All class probabilities → {proba_map_str}")
                else:
                    st.success(f"Predicted class: {raw_pred}")
                    if proba_map_str:
                        st.caption(f"All class probabilities → {proba_map_str}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

        with st.expander("Show prepared feature vector"):
            aligned = pd.DataFrame(
                align_and_scale(df_input.copy(), feature_names, scaler, disable_scaling=disable_scaling),
                columns=feature_names,
            )
            st.dataframe(aligned)

        # Debug section
        with st.expander("Debug Info"):
            st.write(f"Model expects {len(feature_names)} features")
            st.write(f"Feature names: {feature_names}")
            if hasattr(model, 'classes_'):
                st.write(f"Model classes: {model.classes_}")
            if hasattr(model, 'class_prior_'):
                st.write(f"Class priors: {model.class_prior_}")
            st.write("Raw input values:")
            st.dataframe(df_input)
            
            # Test model on training data
            st.write("Testing model on training data:")
            df_proc = apply_minimal_transformations(df_raw)
            X_train, y_train = split_features_target(df_proc)
            if len(X_train.columns) >= len(feature_names):
                # Align training data to same features
                for name in feature_names:
                    if name not in X_train.columns:
                        X_train[name] = 0
                X_test_aligned = X_train[feature_names].iloc[:5]  # First 5 rows
                if scaler is not None and not disable_scaling:
                    X_test_aligned = scaler.transform(X_test_aligned)
                try:
                    train_preds = model.predict(X_test_aligned)
                    st.write(f"Training data predictions (first 5): {train_preds}")
                except Exception as e:
                    st.write(f"Training prediction failed: {e}")

    with tabs[1]:
        render_dashboard(df_raw)


if __name__ == "__main__":
    main()


