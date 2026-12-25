#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
# PharmaSmart AI — Phase 5: Machine Learning Model Development

## Objective
Train candidate models for next-day stockout classification, next-day
unfulfilled-demand regression, and next-day demand forecasting. Select one
candidate per task using validation data only. The independent test datasets
are deliberately not loaded in this phase.

## Methodology
- Load the Phase 4 train and validation CSVs only.
- Use the Phase 4 feature manifest to identify predictors; exclude identifiers,
  dates, targets and any non-predictor columns.
- Fit imputers, one-hot encoders and estimators inside sklearn Pipelines.
- Compare simple baselines with Logistic Regression / Decision Tree /
  Random Forest / Extra Trees (classification) and Linear Regression /
  Decision Tree / Random Forest / Extra Trees (regression).
- Select classification threshold on validation data by maximising F1.
- Select regression candidate by lowest validation MAE.
- Save complete preprocessing + estimator pipelines and validation metrics.

## Expected outputs
- models/phase5/{stockout,unfulfilled_demand,next_day_demand}/
- reports/audit/phase5_model_comparison.csv
- reports/audit/phase5_feature_schema.json
- reports/phase_summaries/phase5_summary.md

## Important controls
- Test CSV files are not opened or used.
- Validation data is used for model comparison/selection only.
- Random Forest and Extra Trees are deliberately bounded for CPU/RAM use.
- This is a simulated-data portfolio model, not a production clinical or
  pharmaceutical supply-chain decision system.
"""

from __future__ import annotations
import json, logging, sys, warnings, time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, RandomForestRegressor, ExtraTreesRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score, f1_score,
    accuracy_score, mean_absolute_error, mean_squared_error, r2_score,
)

PROJECT_ROOT=Path(__file__).resolve().parents[1]
MODEL_DATA=PROJECT_ROOT/"data"/"model_data"
MODEL_ROOT=PROJECT_ROOT/"models"/"phase5"
AUDIT_DIR=PROJECT_ROOT/"reports"/"audit"
SUMMARY_DIR=PROJECT_ROOT/"reports"/"phase_summaries"
TARGETS={
    "stockout":"target_next_day_stockout",
    "unfulfilled_demand":"target_next_day_unfulfilled_qty",
    "next_day_demand":"target_next_day_demand_qty",
}
# SKU, warehouse and supplier IDs are retained as categorical predictors because
# they describe the entity known at prediction time. Pure row/time identifiers
# remain excluded from model inputs.
ID_COLS={"date","target_date","sku_wh_key","record_id"}
RANDOM_STATE=42
MAX_TRAIN_ROWS=40000  # CPU/RAM guard for Windows PCs with 8 GB RAM.
N_JOBS=2

def setup():
    for p in (MODEL_ROOT,AUDIT_DIR,SUMMARY_DIR): p.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s",datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore", category=FutureWarning)

def read_split(task, split):
    path=MODEL_DATA/task/f"{split}.csv"
    if not path.exists(): raise FileNotFoundError(f"Missing {path}. Run Phase 4 first.")
    return pd.read_csv(path,low_memory=False)

def load_manifest():
    path=AUDIT_DIR/"phase4_feature_manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing feature manifest: {path}. Run corrected Phase 4 first.")
    m=pd.read_csv(path)
    required={"feature","role","task"}
    if not required.issubset(m.columns):
        raise ValueError(f"Phase 4 manifest must contain {sorted(required)}.")
    m=m.copy()
    m["feature"]=m["feature"].astype(str).str.strip()
    m["role"]=m["role"].astype(str).str.strip()
    m["task"]=m["task"].astype(str).str.strip()
    expected_tasks=set(TARGETS)
    actual_tasks=set(m.loc[m["role"].eq("predictor"),"task"].unique())
    if actual_tasks != expected_tasks:
        raise ValueError(f"Manifest tasks mismatch. Expected {expected_tasks}; found {actual_tasks}.")
    for task in TARGETS:
        f=m.loc[(m.task==task)&(m.role=="predictor"),"feature"].dropna().tolist()
        if len(f)!=65 or len(set(f))!=65:
            raise ValueError(f"{task}: expected exactly 65 unique predictors; found {len(f)} rows.")
    forbidden={"base_daily_demand_units","abc_class","xyz_class","abc_xyz_segment",
               "demand_cv_weekly","inventory_policy","recommended_strategy",
               "recommended_action","supplier_disruption_flag"}
    present=sorted(forbidden.intersection(set(m["feature"])))
    if present:
        raise ValueError(f"Forbidden/leakage-risk features remain in manifest: {present}")
    return m

def select_features(train, valid, task, manifest):
    features=manifest.loc[
        (manifest.task==task)&(manifest.role=="predictor"),"feature"
    ].dropna().astype(str).unique().tolist()
    missing=[c for c in features if c not in train.columns or c not in valid.columns]
    if missing:
        raise ValueError(f"{task}: feature columns missing from train/validation: {missing}")
    forbidden=ID_COLS|set(TARGETS.values())
    bad=[c for c in features if c in forbidden or c.startswith("target_")]
    if bad:
        raise ValueError(f"Forbidden feature(s) in manifest: {bad}")
    if len(features)!=65:
        raise ValueError(f"{task}: expected 65 predictors, got {len(features)}.")

    entity_categories={"warehouse_id","sku_id","supplier_id"}
    categorical=[
        c for c in features
        if c in entity_categories or train[c].dtype=="object"
        or str(train[c].dtype)=="category"
    ]
    numeric=[c for c in features if c not in categorical]
    train=train.copy()
    valid=valid.copy()
    for c in numeric:
        train[c]=pd.to_numeric(train[c],errors="coerce")
        valid[c]=pd.to_numeric(valid[c],errors="coerce")
        train[c]=train[c].replace([np.inf,-np.inf],np.nan)
        valid[c]=valid[c].replace([np.inf,-np.inf],np.nan)
    return features,numeric,categorical,train,valid

def make_preprocessor(numeric,categorical,scale_numeric=False):
    num_steps=[("imputer",SimpleImputer(strategy="median"))]
    if scale_numeric: num_steps.append(("scaler",StandardScaler()))
    num_pipe=Pipeline(num_steps)
    cat_pipe=Pipeline([
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("onehot",OneHotEncoder(handle_unknown="ignore",min_frequency=10))
    ])
    transformers=[]
    if numeric: transformers.append(("num",num_pipe,numeric))
    if categorical: transformers.append(("cat",cat_pipe,categorical))
    return ColumnTransformer(transformers=transformers,remainder="drop",sparse_threshold=0.3)

def metric_classification(y_true,proba,threshold):
    pred=(proba>=threshold).astype(int)
    return {
        "threshold":float(threshold),
        "accuracy":float(accuracy_score(y_true,pred)),
        "precision":float(precision_score(y_true,pred,zero_division=0)),
        "recall":float(recall_score(y_true,pred,zero_division=0)),
        "f1":float(f1_score(y_true,pred,zero_division=0)),
        "pr_auc":float(average_precision_score(y_true,proba)),
        "roc_auc":float(roc_auc_score(y_true,proba)) if len(np.unique(y_true))>1 else None,
    }

def choose_threshold(y,proba):
    # Search a deterministic grid; threshold is selected on validation only.
    candidates=np.unique(np.concatenate([np.linspace(0.01,0.99,100),np.quantile(proba,np.linspace(0.01,0.99,99))]))
    best=(0.5,-1.0)
    for t in candidates:
        f=f1_score(y,(proba>=t).astype(int),zero_division=0)
        if f>best[1]: best=(float(t),float(f))
    return best[0]

def clean_target(frame, target, task, split):
    values=pd.to_numeric(frame[target],errors="coerce").replace([np.inf,-np.inf],np.nan)
    valid=values.notna()
    if not valid.all():
        logging.warning("%s/%s: dropping %s rows with non-finite target.",
                        task,split,int((~valid).sum()))
    frame=frame.loc[valid].copy()
    frame[target]=values.loc[valid]
    if frame.empty:
        raise ValueError(f"{task}/{split}: no valid target rows remain.")
    if task=="stockout":
        if not frame[target].isin([0,1]).all():
            raise ValueError(f"{task}/{split}: target must contain only 0/1.")
        frame[target]=frame[target].astype(int)
    elif (frame[target]<0).any():
        raise ValueError(f"{task}/{split}: regression target contains negative values.")
    return frame

def validate_split_dates(train, valid, task):
    for frame,name in ((train,"train"),(valid,"validation")):
        if not {"date","target_date"}.issubset(frame.columns):
            raise ValueError(f"{task}/{name}: date and target_date columns are required.")
        dates=pd.to_datetime(frame["date"],errors="coerce")
        targets=pd.to_datetime(frame["target_date"],errors="coerce")
        if dates.isna().any() or targets.isna().any():
            raise ValueError(f"{task}/{name}: invalid date values.")
        if not (targets-dates).dt.days.eq(1).all():
            raise ValueError(f"{task}/{name}: rows must predict exactly the next calendar day.")
    train_max=pd.to_datetime(train["target_date"]).max()
    valid_min=pd.to_datetime(valid["target_date"]).min()
    if not train_max < valid_min:
        raise ValueError(f"{task}: train and validation target dates overlap or are out of order.")

def fit_classifier(name,estimator,preprocessor,X_train,y_train,X_val,y_val):
    pipe=Pipeline([("preprocess",preprocessor),("model",estimator)])
    started=time.time()
    pipe.fit(X_train,y_train)
    proba=pipe.predict_proba(X_val)[:,1]
    threshold=choose_threshold(y_val,proba)
    metrics=metric_classification(y_val,proba,threshold)
    metrics.update({"task":"stockout","model":name,"validation_mae":None,
                    "fit_seconds":round(time.time()-started,2)})
    return pipe,metrics

def metric_regression(y_true,pred):
    return {
        "mae":float(mean_absolute_error(y_true,pred)),
        "rmse":float(np.sqrt(mean_squared_error(y_true,pred))),
        "r2":float(r2_score(y_true,pred)),
    }

def fit_regressor(task,name,estimator,preprocessor,X_train,y_train,X_val,y_val):
    pipe=Pipeline([("preprocess",preprocessor),("model",estimator)])
    started=time.time()
    pipe.fit(X_train,y_train)
    pred=np.maximum(0,pipe.predict(X_val))
    metrics=metric_regression(y_val,pred)
    metrics.update({"task":task,"model":name,"fit_seconds":round(time.time()-started,2)})
    return pipe,metrics

def model_dir(task):
    p=MODEL_ROOT/task
    p.mkdir(parents=True,exist_ok=True)
    return p

def train_stockout(manifest,all_metrics):
    task="stockout"; target=TARGETS[task]
    train=read_split(task,"train"); val=read_split(task,"validation")
    features,num,cat,train,val=select_features(train,val,task,manifest)
    validate_split_dates(train,val,task)
    train=clean_target(train,target,task,"train")
    val=clean_target(val,target,task,"validation")
    if train[target].nunique()<2: raise ValueError("Stockout training target contains only one class.")
    if val[target].nunique()<2:
        logging.warning("Stockout validation contains one class; ROC-AUC will be unavailable.")
    # Reproducible stratified cap, if needed.
    if len(train)>MAX_TRAIN_ROWS:
        train=train.groupby(target,group_keys=False).apply(
            lambda x:x.sample(n=max(1,int(MAX_TRAIN_ROWS*len(x)/len(train))),random_state=RANDOM_STATE)
        ).reset_index(drop=True)
    Xtr=train[features]; ytr=train[target].astype(int)
    Xv=val[features]; yv=val[target].astype(int)
    candidates=[
        ("DummyPrior",DummyClassifier(strategy="prior"),False),
        ("LogisticRegression",LogisticRegression(max_iter=500,class_weight="balanced",solver="liblinear",random_state=RANDOM_STATE),True),
        ("DecisionTree",DecisionTreeClassifier(max_depth=12,min_samples_leaf=20,class_weight="balanced",random_state=RANDOM_STATE),False),
        ("RandomForest",RandomForestClassifier(n_estimators=50,max_depth=14,min_samples_leaf=20,
             class_weight="balanced_subsample",max_features="sqrt",n_jobs=N_JOBS,random_state=RANDOM_STATE),False),
        ("ExtraTrees",ExtraTreesClassifier(n_estimators=50,max_depth=14,min_samples_leaf=20,
             class_weight="balanced",max_features="sqrt",n_jobs=N_JOBS,random_state=RANDOM_STATE),False),
    ]
    best=None; best_score=-1
    for name,est,scale in candidates:
        logging.info("Training stockout candidate: %s",name)
        pipe,met=fit_classifier(name,est,make_preprocessor(num,cat,scale),Xtr,ytr,Xv,yv)
        all_metrics.append(met)
        score=met["pr_auc"] if met["pr_auc"] is not None else -1
        if score>best_score:
            best=(name,pipe,met); best_score=score
    name,pipe,met=best
    joblib.dump({"pipeline":pipe,"features":features,"target":target,"threshold":met["threshold"],
                 "selected_model":name,"sklearn_version":sklearn.__version__},model_dir(task)/"best_model.joblib",compress=3)
    (model_dir(task)/"model_metadata.json").write_text(json.dumps(
        {"task":task,"selected_model":name,"target":target,"features":features,
         "threshold":met["threshold"],"selection_metric":"validation PR-AUC",
         "validation_metrics":met},indent=2),encoding="utf-8")
    return {"task":task,"selected_model":name,"selection_metric":"validation PR-AUC",
            "validation_score":best_score,"features":len(features),"threshold":met["threshold"]}

def train_regression(task,manifest,all_metrics):
    target=TARGETS[task]
    train=read_split(task,"train"); val=read_split(task,"validation")
    features,num,cat,train,val=select_features(train,val,task,manifest)
    validate_split_dates(train,val,task)
    train=clean_target(train,target,task,"train")
    val=clean_target(val,target,task,"validation")
    # Training rows are capped for bounded tree-model memory/time.
    if len(train)>MAX_TRAIN_ROWS:
        train=train.sample(n=MAX_TRAIN_ROWS,random_state=RANDOM_STATE).sort_index()
    Xtr=train[features]; ytr=train[target].astype(float)
    Xv=val[features]; yv=val[target].astype(float)
    candidates=[
        ("DummyMean",DummyRegressor(strategy="mean"),False),
        ("LinearRegression",LinearRegression(n_jobs=N_JOBS),True),
        ("DecisionTree",DecisionTreeRegressor(max_depth=16,min_samples_leaf=20,random_state=RANDOM_STATE),False),
        ("RandomForest",RandomForestRegressor(n_estimators=50,max_depth=14,min_samples_leaf=20,
             max_features=0.8,n_jobs=N_JOBS,random_state=RANDOM_STATE),False),
        ("ExtraTrees",ExtraTreesRegressor(n_estimators=50,max_depth=14,min_samples_leaf=20,
             max_features=0.8,n_jobs=N_JOBS,random_state=RANDOM_STATE),False),
    ]
    best=None; best_score=float("inf")
    for name,est,scale in candidates:
        logging.info("Training %s candidate: %s",task,name)
        pipe,met=fit_regressor(task,name,est,make_preprocessor(num,cat,scale),Xtr,ytr,Xv,yv)
        all_metrics.append(met)
        score=met["mae"]
        if score<best_score:
            best=(name,pipe,met); best_score=score
    name,pipe,met=best
    joblib.dump({"pipeline":pipe,"features":features,"target":target,
                 "selected_model":name,"sklearn_version":sklearn.__version__},
                model_dir(task)/"best_model.joblib",compress=3)
    (model_dir(task)/"model_metadata.json").write_text(json.dumps(
        {"task":task,"selected_model":name,"target":target,"features":features,
         "selection_metric":"validation MAE","validation_metrics":met},indent=2),encoding="utf-8")
    return {"task":task,"selected_model":name,"selection_metric":"validation MAE",
            "validation_score":best_score,"features":len(features),"threshold":None}

def main():
    setup()
    print("="*76+"\nPharmaSmart AI | Phase 5 — Machine Learning Model Development\n"+"="*76)
    manifest=load_manifest()
    metrics=[]; selections=[]
    selections.append(train_stockout(manifest,metrics))
    selections.append(train_regression("unfulfilled_demand",manifest,metrics))
    selections.append(train_regression("next_day_demand",manifest,metrics))
    comparison=pd.DataFrame(metrics)
    comparison.to_csv(AUDIT_DIR/"phase5_model_comparison.csv",index=False)
    schema={
        "phase":5,"generated_at_utc":datetime.now(timezone.utc).isoformat(),
        "sklearn_version":sklearn.__version__,"selection_data":"validation only",
        "test_data_accessed":False,"random_state":RANDOM_STATE,"max_train_rows":MAX_TRAIN_ROWS,
        "expected_predictors_per_task":65,"prediction_contract":"end_of_day_T_to_next_calendar_day_T_plus_1",
        "selections":selections
    }
    (AUDIT_DIR/"phase5_feature_schema.json").write_text(json.dumps(schema,indent=2),encoding="utf-8")
    lines=[]
    for s in selections:
        lines.append(f"- **{s['task']}**: {s['selected_model']} selected by {s['selection_metric']} "
                     f"(validation score: {s['validation_score']:.5f}; features: {s['features']}).")
    summary=f"""# PharmaSmart AI — Phase 5 Summary

## Training protocol
- Training and validation datasets were used.
- Independent test datasets were not opened or evaluated.
- Preprocessing (imputation and one-hot encoding) was fitted inside each pipeline
  using training data only.
- Model selection used validation PR-AUC for stockout and validation MAE for
  regression tasks.
- Stockout decision threshold was selected using validation F1 over an expanded 0.01–0.99 grid plus validation-probability quantiles.
- Tree ensembles are bounded for CPU and RAM usage.

## Selected candidates
{chr(10).join(lines)}

## Candidate comparison
See `reports/audit/phase5_model_comparison.csv` for candidate metrics and
training durations. Saved model pipelines include preprocessing and estimators.

## Artifacts
- `models/phase5/<task>/best_model.joblib`
- `models/phase5/<task>/model_metadata.json`
- `reports/audit/phase5_model_comparison.csv`
- `reports/audit/phase5_feature_schema.json`

## Interpretation
Stockout is highly imbalanced; PR-AUC, recall, precision and F1 are more
informative than accuracy alone. Regression model selection uses MAE, with RMSE
and R² also reported. Validation scores are not final test performance.

## Next phase
Phase 6 will evaluate the selected, frozen pipelines once on the untouched
chronological test sets and produce diagnostics.
"""
    (SUMMARY_DIR/"phase5_summary.md").write_text(summary,encoding="utf-8")
    print("\nSELECTED MODELS")
    for s in selections: print(f"{s['task']}: {s['selected_model']} | {s['selection_metric']}={s['validation_score']:.5f}")
    print("\nPHASE 5 COMPLETED")
    print(f"Comparison: {AUDIT_DIR/'phase5_model_comparison.csv'}")
    print(f"Models: {MODEL_ROOT}")
    print(f"Summary: {SUMMARY_DIR/'phase5_summary.md'}")
    return 0

if __name__=="__main__":
    try: sys.exit(main())
    except Exception as exc:
        logging.exception("Phase 5 failed: %s",exc)
        print(f"\nPHASE 5 FAILED: {exc}")
        sys.exit(1)
