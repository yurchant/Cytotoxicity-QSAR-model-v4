#!/usr/bin/env python3
"""
Standalone prediction script for QSAR model v4 (MCF-7 cytotoxicity).

Model: ensemble (Random Forest + HistGradientBoosting), trained on
ChEMBL MCF-7 72 h IC50 + NCI-60 MCF-7 48 h GI50 (56,554 compounds).
Endpoint scale: pIC50/pGI50 = -log10(M).

Usage:
    python predict_v4.py input.csv --smiles-col smiles --name-col compound -o predictions.csv

Input: CSV file with a SMILES column (invalid SMILES are skipped and reported).
Output: input columns + predicted IC50 (uM), 90% conformal interval, AD flag
(mean Tanimoto to 5 nearest training neighbours, threshold 0.35).

Flag conventions (must match training):
    endpoint flag [GI50, 48h] = [0, 0]  ->  IC50, 72 h   (default)
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator as fpgen

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model", "mcf7_model_v4.joblib")
FEAT_PATH = os.path.join(HERE, "model", "training_features_v4.npz")
META_PATH = os.path.join(HERE, "model", "model_metadata_v4.json")

# Mondrian conformal half-widths (log10 units), fallback if metadata missing
Q_IN, Q_OUT = 1.113, 1.251
AD_THRESHOLD = 0.35


def morgan_counts(mol, radius=2, nbits=2048):
    gen = fpgen.GetMorganGenerator(radius=radius, fpSize=nbits)
    return np.asarray(gen.GetCountFingerprintAsNumPy(mol), dtype=np.float32)


def build_features(smiles_list, desc_names, endpoint_flags):
    """Reproduce the training feature matrix exactly."""
    all_desc = {n: f for n, f in Descriptors._descList}
    X = np.zeros((len(smiles_list), 2048 + len(desc_names) + 2), dtype=np.float32)
    valid = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        X[i, :2048] = morgan_counts(mol)
        for j, name in enumerate(desc_names):
            v = all_desc[name](mol)
            X[i, 2048 + j] = v if np.isfinite(v) and abs(v) < 1e30 else 0.0
        X[i, -2:] = endpoint_flags
        valid.append(i)
    return X, valid


def main():
    ap = argparse.ArgumentParser(description="MCF-7 cytotoxicity QSAR model v4")
    ap.add_argument("input", help="input CSV with a SMILES column")
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--name-col", default=None, help="optional name column to carry over")
    ap.add_argument("-o", "--output", default="v4_predictions.csv")
    ap.add_argument("--gi50", action="store_true",
                    help="set endpoint flag to NCI-60 GI50 (default: ChEMBL IC50)")
    ap.add_argument("--48h", dest="h48", action="store_true",
                    help="set exposure flag to 48 h (default: 72 h)")
    args = ap.parse_args()

    flags = [1.0 if args.gi50 else 0.0, 1.0 if args.h48 else 0.0]

    df = pd.read_csv(args.input)
    if args.smiles_col not in df.columns:
        sys.exit(f"column '{args.smiles_col}' not found; columns: {list(df.columns)}")
    smiles = df[args.smiles_col].astype(str).tolist()

    feat = np.load(FEAT_PATH, allow_pickle=True)
    desc_names = list(feat["desc_names"])
    train_bits = (feat["counts"] > 0).astype(np.uint8)

    try:
        meta = json.load(open(META_PATH))
        q = meta.get("conformal_90_halfwidth_log", {})
        q_in, q_out = q.get("in_AD", Q_IN), q.get("out_AD", Q_OUT)
    except Exception:
        q_in, q_out = Q_IN, Q_OUT

    X, valid = build_features(smiles, desc_names, flags)
    if not valid:
        sys.exit("no valid SMILES in input")

    model = joblib.load(MODEL_PATH)
    p = (model["rf"].predict(X[valid]) + model["gb"].predict(X[valid])) / 2.0

    # AD: mean binary Tanimoto to 5 nearest training neighbours
    bits = (X[valid][:, :2048] > 0).astype(np.uint8)
    tan5 = np.zeros(len(valid), dtype=np.float32)
    ti = train_bits.sum(axis=1)
    for i in range(len(valid)):
        inter = train_bits @ bits[i]
        union = bits[i].sum() + ti - inter
        sim = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        tan5[i] = np.sort(sim)[-5:].mean()

    q_arr = np.where(tan5 >= AD_THRESHOLD, q_in, q_out)
    res = df.iloc[[df.index.to_numpy()[i] if df.index.dtype != object else i for i in valid]].copy() if False else df.iloc[valid].copy()
    res["v4_pred_uM"] = np.power(10, -p) * 1e6
    res["v4_CI90_lo_uM"] = np.power(10, -(p + q_arr)) * 1e6
    res["v4_CI90_hi_uM"] = np.power(10, -(p - q_arr)) * 1e6
    res["v4_AD_tanimoto5"] = np.round(tan5, 3)
    res["v4_in_AD"] = tan5 >= AD_THRESHOLD
    res["v4_resid_note"] = "positive resid = model overestimates potency (see README)"
    res.to_csv(args.output, index=False)
    print(f"predicted {len(valid)}/{len(df)} compounds -> {args.output}")
    print(f"in AD: {int((tan5 >= AD_THRESHOLD).sum())}/{len(valid)}")


if __name__ == "__main__":
    main()
