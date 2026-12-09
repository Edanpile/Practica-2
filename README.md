# Probabilistic Stratification of Metastatic Differentiated Thyroid Cancer Using Stimulated Thyroglobulin (MLE in PyTorch)

## Overview
This project applies **Maximum Likelihood Estimation (MLE)** implemented in **PyTorch** to model the conditional probability of multi-organ ($Y = 1$, $\ge 2$ sites) versus single-organ ($Y = 0$) distant metastases in a real-world, anonymized clinical cohort of **$N = 160$ patients** with differentiated thyroid cancer (DTC).

## Key Findings
* **Cohort Distribution:** Out of 160 metastatic patients, **135 (84.4%)** had single-organ involvement (median stimulated Tg = **13.6 ng/mL**) and **25 (15.6%)** had multi-organ involvement (median stimulated Tg = **150.0 ng/mL**).
* **Optimal Clinical Cutoff (Model 1 - Univariate Tg):** Using Youden's Index on the MLE probability curve, the optimal threshold was identified at **Tg = 96.0 ng/mL** (76.3% specificity, 56.0% sensitivity), closely aligning with the ~100 ng/mL clinical benchmark reported in endocrinology literature (**AUC-ROC = 0.727**; **5-fold CV AUC = 0.712**; **Brier Score = 0.118**).
* **Bias-Variance Trade-off (Model 2 - Multivariable):** Adding $\log(\text{Anti-Tg} + 1)$ and $\text{FT4}$ improved apparent training discrimination (**AUC = 0.738**, specificity = 80.7%), with $\log(\text{Tg})$ remaining the dominant predictor ($w = +0.884$, $\text{OR} = 2.42$). However, out-of-sample generalization dropped (**5-fold CV AUC = 0.683**), demonstrating that a parsimonious single-biomarker model generalizes more reliably in moderate clinical cohorts ($n = 25$ positive events).

## Repository Structure
* `METS TG.xlsx` — Anonymized clinical dataset (`CDT 1` – `CDT 160`) containing stimulated thyroid biomarkers and multi-organ metastatic involvement labels.
* `METS TG.py` — Complete Python/PyTorch pipeline: data preprocessing, $\log(x+1)$ and Z-score scaling, MLE optimization (`BCEWithLogitsLoss`), Youden threshold derivation, multivariable comparison, and 5-fold stratified cross-validation.
* `thyroid_mle_writeup.pdf` — Two-page technical writeup detailing the clinical question, prior hypothesis, probabilistic formulation, validation strategy, and results.
* `figura1_umbral_tg.png` — Predicted probability curve vs. stimulated Tg with the optimal 96.0 ng/mL cutoff.
* `figura2_multivariable_roc.png` — Standardized MLE weights and comparative ROC curves (Model 1 vs. Model 2).
* `figura3_validacion_cruzada.png` — Out-of-sample 5-fold stratified cross-validation ROC comparison.

## Requirements & Execution
```bash
pip install numpy pandas openpyxl matplotlib scikit-learn torch
python "METS TG.py"
```

## AI Disclosure
The clinical research question, anonymized patient cohort curation ($N = 160$), biomarker selection, prior hypothesis, and clinical interpretation are entirely my own work. Google Gemini was used as a coding assistant to structure and debug the PyTorch/Python scripts and refine the English academic writing.