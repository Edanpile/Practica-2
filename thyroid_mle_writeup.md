<div style="font-size: 13pt; font-weight: bold; line-height: 1.2; margin-bottom: 6px; border-bottom: 1px solid #cccccc; padding-bottom: 4px;">
  Probabilistic Stratification of Single-Organ vs. Multi-Organ Metastatic Thyroid Cancer Using Stimulated Thyroglobulin
</div>

<div style="font-size: 10.5pt; font-weight: bold; margin-top: 8px; margin-bottom: 2px;">
  1. The Question and Prior Hypothesis
</div>

In patients with differentiated thyroid cancer (DTC) and confirmed distant metastases, can serum biomarkers—specifically stimulated thyroglobulin (Tg)—predict whether metastatic involvement is confined to a single organ (**Y** = 0) or disseminated across multiple organs (**Y** = 1)? Endocrinologists and nuclear medicine physicians care about this distinction because multi-organ spread alters radioiodine (**131**) dosing, cross-sectional imaging frequency (such as PET-CT), and overall prognosis.

**Prior Hypothesis (Before Data Inspection):** Based on clinical endocrinology literature, I was **75% sure** that stimulated Tg alone would discriminate multi-organ from single-organ metastasis with an optimal cutoff near **100 ng/mL**, and **60% sure** that adding anti-thyroglobulin antibodies (Anti-Tg) and free T4 (FT4) would improve out-of-sample predictive performance.

<div style="font-size: 10.5pt; font-weight: bold; margin-top: 8px; margin-bottom: 2px;">
  2. The Data
</div>

I analyzed a real-world clinical cohort of **<i>N</i> = 160 patients** with differentiated thyroid cancer and confirmed distant metastases from my clinical database (`METS TG.xlsx`). All records were anonymized prior to analysis. Metastatic involvement was evaluated across 9 anatomical sites (lung, bone, brain, breast, mediastinum, kidney, liver, skin, and cerebellum). Patients with 1 affected site were labeled single-organ (**Y** = 0, **n** = 135, 84.4%), and those with &ge; 2 sites were labeled multi-organ (**Y** = 1, **n** = 25, 15.6%). Predictor variables included final stimulated serum Tg (ng/mL), Anti-Tg antibodies (UI/mL), and FT4 (ng/dL).

<div style="font-size: 10.5pt; font-weight: bold; margin-top: 8px; margin-bottom: 2px;">
  3. The Model's Story and Parameter Estimation
</div>

Because serum Tg and Anti-Tg span several orders of magnitude with strong right-skewness (Log-Normal behavior), I applied a log(**x** + 1) transformation to Tg and Anti-Tg, followed by Z-score standardization (&mu; = 0, &sigma; = 1) so learned weights could be directly compared across biomarkers.

I modeled multi-organ metastasis as a conditional Bernoulli random variable, **Y** | **x** ~ Bernoulli(**p**), parameterized via the logistic sigmoid function: <i>p</i> = <i>P</i>(<i>Y</i> = 1 | <b>x</b>) = &sigma;(<b>w</b><sup>T</sup><b>x</b> + <i>b</i>) = 1 / (1 + <i>e</i><sup>&minus;(<b>w</b><sup>T</sup><b>x</b> + <i>b</i>)</sup>). Using PyTorch, I estimated parameters (<b>w</b>, <i>b</i>) via **Maximum Likelihood Estimation (MLE)** by minimizing binary cross-entropy loss (`BCEWithLogitsLoss`) with the Adam optimizer. I compared two nested models:
1. **Model 1 (Univariate):** Stimulated log(Tg + 1) alone.
2. **Model 2 (Multivariable):** log(Tg + 1), log(Anti-Tg + 1), and FT4 jointly.

The optimal clinical cutoff in ng/mL was analytically inverted from the probability threshold maximizing Youden's Index (<i>J</i> = Sensitivity + Specificity &minus; 1).

<div style="font-size: 10.5pt; font-weight: bold; margin-top: 8px; margin-bottom: 2px;">
  4. Validation Strategy
</div>

Because the cohort had a moderate sample size (<i>N</i> = 160) with 25 positive multi-organ events, holding out a single small test split (e.g., 20%, yielding only 5 positive cases) would create high evaluation variance. Instead, I implemented **5-fold stratified cross-validation**, fitting Z-score scalers and MLE parameters strictly inside each training fold before evaluating out-of-sample probabilities on the held-out fold.

<div style="font-size: 10.5pt; font-weight: bold; margin-top: 8px; margin-bottom: 2px;">
  5. Results, Confidence, and What Didn't Work
</div>

* **Cohort Biomarker Separation:** Single-organ patients had a median stimulated Tg of **13.6 ng/mL**, compared to **150.0 ng/mL** in multi-organ patients (an 11-fold difference).
<p align="center">
  <img src="figura1_umbral_tg.png" width="46%" />
</p>

* **Model 1 (Univariate Tg) & Cutoff Discovery:** Model 1 achieved an apparent **AUC-ROC of 0.727** and an out-of-sample **5-fold CV AUC of 0.712** (Brier Score = **0.118**). Youden's Index identified an optimal threshold at **Tg = 96.0 ng/mL** (<i>P</i>(<i>Y</i> = 1) = 19.1%), yielding **76.3% specificity** and **56.0% sensitivity**—closely validating my prior hypothesis of a ~100 ng/mL clinical benchmark.
<p align="center">
  <img src="figura2_multivariable_roc.png" width="68%" />
</p>

* **Model 2 (Multivariable) & What Didn't Work:** Standardized MLE weights confirmed that log(Tg) was the dominant predictor (<i>w</i> = +0.884, OR = 2.42 per +1 SD), nearly three times stronger than FT4 (<i>w</i> = +0.335, OR = 1.40) and Anti-Tg (<i>w</i> = &minus;0.307, OR = 0.74). However, while apparent training AUC rose to **0.738**, **out-of-sample 5-fold CV AUC dropped to 0.683** (Brier Score = 0.119). With only 25 multi-organ cases, adding two extra covariates increased estimation variance and caused mild overfitting. Thus, the parsimonious univariate Tg model proved more reliable for clinical generalization.
<p align="center">
  <img src="figura3_validacion_cruzada.png" width="46%" />
</p>
