<style>
  body {
    font-size: 9.5pt !important;
    line-height: 1.3 !important;
  }
  h1 {
    font-size: 13pt !important;
    margin-top: 0px !important;
    margin-bottom: 6px !important;
  }
  h2 {
    font-size: 10.5pt !important;
    margin-top: 8px !important;
    margin-bottom: 3px !important;
  }
</style>

</h1 style = font-size: 13pt !important; margin-top: 0px !important; margin-bottom: 6px !important>
Probabilistic Stratification of Single-Organ vs. Multi-Organ Metastatic Thyroid Cancer Using Stimulated Thyroglobulin 
</h1>

## 1. The Question and Prior Hypothesis
In patients with differentiated thyroid cancer (DTC) and confirmed distant metastases, can serum biomarkers—specifically stimulated thyroglobulin (Tg)—predict whether metastatic involvement is confined to a single organ ($Y=0$) or disseminated across multiple organs ($Y=1$)? Endocrinologists and nuclear medicine physicians care about this distinction because multi-organ spread alters radioiodine ($^{131}\text{I}$) dosing, cross-sectional imaging frequency (such as PET-CT), and overall prognosis.

**Prior Hypothesis (Before Data Inspection):** Based on clinical endocrinology literature, I was **75% sure** that stimulated Tg alone would discriminate multi-organ from single-organ metastasis with an optimal cutoff near **100 ng/mL**, and **60% sure** that adding anti-thyroglobulin antibodies (Anti-Tg) and free T4 (FT4) would improve out-of-sample predictive performance.

## 2. The Data
I analyzed a real-world clinical cohort of **$N = 160$ patients** with differentiated thyroid cancer and confirmed distant metastases from my clinical database (`METS TG.xlsx`). All records were anonymized prior to analysis. For each patient, metastatic involvement was evaluated across 9 anatomical sites (lung, bone, brain, breast, mediastinum, kidney, liver, skin, and cerebellum). Patients with 1 affected site were labeled single-organ ($Y = 0$, $n = 135$, $84.4\%$), and those with $\ge 2$ sites were labeled multi-organ ($Y = 1$, $n = 25$, $15.6\%$). Predictor variables included final stimulated serum Tg (ng/mL), Anti-Tg antibodies (UI/mL), and FT4 (ng/dL).

## 3. The Model's Story and Parameter Estimation
Because serum Tg and Anti-Tg span several orders of magnitude with strong right-skewness (Log-Normal behavior), I applied a $\log(x + 1)$ transformation to Tg and Anti-Tg, followed by Z-score standardization ($\mu = 0, \sigma = 1$) so learned weights could be directly compared across biomarkers.

I modeled multi-organ metastasis as a conditional Bernoulli random variable, $Y \mid \mathbf{x} \sim \text{Bernoulli}(p)$, parameterized via the logistic sigmoid function:
$$p = P(Y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}$$
Using PyTorch, I estimated parameters $(\mathbf{w}, b)$ via **Maximum Likelihood Estimation (MLE)** by minimizing the binary cross-entropy loss (`BCEWithLogitsLoss`) with the Adam optimizer. I compared two nested models:
1. **Model 1 (Univariate):** Stimulated $\log(\text{Tg} + 1)$ alone.
2. **Model 2 (Multivariable):** $\log(\text{Tg} + 1)$, $\log(\text{Anti-Tg} + 1)$, and FT4 jointly.

The optimal clinical cutoff in ng/mL was analytically inverted from the probability threshold maximizing Youden's Index ($J = \text{Sensitivity} + \text{Specificity} - 1$).

## 4. Validation Strategy
Because the cohort had a moderate sample size ($N = 160$) with $25$ positive multi-organ events, holding out a single small test split (e.g., 20%, yielding only 5 positive cases) would create high evaluation variance. Instead, I implemented **5-fold stratified cross-validation**, fitting Z-score scalers and MLE parameters strictly inside each training fold before evaluating out-of-sample probabilities on the held-out fold.

## 5. Results, Confidence, and What Didn't Work
* **Cohort Biomarker Separation:** Single-organ patients had a median stimulated Tg of **13.6 ng/mL**, compared to **150.0 ng/mL** in multi-organ patients (an 11-fold difference).
<p align="center">
  <img src="figura1_umbral_tg.png" width="50%" />
</p>
* **Model 1 (Univariate Tg) & Cutoff Discovery:** Model 1 achieved an apparent **AUC-ROC of 0.727** and an out-of-sample **5-fold CV AUC of 0.712** (Brier Score = **0.118**). Youden's Index identified an optimal threshold at **$\text{Tg} = 96.0\text{ ng/mL}$** ($P(Y=1) = 19.1\%$), yielding **76.3% specificity** and **56.0% sensitivity**—closely validating my prior hypothesis of a ~100 ng/mL clinical benchmark.
* **Model 2 (Multivariable) & What Didn't Work:** Standardized MLE weights confirmed that $\log(\text{Tg})$ was the dominant predictor ($w = +0.884$, $\text{OR} = 2.42$ per $+1\text{ SD}$), nearly three times stronger than FT4 ($w = +0.335$, $\text{OR} = 1.40$) and Anti-Tg ($w = -0.307$, $\text{OR} = 0.74$). However, while apparent training AUC rose to **0.738**, **out-of-sample 
<p align="center">
  <img src="figura2_multivariable_roc.png" width="55%" />
</p>
5-fold CV AUC dropped to 0.683** (Brier Score = 0.119). With only 25 multi-organ cases, adding two extra covariates increased estimation variance and caused mild overfitting. Thus, the parsimonious univariate Tg model proved more reliable for clinical generalization.
<p align="center">
  <img src="figura3_validacion_cruzada.png" width="52%" />
</p>