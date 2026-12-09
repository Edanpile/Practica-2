import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

# ==============================================================================
# 1. CARGAR TU EXCEL REAL (Pon el nombre exacto de tu archivo)
# ==============================================================================
archivo = r"C:\Users\PC\OneDrive\Desktop\METS TG\METS TG.xlsx"  # <--- CAMBIA ESTO POR EL NOMBRE DE TU ARCHIVO
df = pd.read_excel(archivo) 

# Limpiamos espacios extra en los nombres de columnas por si acaso
df.columns = df.columns.str.strip()

# ==============================================================================
# 2. CREAR VARIABLE OBJETIVO: UN ÓRGANO (0) VS MULTIORGÁNICA (1)
# ==============================================================================
# Nombres exactos de tus columnas en la segunda imagen (incluyendo 'MEDISTINO')
columnas_organos = [
    "PULMON", "HUESO", "CEREBRO", "GLANDULA MAMARIA",
    "MEDIASTINO", "RIÑON", "HIGADO", "PIEL", "CEREBELO"
]

# Convertimos tu codificación (1 = Sí -> 1, 2 = No -> 0)
df_organos = df[columnas_organos].replace({1: 1, 2: 0}).fillna(0)
df["num_organos"] = df_organos.sum(axis=1)

# Filtramos solo pacientes que tengan al menos 1 órgano metastásico registrado
df = df[df["num_organos"] >= 1].copy()
df["multiorganica"] = (df["num_organos"] >= 2).astype(int)

# ==============================================================================
# 3. LIMPIAR TIROGLOBULINA ESTIMULADA ('TG (ng/ml) ULTIMA')
# ==============================================================================
col_tg = "TG (ng/ml)"

# Función para limpiar comas o símbolos como '<' o '>' si los hay en el Excel
def limpiar_numero(val):
    if pd.isna(val):
        return np.nan
    s = str(val).replace(",", ".").replace("<", "").replace(">", "").strip()
    try:
        return float(s)
    except:
        return np.nan

df["tg_limpia"] = df[col_tg].apply(limpiar_numero)
df = df.dropna(subset=["tg_limpia", "multiorganica"]).copy()


print(f"Pacientes analizados: {len(df)}")
print(f"Un solo órgano (0): {(df['multiorganica']==0).sum()} | Multiorgánica (1): {(df['multiorganica']==1).sum()}")
print(f"Mediana Tg Un órgano: {df[df['multiorganica']==0]['tg_limpia'].median():.1f} ng/mL")
print(f"Mediana Tg Multiorgánica: {df[df['multiorganica']==1]['tg_limpia'].median():.1f} ng/mL")

# ==============================================================================
# 4. MINI MODELO MLE EN PYTORCH
# ==============================================================================
df["log_tg"] = np.log1p(df["tg_limpia"])
X = df[["log_tg"]].values
y = df["multiorganica"].values

class MiniModeloTgEstimulada(nn.Module):
    def __init__(self):
        super().__init__()
        self.lineal = nn.Linear(1, 1)

    def forward(self, x):
        return self.lineal(x)

torch.manual_seed(42)
modelo = MiniModeloTgEstimulada()
criterio = nn.BCEWithLogitsLoss()
optimizador = torch.optim.Adam(modelo.parameters(), lr=0.05)

X_t = torch.tensor(X, dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

for _ in range(800):
    modelo.train()
    optimizador.zero_grad()
    loss = criterio(modelo(X_t), y_t)
    loss.backward()
    optimizador.step()

# ==============================================================================
# 5. UMBRAL ÓPTIMO (ÍNDICE DE YOUDEN) Y MÉTRICAS
# ==============================================================================
modelo.eval()
with torch.no_grad():
    probs = torch.sigmoid(modelo(X_t)).numpy().flatten()

auc = roc_auc_score(y, probs)
fpr, tpr, umbrales_prob = roc_curve(y, probs)
idx_optimo = np.argmax(tpr - fpr)
prob_corte = umbrales_prob[idx_optimo]

w = modelo.lineal.weight.item()
b = modelo.lineal.bias.item()
log_tg_corte = (np.log(prob_corte / (1 - prob_corte)) - b) / w
tg_corte = np.expm1(log_tg_corte)

pred_bin = (df["tg_limpia"] >= tg_corte).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred_bin).ravel()

print(f"\n--- RESULTADOS MLE (Tg Estimulada) ---")
print(f"AUC-ROC: {auc:.3f}")
print(f"Umbral Óptimo hallado: Tg = {tg_corte:.1f} ng/mL (Probabilidad = {prob_corte:.1%})")
print(f"Sensibilidad: {tp/(tp+fn):.1%} | Especificidad: {tn/(tn+fp):.1%}")

# ==============================================================================
# 6. GRÁFICA DE PROBABILIDAD VS TG ESTIMULADA
# ==============================================================================
tg_rango = np.linspace(df["tg_limpia"].min(), np.percentile(df["tg_limpia"], 95), 300)
log_tg_rango = torch.tensor(np.log1p(tg_rango).reshape(-1, 1), dtype=torch.float32)

with torch.no_grad():
    curva_prob = torch.sigmoid(modelo(log_tg_rango)).numpy().flatten()

plt.figure(figsize=(8, 5))
plt.plot(tg_rango, curva_prob, color="#1f77b4", linewidth=2.5, label="Curva Probabilística MLE (PyTorch)")
plt.axvline(tg_corte, color="red", linestyle="--", linewidth=2,
            label=f"Umbral Óptimo Cohorte ({tg_corte:.1f} ng/mL)")
plt.xlabel("Tiroglobulina Estimulada - TG ULTIMA (ng/mL)")
plt.ylabel("Probabilidad de Metástasis Multiorgánica P(Y=1 | Tg)")
plt.title(f"Modelo MLE: Tg Estimulada y Extensión Metastásica (N={len(df)})")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\Users\PC\OneDrive\Desktop\METS TG\figura1_umbral_tg.png", dpi=300, bbox_inches="tight")
plt.show()
# ==============================================================================
# PARTE 2 (A CONTINUACIÓN): MODELO MULTIVARIABLE (TG + ANTI-TG + FT4)
# ==============================================================================
from sklearn.preprocessing import StandardScaler

# 1. Detectamos automáticamente las columnas de ANTI-TG y FT4 en tu tabla ya cargada
col_antitg = [c for c in df.columns if "ANTI" in c.upper() and "TG" in c.upper()][0]
col_ft4 = [c for c in df.columns if "FT4" in c.upper()][0]

df["antitg_limpia"] = df[col_antitg].apply(limpiar_numero)
df["ft4_limpia"] = df[col_ft4].apply(limpiar_numero)

# Filtramos pacientes que tengan completos los 3 laboratorios
df_multi = df.dropna(subset=["tg_limpia", "antitg_limpia", "ft4_limpia", "multiorganica"]).copy()
df_multi["log_antitg"] = np.log1p(df_multi["antitg_limpia"])

etiquetas_vars = ["Log(Tg)", "Log(Anti-Tg)", "FT4"]
X_multi_raw = df_multi[["log_tg", "log_antitg", "ft4_limpia"]].values
y_multi = df_multi["multiorganica"].values

# 2. Escalamiento Z-score (para que los 3 pesos estén en la misma escala y sean comparables)
scaler_multi = StandardScaler()
X_multi_sc = scaler_multi.fit_transform(X_multi_raw)

# 3. Modelo MLE Multivariable en PyTorch
class ModeloMultivariableMLE(nn.Module):
    def __init__(self):
        super().__init__()
        self.lineal = nn.Linear(3, 1)

    def forward(self, x):
        return self.lineal(x)

torch.manual_seed(42)
modelo_multi = ModeloMultivariableMLE()
criterio_multi = nn.BCEWithLogitsLoss()
opt_multi = torch.optim.Adam(modelo_multi.parameters(), lr=0.05)

X_m_t = torch.tensor(X_multi_sc, dtype=torch.float32)
y_m_t = torch.tensor(y_multi, dtype=torch.float32).unsqueeze(1)

for _ in range(1000):
    modelo_multi.train()
    opt_multi.zero_grad()
    loss_m = criterio_multi(modelo_multi(X_m_t), y_m_t)
    loss_m.backward()
    opt_multi.step()

# 4. Resultados y Pesos Comparativos
modelo_multi.eval()
with torch.no_grad():
    probs_multi = torch.sigmoid(modelo_multi(X_m_t)).numpy().flatten()

pesos_m = modelo_multi.lineal.weight.detach().numpy().flatten()
auc_multi = roc_auc_score(y_multi, probs_multi)

fpr_m, tpr_m, umbrales_m = roc_curve(y_multi, probs_multi)
idx_m = np.argmax(tpr_m - fpr_m)
pred_m_bin = (probs_multi >= umbrales_m[idx_m]).astype(int)
tn_m, fp_m, fn_m, tp_m = confusion_matrix(y_multi, pred_m_bin).ravel()

print(f"\n=======================================================")
print(f"--- RESULTADOS MODELO 2: TG + ANTI-TG + FT4 (N={len(df_multi)}) ---")
print(f"=======================================================")
for nombre, w in zip(etiquetas_vars, pesos_m):
    print(f"Peso MLE {nombre:<14}: {w:+.3f} (Odds Ratio por +1 DE: {np.exp(w):.2f})")

print(f"\nAUC-ROC Multivariable: {auc_multi:.3f} (vs. {auc:.3f} solo con Tg)")
print(f"Sensibilidad: {tp_m/(tp_m+fn_m):.1%} | Especificidad: {tn_m/(tn_m+fp_m):.1%}")

# 5. Gráfica Comparativa: Pesos de cada biomarcador + Curvas ROC (Modelo 1 vs Modelo 2)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

# Panel 1: Barras de pesos estandarizados
colores = ["#1f77b4" if w >= 0 else "#d62728" for w in pesos_m]
ax1.bar(etiquetas_vars, pesos_m, color=colores, width=0.5)
ax1.axhline(0, color="black", linewidth=0.8)
ax1.set_ylabel("Peso Estandarizado MLE (w)")
ax1.set_title("Importancia de Cada Biomarcador (Escala Z)")
ax1.grid(axis="y", alpha=0.3)

# Panel 2: Comparación directa de Curvas ROC
ax2.plot(fpr, tpr, linestyle="--", color="#1f77b4", label=f"Modelo 1: Solo Tg (AUC = {auc:.3f})")
ax2.plot(fpr_m, tpr_m, linewidth=2.5, color="#2ca02c", label=f"Modelo 2: Tg + Anti-Tg + FT4 (AUC = {auc_multi:.3f})")
ax2.plot([0, 1], [0, 1], color="gray", linestyle=":")
ax2.set_xlabel("1 - Especificidad (Falsos Positivos)")
ax2.set_ylabel("Sensibilidad (Verdaderos Positivos)")
ax2.set_title("Evolución del Rendimiento Diagnóstico (ROC)")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(r"C:\Users\PC\OneDrive\Desktop\METS TG\figura2_multivariable_roc.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================================================================
# PARTE 3 (FINAL): VALIDACIÓN CRUZADA ESTRATIFICADA (5-FOLD CV)
# ==============================================================================
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import brier_score_loss

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_prob_m1 = np.zeros(len(df_multi))
oof_prob_m2 = np.zeros(len(df_multi))

X1_all = df_multi[["log_tg"]].values
X2_all = df_multi[["log_tg", "log_antitg", "ft4_limpia"]].values
y_all = df_multi["multiorganica"].values

for fold, (tr_idx, val_idx) in enumerate(skf.split(X2_all, y_all), 1):
    # Escalamiento independiente dentro de cada pliegue (evita fuga de datos)
    sc1 = StandardScaler()
    X1_tr, X1_val = sc1.fit_transform(X1_all[tr_idx]), sc1.transform(X1_all[val_idx])

    sc2 = StandardScaler()
    X2_tr, X2_val = sc2.fit_transform(X2_all[tr_idx]), sc2.transform(X2_all[val_idx])

    y_tr_t = torch.tensor(y_all[tr_idx], dtype=torch.float32).unsqueeze(1)

    # Entrenamiento Modelo 1 (Solo Tg)
    torch.manual_seed(42 + fold)
    m1 = nn.Linear(1, 1)
    opt1 = torch.optim.Adam(m1.parameters(), lr=0.05)
    for _ in range(800):
        opt1.zero_grad()
        loss = nn.BCEWithLogitsLoss()(m1(torch.tensor(X1_tr, dtype=torch.float32)), y_tr_t)
        loss.backward()
        opt1.step()
    with torch.no_grad():
        oof_prob_m1[val_idx] = torch.sigmoid(m1(torch.tensor(X1_val, dtype=torch.float32))).numpy().flatten()

    # Entrenamiento Modelo 2 (Tg + Anti-Tg + FT4)
    torch.manual_seed(42 + fold)
    m2 = nn.Linear(3, 1)
    opt2 = torch.optim.Adam(m2.parameters(), lr=0.05)
    for _ in range(800):
        opt2.zero_grad()
        loss = nn.BCEWithLogitsLoss()(m2(torch.tensor(X2_tr, dtype=torch.float32)), y_tr_t)
        loss.backward()
        opt2.step()
    with torch.no_grad():
        oof_prob_m2[val_idx] = torch.sigmoid(m2(torch.tensor(X2_val, dtype=torch.float32))).numpy().flatten()

print("\n=======================================================")
print("--- VALIDACIÓN CRUZADA 5-FOLD (FUERA DE MUESTRA) ---")
print("=======================================================")
print(f"Modelo 1 (Solo Tg)         -> AUC CV: {roc_auc_score(y_all, oof_prob_m1):.3f} | Brier: {brier_score_loss(y_all, oof_prob_m1):.3f}")
print(f"Modelo 2 (Tg+Anti-Tg+FT4)  -> AUC CV: {roc_auc_score(y_all, oof_prob_m2):.3f} | Brier: {brier_score_loss(y_all, oof_prob_m2):.3f}")

# ==============================================================================
# GRÁFICA DE VALIDACIÓN CRUZADA (5-FOLD CV) - FIGURA 3 PARA EL PDF
# ==============================================================================
fpr_cv1, tpr_cv1, _ = roc_curve(y_all, oof_prob_m1)
fpr_cv2, tpr_cv2, _ = roc_curve(y_all, oof_prob_m2)

plt.figure(figsize=(7.5, 5))
plt.plot(fpr_cv1, tpr_cv1, color="#1f77b4", linewidth=2.5,
         label=f"Modelo 1: Solo Tg (AUC CV = {roc_auc_score(y_all, oof_prob_m1):.3f})")
plt.plot(fpr_cv2, tpr_cv2, color="#d62728", linestyle="--", linewidth=2.2,
         label=f"Modelo 2: Tg + Anti-Tg + FT4 (AUC CV = {roc_auc_score(y_all, oof_prob_m2):.3f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle=":", label="Clasificador Aleatorio (AUC = 0.500)")

plt.xlabel("1 - Especificidad (Falsos Positivos)")
plt.ylabel("Sensibilidad (Verdaderos Positivos)")
plt.title("Validación Cruzada 5-Fold (Fuera de Muestra, N=160)")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

# Antes del tercer plt.show() (Gráfica de validación cruzada):
plt.savefig(r"C:\Users\PC\OneDrive\Desktop\METS TG\figura3_validacion_cruzada.png", dpi=300, bbox_inches="tight")
plt.show()
##final del script