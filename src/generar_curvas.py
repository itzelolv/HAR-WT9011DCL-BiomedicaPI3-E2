import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import glob
import sys
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import roc_curve, auc, precision_recall_curve

# Importar configuración del proyecto
sys.path.append('src')
from processing import cargar_archivo, procesar_dataframe, FEATURE_NAMES
from config import WINDOW_SIZE, STEP_SIZE, DISCARD_INITIAL_SAMPLES

# 1. Definir sujetos para validación LOSO (Train: 1-6, Test: 7)
sujetos_train = ['S01', 'S02', 'S03', 'S04', 'S05', 'S06']
sujeto_test = 'S07'

X_train_list, y_train_list = [], []
X_test_list, y_test_list = [], []

print("Procesando datos (esto puede tardar un momento)...")
archivos = glob.glob('data/raw/*.csv')

for archivo in archivos:
    nombre_archivo = os.path.basename(archivo)
    sujeto = nombre_archivo.split('_')[0]
    
    if sujeto not in sujetos_train and sujeto != sujeto_test:
        continue

    df_raw = cargar_archivo(archivo)
    df_vent = procesar_dataframe(df_raw, window_size=WINDOW_SIZE, step_size=STEP_SIZE, discard_initial=DISCARD_INITIAL_SAMPLES)
    etiqueta = df_raw['movimiento'][0]
    

    #features_usar = FEATURE_NAMES 
    features_usar = ['acc_min', 'ay_rango', 'gx_min', 'gx_desv', 'ay_rms', 'giro_rango', 'az_max', 'az_rango']

    
    if sujeto in sujetos_train:
        X_train_list.append(df_vent[features_usar])
        y_train_list.extend([etiqueta] * len(df_vent))
    elif sujeto == sujeto_test:
        X_test_list.append(df_vent[features_usar])
        y_test_list.extend([etiqueta] * len(df_vent))

X_train = pd.concat(X_train_list, ignore_index=True)
y_train = np.array(y_train_list)
X_test = pd.concat(X_test_list, ignore_index=True)
y_test = np.array(y_test_list)

# 2. Escalar datos (fit solo en train)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# Binarizar etiquetas
clases_orden = ['brincar', 'caminar', 'subir_escaleras']
y_bin = label_binarize(y_test, classes=clases_orden)

# 3. Definir los 3 modelos
modelos = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600, alpha=1e-3, random_state=42)
}

os.makedirs('results/figuras_articulo', exist_ok=True)
colores = ['blue', 'red', 'green']

# 4. Entrenar, predecir y graficar para CADA modelo
for nombre_modelo, modelo in modelos.items():
    print(f"Entrenando {nombre_modelo}...")
    modelo.fit(X_train_sc, y_train)
    y_proba = modelo.predict_proba(X_test_sc)
    
    # --- GRAFICAR CURVA ROC ---
    plt.figure(figsize=(8, 6))
    for i in range(len(clases_orden)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colores[i], lw=2, label=f'{clases_orden[i]} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlabel('Tasa de Falsos Positivos')
    plt.ylabel('Tasa de Verdaderos Positivos')
    plt.title(f'Curva ROC - {nombre_modelo} (Probado en S07)')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(f'results/figuras_articulo/curva_ROC_{nombre_modelo}.png', dpi=300, bbox_inches='tight')
    plt.close() # Cierra la gráfica para no saturar la memoria

    # --- GRAFICAR CURVA PRECISION-RECALL ---
    plt.figure(figsize=(8, 6))
    for i in range(len(clases_orden)):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
        plt.plot(recall, precision, color=colores[i], lw=2, label=f'{clases_orden[i]}')

    plt.xlabel('Recall (Sensibilidad)')
    plt.ylabel('Precision')
    plt.title(f'Curva Precision-Recall - {nombre_modelo} (Probado en S07)')
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.savefig(f'results/figuras_articulo/curva_PR_{nombre_modelo}.png', dpi=300, bbox_inches='tight')
    plt.close()

print("\n¡Listo! Se generaron 6 imágenes en 'results/figuras_articulo/':")
print("- curva_ROC_RandomForest.png y curva_PR_RandomForest.png")
print("- curva_ROC_SVM.png y curva_PR_SVM.png")
print("- curva_ROC_MLP.png y curva_PR_MLP.png")