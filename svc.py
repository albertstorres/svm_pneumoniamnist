import numpy as np
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import medmnist
from medmnist import INFO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay)

info = INFO["pneumoniamnist"]
#print(info)

# Variáveis e configurações
DATASET = "pneumoniamnist"
SEED = 42
PROPORCAO_TESTE = 0.30
CONFIG_MODELOS ={
    "linear": dict(kernel="linear", C=1.0),
    "rbf_sino": dict(kernel="rbf", C=1.0, gamma="scale"),
}

# Coleta de Dados
dataset_treino = medmnist.PneumoniaMNIST(split='train', download=True)
dataset_val = medmnist.PneumoniaMNIST(split='val', download=True)
dataset_teste = medmnist.PneumoniaMNIST(split='test', download=True)

x = np.concatenate((dataset_teste.imgs, dataset_val.imgs, dataset_treino.imgs), axis=0)
y = np.concatenate((dataset_teste.labels, dataset_val.labels, dataset_treino.labels), axis=0)

metodo_media = 'binary'

rotulos = y.squeeze()

caracteristicas = x

# Processamento > A. EDA mínima; B. Split; C. Escala; D. Treinar e medir cada kernel

# A
print(f"Dataset = {DATASET} - Formato Imagens = {caracteristicas.shape} - classes = {np.unique(rotulos)}")
classes_unicas, contagens = np.unique(rotulos, return_counts=True)
print(f"Distribuição das classes:", dict(zip(classes_unicas.tolist(), contagens.tolist())))

# B
caracteristicas_treino, caracteristicas_teste, rotulos_treino, rotulos_teste = train_test_split(
    caracteristicas,
    rotulos,
    test_size=PROPORCAO_TESTE,
    random_state=SEED,
    stratify=rotulos
)
n_amostras_treino = caracteristicas_treino.shape[0]
n_amostras_teste = caracteristicas_teste.shape[0]
caracteristicas_treino_plano = caracteristicas_treino.reshape(n_amostras_treino, -1)
caracteristicas_teste_plano = caracteristicas_teste.reshape(n_amostras_teste, -1)

# C
print(f'Padronizando atributos (StandardScaler) ...')
escalonador = StandardScaler().fit(caracteristicas_treino_plano) # Aplicando .fit() só no conjunto de treino
caracteristicas_treino_escaladas = escalonador.transform(caracteristicas_treino_plano)
caracteristicas_teste_escaladas = escalonador.transform(caracteristicas_teste_plano)

# D
resultados_por_modelo = {}
for nome_modelo, parametros in CONFIG_MODELOS.items():
    print(f"Treinando modelo SVM com kernel: {nome_modelo}...")
    classificador = SVC(**parametros, random_state=SEED)
    classificador.fit(caracteristicas_treino_escaladas, rotulos_treino) # Treino
    rotulos_previstos = classificador.predict(caracteristicas_teste_escaladas) # Teste
    resultados_por_modelo[nome_modelo] = {
        "accuracy": accuracy_score(rotulos_teste, rotulos_previstos),
        "precision": precision_score(rotulos_teste, rotulos_previstos, average=metodo_media, zero_division=0),
        "recall": recall_score(rotulos_teste, rotulos_previstos, average=metodo_media, zero_division=0),
        "f1": f1_score(rotulos_teste, rotulos_previstos,average=metodo_media, zero_division=0),
        "qtd_vetores_suporte": int(classificador.n_support_.sum()),
        "rotulos_previstos": rotulos_previstos,
    } 

# Saída
print("\n" + "=" * 70)
print(f"MÉTRICAS - {DATASET} (Teste = {len(rotulos_teste)}) amostras")
print("=" * 70)
print(f"{'modelo':<12}{'acc':>8}{'prec':>8}{'recall':>8}{'f1':>8}{'#SV':>8}")
for nome_modelo, metricas in resultados_por_modelo.items():
    print(f"{nome_modelo:<12}{metricas['accuracy']:>8.3f}{metricas['precision']:>8.3f}"
          f"{metricas['recall']:>8.3f}{metricas['f1']:>8.3f}{metricas['qtd_vetores_suporte']:>8d}")

melhor_modelo = max(resultados_por_modelo, key=lambda nome:resultados_por_modelo[nome]["f1"])
matriz_confusao = confusion_matrix(rotulos_teste,resultados_por_modelo[melhor_modelo]["rotulos_previstos"])
ConfusionMatrixDisplay(matriz_confusao).plot(colorbar=False)
plt.title(f"Matriz de confusão - {DATASET} - {melhor_modelo}")
plt.tight_layout(); plt.savefig(f"confusao_{DATASET}.png"); plt.close()
print(f"\nMelhor Modelo por F1;. {melhor_modelo}")
print(f"Matriz de confusão salva em: confusao_{DATASET}.png")