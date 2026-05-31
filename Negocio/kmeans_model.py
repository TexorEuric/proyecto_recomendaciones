"""
kmeans.py
Fase 3 del pipeline: RF3 + RF7
Entrada:  restaurantes_procesados.csv  (24 features normalizadas)
          restaurantes_meta.csv        (datos de identidad)
Salida:   restaurantes_con_clusters.csv
          categorias.json
"""

import numpy as np
import random
import matplotlib.pyplot as plt
import pandas as pd
import json
from sklearn.metrics import silhouette_score

# ─────────────────────────────────────────────
# RF3 · CLUSTERING K-MEANS
# ─────────────────────────────────────────────

def distancia_euclidiana(centroide, dato):
  centroide = np.array(centroide)
  dato = np.array(dato)
  diferencia = (centroide - dato)**2
  distancia = np.sqrt(np.sum(diferencia))
  return distancia

def kmeans(data, k, epocas):
    data = np.array(data)
    num_muestras, num_caracteristicas = data.shape

    indices_usados = [-1]*k
    centroides = []
    random.seed(42)
    for i in range(k):
        while True:
            random_centroides = random.randint(0, num_muestras-1)
            duplicado = False
            for j in range(i):
                if indices_usados[j] == random_centroides:
                    duplicado = True
                    break
            if not duplicado:
                indices_usados[i] = random_centroides
                centroides.append(data[random_centroides])
                break

    clouster_asignado = [0]*num_muestras

    for epoch in range(epocas):
        clouster_asignado = [0]*num_muestras
        for i in range(num_muestras):
            distancia = [distancia_euclidiana(centroides[j], data[i]) for j in range(k)]
            clouster_asignado[i] = np.argmin(distancia)

        nuevos_centroides = []
        for clouser_index in range(k):
            puntos_en_clouster = [data[i] for i in range(num_muestras)
                                  if clouster_asignado[i] == clouser_index]
            if puntos_en_clouster:
                nuevos_centroides.append(np.mean(puntos_en_clouster, axis=0))
            else:
                nuevos_centroides.append(centroides[clouser_index])

        variacion = any(
            distancia_euclidiana(centroides[i], nuevos_centroides[i]) > 1e-4
            for i in range(k)
        )
        centroides = nuevos_centroides

        if not variacion:
            print(f"  Early stop en época {epoch+1}")
            break

    clusters = [[] for _ in range(k)]
    for i in range(num_muestras):
        clusters[clouster_asignado[i]].append(data[i].tolist())

    return centroides, clusters, clouster_asignado

# ─────────────────────────────────────────────
# RF7 · ELBOW METHOD + SILHOUETTE SCORE
# ─────────────────────────────────────────────

def evaluar_k(data, k_min=2, k_max=10, epocas=100):
    """
    Prueba varios valores de k y calcula WCSS y Silhouette Score.
    Devuelve el k recomendado.
    """
    wcss_vals = []
    silh_vals = []
    ks = list(range(k_min, k_max+1))

    for k in ks:
        print(f"Probando k={k}...")
        centroides, clusters, asignaciones = kmeans(data, k, epocas)

        # WCSS: suma de distancias cuadradas al centroide
        wcss = 0
        for i, punto in enumerate(data):
            c = asignaciones[i]
            wcss += distancia_euclidiana(centroides[c], punto)**2
        wcss_vals.append(wcss)

        # Silhouette Score (usa sklearn porque el cálculo manual es costoso)
        score = silhouette_score(data, asignaciones)
        silh_vals.append(score)
        print(f"  WCSS={wcss:.1f}  Silhouette={score:.4f}")

    # Graficar Elbow Method
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(ks, wcss_vals, 'o-', color='#534AB7')
    plt.xlabel('k'); plt.ylabel('WCSS')
    plt.title('Elbow Method')
    plt.grid(True, alpha=0.3)

    # Graficar Silhouette Score
    plt.subplot(1, 2, 2)
    best_k = ks[np.argmax(silh_vals)]
    plt.plot(ks, silh_vals, 'o-', color='#0F6E56')
    plt.axvline(x=best_k, color='#D85A30', linestyle='--', label=f'Mejor k={best_k}')
    plt.xlabel('k'); plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score')
    plt.legend(); plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('evaluacion_k.png', dpi=150)
    plt.show()

    print(f"\nk recomendado por Silhouette: {best_k}")
    return best_k, ks, wcss_vals, silh_vals