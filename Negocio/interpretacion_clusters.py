"""
interpretacion_clusters.py
Fase 4 del pipeline: RF4 + RF6

Entrada:
    restaurantes_con_clusters.csv

Salida:
    categorias.json
"""

import pandas as pd
import json

# --------------------------------------------------
# Funciones auxiliares
# --------------------------------------------------

def resumir_tipo(tipo: str) -> str:
    """
    Convierte nombres largos de INEGI en categorías amigables.
    """

    tipo = str(tipo).lower()

    if "cafeter" in tipo:
        return "Cafeterías"

    elif "tacos" in tipo or "tortas" in tipo:
        return "Tacos y tortas"

    elif "bares" in tipo or "cantinas" in tipo:
        return "Bares"

    elif "comida corrida" in tipo:
        return "Comida corrida"

    elif "a la carta" in tipo:
        return "Restaurantes a la carta"

    elif "otros alimentos" in tipo:
        return "Comida rápida"

    return "Restaurantes"


def nivel_precio(precio_promedio):
    """
    Clasificación simple por rango de precio.
    """

    if precio_promedio < 150:
        return "Económico"

    elif precio_promedio < 300:
        return "Intermedio"

    return "Premium"


# --------------------------------------------------
# RF4 + RF6
# --------------------------------------------------

def generar_categorias(csv_entrada, json_salida):

    df = pd.read_csv(csv_entrada)

    categorias = []

    grupos = df.groupby("cluster_id")

    for cluster_id, grupo in grupos:

        # Estadísticas solicitadas por RF6

        precio_promedio = round(
            grupo["precio"].mean(),
            2
        )

        rating_promedio = round(
            grupo["rating"].mean(),
            2
        )

        cantidad_restaurantes = len(grupo)

        tipo_dominante = (
            grupo["nombre_act"]
            .mode()
            .iloc[0]
        )

        ocupacion_dominante = (
            grupo["per_ocu"]
            .mode()
            .iloc[0]
        )

        # Interpretación del cluster (RF4)

        tipo_resumido = resumir_tipo(
            tipo_dominante
        )

        categoria = (
            f"{tipo_resumido} "
            f"{nivel_precio(precio_promedio)}"
        )

        categorias.append({

            "cluster_id": int(cluster_id),

            "categoria": categoria,

            "tipo_dominante": tipo_dominante,

            "precio_promedio": precio_promedio,

            "rating_promedio": rating_promedio,

            "ocupacion_dominante": ocupacion_dominante,

            "cantidad_restaurantes": cantidad_restaurantes

        })

    # Guardar JSON

    with open(
        json_salida,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            categorias,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(
        f" Categorías generadas: {len(categorias)}"
    )

    print(
        f" Archivo guardado: {json_salida}"
    )


# --------------------------------------------------
# Ejecución
# --------------------------------------------------

if __name__ == "__main__":

    generar_categorias(
        "../Datos/restaurantes_con_clusters.csv",
        "../Datos/categorias.json"
    )