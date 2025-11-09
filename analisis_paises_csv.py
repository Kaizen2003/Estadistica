# -*- coding: utf-8 -*-
"""
Analítica por regiones: PIB per cápita vs Mortalidad infantil
- Genera CSVs y gráficos listos para incrustar en el foro.
- Muestra por pantalla resúmenes con formato para copy/paste.
Requisitos: pandas, numpy, matplotlib
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ========= 0) OPCIONES DE FORMATO =========
# Mostrar floats con 2 decimales y separador de miles en la salida de consola
pd.options.display.float_format = "{:,.2f}".format

# ========= 1) CARGA Y LIMPIEZA =========
CSV_IN = "datosPaisesDelMundo.csv"
NA_VALS = ["-99", "…", "NA", "na", "NaN", ""]

df = pd.read_csv(CSV_IN, na_values=NA_VALS)

# Normalizar posibles nombres
if "PIB_PerCapita" not in df.columns and "PIB_PerCapita." in df.columns:
    df = df.rename(columns={"PIB_PerCapita.": "PIB_PerCapita"})

col_map = {
    "Pais": "pais",
    "Region": "region",
    "PIB_PerCapita": "pib_percapita",
    "MortalidadInfantil_porMilNac": "mortalidad_infantil"
}
df = df[list(col_map.keys())].rename(columns=col_map)

# A numérico + quitar faltantes
df["pib_percapita"] = pd.to_numeric(df["pib_percapita"], errors="coerce")
df["mortalidad_infantil"] = pd.to_numeric(df["mortalidad_infantil"], errors="coerce")
df = df.dropna(subset=["pib_percapita", "mortalidad_infantil"]).copy()

# Guardar dataset base con redondeo amable
df_out = df.copy()
df_out["pib_percapita"] = df_out["pib_percapita"].round(2)
df_out["mortalidad_infantil"] = df_out["mortalidad_infantil"].round(2)
df_out.to_csv("paises_pib_mortalidad_limpio.csv", index=False, float_format="%.2f")

# ========= 2) RESUMEN POR REGIÓN =========
g = df.groupby("region")

resumen_region = g.agg(
    paises=("pais", "count"),
    pib_medio=("pib_percapita", "mean"),
    pib_mediana=("pib_percapita", "median"),
    mortalidad_media=("mortalidad_infantil", "mean"),
    mortalidad_mediana=("mortalidad_infantil", "median")
).reset_index()

# Extras de análisis:
resumen_region["pib_std"] = g["pib_percapita"].std().values
resumen_region["mortalidad_p25"] = g["mortalidad_infantil"].quantile(0.25).values
resumen_region["mortalidad_p75"] = g["mortalidad_infantil"].quantile(0.75).values
# Indicador simple de "eficiencia" (mortalidad/PIB) a nivel medio regional
resumen_region["mortalidad_sobre_pib"] = (
    resumen_region["mortalidad_media"] / resumen_region["pib_medio"]
)

# Guardar CSV de resumen con 2 decimales (más legible)
resumen_region.to_csv("resumen_pib_mortalidad_por_region.csv", index=False, float_format="%.2f")

# ========= 3) CORRELACIONES =========
# Global
pearson_global = df["pib_percapita"].corr(df["mortalidad_infantil"], method="pearson")
spearman_global = df["pib_percapita"].corr(df["mortalidad_infantil"], method="spearman")
pd.DataFrame({
    "relacion": ["PIB_percapita vs MortalidadInfantil"],
    "pearson": [pearson_global],
    "spearman": [spearman_global]
}).to_csv("correlacion_global_pib_mortalidad.csv", index=False, float_format="%.3f")

# Por región
corrs = []
for region, datos in df.groupby("region"):
    corrs.append({
        "region": region,
        "pearson": datos["pib_percapita"].corr(datos["mortalidad_infantil"], method="pearson"),
        "spearman": datos["pib_percapita"].corr(datos["mortalidad_infantil"], method="spearman"),
        "n_paises": len(datos)
    })
df_corr = pd.DataFrame(corrs)
df_corr.to_csv("correlacion_por_region.csv", index=False, float_format="%.3f")

# ========= 4) GRÁFICOS (matplotlib; 1 gráfico por figura; sin estilos ni colores forzados) =========

# (a) Dispersión PIB vs Mortalidad por región
plt.figure(figsize=(8,6))
for region, datos in df.groupby("region"):
    plt.scatter(datos["pib_percapita"], datos["mortalidad_infantil"], label=region, alpha=0.6)
plt.title("PIB per cápita vs Mortalidad infantil (por región)")
plt.xlabel("PIB per cápita (USD)")
plt.ylabel("Mortalidad infantil (por 1.000 nacidos vivos)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("dispersion_pib_mortalidad_por_region.png", dpi=150)
plt.close()

# (b) Barras PIB medio por región
plt.figure(figsize=(8,6))
plt.bar(resumen_region["region"], resumen_region["pib_medio"])
plt.title("PIB per cápita promedio por región")
plt.ylabel("PIB per cápita (USD)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("barras_pib_por_region.png", dpi=150)
plt.close()

# (c) Barras Mortalidad media por región
plt.figure(figsize=(8,6))
plt.bar(resumen_region["region"], resumen_region["mortalidad_media"])
plt.title("Mortalidad infantil promedio por región")
plt.ylabel("Mortalidad infantil (por 1.000)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("barras_mortalidad_por_region.png", dpi=150)
plt.close()

# (d) Boxplot Mortalidad por región (variación interna)
plt.figure(figsize=(8,6))
orden_regiones = resumen_region["region"].tolist()
datos_box = [df.loc[df["region"] == r, "mortalidad_infantil"] for r in orden_regiones]
plt.boxplot(datos_box, labels=orden_regiones, vert=True)
plt.title("Mortalidad infantil por región")
plt.ylabel("Mortalidad infantil (por 1.000 nacidos vivos)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("boxplot_mortalidad_por_region.png", dpi=150)
plt.close()

# ========= 5) SALIDA POR PANTALLA (para copy/paste) =========

print("--- RESUMEN POR REGIÓN (medias, mediana y variabilidad) ---")
print(resumen_region[[
    "region", "paises", "pib_medio", "pib_mediana", "pib_std",
    "mortalidad_media", "mortalidad_mediana", "mortalidad_p25", "mortalidad_p75",
    "mortalidad_sobre_pib"
]].round({
    "pib_medio": 2, "pib_mediana": 2, "pib_std": 2,
    "mortalidad_media": 2, "mortalidad_mediana": 2,
    "mortalidad_p25": 2, "mortalidad_p75": 2,
    "mortalidad_sobre_pib": 5
}).sort_values("pib_medio", ascending=False).to_string(index=False))

print("\n--- CORRELACIÓN GLOBAL PIB vs Mortalidad ---")
print(f"Pearson: {pearson_global:.3f}")
print(f"Spearman: {spearman_global:.3f}")

print("\n--- CORRELACIONES POR REGIÓN ---")
print(df_corr[["region", "pearson", "spearman", "n_paises"]]
      .round({"pearson": 3, "spearman": 3})
      .sort_values("pearson", ascending=True)
      .to_string(index=False))

print("\n=============================================================================\n")
print("Informacion generada correctamente. Validar con R Studio si es necesario")
