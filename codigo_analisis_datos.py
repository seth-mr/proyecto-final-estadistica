from pathlib import Path
import math

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figuras"
OUT_XLSX = BASE_DIR / "resultados_calculados.xlsx"

DATASETS = {
    "Dataset A (45 proyectos)": BASE_DIR / "45.csv",
    "Dataset B (429 proyectos)": BASE_DIR / "429.csv",
}


## configuracion

def cargar_fuente(size=18, bold=False):
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
    ]
    for item in candidates:
        if Path(item).exists():
            return ImageFont.truetype(item, size)
    return ImageFont.load_default()


FONT_SMALL = cargar_fuente(16)
FONT_REG = cargar_fuente(19)
FONT_BOLD = cargar_fuente(20, bold=True)
FONT_TITLE = cargar_fuente(24, bold=True)


## lectura de datos

def cargar_dataset(path):
    df = pd.read_csv(path)
    df = df.rename(columns={c: c.strip() for c in df.columns})
    if not {"FSM", "Effort"}.issubset(df.columns):
        raise ValueError(f"{path.name} debe contener columnas FSM y Effort.")
    return df[["FSM", "Effort"]].dropna().astype(float)


## tablas descriptivas

def estadisticos_descriptivos(df):
    rows = []
    for col in ["FSM", "Effort"]:
        serie = df[col]
        rows.append(
            {
                "Variable": col,
                "Media": serie.mean(),
                "Mediana": serie.median(),
                "Desv. est.": serie.std(ddof=1),
                "Min": serie.min(),
                "Q1": serie.quantile(0.25),
                "Q3": serie.quantile(0.75),
                "Max": serie.max(),
            }
        )
    return pd.DataFrame(rows)


## calculo de R, R2 y regresion lineal

def ajustar_regresion_lineal(df):
    x = df["FSM"].to_numpy()
    y = df["Effort"].to_numpy()

    slope, intercept, r_value, p_value, stderr = stats.linregress(x, y)
    y_pred = intercept + slope * x
    residuals = y - y_pred

    mae = np.mean(np.abs(residuals))
    rmse = math.sqrt(np.mean(residuals**2))
    mape = np.mean(np.abs(residuals / y)) * 100
    bias = np.mean(residuals)

    return {
        "intercepto": intercept,
        "pendiente": slope,
        "r": r_value,
        "r2": r_value**2,
        "p_regresion": p_value,
        "error_estandar_pendiente": stderr,
        "prediccion": y_pred,
        "residuales": residuals,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "sesgo_medio": bias,
    }


## pruebas de normalidad

def pruebas_normalidad(residuales):
    shapiro_stat, shapiro_p = stats.shapiro(residuales)
    dagostino_stat, dagostino_p = stats.normaltest(residuales)

    return pd.DataFrame(
        [
            {
                "Prueba": "Shapiro-Wilk",
                "H0": "Los residuales siguen una distribucion normal",
                "H1": "Los residuales no siguen una distribucion normal",
                "Estadistico": shapiro_stat,
                "p-valor": shapiro_p,
                "Interpretacion": "No se rechaza normalidad" if shapiro_p >= 0.05 else "Se rechaza normalidad",
            },
            {
                "Prueba": "D'Agostino K^2",
                "H0": "Los residuales siguen una distribucion normal",
                "H1": "Los residuales no siguen una distribucion normal",
                "Estadistico": dagostino_stat,
                "p-valor": dagostino_p,
                "Interpretacion": "No se rechaza normalidad" if dagostino_p >= 0.05 else "Se rechaza normalidad",
            },
        ]
    )


## utilidades para graficos

def limites(values, pad=0.08):
    arr = np.asarray(values, dtype=float)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if lo == hi:
        return lo - 1, hi + 1
    extra = (hi - lo) * pad
    return lo - extra, hi + extra


def crear_lienzo(title):
    img = Image.new("RGB", (1100, 720), "white")
    draw = ImageDraw.Draw(img)
    draw.text((70, 35), title, fill=(24, 42, 58), font=FONT_TITLE)
    return img, draw


def dibujar_ejes(draw, x0, y0, x1, y1, xlabel, ylabel):
    draw.line((x0, y1, x1, y1), fill=(50, 50, 50), width=2)
    draw.line((x0, y0, x0, y1), fill=(50, 50, 50), width=2)
    draw.text(((x0 + x1) // 2 - 60, y1 + 45), xlabel, fill=(35, 35, 35), font=FONT_REG)
    draw.text((20, (y0 + y1) // 2 - 20), ylabel, fill=(35, 35, 35), font=FONT_REG)


def dibujar_marcas(draw, x0, y0, x1, y1, xmin, xmax, ymin, ymax):
    for t in np.linspace(xmin, xmax, 5):
        px = x0 + (t - xmin) / (xmax - xmin) * (x1 - x0)
        draw.line((px, y1, px, y1 + 8), fill=(80, 80, 80), width=1)
        draw.text((px - 28, y1 + 12), f"{t:.0f}", fill=(70, 70, 70), font=FONT_SMALL)
    for t in np.linspace(ymin, ymax, 5):
        py = y1 - (t - ymin) / (ymax - ymin) * (y1 - y0)
        draw.line((x0 - 8, py, x0, py), fill=(80, 80, 80), width=1)
        draw.text((x0 - 68, py - 8), f"{t:.0f}", fill=(70, 70, 70), font=FONT_SMALL)
        draw.line((x0, py, x1, py), fill=(232, 237, 241), width=1)


## histograma

def graficar_histograma(values, title, xlabel, path):
    img, draw = crear_lienzo(title)
    x0, y0, x1, y1 = 100, 105, 1030, 610
    counts, edges = np.histogram(values, bins=min(12, max(6, int(math.sqrt(len(values))))))
    ymax = max(counts) * 1.15

    dibujar_ejes(draw, x0, y0, x1, y1, xlabel, "Frecuencia")
    dibujar_marcas(draw, x0, y0, x1, y1, edges[0], edges[-1], 0, ymax)

    bar_w = (x1 - x0) / len(counts)
    for i, count in enumerate(counts):
        bx0 = x0 + i * bar_w + 4
        bx1 = x0 + (i + 1) * bar_w - 4
        by = y1 - (count / ymax) * (y1 - y0)
        draw.rectangle((bx0, by, bx1, y1), fill=(69, 123, 157), outline=(35, 81, 108))
    img.save(path)


## boxplot

def graficar_boxplot(values, title, xlabel, path):
    img, draw = crear_lienzo(title)
    x0, y0, x1, y1 = 130, 170, 1010, 460
    vals = np.asarray(values, dtype=float)

    q1, mediana, q3 = np.quantile(vals, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    low = vals[vals >= q1 - 1.5 * iqr].min()
    high = vals[vals <= q3 + 1.5 * iqr].max()
    vmin, vmax = limites(vals)

    def sx(v):
        return x0 + (v - vmin) / (vmax - vmin) * (x1 - x0)

    draw.line((x0, y1, x1, y1), fill=(50, 50, 50), width=2)
    for t in np.linspace(vmin, vmax, 6):
        px = sx(t)
        draw.line((px, y1, px, y1 + 8), fill=(80, 80, 80), width=1)
        draw.text((px - 30, y1 + 15), f"{t:.0f}", fill=(70, 70, 70), font=FONT_SMALL)

    mid = (y0 + y1) // 2
    draw.line((sx(low), mid, sx(high), mid), fill=(35, 81, 108), width=4)
    draw.rectangle((sx(q1), mid - 70, sx(q3), mid + 70), fill=(214, 229, 238), outline=(35, 81, 108), width=3)
    draw.line((sx(mediana), mid - 80, sx(mediana), mid + 80), fill=(171, 68, 54), width=4)
    draw.line((sx(low), mid - 45, sx(low), mid + 45), fill=(35, 81, 108), width=3)
    draw.line((sx(high), mid - 45, sx(high), mid + 45), fill=(35, 81, 108), width=3)

    outliers = vals[(vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)]
    for value in outliers:
        draw.ellipse((sx(value) - 5, mid - 5, sx(value) + 5, mid + 5), fill=(171, 68, 54))

    draw.text((455, 525), xlabel, fill=(35, 35, 35), font=FONT_REG)
    draw.text((130, 610), f"Q1={q1:.1f} | Mediana={mediana:.1f} | Q3={q3:.1f}", fill=(35, 35, 35), font=FONT_REG)
    img.save(path)


## grafico de dispersion

def graficar_dispersion(df, modelo, title, path):
    img, draw = crear_lienzo(title)
    x0, y0, x1, y1 = 105, 105, 1030, 610
    x = df["FSM"].to_numpy()
    y = df["Effort"].to_numpy()
    xmin, xmax = limites(x)
    ymin, ymax = limites(y)

    dibujar_ejes(draw, x0, y0, x1, y1, "FSM / NESMA", "Esfuerzo")
    dibujar_marcas(draw, x0, y0, x1, y1, xmin, xmax, ymin, ymax)

    def sx(v):
        return x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)

    def sy(v):
        return y1 - (v - ymin) / (ymax - ymin) * (y1 - y0)

    for xi, yi in zip(x, y):
        draw.ellipse((sx(xi) - 4, sy(yi) - 4, sx(xi) + 4, sy(yi) + 4), fill=(69, 123, 157))

    lx = np.array([x.min(), x.max()])
    ly = modelo["intercepto"] + modelo["pendiente"] * lx
    draw.line((sx(lx[0]), sy(ly[0]), sx(lx[1]), sy(ly[1])), fill=(171, 68, 54), width=4)
    draw.text((680, 110), f"R2 = {modelo['r2']:.3f}", fill=(24, 42, 58), font=FONT_BOLD)
    img.save(path)


## residuales

def graficar_residuales(df, modelo, title, path):
    img, draw = crear_lienzo(title)
    x0, y0, x1, y1 = 105, 105, 1030, 610
    fitted = modelo["prediccion"]
    residuals = modelo["residuales"]
    xmin, xmax = limites(fitted)
    ymin, ymax = limites(residuals)

    dibujar_ejes(draw, x0, y0, x1, y1, "Valores ajustados", "Residuales")
    dibujar_marcas(draw, x0, y0, x1, y1, xmin, xmax, ymin, ymax)

    def sx(v):
        return x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)

    def sy(v):
        return y1 - (v - ymin) / (ymax - ymin) * (y1 - y0)

    draw.line((x0, sy(0), x1, sy(0)), fill=(171, 68, 54), width=3)
    for xi, yi in zip(fitted, residuals):
        draw.ellipse((sx(xi) - 4, sy(yi) - 4, sx(xi) + 4, sy(yi) + 4), fill=(69, 123, 157))
    img.save(path)


## graficos por dataset

def generar_graficos(nombre_dataset, df, modelo):
    prefix = "A" if "45" in nombre_dataset else "B"
    paths = {
        "hist_fsm": FIG_DIR / f"{prefix}_hist_fsm.png",
        "hist_effort": FIG_DIR / f"{prefix}_hist_effort.png",
        "box_fsm": FIG_DIR / f"{prefix}_box_fsm.png",
        "box_effort": FIG_DIR / f"{prefix}_box_effort.png",
        "scatter": FIG_DIR / f"{prefix}_scatter.png",
        "residuals": FIG_DIR / f"{prefix}_residuals.png",
    }

    graficar_histograma(df["FSM"], f"{nombre_dataset}: distribucion de FSM", "FSM / puntos de funcion", paths["hist_fsm"])
    graficar_histograma(df["Effort"], f"{nombre_dataset}: distribucion de Effort", "Horas-hombre", paths["hist_effort"])
    graficar_boxplot(df["FSM"], f"{nombre_dataset}: boxplot de FSM", "FSM / puntos de funcion", paths["box_fsm"])
    graficar_boxplot(df["Effort"], f"{nombre_dataset}: boxplot de Effort", "Horas-hombre", paths["box_effort"])
    graficar_dispersion(df, modelo, f"{nombre_dataset}: FSM vs. Effort", paths["scatter"])
    graficar_residuales(df, modelo, f"{nombre_dataset}: residuales del modelo lineal", paths["residuals"])


## dataset A y dataset B

def main():
    FIG_DIR.mkdir(exist_ok=True)

    resultados = {}
    hojas_excel = {}

    for nombre, ruta_csv in DATASETS.items():
        df = cargar_dataset(ruta_csv)

        ## tabla de estadisticos
        descriptivos = estadisticos_descriptivos(df)

        ## calculo de R, R2, MAE, RMSE y MAPE
        modelo = ajustar_regresion_lineal(df)

        ## pruebas de normalidad
        normalidad = pruebas_normalidad(modelo["residuales"])

        ## histograma, boxplot, dispersion y residuales
        generar_graficos(nombre, df, modelo)

        ## tabla de predicciones
        tabla_predicciones = df.copy()
        tabla_predicciones["Prediccion"] = modelo["prediccion"]
        tabla_predicciones["Residual"] = modelo["residuales"]
        tabla_predicciones["APE"] = np.abs(tabla_predicciones["Residual"] / tabla_predicciones["Effort"]) * 100

        hojas_excel[f"{nombre[:9]}_datos"] = tabla_predicciones
        hojas_excel[f"{nombre[:9]}_desc"] = descriptivos
        hojas_excel[f"{nombre[:9]}_normalidad"] = normalidad

        resultados[nombre] = {
            "df": df,
            "descriptivos": descriptivos,
            "modelo": modelo,
            "normalidad": normalidad,
            "ape": tabla_predicciones["APE"].to_numpy(),
        }

    ## comparacion no parametrica
    a_ape = resultados["Dataset A (45 proyectos)"]["ape"]
    b_ape = resultados["Dataset B (429 proyectos)"]["ape"]
    u_stat, p_value = stats.mannwhitneyu(a_ape, b_ape, alternative="two-sided")

    ## resumen de modelos
    resumen_modelos = []
    for nombre, resultado in resultados.items():
        modelo = resultado["modelo"]
        resumen_modelos.append(
            {
                "Dataset": nombre,
                "n": len(resultado["df"]),
                "Intercepto": modelo["intercepto"],
                "Pendiente": modelo["pendiente"],
                "r": modelo["r"],
                "R2": modelo["r2"],
                "MAE": modelo["mae"],
                "RMSE": modelo["rmse"],
                "MAPE": modelo["mape"],
                "Sesgo medio": modelo["sesgo_medio"],
            }
        )

    ## tabla de comparacion
    comparacion = pd.DataFrame(
        [
            {
                "Prueba": "Mann-Whitney U",
                "Variable comparada": "APE: error porcentual absoluto",
                "Estadistico U": u_stat,
                "p-valor": p_value,
                "Interpretacion": (
                    "Existen diferencias estadisticamente significativas"
                    if p_value < 0.05
                    else "No existen diferencias estadisticamente significativas"
                ),
            }
        ]
    )

    ## exportacion de tablas
    with pd.ExcelWriter(OUT_XLSX) as writer:
        pd.DataFrame(resumen_modelos).to_excel(writer, sheet_name="Resumen_modelos", index=False)
        comparacion.to_excel(writer, sheet_name="Comparacion", index=False)
        for sheet_name, frame in hojas_excel.items():
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    print(f"Tablas generadas en: {OUT_XLSX}")
    print(f"Graficos generados en: {FIG_DIR}")


if __name__ == "__main__":
    main()
