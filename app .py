"""
Dashboard interactivo: ¿quién se va de la empresa y qué tienen en común?
=========================================================================
Tarea 4 - Programación para el análisis de datos (203008069) - UNAD
Especialización en Ciencia de Datos y Analítica

Dataset: IBM HR Analytics Employee Attrition & Performance (Kaggle)
Origen del análisis: EDA de la Tarea 3 (Dataset D).

Estructura del archivo
----------------------
1. Configuración y constantes
2. Carga y preparación de datos (con caché)
3. Filtros y pruebas estadísticas (funciones puras, sin Streamlit)
4. Gráficos (Plotly) con títulos y etiquetas en lenguaje no técnico
5. Narrativa para tomadores de decisiones
6. Secciones de la página
7. Función principal (main)

Ejecución local:  streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

# ---------------------------------------------------------------------------
# 1. CONFIGURACIÓN Y CONSTANTES
# ---------------------------------------------------------------------------
ARCHIVO_DATOS = "WA_Fn-UseC_-HR-Employee-Attrition.csv"  # debe estar junto a app.py
# Ruta calculada desde la ubicación de app.py (no desde la carpeta donde se ejecuta)
RUTA_DATOS = Path(__file__).resolve().parent / ARCHIVO_DATOS
ALPHA = 0.05      # nivel de significancia usado en la Tarea 3
MIN_GRUPO = 5     # tamaño mínimo de grupo para correr una prueba estadística
MIN_ESPERADA = 5  # frecuencia esperada mínima para confiar en el chi-cuadrado

AUTORA = "Adriana Lucía Orduz Morales"
GRUPO = "203008069_18"
TUTOR = "Felipe Alexander Pipicano Guzmán"
URL_REPOSITORIO = "https://github.com/luzoscury-cloud/dashboard-rotacion-personal"  # enlace del repositorio público

# Traducciones para que el público no técnico lea todo en español
DEPARTAMENTOS_ES = {
    "Sales": "Ventas",
    "Research & Development": "Investigación y Desarrollo",
    "Human Resources": "Recursos Humanos",
}
CARGOS_ES = {
    "Sales Executive": "Ejecutivo de ventas",
    "Research Scientist": "Científico de investigación",
    "Laboratory Technician": "Técnico de laboratorio",
    "Manufacturing Director": "Director de manufactura",
    "Healthcare Representative": "Representante de salud",
    "Manager": "Gerente",
    "Sales Representative": "Representante de ventas",
    "Research Director": "Director de investigación",
    "Human Resources": "Recursos Humanos",
}
VARIABLES_RESUMEN = {
    "Ingreso mensual": "MonthlyIncome",
    "Edad (años)": "Age",
    "Años en la empresa": "YearsAtCompany",
    "Años de experiencia laboral": "TotalWorkingYears",
    "Distancia de casa al trabajo": "DistanceFromHome",
}
# Paleta con buen contraste (azul / rojo) para que se distinga también con daltonismo
COLOR_ESTADO = {"Se quedó": "#2E86AB", "Se fue": "#D1495B"}
COLOR_HORAS = {"Sin horas extra": "#6C8EAD", "Con horas extra": "#E07A1F"}
COLOR_NIVEL = "#5B7B9A"  # gris azulado neutro para el gráfico de nivel de puesto


# ---------------------------------------------------------------------------
# 2. CARGA Y PREPARACIÓN DE DATOS
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Cargando datos...")
def cargar_datos(ruta: str = str(RUTA_DATOS)) -> pd.DataFrame:
    """Lee el CSV, descarta columnas sin información y crea columnas legibles."""
    df = pd.read_csv(ruta)

    # Columnas constantes (un solo valor): no aportan nada al análisis (Tarea 3, Parte 0)
    constantes = [c for c in df.columns if df[c].nunique() == 1]
    df = df.drop(columns=constantes)

    # Columnas auxiliares en lenguaje cotidiano
    df["Renuncia"] = (df["Attrition"] == "Yes").astype(int)  # 1 = se fue, 0 = se quedó
    df["Estado"] = np.where(df["Renuncia"] == 1, "Se fue", "Se quedó")
    df["HorasExtra"] = np.where(df["OverTime"] == "Yes", "Con horas extra", "Sin horas extra")
    df["Departamento"] = df["Department"].map(DEPARTAMENTOS_ES).fillna(df["Department"])
    df["Cargo"] = df["JobRole"].map(CARGOS_ES).fillna(df["JobRole"])
    return df


def fmt(valor: float, decimales: int = 0) -> str:
    """Formato numérico en español: 1.470 y 30,5."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


# ---------------------------------------------------------------------------
# 3. FILTROS Y PRUEBAS ESTADÍSTICAS
# ---------------------------------------------------------------------------
def aplicar_filtros(df, departamento, horas_extra, rango_edad, rango_ingreso):
    """Devuelve solo las filas que cumplen todos los filtros de la barra lateral."""
    mascara = df["Age"].between(*rango_edad) & df["MonthlyIncome"].between(*rango_ingreso)
    if departamento != "Todos":
        mascara &= df["Departamento"] == departamento
    if horas_extra != "Todos":
        mascara &= df["HorasExtra"] == horas_extra
    return df[mascara]


def describir_filtros(n, total, departamento, horas_extra, rango_edad, rango_ingreso) -> str:
    """Frase que resume cuántas personas se muestran y con qué filtros."""
    horas = "con y sin horas extra" if horas_extra == "Todos" else horas_extra.lower()
    depto = "todos los departamentos" if departamento == "Todos" else departamento
    return (f"Mostrando {fmt(n)} de {fmt(total)} empleados ({depto}; {horas}; "
            f"edad {rango_edad[0]} a {rango_edad[1]}; "
            f"ingreso {fmt(rango_ingreso[0])} a {fmt(rango_ingreso[1])}).")


def prueba_t_ingreso(df):
    """t de Welch: ¿el ingreso mensual medio difiere entre quienes se fueron y se quedaron?

    Devuelve None si algún grupo es demasiado pequeño (evita errores con filtros muy
    restrictivos; mejora sugerida por la IA en el ejercicio T4-B).
    """
    se_fue = df.loc[df["Renuncia"] == 1, "MonthlyIncome"]
    se_quedo = df.loc[df["Renuncia"] == 0, "MonthlyIncome"]
    if len(se_fue) < MIN_GRUPO or len(se_quedo) < MIN_GRUPO:
        return None
    t, p = stats.ttest_ind(se_fue, se_quedo, equal_var=False)
    sp = np.sqrt(((len(se_fue) - 1) * se_fue.var() + (len(se_quedo) - 1) * se_quedo.var())
                 / (len(se_fue) + len(se_quedo) - 2))
    d = (se_fue.mean() - se_quedo.mean()) / sp if sp > 0 else np.nan  # d de Cohen
    try:  # verificación adicional que no supone normalidad (Mann-Whitney)
        p_mw = stats.mannwhitneyu(se_fue, se_quedo, alternative="two-sided").pvalue
    except ValueError:
        p_mw = np.nan
    return {"media_fue": se_fue.mean(), "media_quedo": se_quedo.mean(),
            "n_fue": len(se_fue), "n_quedo": len(se_quedo),
            "t": t, "p": p, "d": d, "p_mw": p_mw}


def prueba_chi_horas_extra(df):
    """Chi-cuadrado: ¿hacer horas extra y haberse ido están asociados?

    Devuelve None si la tabla no tiene las dos filas y las dos columnas
    (por ejemplo, cuando el filtro de horas extra deja una sola categoría).
    """
    tabla = pd.crosstab(df["HorasExtra"], df["Estado"])
    if tabla.shape != (2, 2) or (tabla.sum(axis=1) < MIN_GRUPO).any():
        return None
    chi2, p, gl, esperadas = stats.chi2_contingency(tabla)
    # V de Cramér se calcula sin la corrección de Yates, que la subestima en tablas 2x2
    chi2_sin_corregir = stats.chi2_contingency(tabla, correction=False)[0]
    v_cramer = np.sqrt(chi2_sin_corregir / tabla.values.sum())  # 2x2: min(filas, columnas) - 1 = 1
    tasas = df.groupby("HorasExtra")["Renuncia"].mean() * 100
    return {"chi2": chi2, "p": p, "gl": gl, "v": v_cramer,
            "esperada_min": esperadas.min(),  # supuesto de la prueba: al menos 5
            "tasa_con": tasas["Con horas extra"], "tasa_sin": tasas["Sin horas extra"]}


def describir_tamano(valor: float, umbrales, etiquetas) -> str:
    """Convierte un tamaño de efecto numérico en una palabra comprensible."""
    if pd.isna(valor):  # sin esta guarda, un NaN terminaba en la última etiqueta
        return "no determinable"
    for umbral, etiqueta in zip(umbrales, etiquetas):
        if abs(valor) < umbral:
            return etiqueta
    return etiquetas[-1]


def frase_azar(p: float) -> str:
    """Gradúa el lenguaje según el valor p (se usa solo cuando p < ALPHA)."""
    if p < 0.001:
        return "muy poco probable que se deba al azar"
    return "poco probable que se deba solo al azar"


def interpretar_t(res) -> str:
    """Explica la prueba de ingresos sin jerga estadística."""
    comparacion = (f"Quienes se fueron ganaban en promedio {fmt(res['media_fue'])} al mes, "
                   f"frente a {fmt(res['media_quedo'])} de quienes se quedaron.")
    tamano = describir_tamano(res["d"], [0.2, 0.5, 0.8],
                              ["muy pequeña", "pequeña a moderada", "moderada", "grande"])
    if res["p"] < ALPHA:
        return (f"{comparacion} Esa diferencia es lo bastante grande como para que sea "
                f"{frase_azar(res['p'])}. Se trata de una diferencia {tamano}: el ingreso "
                "ayuda a distinguir a los dos grupos, pero no lo explica todo.")
    return (f"{comparacion} Con este grupo de empleados no es posible asegurar que la diferencia "
            "sea real: podría deberse al azar, sobre todo si la selección es pequeña.")


def interpretar_chi(res) -> str:
    """Explica la prueba de horas extra sin jerga estadística."""
    comparacion = (f"Entre quienes hacían horas extra se fue el {fmt(res['tasa_con'], 1)} %; "
                   f"entre quienes no las hacían, el {fmt(res['tasa_sin'], 1)} %.")
    fuerza = describir_tamano(res["v"], [0.1, 0.3, 0.5],
                              ["muy débil", "pequeña a moderada", "moderada", "fuerte"])
    if res["p"] < ALPHA:
        return (f"{comparacion} La diferencia es lo bastante grande como para que sea "
                f"{frase_azar(res['p'])}; la relación es {fuerza}. Importante: esto muestra "
                "que ambas cosas aparecen juntas, no que las horas extra sean la razón de la salida.")
    return (f"{comparacion} Con esta selección no se puede asegurar que la diferencia sea real: "
            "podría deberse al azar.")


# ---------------------------------------------------------------------------
# 4. GRÁFICOS (títulos y etiquetas en lenguaje no técnico)
# ---------------------------------------------------------------------------
def _estilo(fig):
    """Ajustes comunes: márgenes, leyenda y números en formato español."""
    fig.update_layout(separators=",.",  # coma decimal y punto de miles
                      margin=dict(t=70, b=40, l=40, r=20),
                      legend=dict(orientation="h", y=1.02, x=0, title_text=""))
    return fig


def fig_renuncia_depto_horas(df):
    """Barras agrupadas: % de personas que se fueron por departamento y horas extra."""
    g = df.groupby(["Departamento", "HorasExtra"], as_index=False)["Renuncia"].mean()
    g["Porcentaje"] = g["Renuncia"] * 100
    fig = px.bar(g, x="Departamento", y="Porcentaje", color="HorasExtra", barmode="group",
                 color_discrete_map=COLOR_HORAS, text=[f"{fmt(v, 1)} %" for v in g["Porcentaje"]],
                 title="Personas que se fueron, por departamento y horas extra",
                 labels={"Porcentaje": "% de personas que se fueron", "HorasExtra": ""})
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis_range=[0, max(g["Porcentaje"].max() * 1.25, 5)])
    return _estilo(fig)


def fig_caja_ingreso(df):
    """Cajas: distribución del ingreso mensual de quienes se fueron y se quedaron."""
    fig = px.box(df, x="Estado", y="MonthlyIncome", color="Estado",
                 color_discrete_map=COLOR_ESTADO, category_orders={"Estado": ["Se quedó", "Se fue"]},
                 title="Ingreso mensual de quienes se quedaron y de quienes se fueron",
                 labels={"Estado": "Situación", "MonthlyIncome": "Ingreso mensual"})
    fig.update_layout(showlegend=False)
    return _estilo(fig)


def fig_nivel_salario(df):
    """Cajas: ingreso mensual según el nivel del puesto (1 = más bajo, 5 = más alto)."""
    datos = df.assign(Nivel=df["JobLevel"].astype(str))
    fig = px.box(datos, x="Nivel", y="MonthlyIncome", color_discrete_sequence=[COLOR_NIVEL],
                 category_orders={"Nivel": ["1", "2", "3", "4", "5"]},
                 title="Ingreso mensual según el nivel del puesto",
                 labels={"Nivel": "Nivel del puesto (1 = más bajo, 5 = más alto)",
                         "MonthlyIncome": "Ingreso mensual"})
    fig.update_layout(showlegend=False)
    return _estilo(fig)


def fig_hist_edad(df):
    """Histograma superpuesto: edades de quienes se fueron y se quedaron."""
    fig = px.histogram(df, x="Age", color="Estado", nbins=20, barmode="overlay", opacity=0.65,
                       color_discrete_map=COLOR_ESTADO,
                       category_orders={"Estado": ["Se quedó", "Se fue"]},
                       title="¿Qué edades tienen quienes se quedan y quienes se van?",
                       labels={"Age": "Edad (años)", "count": "Número de personas"})
    fig.update_layout(yaxis_title="Número de personas")
    return _estilo(fig)


def fig_dispersion(df):
    """Dispersión: edad frente a ingreso mensual, un punto por persona."""
    fig = px.scatter(df, x="Age", y="MonthlyIncome", color="Estado", opacity=0.6,
                     color_discrete_map=COLOR_ESTADO, symbol="Estado", hover_data=["Cargo", "YearsAtCompany"],
                     category_orders={"Estado": ["Se quedó", "Se fue"]},
                     title="Edad e ingreso mensual de cada persona",
                     labels={"Age": "Edad (años)", "MonthlyIncome": "Ingreso mensual",
                             "YearsAtCompany": "Años en la empresa"})
    return _estilo(fig)


def mostrar(fig, clave):
    """Muestra un gráfico Plotly a todo el ancho.

    La clave única evita StreamlitDuplicateElementId cuando el mismo gráfico
    aparece en dos secciones.
    """
    st.plotly_chart(fig, use_container_width=True, key=clave)


# ---------------------------------------------------------------------------
# 5. NARRATIVA PARA TOMADORES DE DECISIONES (ejercicio T4-C)
# ---------------------------------------------------------------------------
def conclusiones_graficos(df):
    """Una frase de conclusión por cada gráfico esencial, con cifras calculadas de los datos."""
    # Rotación por departamento y horas extra
    tasas = df.groupby(["Departamento", "HorasExtra"])["Renuncia"].mean().unstack() * 100
    detalle = "; ".join(f"{depto}, {fmt(fila['Con horas extra'], 1)} % frente a {fmt(fila['Sin horas extra'], 1)} %"
                        for depto, fila in tasas.iterrows())
    if (tasas["Con horas extra"] > tasas["Sin horas extra"]).all():
        horas = ("En todos los departamentos se fue una proporción mayor de quienes hacían horas extra "
                 f"(con horas extra frente a sin ellas: {detalle}).")
    else:
        horas = ("El gráfico compara, por departamento, el porcentaje de salidas con y sin horas extra: "
                 f"{detalle}. El patrón no es igual en todos los departamentos.")

    # Ingreso de quienes se fueron y de quienes se quedaron (la mediana se explica con palabras sencillas)
    mediana = df.groupby("Estado")["MonthlyIncome"].median()
    ingreso = (f"La mitad de quienes se fueron ganaba menos de {fmt(mediana['Se fue'])} al mes; entre quienes "
               f"se quedaron, la mitad ganaba menos de {fmt(mediana['Se quedó'])}. Es una diferencia visible, "
               "pero no explica por sí sola por qué se fueron.")

    # Nivel del puesto e ingreso (la correlación del ejercicio T4-C)
    r = df["JobLevel"].corr(df["MonthlyIncome"])
    nivel = (f"Cuanto más alto es el nivel del puesto, más alto suele ser el ingreso, y esto se repite casi siempre "
             f"(la relación es de {fmt(r, 2)}; si fuera 1, sería perfecta). Ambas cosas suben juntas, pero eso no demuestra que ascender de nivel "
             "sea lo que aumenta el salario.")
    return {"horas": horas, "ingreso": ingreso, "nivel": nivel}


def construir_narrativa(df):
    """Devuelve las cuatro respuestas, en orden, con cifras calculadas de los datos."""
    n = len(df)
    se_fue = df[df["Renuncia"] == 1]
    se_quedo = df[df["Renuncia"] == 0]
    tasas = df.groupby("HorasExtra")["Renuncia"].mean() * 100
    veces = tasas["Con horas extra"] / tasas["Sin horas extra"]

    que_analice = (
        f"Revisé los datos de {fmt(n)} empleados de una empresa para entender quiénes dejaron la "
        "organización y quiénes se quedaron. Comparé su ingreso mensual, su edad y si hacían horas "
        "extra, y comprobé si las diferencias que se ven a simple vista son lo bastante grandes "
        "como para no ser fruto del azar."
    )
    que_encontre = (
        f"Se fueron {fmt(len(se_fue))} personas, es decir el {fmt(len(se_fue) / n * 100, 1)} % del "
        f"total. Quienes se fueron ganaban en promedio {fmt(se_fue['MonthlyIncome'].mean())} al mes, "
        f"frente a {fmt(se_quedo['MonthlyIncome'].mean())} de quienes se quedaron, y eran algo más "
        f"jóvenes ({fmt(se_fue['Age'].mean(), 1)} frente a {fmt(se_quedo['Age'].mean(), 1)} años en "
        f"promedio). Además, entre quienes hacían horas extra se fue el "
        f"{fmt(tasas['Con horas extra'], 1)} %, mientras que entre quienes no las hacían se fue el "
        f"{fmt(tasas['Sin horas extra'], 1)} %: unas {fmt(veces, 1)} veces más."
    )
    que_significa = (
        "Las diferencias de ingreso y de horas extra no parecen fruto del azar. Sin "
        "embargo, que dos cosas aparezcan juntas no prueba que una provoque la otra. Las horas "
        "extra y el ingreso bajo son señales de alerta, porque están más presentes entre quienes se "
        "fueron, pero también pueden estar ligadas a otros factores, como el tipo de cargo, la "
        "experiencia o la satisfacción con el trabajo. Además, los datos son una foto de un momento "
        "y no siguen a las personas en el tiempo."
    )
    que_recomendaria = (
        "Se recomendaría: (1) revisar la carga de trabajo de los equipos que más horas extra "
        "acumulan y conversar con ellos; (2) comparar los salarios de los cargos con menor ingreso "
        "frente a los del mercado; (3) seguir registrando las salidas y las condiciones de trabajo, para "
        "comprobar con datos nuevos si este patrón se mantiene; y (4) hacer entrevistas de salida "
        "y un análisis más detallado antes de tomar decisiones costosas, porque estos datos por sí "
        "solos no bastan para saber qué motiva la salida."
    )
    return {"¿Qué analicé?": que_analice, "¿Qué encontré?": que_encontre,
            "¿Qué significa?": que_significa, "¿Qué se recomendaría?": que_recomendaria}


# ---------------------------------------------------------------------------
# 6. SECCIONES DE LA PÁGINA
# ---------------------------------------------------------------------------
def seccion_resumen(df):
    """Sección 1: narrativa de las cuatro preguntas y los tres gráficos esenciales con su conclusión."""
    st.header("1. Resumen para quienes toman decisiones")
    st.caption("Esta sección usa a todos los empleados; no cambia con los filtros.")
    for pregunta, respuesta in construir_narrativa(df).items():
        st.subheader(pregunta)
        st.write(respuesta)

    st.subheader("Los tres gráficos clave")
    frases = conclusiones_graficos(df)
    esenciales = [
        (fig_renuncia_depto_horas, "resumen_depto_horas", frases["horas"]),
        (fig_caja_ingreso, "resumen_ingreso", frases["ingreso"]),
        (fig_nivel_salario, "resumen_nivel", frases["nivel"]),
    ]
    for crear_figura, clave, frase in esenciales:
        col_grafico, col_texto = st.columns([2, 1])
        with col_grafico:
            mostrar(crear_figura(df), clave)
        with col_texto:
            st.markdown(f"**Conclusión:** {frase}")


def seccion_exploracion(df, df_total, variable_nombre, variable):
    """Sección 2: métricas clave y tabla filtrable (se actualizan con los filtros)."""
    st.header("2. Exploración de los datos")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Personas en la selección", fmt(len(df)))
    media, desv = df[variable].mean(), df[variable].std()
    c2.metric(f"Media: {variable_nombre.lower()}", fmt(media, 1),
              delta=f"{fmt(media - df_total[variable].mean(), 1)} frente al total",
              delta_color="off")  # gris: una diferencia no es buena ni mala por sí sola
    c3.metric(f"Desviación estándar: {variable_nombre.lower()}",
              fmt(desv, 1) if pd.notna(desv) else "—")
    c4.metric("% que se fue", f"{fmt(df['Renuncia'].mean() * 100, 1)} %")
    st.caption("La media es el valor típico. La desviación estándar indica cuánto se alejan, en "
               "general, las personas de ese valor típico: cuanto mayor, más diferentes son entre sí.")

    columnas = {"Age": "Edad", "Departamento": "Departamento", "Cargo": "Cargo",
                "MonthlyIncome": "Ingreso mensual", "YearsAtCompany": "Años en la empresa",
                "TotalWorkingYears": "Años de experiencia", "HorasExtra": "Horas extra",
                "Estado": "Situación"}
    tabla = df[list(columnas)].rename(columns=columnas)
    st.dataframe(tabla, use_container_width=True, hide_index=True)
    st.download_button("Descargar la selección (CSV)", tabla.to_csv(index=False).encode("utf-8-sig"),
                       file_name="seleccion_empleados.csv", mime="text/csv")


def seccion_graficos(df):
    """Sección 3: visualizaciones interactivas que se actualizan con los filtros de la barra lateral."""
    st.header("3. Visualizaciones interactivas")
    st.caption("Amplían el resumen y cambian con los filtros (el primer gráfico es el mismo de la sección 1, "
               "pero aquí solo muestra la selección actual). Pase el cursor sobre los gráficos para ver los valores.")
    col1, col2 = st.columns(2)
    with col1:
        mostrar(fig_renuncia_depto_horas(df), "graf_depto")
    with col2:
        mostrar(fig_hist_edad(df), "graf_edad")
    mostrar(fig_dispersion(df), "graf_dispersion")


def seccion_validacion(df, df_total):
    """Sección 4: pruebas de la Tarea 3 (parte 1) explicadas en lenguaje claro."""
    st.header("4. Validación estadística: ¿las diferencias son reales o casualidad?")
    st.write("Una diferencia que se ve en un gráfico puede ser pura casualidad. Para comprobarlo "
             "se usan dos pruebas estadísticas, explicadas aquí con palabras sencillas.")
    st.subheader("Ingreso mensual: ¿es distinto entre quienes se van y quienes se quedan?")
    res_t = prueba_t_ingreso(df)
    if res_t is None:
        st.warning("La selección actual tiene muy pocas personas en alguno de los dos grupos. "
                   "Amplíe los filtros para ver esta comprobación.")
    else:
        st.info(interpretar_t(res_t))
        with st.expander("Ver detalle técnico (opcional)"):
            st.write(f"Prueba t de Welch: t = {fmt(res_t['t'], 2)}; p = {res_t['p']:.2e}; "
                     f"d de Cohen = {fmt(res_t['d'], 2)}; Mann-Whitney p = {res_t['p_mw']:.2e}; "
                     f"n = {res_t['n_fue']} (se fueron) y {res_t['n_quedo']} (se quedaron).")

    st.subheader("Horas extra: ¿cambia la salida según se hagan o no?")
    res_chi = prueba_chi_horas_extra(df)
    if res_chi is None:
        st.warning("Para esta comprobación se necesitan personas con y sin horas extra, y que se "
                   "hayan ido y quedado. Ajuste el filtro de horas extra o amplíe la selección.")
    else:
        if res_chi["esperada_min"] < MIN_ESPERADA:
            st.warning("En la selección actual hay muy pocos casos para que esta comprobación sea "
                       "confiable. Tome el resultado con cautela o amplíe los filtros.")
        st.info(interpretar_chi(res_chi))
        with st.expander("Ver detalle técnico (opcional)"):
            st.write(f"Chi-cuadrado = {fmt(res_chi['chi2'], 2)}; gl = {res_chi['gl']}; "
                     f"p = {res_chi['p']:.2e}; V de Cramér = {fmt(res_chi['v'], 2)}.")

    st.caption("Resultado con todos los empleados (Tarea 3, Parte 1):")
    t_tot, chi_tot = prueba_t_ingreso(df_total), prueba_chi_horas_extra(df_total)
    st.success(f"Ingreso: {interpretar_t(t_tot)}\n\nHoras extra: {interpretar_chi(chi_tot)}")
    with st.expander("¿Qué significa «lo bastante grande como para no ser casualidad»?"):
        st.write("Se calcula la probabilidad de ver una diferencia así si en realidad no hubiera "
                 "ninguna. Si esa probabilidad es menor al 5 %, se considera que la diferencia es "
                 "real. Aun así, una diferencia real no dice por qué ocurre.")


def seccion_acerca(df_total):
    """Sección 5: hallazgos principales y sobre el análisis."""
    st.header("5. Acerca del análisis")
    tasas = df_total.groupby("HorasExtra")["Renuncia"].mean() * 100
    st.subheader("Hallazgos principales")
    st.markdown(
        f"- Se fue el **{fmt(df_total['Renuncia'].mean() * 100, 1)} %** de los {fmt(len(df_total))} empleados.\n"
        f"- Quienes se fueron ganaban menos: **{fmt(df_total.loc[df_total['Renuncia'] == 1, 'MonthlyIncome'].mean())}** "
        f"frente a **{fmt(df_total.loc[df_total['Renuncia'] == 0, 'MonthlyIncome'].mean())}** al mes.\n"
        f"- Con horas extra se fue el **{fmt(tasas['Con horas extra'], 1)} %**; sin ellas, el **{fmt(tasas['Sin horas extra'], 1)} %**.\n"
        "- El nivel del puesto y el ingreso mensual van casi de la mano, por eso el ingreso no puede leerse solo.\n"
        "- Son relaciones, no causas: los datos no permiten afirmar por qué se van las personas."
    )
    # Texto final del ejercicio T4-C (reescrito tras corregir el borrador de la IA)
    st.subheader("El nivel del puesto y el salario suben juntos")
    st.write("En esta empresa, las personas que ocupan cargos de mayor nivel suelen recibir salarios "
             "más altos, y esto se repite casi siempre. Por eso conviene comparar los salarios entre "
             "personas del mismo nivel e identificar posibles diferencias, para confirmar si existe una "
             "razón clara. Este resultado muestra que ambas cosas suben juntas, pero no demuestra que "
             "ascender de nivel sea lo que aumenta el salario, ni cuál de las dos influye en la otra.")
    st.subheader("Sobre los datos y las herramientas")
    st.write("Los datos son un conjunto público de ejemplo de IBM (Kaggle) con "
             f"{fmt(len(df_total))} empleados. "
             "Los gráficos se hicieron con Plotly, las pruebas con SciPy y la página con Streamlit. "
             "El análisis completo, con el código y las bitácoras de uso de IA, está en el notebook "
             "de la Tarea 4.")
    st.subheader("Limitaciones")
    st.write("Es una foto en un momento del tiempo, el conjunto de datos es de ejemplo y no incluye "
             "razones de salida ni información externa a la empresa.")
    credito = f"Elaborado por {AUTORA} · Grupo {GRUPO} · Tutor: {TUTOR}"
    if "TU_USUARIO" not in URL_REPOSITORIO:  # no publicar un enlace roto
        credito += f" · [Código fuente en GitHub]({URL_REPOSITORIO})"
    st.caption(credito)


# ---------------------------------------------------------------------------
# 7. FUNCIÓN PRINCIPAL
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Rotación de personal", page_icon="📊", layout="wide")

    if not RUTA_DATOS.exists():
        st.error(f"No se encontró el archivo de datos «{ARCHIVO_DATOS}». "
                 "Debe estar en la misma carpeta que app.py.")
        st.stop()
    df = cargar_datos(str(RUTA_DATOS))

    # Título descriptivo del análisis y del dataset
    st.title("Rotación de personal: ¿quién se va de la empresa y qué tienen en común?")
    st.caption("Análisis exploratorio del dataset IBM HR Analytics Employee Attrition & "
               f"Performance · {fmt(len(df))} empleados · Tarea 4, Programación para el análisis "
               "de datos (UNAD)")

    # Barra lateral con filtros (3 selectbox y 2 slider)
    st.sidebar.header("Filtros")
    departamento = st.sidebar.selectbox("Departamento", ["Todos"] + sorted(df["Departamento"].unique()))
    horas_extra = st.sidebar.selectbox("Horas extra", ["Todos", "Con horas extra", "Sin horas extra"])
    edad_min, edad_max = int(df["Age"].min()), int(df["Age"].max())
    rango_edad = st.sidebar.slider("Edad (años)", edad_min, edad_max, (edad_min, edad_max))
    # Límites redondeados a centenas para que el paso del slider (100) coincida con los extremos
    ing_min = int(df["MonthlyIncome"].min() // 100 * 100)
    ing_max = int(-(-df["MonthlyIncome"].max() // 100) * 100)
    rango_ingreso = st.sidebar.slider("Ingreso mensual", ing_min, ing_max, (ing_min, ing_max), step=100)
    variable_nombre = st.sidebar.selectbox("Variable a resumir en las métricas", list(VARIABLES_RESUMEN))
    st.sidebar.caption("Las secciones 2, 3 y 4 se actualizan con estos filtros.")

    df_filtrado = aplicar_filtros(df, departamento, horas_extra, rango_edad, rango_ingreso)

    seccion_resumen(df)
    st.markdown(f"**{describir_filtros(len(df_filtrado), len(df), departamento, horas_extra, rango_edad, rango_ingreso)}**")
    if df_filtrado.empty:
        st.warning("Ningún empleado cumple los filtros elegidos. Amplíe la selección en la barra lateral.")
    else:
        seccion_exploracion(df_filtrado, df, variable_nombre, VARIABLES_RESUMEN[variable_nombre])
        seccion_graficos(df_filtrado)
        seccion_validacion(df_filtrado, df)
    seccion_acerca(df)


if __name__ == "__main__":
    main()