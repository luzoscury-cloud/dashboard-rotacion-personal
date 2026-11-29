# Dashboard de rotación de personal (IBM HR Analytics)

[![Abrir el dashboard en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rotacion-personal-adriana.streamlit.app/)

Dashboard interactivo hecho con **Streamlit** para explorar por qué algunas personas dejan una empresa.
Convierte el análisis exploratorio de datos (EDA) de la Tarea 3 en una página que cualquier persona puede
usar, sin saber programación ni estadística.

## Descripción del proyecto

El análisis usa el conjunto de datos público **IBM HR Analytics Employee Attrition & Performance** (Kaggle),
con 1.470 empleados y 35 variables sobre edad, ingreso mensual, horas extra, antigüedad, cargo y
satisfacción, junto con la variable de interés: si la persona se fue (*Attrition*).

La página incluye una barra lateral con filtros (departamento, horas extra, edad e ingreso mensual),
una tabla filtrable con métricas (conteo, media y desviación estándar), cuatro gráficos interactivos,
una sección que explica en lenguaje sencillo las pruebas estadísticas (t de Welch y chi-cuadrado) y una
narrativa de cuatro preguntas pensada para quienes toman decisiones.

Es el producto de la **Tarea 4** del curso *Programación para el análisis de datos* (203008069) de la
Especialización en Ciencia de Datos y Analítica de la UNAD. Autora: Adriana Lucía Orduz Morales (grupo 203008069_18).

## Aplicación publicada

🔗 https://rotacion-personal-adriana.streamlit.app/

![Captura del dashboard](captura_dashboard.png)

## Hallazgos principales del EDA

- Se fue el **16,1 %** de los empleados (237 de 1.470).
- Quienes se fueron ganaban en promedio **4.787** al mes, frente a **6.833** de quienes se quedaron
  (diferencia estadísticamente real, de tamaño pequeño a moderado).
- Entre quienes hacen horas extra se fue el **30,5 %**; entre quienes no, el **10,4 %**.
- Quienes se fueron eran algo más jóvenes: 33,6 años en promedio frente a 37,6.
- Son **asociaciones, no causas**: los datos no permiten afirmar por qué se van las personas.

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `app.py` | Código del dashboard |
| `WA_Fn-UseC_-HR-Employee-Attrition.csv` | Dataset utilizado |
| `requirements.txt` | Librerías necesarias |
| `README.md` | Este documento |
| `captura_dashboard.png` | Captura de pantalla de la aplicación |

## Instalación y ejecución local

1. Instalar [Python 3.10 o superior](https://www.python.org/downloads/) y [Git](https://git-scm.com/).
2. Clonar el repositorio y entrar a la carpeta:

   ```bash
   git clone https://github.com/luzoscury-cloud/dashboard-rotacion-personal.git
   cd dashboard-rotacion-personal
   ```

3. Crear y activar un entorno virtual:

   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

4. Instalar las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

5. Ejecutar la aplicación:

   ```bash
   streamlit run app.py
   ```

6. Abrir en el navegador la dirección que aparece en la terminal (normalmente http://localhost:8501).

## Datos

Fuente: *IBM HR Analytics Employee Attrition & Performance* (Kaggle). Es un conjunto de datos de ejemplo
creado por científicos de datos de IBM; el archivo, de menos de 1 MB, se incluye en este repositorio.

## Autoría

- **Estudiante:** Adriana Lucía Orduz Morales (grupo 203008069_18)
- **Curso:** Programación para el análisis de datos (203008069)
- **Universidad:** Universidad Nacional Abierta y a Distancia (UNAD)
- **Fecha:** 29 de noviembre de 2026
