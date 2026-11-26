# AutoValuador & DepreciaLab IQ

Aplicación interactiva de análisis del mercado de autos usados, construida con Python, Streamlit y Plotly. Incluye módulos de calidad de datos, tasación, detección de oportunidades, depreciación y pruebas estadísticas.

## Requisitos

- Python 3.11 recomendado.
- Git, para clonar el repositorio.
- Los archivos de datos están incluidos en `data/`, por lo que la aplicación puede ejecutarse sin una cuenta de Kaggle.

## Instalación en Windows

Abre PowerShell en la carpeta donde quieras guardar el proyecto y ejecuta:

```powershell
git clone https://github.com/EmilioVP72/AutoValuador-DepreciaLab.git
cd AutoValuador-DepreciaLab
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run app.py
```

La aplicación se abrirá en `http://localhost:8501`.

## Instalación en macOS o Linux

```bash
git clone https://github.com/EmilioVP72/AutoValuador-DepreciaLab.git
cd AutoValuador-DepreciaLab
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Luego abre `http://localhost:8501` en tu navegador.

## Datos

El directorio `data/` contiene los CSV usados por la aplicación. `Dataset.py` busca primero esos archivos locales; si faltan, intenta descargarlos con KaggleHub desde el [dataset Vehicle Dataset de Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho). Consulta la ficha original para ver su atribución y condiciones de uso.

## Módulos

1. **Calidad de datos:** auditoría, estadísticas descriptivas, distribuciones, gráficos Q-Q y detección de valores extremos.
2. **Tasador inteligente:** estimación de precios con regresión y modelos de aprendizaje automático.
3. **Oportunidades:** filtros de inventario, precios estimados y detección de anomalías.
4. **Depreciación:** curvas de depreciación y simulación de reventa.
5. **Laboratorio de hipótesis:** pruebas de dos grupos, multigrupo y asociación categórica.

La moneda de visualización y los filtros de limpieza se ajustan desde la barra lateral.

## Estructura

```text
.
├── app.py                 # Interfaz Streamlit
├── Dataset.py             # Carga de los CSV locales o desde KaggleHub
├── requirements.txt       # Dependencias de Python
├── data/                  # Datos usados por la aplicación
├── src/
│   ├── data_pipeline.py   # Limpieza y preparación de datos
│   └── stats_engine.py    # Modelos y métodos estadísticos
└── .streamlit/
    └── config.toml        # Tema visual
```
