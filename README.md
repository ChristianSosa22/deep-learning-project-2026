# El café en Guatemala y Latinoamérica visto con redes neuronales

Proyecto final del curso **Introducción a Deep Learning** (Universidad Galileo).

**Estudiante:** Christian Sosa (carné 22000102)

El proyecto aplica tres arquitecturas de redes neuronales a problemas reales de la cadena del café, uno de los cultivos más importantes de Guatemala y de la región:

| Parte | Arquitectura | Problema | Dataset |
|---|---|---|---|
| 1 | MLP | ¿Se puede predecir la calidad de un café antes de catarlo? | Coffee Quality Institute (CQI) |
| 2 | CNN | Diagnóstico de enfermedades en hojas de café a partir de fotos | JMuBEN (hojas de café arábica) |
| 3 | LSTM / GRU | Pronóstico de la temperatura de los próximos 7 días en Huehuetenango | Open-Meteo (reanálisis ERA5) |

Todo el trabajo está en un solo notebook: [`Proyecto_Final_Deep_Learning_Cafe.ipynb`](Proyecto_Final_Deep_Learning_Cafe.ipynb). Ya incluye las salidas de una ejecución completa en Google Colab con GPU T4.

---

## Datasets

### 1. Coffee Quality Institute (MLP)
- Unos 1,300 lotes de café arábica catados por el Coffee Quality Institute (2018). México, Colombia y Guatemala son los países con más muestras.
- Variables usadas: país, altitud, método de procesamiento, variedad, color, humedad y defectos del grano.
- Fuente: [jldbc/coffee-quality-database](https://github.com/jldbc/coffee-quality-database). El notebook lo descarga automáticamente.

### 2. JMuBEN / JMuBEN2 (CNN)
- Unas 58,500 fotos de hojas de café arábica en 5 clases: cercospora, sana, roya, minador y phoma. Se tomaron en Kirinyaga, Kenia (Jepkoech et al., 2021, *Data in Brief*).
- Se usa una muestra balanceada de 1,200 imágenes por clase, redimensionadas a 128 × 128 px.
- Fuente: [Project-AgML/arabica_coffee_leaf_disease_classification](https://huggingface.co/datasets/Project-AgML/arabica_coffee_leaf_disease_classification) en Hugging Face (CC-BY-4.0). El notebook lo descarga automáticamente (~1.8 GB).

### 3. Clima diario de Huehuetenango (LSTM / GRU)
- Datos diarios de 1990 a 2025: temperatura media, máxima y mínima, lluvia y radiación solar (13,149 días).
- Fuente: [API histórica de Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api), basada en el reanálisis ERA5. Es gratuita, no requiere llave y el notebook la consulta directamente.

---

## Modelos

### Parte 1: MLP (clasificación binaria)
- **Objetivo:** clasificar un lote como de alta calidad (puntaje de taza ≥ 82.5) o estándar.
- **Feature engineering:** se limpiaron altitudes imposibles, se agregó un indicador de altitud faltante, se aplicó `log(1+x)` a los defectos, se usó one-hot con agrupación de categorías raras y se estandarizaron las variables.
- **Fuga de datos:** las notas de cata se excluyeron, porque su suma es exactamente el puntaje total. El notebook demuestra que con ellas se obtiene un 100% falso.
- **Arquitectura:** Dense(32) → Dropout → Dense(16) → Dropout → Dense(1, sigmoide), con regularización L2, early stopping y checkpoint.
- **Comparación:** se compara con la clase mayoritaria y con una regresión logística. Incluye seis experimentos de hiperparámetros y la importancia de variables por permutación.

### Parte 2: CNN (clasificación de imágenes, 5 clases)
- **Arquitectura desde cero:** 4 bloques Conv2D, BatchNorm, ReLU y MaxPooling (32 → 64 → 128 → 256 filtros), seguidos de GlobalAveragePooling, Dropout y Dense(5, softmax).
- **Data augmentation:** volteos, rotación, zoom y contraste.
- **Comparación:** se compara con una red densa entrenada sobre los píxeles. Incluye la matriz de confusión, ejemplos de aciertos y errores, y los mapas de activación de los filtros.

### Parte 3: LSTM y GRU (series de tiempo)
- **Entrada:** ventanas de 30 días con 7 features: temperaturas, `log` de la lluvia, radiación y el día del año codificado con seno y coseno.
- **Salida:** la temperatura media de cada uno de los próximos 7 días.
- **División cronológica:** entrenamiento 1990–2017, validación 2018–2021 y test 2022–2025.
- **Arquitectura:** LSTM o GRU de 64 unidades → Dropout → Dense(32) → Dense(7).
- **Comparación:** se compara con la persistencia (mañana igual a hoy) y con la climatología (promedio histórico). Incluye el error por horizonte, el error por mes y la distribución de errores.

---

## Resultados principales (conjunto de test)

**Parte 1: MLP**

| Modelo | Accuracy | F1 | ROC AUC |
|---|---|---|---|
| Clase mayoritaria | 51.3% | 0.678 | — |
| Regresión logística | 68.0% | 0.687 | 0.742 |
| **MLP** | **67.5%** | **0.692** | **0.758** |

**Parte 2: CNN**

| Modelo | Accuracy | F1 (macro) | Parámetros |
|---|---|---|---|
| Red densa sobre píxeles | 77.1% | 0.764 | 6.3 M |
| **CNN** | **99.0%** | **0.990** | 0.39 M |

**Parte 3: LSTM / GRU** (error en °C, promedio de los 7 días)

| Modelo | MAE | RMSE |
|---|---|---|
| Persistencia | 1.014 | 1.390 |
| Climatología | 1.611 | 1.979 |
| LSTM | 1.009 | 1.327 |
| **GRU** | **0.973** | **1.277** |

Los resultados pueden variar ligeramente entre ejecuciones, sobre todo en GPU.

---

## Instalación y ejecución

### Opción recomendada: Google Colab
1. Abre el notebook en Colab: *File → Open notebook → GitHub* y pega la URL de este repositorio.
2. Activa la GPU: *Entorno de ejecución → Cambiar tipo de entorno → GPU T4*.
3. Ejecuta todo con *Entorno de ejecución → Ejecutar todo*. Tarda unos 15 minutos en total.

Los datos se descargan automáticamente, así que no hace falta subir archivos.

### Opción local
Requiere Python 3.11 o superior. Se recomienda una GPU para la Parte 2.

```bash
git clone <URL de este repositorio>
cd <carpeta del repositorio>
pip install -r requirements.txt
jupyter notebook Proyecto_Final_Deep_Learning_Cafe.ipynb
```

Para dibujar los diagramas de arquitectura con `plot_model` también se necesita Graphviz instalado en el sistema. Si no está, el notebook muestra un aviso y continúa.

---

## Conclusiones y aprendizajes

- **Datos tabulares pequeños:** el MLP no supera a una regresión logística. Con unos 1,300 registros, la red neuronal no aporta ventaja sobre un modelo lineal. El origen y la altitud explican solo una parte de la calidad del café.
- **Fuga de datos:** detectar variables que "contienen la respuesta" fue clave. Sin ese análisis, la Parte 1 habría reportado un 100% engañoso.
- **Imágenes:** la CNN supera por más de 20 puntos a la red densa con 16 veces menos parámetros, porque las convoluciones aprovechan la estructura espacial de la imagen. El 99% probablemente está inflado: el dataset original ya contiene versiones rotadas de las mismas hojas, y todas las fotos vienen de una sola finca en Kenia. Habría que validarla con fotos de fincas guatemaltecas.
- **Series de tiempo:** vencer a la persistencia es difícil. La GRU la supera por poco y tiene menos parámetros que la LSTM. La zona se ha calentado alrededor de 0.44 °C por década, así que los años de test son más cálidos que los de entrenamiento. Por eso los modelos subestiman la temperatura en 0.57 °C en promedio, un caso real de cambio en la distribución de los datos (*data drift*).
- **Buenas prácticas aplicadas:** semillas fijas, división correcta de entrenamiento, validación y test (cronológica en series de tiempo), transformaciones ajustadas solo con los datos de entrenamiento, comparación contra baselines, early stopping y checkpoints.

**Posibles mejoras:**
- Transfer learning o un Vision Transformer para la Parte 2.
- En la Parte 3, pronosticar el cambio de temperatura en lugar del valor absoluto.
- Usar *embeddings* de región en la Parte 1 para distinguir cafés dentro de un mismo país.

---

## Estructura del repositorio

```
├── Proyecto_Final_Deep_Learning_Cafe.ipynb   # Notebook integrado (MLP, CNN y LSTM/GRU) con resultados
├── README.md
└── requirements.txt
```

## Referencias
- Coffee Quality Institute, vía J. LeDoux: [coffee-quality-database](https://github.com/jldbc/coffee-quality-database).
- Jepkoech, J. et al. (2021). *Arabica coffee leaf images dataset for coffee leaf disease detection and classification*. Data in Brief, 36, 107142.
- Open-Meteo Historical Weather API (ERA5 / ERA5-Land), licencia CC BY 4.0.
