# U-Net-Ablation-Study

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white)

Segmentación semántica de monedas con una U-Net en PyTorch: simplificación por reducción de canales y estudio de
ablación de las conexiones *skip*.

El repositorio contiene la U-Net de referencia con 31 millones de parámetros (`unet_baseline.ipynb`), su
simplificación progresiva reduciendo el número de canales de 64 a 1 (`unet_channel_reduction.ipynb`) y un estudio de
ablación de las cuatro conexiones *skip* sobre el modelo grande (`c=64`) y el pequeño (`c=8`), evaluado con métricas
de región (Dice, IoU) y de contorno (Boundary IoU, HD95) (`unet_skip_ablation.ipynb`). El conjunto de datos, de ocho
imágenes de monedas de 512×512 píxeles con sus máscaras binarias, está incluido en el repositorio.

La [memoria](unet_ablation_study_report.pdf) de la práctica, disponible en la raíz del repositorio, recoge el
desarrollo completo del trabajo: la descripción del conjunto de datos y de las métricas de evaluación, la arquitectura
U-Net y el diseño de la simplificación y de la ablación, el protocolo de entrenamiento, los resultados de cada fase con
sus tablas y figuras, la discusión de los resultados, las limitaciones y las conclusiones. Su código fuente en LaTeX y
todas las figuras están en la carpeta [`report/`](report/).

---

## Índice

1. [Estructura del repositorio](#1-estructura-del-repositorio)
2. [Instalación](#2-instalación)
3. [Conjunto de datos](#3-conjunto-de-datos)
4. [Ejecución](#4-ejecución)
5. [Reproducibilidad](#5-reproducibilidad)
6. [Autores](#6-autores)

---

## 1. Estructura del repositorio

```
unet-ablation-study/
├── unet_baseline.ipynb              # Fase 1: U-Net de referencia (c=64), 3 semillas y curva de pérdida
├── unet_channel_reduction.ipynb     # Fase 2: reducción de canales, c = 64, 32, 16, 8, 4, 2, 1
├── unet_skip_ablation.ipynb         # Fase 3: ablación de las conexiones skip con c=64 y c=8
├── unet_ablation_study_report.pdf   # Memoria completa del proyecto
├── u-net-architecture.webp          # Esquema de la arquitectura U-Net
├── train/                           # Imágenes de entrenamiento (money_001–004)
├── test/                            # Imágenes de prueba (money_005–008)
├── labels/                          # Máscaras binarias de las ocho imágenes
├── report/
│   ├── main.tex                     # Código fuente LaTeX de la memoria
│   ├── main.pdf                     # Memoria compilada (igual que unet_ablation_study_report.pdf)
│   └── figures/                     # Figuras de la memoria en PDF y PNG
└── runs/                            # (no versionado) pesos, resultados y figuras de cada ejecución
```

## 2. Instalación

Requisitos: Python 3.10 o superior. Si existe GPU con CUDA, el código la usa automáticamente.

```bash
git clone https://github.com/aa2-javierruano-hugogonzalez/unet-ablation-study.git
cd unet-ablation-study

python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows

pip install torch torchvision numpy pandas matplotlib scipy jupyter
```

Para entrenar en GPU, instala antes PyTorch con soporte CUDA usando el comando que indica
<https://pytorch.org/get-started/locally/>. SciPy solo se usa para la métrica HD95 del estudio de ablación: si no está
instalado, el notebook funciona igual y deja esa métrica como `NaN`.

## 3. Conjunto de datos

Las imágenes y sus máscaras están incluidas en el repositorio, así que no hace falta descargar nada. Son ocho escenas
de monedas de euro sobre mesas de madera, en PNG de 512×512 píxeles, con una partición fija:

```
train/money_001.png … money_004.png    # entrenamiento
test/money_005.png  … money_008.png    # prueba
labels/money_001.png … money_008.png   # máscara binaria de cada imagen (moneda frente a fondo)
```

Los notebooks esperan encontrar las carpetas `train/`, `test/` y `labels/` en el directorio de trabajo. La máscara
original de `money_008` era una copia de la de `money_007` y se corrigió en el commit `06041b1`.

## 4. Ejecución

Los notebooks se ejecutan en orden, desde la raíz del repositorio. En local basta con lanzar Jupyter:

```bash
jupyter notebook
```

Se recomienda ejecutarlos con GPU. Como referencia, en una Tesla T4 de Google Colab el baseline tarda unos
12 minutos, la reducción de canales unos 25 y el estudio de ablación unas 2 horas. En CPU, la configuración con
`c=64` tarda varias horas.

| Notebook | Qué hace | Entrenamientos |
|---|---|---|
| `unet_baseline.ipynb` | Entrena la U-Net de referencia y dibuja su curva de pérdida | 3 (1 configuración × 3 semillas) |
| `unet_channel_reduction.ipynb` | Entrena la U-Net con `c` = 64, 32, 16, 8, 4, 2 y 1 y compara calidad y coste | 21 (7 × 3) |
| `unet_skip_ablation.ipynb` | Elimina las conexiones *skip*: factorial completo con `c=8` y 10 configuraciones con `c=64` | 78 |

### Google Colab

Para `unet_baseline.ipynb` y `unet_channel_reduction.ipynb`:

1. Abre el notebook desde GitHub (*Archivo → Abrir cuaderno → GitHub*) y activa la GPU (*Entorno de ejecución →
   Cambiar tipo de entorno de ejecución → GPU T4*).
2. Sube al panel de archivos un ZIP con las carpetas `train/`, `test/` y `labels/` (`unet_data.zip`).
3. Añade al principio una celda que descomprima los datos y guarde `runs/` en Google Drive, para no perder los
   resultados si la sesión se desconecta:

```python
from google.colab import drive
drive.mount("/content/drive")

!unzip -oq /content/unet_data.zip -d /content
%cd /content

!mkdir -p /content/drive/MyDrive/unet-runs
!ln -sfn /content/drive/MyDrive/unet-runs runs
```

`unet_skip_ablation.ipynb` detecta Colab por sí mismo: monta Google Drive y trabaja en la carpeta
`MyDrive/unet-ablation-study`, que debe contener una copia del repositorio con `train/`, `test/` y `labels/`. La
ruta se cambia en la variable `COLAB_PROJECT_DIR` de su primera celda.

### Resultados de cada ejecución

Cada notebook guarda sus resultados en una carpeta propia dentro de `runs/`:

- `unet_baseline.ipynb` → `runs/<fecha>_baseline/`: un `.pth` por semilla con los pesos, las métricas y el historial
  de pérdida, y la figura `loss_baseline`.
- `unet_channel_reduction.ipynb` → `runs/<fecha>_channel_reduction/`: un `.pth` por configuración y semilla,
  `results.csv`, `loss_history.json`, `summary.csv` y las figuras `dice_vs_params`, `loss_curves` y `predictions`.
- `unet_skip_ablation.ipynb` → `runs/unet_skip_ablation/`: `results.csv`, `loss_history.json`, `run_config.json`,
  `summary.csv`, `paired_deltas.csv`, `factorial_effects_c8.csv`, los pesos de la semilla 0 en `checkpoints/` y las
  figuras `ablation_*`.

Las celdas de entrenamiento crean siempre una carpeta nueva, así que nunca sobrescriben una ejecución anterior. Las
figuras se exportan en PDF y PNG a 300 DPI, tanto en la carpeta de la ejecución como en `report/figures/`.

Las celdas de análisis de los dos primeros notebooks leen una ejecución concreta, la que se usó en la memoria:

- `unet_baseline.ipynb`: variable `LOAD_RUN_DIR` (`runs/20261203_212808_baseline`).
- `unet_channel_reduction.ipynb`: variable `RUN_DIR` (`runs/20261203_203331_channel_reduction`).

Para analizar una ejecución nueva, cambia esas variables por la carpeta creada. En `unet_channel_reduction.ipynb`,
`RUN_DIR = None` usa la ejecución que se acaba de entrenar. Los pesos no están en el repositorio, así que sin
volver a entrenar estas celdas no se pueden ejecutar.

## 5. Reproducibilidad

- Las semillas de `random`, `numpy` y `torch` se fijan en cada entrenamiento, y cada configuración se entrena con las
  semillas 0, 1 y 2. Los resultados se dan como media ± desviación típica entre semillas.
- La partición entrenamiento/prueba es fija y todos los notebooks se evalúan sobre las mismas cuatro imágenes de
  prueba. Con solo cuatro imágenes de entrenamiento no hay conjunto de validación.
- Todos los modelos usan el mismo protocolo: pérdida MSE, Adam (`lr=1e-3`, `weight_decay=1e-5`), lote de 4 y
  200 épocas.
- En GPU, aunque se activa `cudnn.deterministic`, algunas operaciones de CUDA no son deterministas: la misma semilla
  da resultados ligeramente distintos en cada ejecución. Por eso cada estudio compara siempre con la red de referencia
  entrenada en la misma ejecución.
- `unet_skip_ablation.ipynb` se puede interrumpir y reanudar: guarda cada entrenamiento en `results.csv` al terminarlo
  y, al volver a ejecutarse, salta los que ya están hechos. `run_config.json` impide mezclar en la misma carpeta
  ejecuciones con hiperparámetros distintos.

## 6. Autores

- [Javier Ruano Hernández](https://github.com/javierruanohdez)
- [Hugo González Fernández](https://github.com/hugogzfz)

_Aprendizaje Automático II · Curso 2026-27_
