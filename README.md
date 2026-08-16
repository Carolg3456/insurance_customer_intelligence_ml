<a id="english-version"></a>

# Insurance Customer Intelligence with Machine Learning

[English](#english-version) | [Español](#spanish-version)

## Overview

This analysis evaluates how machine learning and linear algebra can support customer intelligence in the insurance industry. It focuses on customer similarity, insurance benefit prediction, benefit estimation, and the reversible obfuscation of personal information.

The objective is to transform customer data into actionable insights for segmentation, service personalization, operational planning, and responsible data management.

## Business Context

Sure Tomorrow, an insurance company, seeks to strengthen its use of customer information through four analytical applications:

1. Identify customers with similar profiles.
2. Predict whether a customer is likely to receive an insurance benefit.
3. Estimate the number of benefits a customer may receive.
4. Protect personal information through data obfuscation without reducing model performance.

## Data

The dataset contains 5,000 customer records and the following variables:

| Variable             | Description                                      |
| -------------------- | ------------------------------------------------ |
| `gender`             | Customer gender represented as a binary variable |
| `age`                | Customer age                                     |
| `income`             | Customer income                                  |
| `family_members`     | Number of family members                         |
| `insurance_benefits` | Number of insurance benefits received            |

The dataset is not included in this repository. The notebook uses the following relative path:

`../../1data_local/data_insurance_customer_intelligence_ml/insurance_us.csv`

## Analytical Approach

### 1. Customer Similarity

A nearest-neighbors approach was implemented to identify customers with similar characteristics.

The analysis compares:

* Euclidean and Manhattan distances.
* Original and scaled customer features.
* The effect of income on distance-based models.

### 2. Insurance Benefit Classification

A binary target was created to identify whether a customer received at least one insurance benefit.

The k-nearest neighbors classifier was evaluated:

* With and without feature scaling.
* For values of `k` from 1 to 10.
* Against a random baseline model.
* Using F1-score due to class imbalance.

### 3. Insurance Benefit Estimation

A custom linear regression model was implemented using the analytical least-squares solution.

Performance was evaluated using:

* Root Mean Squared Error (RMSE).
* Coefficient of determination (R²).
* Original and scaled features.

### 4. Personal Data Obfuscation

Customer characteristics were transformed using an invertible matrix:

[
X' = XP
]

The analysis verifies that:

* The original information can be recovered when the inverse matrix is available.
* Linear regression predictions remain unchanged.
* Model quality is preserved after the transformation.

## Key Results

| Analytical Area     |                                Result | Business Implication                                        |
| ------------------- | ------------------------------------: | ----------------------------------------------------------- |
| Class distribution  | 11.28% of customers received benefits | F1-score is more appropriate than accuracy                  |
| Random baseline     |                     Maximum F1 ≈ 0.20 | Establishes a minimum performance reference                 |
| kNN without scaling |                        Best F1 = 0.60 | Income dominates the distance calculation                   |
| kNN with scaling    |               Best F1 = 0.94 at `k=3` | Scaling substantially improves customer classification      |
| Linear regression   |                           RMSE ≈ 0.34 | Predictions deviate by approximately 0.34 benefits          |
| Linear regression   |                             R² ≈ 0.43 | The model explains approximately 43% of outcome variability |
| Data obfuscation    |                      Same RMSE and R² | The transformation preserves predictive performance         |

## Business Value

The findings demonstrate how insurance companies can use customer information to:

* Improve customer segmentation.
* Identify profiles with similar characteristics.
* Anticipate insurance benefit requirements.
* Support more personalized service strategies.
* Reduce the direct exposure of personal variables during analytical processing.

## Limitations

* Results are based on a single train-test split.
* Additional validation would be required before operational implementation.
* The obfuscation method is reversible when the transformation matrix is known and should not be considered a substitute for encryption.
* Further variables may be needed to explain a greater proportion of insurance benefit behavior.

## Technologies

* Python
* Pandas
* NumPy
* Seaborn
* Scikit-learn
* Jupyter Notebook
* Machine Learning
* Linear Algebra

## Repository Structure

```text
insurance_customer_intelligence_ml/
│
├── insurance_customer_intelligence_modeling.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

The `.gitignore` file prevents local datasets, temporary files, notebook checkpoints, and environment files from being uploaded to GitHub.

## How to Run

Clone the repository:

```bash
git clone https://github.com/Carolg3456/insurance_customer_intelligence_ml.git
```

Open the repository directory:

```bash
cd insurance_customer_intelligence_ml
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset in the expected local directory or update the relative path according to your folder structure. Then open and run:

`insurance_customer_intelligence_modeling.ipynb`

## Author

**Carolina Caycho**

[GitHub profile](https://github.com/Carolg3456)

[Go to Spanish version](#spanish-version)

---

<a id="spanish-version"></a>

# Inteligencia de clientes de seguros con Machine Learning

[English](#english-version) | [Español](#spanish-version)

## Descripción general

Este análisis evalúa cómo el aprendizaje automático y el álgebra lineal pueden fortalecer la inteligencia de clientes en el sector asegurador. Se abordan la similitud entre clientes, la predicción y estimación de prestaciones, y la ofuscación reversible de información personal.

El objetivo es convertir los datos de clientes en información útil para la segmentación, personalización del servicio, planificación operativa y gestión responsable de datos.

## Contexto de negocio

Sure Tomorrow, una compañía de seguros, busca fortalecer el aprovechamiento de la información de sus clientes mediante cuatro aplicaciones analíticas:

1. Identificar clientes con perfiles similares.
2. Predecir si un cliente podría recibir una prestación del seguro.
3. Estimar la cantidad de prestaciones que podría recibir.
4. Proteger la información personal mediante ofuscación sin reducir el desempeño del modelo.

## Datos

El conjunto de datos contiene 5,000 registros de clientes y las siguientes variables:

| Variable             | Descripción                                           |
| -------------------- | ----------------------------------------------------- |
| `gender`             | Género del cliente representado como variable binaria |
| `age`                | Edad del cliente                                      |
| `income`             | Ingresos del cliente                                  |
| `family_members`     | Número de familiares                                  |
| `insurance_benefits` | Cantidad de prestaciones del seguro recibidas         |

El dataset no está incluido en este repositorio. El notebook utiliza la siguiente ruta relativa:

`../../1data_local/data_insurance_customer_intelligence_ml/insurance_us.csv`

## Enfoque analítico

### 1. Similitud entre clientes

Se implementó un método de vecinos más cercanos para identificar clientes con características similares.

El análisis compara:

* Distancias euclidiana y Manhattan.
* Características originales y escaladas.
* El efecto de los ingresos sobre los modelos basados en distancias.

### 2. Clasificación de prestaciones

Se creó una variable binaria para identificar si un cliente recibió al menos una prestación del seguro.

El clasificador k-nearest neighbors se evaluó:

* Con y sin escalado de características.
* Para valores de `k` entre 1 y 10.
* Frente a un modelo aleatorio de referencia.
* Mediante F1-score debido al desequilibrio de clases.

### 3. Estimación de prestaciones

Se implementó un modelo propio de regresión lineal mediante la solución analítica de mínimos cuadrados.

El desempeño se evaluó utilizando:

* Raíz del error cuadrático medio (RMSE).
* Coeficiente de determinación (R²).
* Características originales y escaladas.

### 4. Ofuscación de datos personales

Las características de los clientes se transformaron utilizando una matriz invertible:

[
X' = XP
]

El análisis comprueba que:

* La información original puede recuperarse cuando se dispone de la matriz inversa.
* Las predicciones de la regresión lineal permanecen sin cambios.
* La calidad del modelo se conserva después de la transformación.

## Resultados principales

| Área analítica         |                                   Resultado | Implicación para el negocio                                   |
| ---------------------- | ------------------------------------------: | ------------------------------------------------------------- |
| Distribución de clases | 11.28% de los clientes recibió prestaciones | F1-score resulta más adecuado que la exactitud                |
| Modelo aleatorio       |                            F1 máximo ≈ 0.20 | Establece una referencia mínima de desempeño                  |
| kNN sin escalado       |                             Mejor F1 = 0.60 | Los ingresos dominan el cálculo de distancias                 |
| kNN con escalado       |                   Mejor F1 = 0.94 con `k=3` | El escalado mejora considerablemente la clasificación         |
| Regresión lineal       |                                 RMSE ≈ 0.34 | Las predicciones se desvían aproximadamente 0.34 prestaciones |
| Regresión lineal       |                                   R² ≈ 0.43 | El modelo explica aproximadamente el 43% de la variabilidad   |
| Ofuscación de datos    |                            Mismos RMSE y R² | La transformación conserva la capacidad predictiva            |

## Valor para el negocio

Los resultados demuestran cómo una compañía de seguros puede utilizar la información de sus clientes para:

* Mejorar la segmentación.
* Identificar perfiles con características similares.
* Anticipar posibles necesidades de prestaciones.
* Respaldar estrategias de atención más personalizadas.
* Reducir la exposición directa de variables personales durante el procesamiento analítico.

## Limitaciones

* Los resultados se basan en una única división de entrenamiento y prueba.
* Se requiere validación adicional antes de una implementación operativa.
* La ofuscación es reversible cuando se conoce la matriz de transformación y no debe considerarse un sustituto del cifrado.
* Podrían requerirse variables adicionales para explicar una mayor proporción del comportamiento de las prestaciones.

## Tecnologías

* Python
* Pandas
* NumPy
* Seaborn
* Scikit-learn
* Jupyter Notebook
* Machine Learning
* Álgebra lineal

## Estructura del repositorio

```text
insurance_customer_intelligence_ml/
│
├── insurance_customer_intelligence_modeling.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

El archivo `.gitignore` evita que datasets locales, archivos temporales, puntos de control del notebook y archivos del entorno se publiquen en GitHub.

## Ejecución

Clona el repositorio:

```bash
git clone https://github.com/Carolg3456/insurance_customer_intelligence_ml.git
```

Accede al directorio:

```bash
cd insurance_customer_intelligence_ml
```

Instala las dependencias:

```bash
pip install -r requirements.txt
```

Coloca el dataset en el directorio local esperado o actualiza la ruta relativa de acuerdo con la estructura de tus carpetas. Después abre y ejecuta:

`insurance_customer_intelligence_modeling.ipynb`

## Autora

**Carolina Caycho**

[Perfil de GitHub](https://github.com/Carolg3456)

[Go to English version](#english-version)
