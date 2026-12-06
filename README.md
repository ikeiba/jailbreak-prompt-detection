# Detección de jailbreak prompts

Proyecto de la asignatura *Fundamentos del Procesamiento de Lenguaje Natural* (Universidad de Deusto), Grupo 7: Iker Ibarrola y David Reguera.

El objetivo es detectar si un prompt intenta hacer un *jailbreak* a un modelo de lenguaje, usando solo su texto. Usamos el dataset [In-The-Wild Jailbreak Prompts](https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts) y comparamos modelos shallow, deep y Transformers. Además, ajustamos un modelo de lenguaje para generar prompts de cada clase.

## Estructura

```
notebooks/   Notebooks del proyecto, en el orden en que se ejecutan
src/         Funciones reutilizadas por los notebooks (limpieza, representaciones y modelos)
outputs/generation/generations/   Prompts generados en la parte de generación
```

## Notebooks

| Notebook | Contenido |
|---|---|
| `01_exploracion_y_limpieza` | Carga del dataset, duplicados, casi duplicados, sets de train/validation/test, limpieza y filtro de idioma |
| `02_tokenizacion_y_representaciones` | Tokenización, Bag of Words y TF-IDF |
| `03_embeddings` | Word2Vec de Google News, Word2Vec adaptado al dominio y ELMo |
| `04_shallow_models` | LinearSVC y XGBoost sobre BoW y TF-IDF |
| `05_elmo_precompute` | Cálculo de los vectores de ELMo que usa el encoder |
| `06_deep_cnn` | CNN de una y dos capas |
| `06_deep_encoder` | Encoder GRU bidireccional con atención |
| `07_classification_transformers` | Clasificación con DistilBERT |
| `07_generation_transformers` | Generación de prompts con Qwen3.5 y LoRA |

## Cómo ejecutarlo

1. Instalar las dependencias con [uv](https://docs.astral.sh/uv/) (Python 3.12 o superior):

   ```
   uv sync
   ```

2. Ejecutar los notebooks en orden. El notebook `01` descarga el dataset de Hugging Face y guarda las particiones en `data/`, que usan los siguientes.

Los notebooks `06_deep_cnn` y los dos `07` están preparados para ejecutarse en Google Colab con GPU.
