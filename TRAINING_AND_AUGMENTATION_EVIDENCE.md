# SHuBERT: evidencia de entrenamiento y data augmentation

Este documento resume, en formato practico, la evidencia encontrada en el repositorio sobre:

1) como se entreno SHuBERT,
2) que tipo de data augmentation se uso,
3) que cosas no aparecen de forma explicita.

La idea es que cualquier persona pueda abrir este archivo y entender rapidamente el pipeline real de pretraining.

---

## 1. Resumen ejecutivo

- Si hay evidencia clara de pretraining de SHuBERT en este repo.
- El entrenamiento principal esta montado sobre Fairseq + Hydra y se lanza con `train_shubert.sh`.
- El esquema es self-supervised por prediccion de clusters (k-means labels) en 4 streams: face, left hand, right hand, body posture.
- La augmentation principal observada es masking (estilo HuBERT/wav2vec) + random temporal crop en batching.
- No se observa evidencia fuerte de augmentacion visual clasica (flip, color jitter, blur, ruido) dentro del pipeline de SHuBERT pretraining.

---

## 2. Evidencia de como se entreno SHuBERT

### 2.1 Declaracion explicita en README

- El README principal describe SHuBERT como modelo self-supervised y menciona pretraining sobre ~1000 horas de ASL:
  - `README.md:11`
- El README indica directamente el paso de pretraining:
  - `README.md:34`
  - `README.md:36`

### 2.2 Script de entrenamiento distribuido

- El launcher de entrenamiento es SLURM + Fairseq Hydra:
  - `train_shubert.sh:36`
- Usa config de ejemplo SHuBERT:
  - `train_shubert.sh:37`
  - `train_shubert.sh:38`
- Configurado para entrenamiento distribuido (8 tasks/GPU segun setup):
  - `train_shubert.sh:5`
  - `train_shubert.sh:6`
  - `train_shubert.sh:12`

### 2.3 Config de pretraining (Hydra)

La config base encontrada es:

- `fairseq/examples/shubert/config/base_random.yaml`

Puntos clave:

- Task de pretraining:
  - `.../base_random.yaml:17` (`audio_pretraining`)
- Data de entrada y labels k-means por stream:
  - `.../base_random.yaml:18`
  - `.../base_random.yaml:19`
  - `.../base_random.yaml:20`
  - `.../base_random.yaml:21`
  - `.../base_random.yaml:22`
  - `.../base_random.yaml:23`
- Escala de entrenamiento:
  - `.../base_random.yaml:45` (`max_update: 400000`)
  - `.../base_random.yaml:46` (`lr: [0.0005]`)

### 2.4 Task y dataset custom para SHuBERT

El codigo de task/dataset confirma que no es solo config, sino que hay implementacion concreta:

- Task acepta rutas de labels k-means por stream:
  - `fairseq/fairseq/tasks/audio_pretraining.py:99`
- Esas rutas se pasan al dataset:
  - `fairseq/fairseq/tasks/audio_pretraining.py:182`
- Dataset carga labels k-means y los alinea por muestra:
  - `fairseq/fairseq/data/audio/raw_audio_dataset.py:288`
  - `fairseq/fairseq/data/audio/raw_audio_dataset.py:303`
  - `fairseq/fairseq/data/audio/raw_audio_dataset.py:313`

### 2.5 Formato de datos esperado para entrenar

El `FileAudioDataset` espera manifest con 5 columnas:

1. path de feature face
2. path de feature left_hand
3. path de feature right_hand
4. path de feature body_posture
5. length

Evidencia:

- `fairseq/fairseq/data/audio/raw_audio_dataset.py:270`

Esto confirma un entrenamiento multi-stream con features preextraidas, no directamente sobre pixeles.

---

## 3. Pipeline reproducible (de datos crudos a pretraining)

Esta seccion organiza el flujo que aparece distribuido en varios docs/scripts.

### Paso 1: dataset base (YouTube-ASL)

- Documento de preparacion:
  - `DATASETS.md:5`
  - `DATASETS.md:6`
- Descarga de videos:
  - `dataset/download_youtubeasl.sh`
  - `dataset/download_youtubeasl.py`

### Paso 2: recorte en clips temporales

- Scripts:
  - `dataset/clips_youtubeasl.sh`
  - `dataset/clips_youtubeasl.py`

### Paso 3: crop del signer

- Scripts:
  - `dataset/clips_crop.sh`
  - `dataset/clips_bbox.py:140`

Se usa YOLO para detectar personas y recortar la region del signer principal.

### Paso 4: pose estimation

- Script:
  - `dataset/kpe_mediapipe.sh`

### Paso 5: crop de cara y manos

- Scripts:
  - `dataset/crop_face.sh`
  - `dataset/crop_hands.sh`
- Codigo:
  - `dataset/crop_face.py`
  - `dataset/crop_hands.py`

### Paso 6: extraccion de features

- Body:
  - `features/body_features.sh`
  - `features/body_features.py`
- Face y hands con DINOv2 finetuned:
  - `features/face_features.sh`
  - `features/hands_features.sh`
  - `features/dinov2_features.py`

### Paso 7: k-means por stream + labels discretas

- Aprender k-means:
  - `fairseq/examples/shubert/models/simple_kmeans/learn_kmeans.py`
- Generar archivos `.km` por stream:
  - `fairseq/examples/shubert/models/simple_kmeans/dump_km_label.py`

### Paso 8: pretraining SHuBERT

- Launcher:
  - `train_shubert.sh`
- Config:
  - `fairseq/examples/shubert/config/base_random.yaml`

---

## 4. Evidencia de data augmentation

## 4.1 Augmentation principal: masking self-supervised

En config:

- `mask_prob: 0.8` -> `.../base_random.yaml:69`
- `mask_length: 3` -> `.../base_random.yaml:70`
- `mask_strategy: random` -> `.../base_random.yaml:78`

En modelo:

- Se implementan estrategias `channel`, `gloss` y `random`:
  - `fairseq/examples/shubert/models/shubert.py:131`
  - `fairseq/examples/shubert/models/shubert.py:144`
  - `fairseq/examples/shubert/models/shubert.py:167`
- Se usa `compute_mask_indices` para crear mascaras temporales/estructurales.

Interpretacion:

- Esta es la forma principal de corrupcion de entrada para entrenar por prediccion de clusters en posiciones enmascaradas.

## 4.2 Augmentation de secuencia: random temporal crop

En el collater del dataset:

- Se recortan secuencias al `target_size` del batch.
- El inicio del recorte se toma al azar:
  - `fairseq/fairseq/data/audio/raw_audio_dataset.py:93`

Interpretacion:

- Esto introduce variacion temporal (jitter/crop temporal) y tambien controla memoria/batching.

## 4.3 Que NO se observa claramente

No hay evidencia fuerte en el pipeline de pretraining SHuBERT de transformaciones visuales tipicas como:

- random horizontal flip
- color jitter
- gaussian noise
- blur
- random erasing en frames

Lo observado en `dataset/*.py` es principalmente:

- deteccion de persona,
- recortes geometricos,
- resize,
- relleno con frame previo o frame en negro cuando faltan landmarks.

Eso es mas bien preprocesamiento/normalizacion robusta que augmentation visual estocastica clasica.

---

## 5. Notas sobre `shubert_weights` y entrenamiento downstream

En `externals/shubert_weights` hay checkpoints que parecen incluir tambien un modelo de traduccion downstream (ByT5), no solo el pretraining puro de SHuBERT.

Evidencia:

- `models/checkpoint-11625/trainer_state.json` contiene metricas de eval (`sacrebleu`, `wer`) y logs por epochs/steps.
- `models/checkpoint-11625/config.json` define arquitectura `SignLanguageByT5ForConditionalGeneration`.

Interpretacion:

- Ese checkpoint parece corresponder a fine-tuning de traduccion, no al pretraining base de representaciones SHuBERT.

---

## 6. Limitaciones de la auditoria

- No se ejecutaron entrenamientos; la auditoria es de evidencia en codigo/scripts/configs.
- No se pudo inspeccionar internamente `checkpoint_836_400000.pt` (entorno sin `torch` en runtime de inspeccion), por lo que la conclusion se basa en scripts/configs y estructura del repo.
- Aun con esa limitacion, la evidencia de pipeline y entrenamiento es consistente y fuerte.

---

## 7. Comando base de entrenamiento (referencia)

Desde raiz de `shubert_upstream`:

```bash
sbatch train_shubert.sh
```

Este script termina lanzando:

```bash
fairseq-hydra-train \
  --config-dir fairseq/examples/shubert/config \
  --config-name base_random \
  common.user_dir=fairseq/examples/shubert \
  checkpoint.save_dir=<log_dir>/ckpt
```

---

## 8. Ubicacion del archivo

Se guardo este documento en:

- `TRAINING_AND_AUGMENTATION_EVIDENCE.md`

Ruta completa:

- `\\wsl.localhost\Ubuntu-22.04\home\lolo\projects\lsa2es\externals\shubert_upstream\TRAINING_AND_AUGMENTATION_EVIDENCE.md`
