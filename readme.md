# Emotions Detector
## Overview

Project implements facial emotion recognition using a CNN trained on FER2013.
Includes full training pipeline, test evaluation, preprocessing from webcam or video, and live stream emotion prediction.

![Sample Preprocessed Face](image0.png)

## Structure

`scripts/train.py` — trains CNN on FER2013 with augmentation, early stopping, LR scheduler.

`scripts/predict.py` — evaluates model on test set.

`scripts/predict_strong.py` — enhanced evaluation with Monte Carlo dropout and TTA (light/strong).

`scripts/preprocess.py` — reads webcam/video stream, detects and crops faces (48×48 grayscale), saves at least 20 preprocessed frames.

`scripts/predict_live_stream.py` — real-time webcam emotion detection, prints label + probability every second.

`scripts/model_zoo.py` — CNN architecture (4 conv blocks, GAP, dropout, label smoothing).

`scripts/common.py` — constants, utilities, label mapping, data parsing.

## Features

Data augmentation: flip, rotation, zoom, translation, contrast.

Label smoothing and L2 regularization.

Early stopping + LR reduction to avoid overfitting.

TensorBoard monitoring.

Monte Carlo dropout + TTA for robust test evaluation.

Live face detection via OpenCV.

## Setup

1. Create environment
```
conda env create -f environment.yml
conda activate emotions-detector
```

2. Train model
```
python ./scripts/train.py
```

3. Evaluate accuracy
```
python ./scripts/predict.py
```

4. Advanced evaluation (Monte Carlo + TTA)
```
python scripts/predict_strong.py --model results/model/final_emotion_model.keras --tta strong --mc 30 --bs 256
python scripts/predict_strong.py --model results/model/final_emotion_model.keras --tta light --mc 5 --bs 256
```

5. View training logs
```
tensorboard --logdir results/model/logs/
```

6. Preprocess webcam or video stream (face capture)
```
python scripts/preprocess.py --source 0
```

7. Live emotion detection from webcam
```
python scripts/predict_live_stream.py --source 0
python scripts/predict_live_stream.py --source 0 --max_seconds 30
```

## Expected behavior

Model trained on training set only, reaches ≥60% accuracy on test set.

Preprocessing saves ≥20 centered grayscale face images (48×48).

Live stream prints timestamped emotion predictions continuously.