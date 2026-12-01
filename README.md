# LCA_CBTL_TB_Detection
LCA_CBTL_TB_Detection

## Overview
Lung-Contextualized Attention and Class-Balanced Transfer Learning (LCA-CBTL) for Tuberculosis Detection
Purpose: reproducible binary chest-radiograph classification (Normal vs TB) with lung-region context, attention, class-balanced loss, transfer learning, patient/group-aware splitting where metadata permits, and model comparison.

## The proposed novelty:
1.	Lung-Contextualized Attention (LCA) – focus feature learning on lung regions rather than irrelevant background anatomy.
2.	Multi-Scale Lung Attention – capture features at different spatial scales, potentially helping with diverse TB manifestations.
3.	Channel + Spatial + Lung Context Modeling – combine complementary attention signals.
4.	Class-Balanced Transfer Learning (CB-TL) – use class-balanced sampling and a class-aware loss during transfer learning.
5.	Fine-tuning – adapt pretrained backbone weights to the chest X-ray task.

## Install dependencies
````bash
%pip -q install tensorflow scikit-learn pandas numpy matplotlib seaborn pillow
````

## Imports and reproducibility
````bash
import os, random, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve)

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))
````

 ## Dataset configuration 
 ````bash
from google.colab import drive
drive.mount('/content/drive')
````

````bash
#Zip Download
import requests
from pathlib import Path

zip_path = Path('/content/ChinaSet_AllFiles.zip')

url = "https://openi.nlm.nih.gov/imgs/collections/ChinaSet_AllFiles.zip"

response = requests.get(url)
response.raise_for_status()

zip_path.write_bytes(response.content)

print("ZIP downloaded:", zip_path.exists())
print("File size:", round(zip_path.stat().st_size / (1024*1024), 2), "MB")
````

````bash
#Current Working Directory
import os

print("Current working directory:")
print(os.getcwd())

print("\nFiles and folders:")
print(os.listdir("."))
````
