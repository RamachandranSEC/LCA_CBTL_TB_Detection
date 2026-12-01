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

````bash
import os

for root, dirs, files in os.walk("/"):
    if "chest_xray" in dirs:
        print(os.path.join(root, "chest_xray"))
        break
````

````bash
import zipfile

zip_path = "/content/ChinaSet_AllFiles.zip"

with zipfile.ZipFile(zip_path, "r") as zip_ref:
    files = zip_ref.namelist()

    print("Total files:", len(files))

    for file in files[:30]:
        print(file)
````

````bash
import zipfile
import os

zip_path = "/content/ChinaSet_AllFiles.zip"
extract_path = "/content/ChinaSet_AllFiles"

with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(extract_path)

print("Dataset extracted successfully!")
````

## Locate the images
````bash
for p in extract_path.rglob("*"):
    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        print(p)
````

````bash
import os

for root, dirs, files in os.walk("/content/ChinaSet_AllFiles"):
    image_files = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    if image_files:
        print("Image folder:", root)
        print("Number of images:", len(image_files))
````
````bash
# Class distribution
import os
import pandas as pd

IMG_DIR = "/content/ChinaSet_AllFiles/ChinaSet_AllFiles/CXR_png"

image_paths = []
labels = []

for filename in os.listdir(IMG_DIR):

    if filename.lower().endswith(".png"):

        label = int(filename.split("_")[-1].split(".")[0])

        image_paths.append(os.path.join(IMG_DIR, filename))
        labels.append(label)

df = pd.DataFrame({
    "path": image_paths,
    "label": labels
})

print("Total images:", len(df))
print("\nClass distribution:")
print(df["label"].value_counts().sort_index())
````

````bash
import os

IMG_DIR = "/content/ChinaSet_AllFiles/ChinaSet_AllFiles/CXR_png"

images = [
    f for f in os.listdir(IMG_DIR)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]

print("Total images:", len(images))
print("\nFirst 20 images:")

for img in images[:20]:
    print(img)
````

````bash
ROOT_DIR = "/content/ChinaSet_AllFiles/ChinaSet_AllFiles"

for root, dirs, files in os.walk(ROOT_DIR):
    for f in files:
        if f.lower().endswith((".txt", ".csv", ".xml")):
            print(os.path.join(root, f))
````

## Create the DataFrame
````bash
import pandas as pd

data = []

for img in images:
    if img.stem.endswith("_0"):
        label = 0  # Normal
    elif img.stem.endswith("_1"):
        label = 1  # Tuberculosis
    else:
        continue

    data.append({
        "path": str(img),
        "label": label
    })

df = pd.DataFrame(data)

print("DataFrame created:", not df.empty)
print("Total images:", len(df))
print(df["label"].value_counts())
print(df.head())
````

## Split data
````bash
from sklearn.model_selection import train_test_split

SEED = 42

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=SEED,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["label"]
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))
````
## Image preprocessing
````bash
import tensorflow as tf
import numpy as np

IMG_SIZE = 224
BATCH_SIZE = 16
AUTOTUNE = tf.data.AUTOTUNE

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_png(image, channels=3)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32) / 255.0

    return image, tf.cast(label, tf.float32)

def create_dataset(dataframe, training=False):
    paths = dataframe["path"].values
    labels = dataframe["label"].values

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)

    if training:
        ds = ds.shuffle(len(dataframe), seed=42)

    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df)
test_ds = create_dataset(test_df)

print("Image preprocessing completed!")
````
````bash
#Display Image
import matplotlib.pyplot as plt

images, labels = next(iter(train_ds))

plt.figure(figsize=(5, 5))
plt.imshow(images[0].numpy())
plt.title("TB" if labels[0].numpy() == 1 else "Normal")
plt.axis("off")
plt.show()
````
## Model blocks: channel + spatial attention and context gate
````bash
from tensorflow.keras import layers as L

@tf.keras.utils.register_keras_serializable(package="LCACBTL")
class ChannelSpatialAttention(L.Layer):
    def __init__(self, reduction=16, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction
    def build(self, input_shape):
        ch = int(input_shape[-1])
        self.fc1 = L.Dense(max(ch // self.reduction, 8), activation="relu")
        self.fc2 = L.Dense(ch, activation="sigmoid")
        self.spatial = L.Conv2D(1, 7, padding="same", activation="sigmoid")
        super().build(input_shape)
    def call(self, x):
        avg = tf.reduce_mean(x, axis=[1,2])
        mx = tf.reduce_max(x, axis=[1,2])
        scale = self.fc2(self.fc1(avg)) + self.fc2(self.fc1(mx))
        scale = tf.nn.sigmoid(scale)[:, None, None, :]
        x = x * scale
        avg_map = tf.reduce_mean(x, axis=-1, keepdims=True)
        max_map = tf.reduce_max(x, axis=-1, keepdims=True)
        spatial = self.spatial(tf.concat([avg_map, max_map], axis=-1))
        return x * spatial
    def get_config(self):
        return {**super().get_config(), "reduction": self.reduction}

@tf.keras.utils.register_keras_serializable(package="LCACBTL")
class GateWeight(L.Layer):
    def __init__(self, index, **kwargs):
        super().__init__(**kwargs)
        self.index = index
    def call(self, x):
        return x[:, self.index:self.index+1]
    def get_config(self):
        return {**super().get_config(), "index": self.index}

@tf.keras.utils.register_keras_serializable(package="LCACBTL")
class DenseNetPreprocess(L.Layer):
    def call(self, x):
        return tf.keras.applications.densenet.preprocess_input(x)
    def get_config(self):
        return super().get_config()

def build_model(attention=True, dual_view=True, train_backbone=False):
    full_in = L.Input((IMG_SIZE, IMG_SIZE, 3), name="full_radiograph")
    roi_in = L.Input((IMG_SIZE, IMG_SIZE, 3), name="context_roi")
    base = tf.keras.applications.DenseNet121(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base.trainable = train_backbone
    for layer in base.layers:
        if isinstance(layer, L.BatchNormalization):
            layer.trainable = False

    prep = DenseNetPreprocess()
    def encode(inp, name):
        z = prep(inp)
        fmap = base(z, training=False)
        if attention:
            fmap = ChannelSpatialAttention(name=f"{name}_attention")(fmap)
        return L.GlobalAveragePooling2D(name=f"{name}_gap")(fmap)

    f_full = encode(full_in, "full")
    if dual_view:
        f_roi = encode(roi_in, "roi")
        joined = L.Concatenate()([f_full, f_roi])
        gate = L.Dense(2, activation="softmax", name="context_gate")(joined)
        g1 = GateWeight(0, name="full_view_gate_weight")(gate)
        g2 = GateWeight(1, name="roi_view_gate_weight")(gate)
        fused = L.Add()([L.Multiply()([f_full, g1]), L.Multiply()([f_roi, g2])])
    else:
        fused = f_full
    x = L.Dropout(0.45)(fused)
    x = L.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = L.BatchNormalization()(x)
    x = L.Dropout(0.35)(x)
    out = L.Dense(1, activation="sigmoid", name="tb_probability")(x)
    return tf.keras.Model([full_in, roi_in], out)

model = build_model(attention=True, dual_view=True, train_backbone=False)
model.summary()
````
````bash
from sklearn.model_selection import train_test_split

SEED = 42

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=SEED,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["label"]
)

print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nTraining distribution:")
print(train_df.label.value_counts())

print("\nValidation distribution:")
print(val_df.label.value_counts())

print("\nTesting distribution:")
print(test_df.label.value_counts())
````
````bash
##Model compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
)

print("LCA-CBTL model compiled successfully!")
````
## class-balanced focal loss
````bash
import tensorflow as tf

def class_balanced_focal_loss(beta=0.99, gamma=2.0):
    counts = tf.constant([326.0, 336.0])

    effective_num = 1.0 - tf.pow(beta, counts)

    weights = (1.0 - beta) / effective_num
    weights = weights / tf.reduce_sum(weights) * 2.0

    def loss(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.reshape(y_pred, [-1])
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        p_t = tf.where(
            tf.equal(y_true, 1),
            y_pred,
            1.0 - y_pred
        )

        alpha_t = tf.gather(weights, y_true)

        focal = -alpha_t * tf.pow(1.0 - p_t, gamma) * tf.math.log(p_t)

        return tf.reduce_mean(focal)

    return loss

cb_focal_loss = class_balanced_focal_loss()
print("Class-balanced focal loss created!")
````
````bash
EPOCHS_HEAD = 30

history_head = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD
)
````
#Dataset created
````bash
train_ds = make_ds(train_df, training=True)
val_ds = make_ds(val_df)
test_ds = make_ds(test_df)

print("Training dataset created!")
print("Validation dataset created!")
print("Testing dataset created!")
````
## Compile with the proposed loss
````bash
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=cb_focal_loss,
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc")
    ]
)
print("LCA-CBTL compiled with class-balanced focal loss!")
````
# Calculate class weight from training data only
````bash
import tensorflow as tf
n0 = int((train_df.label == 0).sum())
n1 = int((train_df.label == 1).sum())

alpha_pos = n0 / max(n0 + n1, 1)

print("Alpha positive:", alpha_pos)


@tf.keras.utils.register_keras_serializable(package="LCACBTL")
class BinaryFocalLoss(tf.keras.losses.Loss):

    def __init__(self, alpha=0.5, gamma=2.0,
                 name="binary_focal_loss"):

        super().__init__(name=name)
        self.alpha = alpha
        self.gamma = gamma

    def call(self, y_true, y_pred):

        y_true = tf.cast(
            tf.reshape(y_true, [-1, 1]), tf.float32
        )

        p = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        pt = y_true * p + (1 - y_true) * (1 - p)

        a = y_true * self.alpha + (1 - y_true) * (1 - self.alpha)

        loss = -a * tf.pow(1 - pt, self.gamma) * (
            y_true * tf.math.log(p) +
            (1 - y_true) * tf.math.log(1 - p)
        )

        return tf.reduce_mean(loss)

    def get_config(self):

        config = super().get_config()

        config.update({
            "alpha": self.alpha,
            "gamma": self.gamma
        })

        return config
````

## Class-balanced focal loss and callbacks
````bash
import tensorflow as tf

def class_balanced_focal_loss(beta=0.99, gamma=2.0):
    counts = tf.constant([326.0, 336.0])

    effective_num = 1.0 - tf.pow(beta, counts)

    weights = (1.0 - beta) / effective_num
    weights = weights / tf.reduce_sum(weights) * 2.0

    def loss(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.reshape(y_pred, [-1])
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        p_t = tf.where(
            tf.equal(y_true, 1),
            y_pred,
            1.0 - y_pred
        )

        alpha_t = tf.gather(weights, y_true)

        focal = -alpha_t * tf.pow(1.0 - p_t, gamma) * tf.math.log(p_t)

        return tf.reduce_mean(focal)

    return loss

cb_focal_loss = class_balanced_focal_loss()
print("Class-balanced focal loss created!")
````

## Estimate alpha from training split only
````bash
n0 = int((train_df.label == 0).sum())
n1 = int((train_df.label == 1).sum())
alpha_pos = n0 / max(n0+n1, 1)

@tf.keras.utils.register_keras_serializable(package="LCACBTL")
class BinaryFocalLoss(tf.keras.losses.Loss):
    def __init__(self, alpha=0.5, gamma=2.0, name="binary_focal_loss"):
        super().__init__(name=name)
        self.alpha, self.gamma = alpha, gamma
    def call(self, y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1,1]), tf.float32)
        p = tf.clip_by_value(y_pred, 1e-7, 1.-1e-7)
        pt = y_true*p + (1-y_true)*(1-p)
        a = y_true*self.alpha + (1-y_true)*(1-self.alpha)
        return tf.reduce_mean(-a * tf.pow(1-pt, self.gamma) *
                              (y_true*tf.math.log(p)+(1-y_true)*tf.math.log(1-p)))
    def get_config(self):
        return {**super().get_config(), "alpha": self.alpha, "gamma": self.gamma}

def compile_model(m, lr):
    m.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=BinaryFocalLoss(alpha=alpha_pos, gamma=2.0),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc"),
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")]
    )

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "best_lca_cbtl.keras", monitor="val_auc", mode="max",
        save_best_only=True, verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=4,
        restore_best_weights=True, verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=1
    )
]
compile_model(model, 2e-4)
````
## Compiler metrics
````bash
test_results = model.evaluate(test_ds, verbose=1)

for name, value in zip(model.metrics_names, test_results):
    print(f"{name}: {value:.4f}")
````

````bash
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

y_true = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

y_prob = model.predict(test_ds).ravel()
y_pred = (y_prob >= 0.5).astype(int)

cm = confusion_matrix(y_true, y_pred)

print("Confusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_true, y_pred))
````

## Train the classification head
````bash
EPOCHS_HEAD = 30

history_head = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD
)
````

## fine-tune last DenseNet blocks
````bash
# Find the shared DenseNet backbone by layer name
backbone = next(layer for layer in model.layers
                if isinstance(layer, tf.keras.Model) and "densenet" in layer.name.lower())
backbone.trainable = True
for layer in backbone.layers[:-60]:
    layer.trainable = False
for layer in backbone.layers:
    if isinstance(layer, L.BatchNormalization):
        layer.trainable = False

compile_model(model, 1e-5)
history_fine = model.fit(
    train_ds, validation_data=val_ds, epochs=EPOCHS_FINE,
    callbacks=callbacks, verbose=1
)
````
## Load best checkpoint safely
````bash
best_path = "best_lca_cbtl.keras"
if os.path.exists(best_path):
    model = tf.keras.models.load_model(best_path, compile=False)
    compile_model(model, 1e-5)
    print("Best checkpoint loaded:", best_path)
else:
    print("Checkpoint not found; using current in-memory model.")
  ````
## Test evaluation
````bash
y_true = np.concatenate([y.numpy().reshape(-1) for _, y in test_ds]).astype(int)
y_prob = model.predict(test_ds, verbose=1).reshape(-1)
THRESHOLD = 0.5
y_pred = (y_prob >= THRESHOLD).astype(int)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
specificity = tn / max(tn+fp, 1)
results = {
    "accuracy": accuracy_score(y_true, y_pred),
    "precision": precision_score(y_true, y_pred, zero_division=0),
    "sensitivity_recall": recall_score(y_true, y_pred, zero_division=0),
    "specificity": specificity,
    "f1": f1_score(y_true, y_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true))==2 else np.nan,
    "pr_auc": average_precision_score(y_true, y_prob) if len(np.unique(y_true))==2 else np.nan,
    "tn": tn, "fp": fp, "fn": fn, "tp": tp
}
display(pd.DataFrame([results]).T.rename(columns={0:"Test result"}))
print(classification_report(y_true, y_pred, target_names=["Normal","TB"], zero_division=0))
````
## Confusion matrix
````bash
fig, ax = plt.subplots(1, 2, figsize=(11,4))
sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal","TB"], yticklabels=["Normal","TB"], ax=ax[0])
ax[0].set_title("Confusion matrix"); ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("True")
if len(np.unique(y_true)) == 2:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ax[1].plot(fpr, tpr, label=f"AUC={results['roc_auc']:.3f}")
    ax[1].plot([0,1],[0,1],"--")
    ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate")
    ax[1].set_title("ROC curve"); ax[1].legend()
plt.tight_layout(); plt.show()

if len(np.unique(y_true)) == 2:
    pr, rc, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(figsize=(5,4)); plt.plot(rc, pr)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision–Recall curve")
    plt.grid(True); plt.show()
 ````
## Threshold optimization
````bash
import matplotlib.pyplot as plt

plt.figure(figsize=(9, 5))

plt.plot(
    results_df["Threshold"],
    results_df["Accuracy"],
    label="Accuracy"
)

plt.plot(
    results_df["Threshold"],
    results_df["Precision"],
    label="Precision"
)

plt.plot(
    results_df["Threshold"],
    results_df["Recall"],
    label="Recall"
)

plt.plot(
    results_df["Threshold"],
    results_df["F1"],
    label="F1-score"
)

plt.axvline(
    BEST_THRESHOLD,
    linestyle="--",
    label=f"Best threshold = {BEST_THRESHOLD:.2f}"
)

plt.xlabel("Decision Threshold")
plt.ylabel("Score")
plt.title("Threshold Optimization")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
````

## Accuracy and ROC-Accuracy
````bash
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["auc"], label="Training")
plt.plot(history.history["val_auc"], label="Validation")
plt.title("ROC-AUC")
plt.xlabel("Epoch")
plt.legend()

plt.tight_layout()
plt.show()
````

## Report
````bash
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

y_true = np.concatenate([
    labels.numpy().reshape(-1)
    for images, labels in test_ds
])

y_prob = model.predict(test_ds).ravel()
y_pred = (y_prob >= 0.5).astype(int)

cm = confusion_matrix(y_true, y_pred)

tn, fp, fn, tp = cm.ravel()

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
sensitivity = recall_score(y_true, y_pred)
specificity = tn / (tn + fp)
f1 = f1_score(y_true, y_pred)
auc = roc_auc_score(y_true, y_prob)

print("Confusion Matrix:\n", cm)
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")

print("Sensitivity:", round(sensitivity * 100, 2), "%")
print("Specificity:", round(specificity * 100, 2), "%")
print("F1-score:", round(f1 * 100, 2), "%")
print("AUC:", round(auc, 4))
````
## Save model and test predictions
````bash
model.save("lca_cbtl_final.keras")
pd.DataFrame({"y_true": y_true, "probability_TB": y_prob, "predicted": y_pred}).to_csv(
    "lca_cbtl_test_predictions.csv", index=False
)
with open("lca_cbtl_test_metrics.json","w") as f:
    json.dump({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
               for k,v in results.items()}, f, indent=2)
print("Saved model, predictions, and metrics.")
````

