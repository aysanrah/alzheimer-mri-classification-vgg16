"""
پروژه: طبقه‌بندی مراحل آلزایمر بر اساس تصاویر MRI (دیتاست OASIS)
معماری: Transfer Learning با VGG16 (وزن‌های از پیش‌آموزش‌دیده‌ی ImageNet)

چرا این‌بار Transfer Learning منطقی‌ست (برخلاف پروژه‌ی قبلی روی ABIDE):
اینجا با تصاویر واقعی MRI کار می‌کنیم، نه ماتریس همبستگی انتزاعی. لبه‌ها،
بافت‌ها و الگوهای بصری‌ای که VGG16 از میلیون‌ها عکس واقعی یاد گرفته
(تشخیص لبه، تضاد، بافت) به درد تشخیص الگوهای بصری در MRI هم می‌خورد.

⚠️ این پروژه یک تمرین پژوهشی/آموزشی روی داده‌ی عمومی است، نه ابزار
   تشخیص بالینی. تشخیص آلزایمر واقعی نیازمند ارزیابی جامع بالینی است.

دیتاست: OASIS Alzheimer's Detection (Kaggle: ninadaithal/imagesoasis)
        ۴ کلاس: Non Demented, Very Mild Dementia, Mild Dementia, Moderate Dementia

نصب پیش‌نیازها:
    pip install tensorflow scikit-learn matplotlib numpy kagglehub

نحوه‌ی احراز هویت Kaggle (فقط یک‌بار لازم است):
    ۱. یک حساب در kaggle.com بساز (اگر نداری)
    ۲. برو به Settings -> API -> Create New Token
       (یک فایل kaggle.json دانلود می‌شود)
    ۳. این فایل را در مسیر ~/.kaggle/kaggle.json (لینوکس/مک) یا
       C:\\Users\\<username>\\.kaggle\\kaggle.json (ویندوز) قرار بده
    اگر روی Google Colab اجرا می‌کنی، این بخش را با آپلود دستی فایل
    kaggle.json در ابتدای نوت‌بوک انجام بده (توضیح در README).
"""

import numpy as np
import matplotlib.pyplot as plt
import kagglehub

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# ۱. دانلود دیتاست
# ============================================================
print("در حال دانلود دیتاست OASIS از Kaggle...")
dataset_path = kagglehub.dataset_download("ninadaithal/imagesoasis")
print("مسیر دیتاست:", dataset_path)
# نکته: ساختار پوشه‌ها معمولاً به‌صورت زیرپوشه برای هر کلاس است.
# اگر مسیر دقیق فرق داشت، با print(os.listdir(dataset_path)) بررسی کن.

IMG_SIZE = (128, 128)
BATCH_SIZE = 32


# ============================================================
# ۲. بارگذاری داده با keras.utils.image_dataset_from_directory
# ============================================================
train_ds = keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",  # چون چند کلاسه است (نه دودویی)
)

val_ds = keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("کلاس‌ها:", class_names)

# جداسازی بخشی از داده‌ی اعتبارسنجی به‌عنوان داده‌ی تست نهایی
val_batches = tf.data.experimental.cardinality(val_ds)
test_ds = val_ds.take(val_batches // 2)
val_ds = val_ds.skip(val_batches // 2)

# پیش‌پردازش مخصوص VGG16 (نرمالایز کردن مطابق چیزی که VGG16 روی آن آموزش دیده)
train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y))
val_ds = val_ds.map(lambda x, y: (preprocess_input(x), y))
test_ds = test_ds.map(lambda x, y: (preprocess_input(x), y))

# کش کردن و پیش‌واکشی برای سرعت بیشتر
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)


# ============================================================
# ۳. ساخت مدل با Transfer Learning (VGG16)
# ============================================================
base_model = VGG16(
    weights="imagenet",
    include_top=False,           # لایه‌های Dense اصلی VGG16 را کنار می‌گذاریم
    input_shape=(*IMG_SIZE, 3),
)
base_model.trainable = False     # مرحله‌ی اول: لایه‌های پایه را منجمد نگه می‌داریم

inputs = keras.Input(shape=(*IMG_SIZE, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.summary()


# ============================================================
# ۴. مرحله‌ی اول آموزش: فقط لایه‌های جدید (Feature Extraction)
# ============================================================
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)

print("\n=== مرحله ۱: آموزش فقط لایه‌های جدید (base_model منجمد) ===")
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=[early_stop],
)


# ============================================================
# ۵. مرحله‌ی دوم: Fine-tuning (باز کردن چند لایه‌ی آخر VGG16)
# ============================================================
base_model.trainable = True
# فقط بلوک آخر VGG16 را قابل‌آموزش می‌کنیم، بقیه منجمد می‌ماند
for layer in base_model.layers[:-4]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),  # نرخ یادگیری بسیار کوچک‌تر
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

print("\n=== مرحله ۲: Fine-tuning چند لایه‌ی آخر VGG16 ===")
history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=[early_stop],
)


# ============================================================
# ۶. ارزیابی نهایی روی داده‌ی تست
# ============================================================
test_loss, test_acc = model.evaluate(test_ds)
print(f"\nدقت نهایی روی داده‌ی تست: {test_acc:.4f}")

y_true, y_pred = [], []
for images, labels_batch in test_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels_batch.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

print("\nگزارش کامل طبقه‌بندی:")
print(classification_report(y_true, y_pred, target_names=class_names))


# ============================================================
# ۷. نمودارها
# ============================================================
acc = history1.history["accuracy"] + history2.history["accuracy"]
val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
loss = history1.history["loss"] + history2.history["loss"]
val_loss = history1.history["val_loss"] + history2.history["val_loss"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(acc, label="Train Accuracy")
axes[0].plot(val_acc, label="Validation Accuracy")
axes[0].axvline(x=len(history1.history["accuracy"]), color="gray", linestyle="--", label="شروع Fine-tuning")
axes[0].set_title("روند دقت")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(loss, label="Train Loss")
axes[1].plot(val_loss, label="Validation Loss")
axes[1].axvline(x=len(history1.history["loss"]), color="gray", linestyle="--", label="شروع Fine-tuning")
axes[1].set_title("روند Loss")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.tight_layout()
plt.savefig("training_curves.png")

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xticks(range(num_classes), class_names, rotation=45, ha="right")
plt.yticks(range(num_classes), class_names)
for i in range(num_classes):
    for j in range(num_classes):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.tight_layout()
plt.savefig("confusion_matrix.png")

print("\nنمودارها در training_curves.png و confusion_matrix.png ذخیره شدند.")
