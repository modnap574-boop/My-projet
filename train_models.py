import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping

print("--- 1. تحميل وتجهيز البيانات ---")
# تحميل مجموعة البيانات (تأكد من وجود heart-disease.csv في نفس المجلد أو قم بتوليد بيانات تجريبية)
try:
    df = pd.read_csv("heart-disease.csv")
except FileNotFoundError:
    print("ملف heart-disease.csv غير موجود، يتم إنشاء بيانات تجريبية مؤقتة للمحاكاة...")
    from sklearn.datasets import make_classification
    X_raw, y_raw = make_classification(n_samples=303, n_features=13, random_state=42)
    df = pd.DataFrame(X_raw, columns=[f"feature_{i}" for i in range(13)])
    df["target"] = y_raw

X = df.drop("target", axis=1)
y = df["target"]

# تقسيم البيانات 80% تدريب و20% اختبار
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# التقييس المعياري
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# إعداد التوقف المبكر Early Stopping
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# ----------------------------------------------------
# 1. النموذج الأول: بدون تقنين (Base Model)
# ----------------------------------------------------
print("\n--- 2. تدريب النموذج 1: بدون تقنين (Base Model) ---")
model_base = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

model_base.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_base = model_base.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=16,
    verbose=0
)
y_pred_base = (model_base.predict(X_test) > 0.5).astype(int)
print("تقرير تصنيف النموذج الأساسي:")
print(classification_report(y_test, y_pred_base))

# ----------------------------------------------------
# 2. النموذج الثاني: تقنين L2 (Ridge)
# ----------------------------------------------------
print("\n--- 3. تدريب النموذج 2: تقنين L2 Regularization ---")
model_l2 = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
    Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
    Dense(1, activation='sigmoid')
])

model_l2.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_l2 = model_l2.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=16,
    verbose=0
)
y_pred_l2 = (model_l2.predict(X_test) > 0.5).astype(int)
print("تقرير تصنيف نموذج L2:")
print(classification_report(y_test, y_pred_l2))

# ----------------------------------------------------
# 3. النموذج الثالث: تقنين الإسقاط (Dropout)
# ----------------------------------------------------
print("\n--- 4. تدريب النموذج 3: Dropout Regularization ---")
model_dropout = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model_dropout.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_dropout = model_dropout.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=16,
    verbose=0
)
y_pred_dropout = (model_dropout.predict(X_test) > 0.5).astype(int)
print("تقرير تصنيف نموذج Dropout:")
print(classification_report(y_test, y_pred_dropout))

# ----------------------------------------------------
# 4. النماذج مع التوقف المبكر (Early Stopping)
# ----------------------------------------------------
print("\n--- 5. تدريب النماذج مع Early Stopping ---")
# نموذج Dropout مع Early Stopping كأفضل توليفة
model_es = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model_es.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_es = model_es.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=16,
    callbacks=[early_stop],
    verbose=0
)
y_pred_es = (model_es.predict(X_test) > 0.5).astype(int)
print(f"تم إيقاف التدريب مبكراً عند الحقبة رقم: {len(history_es.history['loss'])}")
print("تقرير تصنيف النموذج مع Early Stopping:")
print(classification_report(y_test, y_pred_es))
print("\nاكتمل التدريب والتقييم بنجاح!")
