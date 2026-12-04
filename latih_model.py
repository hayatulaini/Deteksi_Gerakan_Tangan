
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Membaca dataset
print("MEMBACA DATASET...")

data = pd.read_csv("dataset_gerakan.csv")

print("Jumlah seluruh data:", len(data))
print("\nJumlah data setiap gerakan:")
print(data["label"].value_counts())

# 2. Memisahkan fitur dan label
X = data.drop("label", axis=1)
y = data["label"]

# 3. Membagi data menjadi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nJumlah data latih:", len(X_train))
print("Jumlah data uji:", len(X_test))

# 4. Membuat model Random Forest
print("\nMELATIH MODEL RANDOM FOREST...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 5. Menguji model
print("\nMENGUJI MODEL...")

prediksi = model.predict(X_test)

akurasi = accuracy_score(y_test, prediksi)

print("\nAKURASI MODEL:")
print(f"{akurasi * 100:.2f}%")

print("\nLAPORAN KLASIFIKASI:")
print(classification_report(y_test, prediksi))

# 6. Menampilkan confusion matrix
cm = confusion_matrix(
    y_test,
    prediksi,
    labels=model.classes_
)

tampilan = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

tampilan.plot(cmap="Blues")
plt.title("Confusion Matrix - Random Forest")
plt.tight_layout()
plt.show()

# 7. Menyimpan model
joblib.dump(model, "model_gerakan_tangan.pkl")

print("\nMODEL BERHASIL DISIMPAN!")
print("Nama file: model_gerakan_tangan.pkl")
print("PROSES PELATIHAN SELESAI.")
