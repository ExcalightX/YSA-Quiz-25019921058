"""Yapay Sinir Agi ile El Yazisi Rakam Tanima (MNIST)"""
import math

import matplotlib
matplotlib.use("Agg")  # grafikler ekrana acilmadan dosyaya kaydedilir
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Sonuclarin tekrarlanabilir olmasi icin rastgelelik sabitlenir
keras.utils.set_random_seed(42)

EPOCHS = 5
BATCH_SIZE = 64

# ---------- Asama 1: Veri setinin hazirlanmasi ----------
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Egitim goruntuleri:", x_train.shape, "Egitim etiketleri:", y_train.shape)
print("Test goruntuleri  :", x_test.shape, "Test etiketleri  :", y_test.shape)

plt.figure(figsize=(10, 2.5))
for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Etiket: {y_train[i]}")
    plt.axis("off")
plt.tight_layout()
plt.savefig("ornek_goruntuler.png", dpi=150)
plt.close()

# Piksel degerleri 0-255 araligindan 0-1 araligina getirilir
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# ---------- Asama 2: Modelin olusturulmasi ----------
model = keras.Sequential([
    keras.layers.Input(shape=(28, 28)),             # giris katmani
    keras.layers.Flatten(),                         # 28x28 -> 784
    keras.layers.Dense(128, activation="relu"),     # 1. gizli katman
    keras.layers.Dense(64, activation="relu"),      # 2. gizli katman
    keras.layers.Dense(10, activation="softmax"),   # cikis katmani
])
model.summary()

# ---------- Asama 3: Modelin egitilmesi ----------
# Etiketler tam sayi (0-9) oldugu icin sparse_categorical_crossentropy kullanilir
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

steps = math.ceil(len(x_train) / BATCH_SIZE)
print(f"Epoch basina iterasyon: {steps}, toplam iterasyon: {steps * EPOCHS}")

history = model.fit(x_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=2)

# ---------- Asama 4: Test ve gorsellestirme ----------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test dogrulugu: {test_acc:.4f}")
print(f"Test kaybi    : {test_loss:.4f}")

epochs_range = range(1, EPOCHS + 1)
for key, title, filename in [("accuracy", "Egitim Dogrulugu", "egitim_dogruluk.png"),
                             ("loss", "Egitim Kaybi", "egitim_kayip.png")]:
    plt.figure(figsize=(6, 4))
    plt.plot(epochs_range, history.history[key], marker="o")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(title)
    plt.xticks(epochs_range)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()

# Test setinden rastgele 5 farkli goruntu
indices = np.random.choice(len(x_test), 5, replace=False)
predictions = np.argmax(model.predict(x_test[indices], verbose=0), axis=1)

plt.figure(figsize=(10, 2.8))
lines = []
for i, (idx, pred) in enumerate(zip(indices, predictions)):
    plt.subplot(1, 5, i + 1)
    plt.imshow(x_test[idx], cmap="gray")
    plt.title(f"Tahmin: {pred}\nGercek: {y_test[idx]}",
              color="green" if pred == y_test[idx] else "red")
    plt.axis("off")
    lines.append(f"Test #{idx}: tahmin={pred}, gercek={y_test[idx]}")
plt.tight_layout()
plt.savefig("tahminler.png", dpi=150)
plt.close()
print("\n".join(lines))

# Sonuclari dosyaya kaydet
with open("sonuclar.txt", "w", encoding="utf-8") as f:
    for e in range(EPOCHS):
        f.write(f"Epoch {e + 1}: accuracy={history.history['accuracy'][e]:.4f}, "
                f"loss={history.history['loss'][e]:.4f}\n")
    f.write(f"\nTest dogrulugu: {test_acc:.4f}\nTest kaybi: {test_loss:.4f}\n\n")
    f.write("\n".join(lines) + "\n")
