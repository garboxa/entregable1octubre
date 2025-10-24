import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
import seaborn as sns

(ds_train, ds_test), ds_info = tfds.load(
    'mnist',
    split=['train[:80%]', 'train[80%:]'],
    as_supervised=True,
    with_info=True
)

def preprocessing(img, label):
    img = tf.image.resize(img, (28, 28))
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

train_ds = ds_train.map(preprocessing).shuffle(10000).batch(32).prefetch(1)
test_ds = ds_test.map(preprocessing).batch(32).prefetch(1)

for imgs, labels in train_ds.take(1):
    for i in range(6):
        plt.subplot(2,3, i+1)
        plt.imshow(tf.squeeze(imgs[i]), cmap='gray')
        plt.title(f"{labels[i].numpy()}")
        plt.axis('off')
plt.show()

model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(16, (3,3), activation='relu', input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.summary()

model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

history = model.fit(train_ds, epochs=5, validation_data=test_ds)

plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.title('Precisión del modelo CNN')
plt.grid()
plt.legend()
plt.show()

test_loss, test_acc = model.evaluate(test_ds)
print("Precisión final del modelo CNN:", test_acc)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d')
plt.title('Matriz de confusión - CNN')
plt.xlabel('Predicción')
plt.ylabel('Etiqueta real')
plt.show()

# Extraemos datos del dataset MNIST para KNN y SVM
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

train_images = train_images.reshape(-1, 28*28) / 255.0
test_images = test_images.reshape(-1, 28*28) / 255.0

# KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(train_images[:5000], train_labels[:5000])
knn_acc = knn.score(test_images[:1000], test_labels[:1000])

# SVM
svm = SVC(kernel='linear')
svm.fit(train_images[:3000], train_labels[:3000])
svm_acc = svm.score(test_images[:1000], test_labels[:1000])

print("Precisión CNN:", round(test_acc, 4))
print("Precisión KNN:", round(knn_acc, 4))
print("Precisión SVM:", round(svm_acc, 4))

for imgs, labels in test_ds.take(1):
    preds = model.predict(imgs)
    for i in range(6):
        plt.subplot(2,3, i+1)
        plt.imshow(tf.squeeze(imgs[i]), cmap='gray')
        plt.title(f"Real: {labels[i].numpy()} | Pred: {np.argmax(preds[i])}")
        plt.axis('off')
plt.show()
