import csv
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
import tensorflow as tf

tf.keras.utils.set_random_seed(42)

clases = ['bueno', 'malo', 'neutro']
with open('comentarios_productos.csv', encoding='utf-8') as f:
    filas = list(csv.DictReader(f))

textos = np.array([r['comentario'] for r in filas])
y = np.array([clases.index(r['sentimiento']) for r in filas])

X_train_texto, X_test_texto, y_train, y_test = train_test_split(
    textos, y, test_size=0.2, random_state=42, stratify=y
)

vectorizador = layers.TextVectorization(
    max_tokens=2000, output_mode='int', output_sequence_length=20
)
vectorizador.adapt(X_train_texto)

X_train = vectorizador(X_train_texto)
X_test = vectorizador(X_test_texto)

modelo = models.Sequential([
    layers.Input(shape=(20,)),
    layers.Embedding(input_dim=2000, output_dim=16),
    layers.LSTM(32, dropout=0.2),
    layers.Dense(16, activation='relu'),
    layers.Dense(3, activation='softmax'),
])

modelo.compile(optimizer='adam',
               loss='sparse_categorical_crossentropy',
               metrics=['accuracy'])

modelo.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.15)

test_loss, test_acc = modelo.evaluate(X_test, y_test, verbose=0)
print(f'Parámetros totales: {modelo.count_params()}')
print(f'Test accuracy: {test_acc:.2%}')
modelo.save('modelo_resenas_unidad3.keras')

nuevos = [
    'Me llegó el notebook con la pantalla rota, pésimo servicio',
    'Las zapatillas son cómodas y livianas, volvería a comprarlas',
    'El parlante suena normal, ni mejor ni peor que otros de su precio',
    'Qué excelente la plancha, se quemó al segundo uso, gracias por nada',
    'Tardó una eternidad en llegar pero la silla es muy firme y cómoda',
]
predicciones = modelo.predict(vectorizador(nuevos), verbose=0)
for comentario, p in zip(nuevos, predicciones):
    print(f'[{clases[p.argmax()]}] ({p.max():.0%}) {comentario}')
