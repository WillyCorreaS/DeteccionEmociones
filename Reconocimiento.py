import cv2
import os
import numpy as np
import time

# ----------- Método a usar ----------
method = 'EigenFaces'
# method = 'FisherFaces'
# method = 'LBPH'
# ------------------------------------

# Crear el reconocedor según el método
if method == 'EigenFaces':
    emotion_recognizer = cv2.face.EigenFaceRecognizer_create()
elif method == 'FisherFaces':
    emotion_recognizer = cv2.face.FisherFaceRecognizer_create()
elif method == 'LBPH':
    emotion_recognizer = cv2.face.LBPHFaceRecognizer_create()
else:
    raise ValueError("Método no soportado: " + method)

# Cargar modelo entrenado
model_path = 'modelo_' + method + '.xml'
print("Cargando modelo desde:", model_path)
emotion_recognizer.read(model_path)

dataPath = '/Users/wildercorrea/Documents/Maestria_UNI/Programación Para Machine Learning/Deteccion_Emociones/data'

imagePaths = [
    d for d in os.listdir(dataPath)
    if os.path.isdir(os.path.join(dataPath, d))
]
print('Clases (imagePaths) =', imagePaths)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("No se puede abrir la cámara")
    exit()

faceClassif = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Tamaño constante de rostro (como en el entrenamiento)
img_width = 150
img_height = 150

# Control de tiempo
capture_duration = 20 # segundos
start_time = time.time()
last_time = start_time
emotion_time = {name: 0.0 for name in imagePaths}

while True:
    current_time = time.time()

    # Salir si ya pasaron XY segundos
    if current_time - start_time > capture_duration:
        print("Tiempo máximo alcanzado, cerrando...")
        break

    ret, frame = cap.read()
    print("Reconociendo", ret)
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    auxFrame = gray.copy()

    # Lienzo para concatenar
    nFrame = cv2.hconcat([frame, np.zeros((frame.shape[0], 300, 3), dtype=np.uint8)])

    faces = faceClassif.detectMultiScale(gray, 1.3, 5)

    # Delta de tiempo desde el último frame
    dt = current_time - last_time
    last_time = current_time

    for (x, y, w, h) in faces:
        rostro = auxFrame[y:y + h, x:x + w]
        rostro = cv2.resize(rostro, (img_width, img_height), interpolation=cv2.INTER_CUBIC)

        result = emotion_recognizer.predict(rostro)
        label = result[0]
        confidence = result[1]

        cv2.putText(frame, f'{label, confidence}', (x, y - 5), 1, 1.3,
                    (255, 255, 0), 1, cv2.LINE_AA)

        # Umbrales por método
        if method == 'EigenFaces':
            umbral = 5700
        elif method == 'FisherFaces':
            umbral = 500
        else:  # LBPH
            umbral = 60

        # Si se reconoce alguna emoción conocida, acumular tiempo
        if confidence < umbral and 0 <= label < len(imagePaths):
            name = imagePaths[label]
            emotion_time[name] += dt

            cv2.putText(frame, name, (x, y - 25), 2, 1.1,
                        (0, 255, 0), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (x, y), (x + w, y + h),
                          (0, 255, 0), 2)
            nFrame = cv2.hconcat([frame])
        else:
            cv2.putText(frame, 'No identificado', (x, y - 20), 2, 0.8,
                        (0, 0, 255), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (x, y), (x + w, y + h),
                          (0, 0, 255), 2)
            nFrame = cv2.hconcat(
                [frame, np.zeros((frame.shape[0], 300, 3), dtype=np.uint8)]
            )

    cv2.imshow('nFrame', nFrame)
    k = cv2.waitKey(1)
    if k == 27:  # Esc
        break

cap.release()
cv2.destroyAllWindows()

# ---- Resumen de tiempos por emoción ----
if emotion_time:
    print("\nTiempo por emoción (segundos):")
    for emo, t in emotion_time.items():
        print(f"  {emo}: {t:.2f}")

    best_emotion = max(emotion_time, key=emotion_time.get)
    print(f"\nEmoción predominante: {best_emotion} "
          f"({emotion_time[best_emotion]:.2f} s)")
