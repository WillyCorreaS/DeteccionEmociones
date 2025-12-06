import cv2
import os
import imutils

# emotionName = 'Enojo'
# emotionName = 'Felicidad'
# emotionName = 'Sorpresa'
emotionName = 'Tristeza'

dataPath = '/Users/wildercorrea/Documents/Maestria_UNI/Programación Para Machine Learning/Deteccion_Emociones/data'
emotionsPath = dataPath + '/' + emotionName

# Crear carpeta si no existe
if not os.path.exists(emotionsPath):
    print('Carpeta creada:', emotionsPath)
    os.makedirs(emotionsPath)

# Abrir cámara
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No se puede abrir la cámara")
    exit()

# Clasificador de rostros
faceClassif = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

count = 0

while True:
    ret, frame = cap.read()
    print("ret =", ret)
    if not ret:
        break

    # Redimensionar frame
    frame = imutils.resize(frame, width=640)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    auxFrame = frame.copy()

    # Detección de rostros
    faces = faceClassif.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        rostro = auxFrame[y:y + h, x:x + w]
        rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(emotionsPath + '/rostro_{}.jpg'.format(count), rostro)
        count += 1

    cv2.imshow('frame', frame)

    k = cv2.waitKey(1)
    if k == 27 or count >= 500:
        break

cap.release()
cv2.destroyAllWindows()
