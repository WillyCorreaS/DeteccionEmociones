import cv2
import os
import numpy as np
import time


def obtenerModelo(method, facesData, labels):
    if method == 'EigenFaces':
        emotion_recognizer = cv2.face.EigenFaceRecognizer_create()
    if method == 'FisherFaces':
        emotion_recognizer = cv2.face.FisherFaceRecognizer_create()
    if method == 'LBPH':
        emotion_recognizer = cv2.face.LBPHFaceRecognizer_create()

    print("Entrenando (" + method + ")...")
    inicio = time.time()
    emotion_recognizer.train(facesData, np.array(labels))
    tiempoEntrenamiento = time.time() - inicio
    print("Tiempo de entrenamiento (" + method + "):", tiempoEntrenamiento)

    emotion_recognizer.write("modelo_" + method + ".xml")


dataPath = '/Users/wildercorrea/Documents/Maestria_UNI/Programación Para Machine Learning/Deteccion_Emociones/data'
emotionsList = os.listdir(dataPath)
print('Lista de personas:', emotionsList)

labels = []
facesData = []
label = 0

# Tamaño fijo de las imágenes (igual que en la captura de rostros)
img_width = 150
img_height = 150

for nameDir in emotionsList:
    emotionsPath = os.path.join(dataPath, nameDir)

    if not os.path.isdir(emotionsPath):
        continue

    for fileName in os.listdir(emotionsPath):
        filePath = os.path.join(emotionsPath, fileName)

        if not os.path.isfile(filePath):
            continue

        # Leer en escala de grises
        image = cv2.imread(filePath, 0)

        # Si la imagen no se pudo leer, se salta
        if image is None:
            print("Lectura", filePath)
            continue

        # Redimensionar al tamaño fijo
        image = cv2.resize(image, (img_width, img_height), interpolation=cv2.INTER_CUBIC)

        facesData.append(image)
        labels.append(label)

    label += 1

obtenerModelo('EigenFaces', facesData, labels)
obtenerModelo('FisherFaces', facesData, labels)
obtenerModelo('LBPH', facesData, labels)
