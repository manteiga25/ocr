from cv2 import imread, cvtColor, threshold, THRESH_OTSU, THRESH_BINARY_INV, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE, COLOR_BGR2GRAY, findContours, boundingRect
from os import listdir
from numpy import array, float32, int32
from joblib import dump

from process import process_image
from sklearn.neighbors import KNeighborsClassifier

vector_map = {}

def preProcess(category, dir):
    files = listdir(dir)
    images = []
    for file in files:
        image = imread(dir + "/" + file)

        image = cvtColor(image, COLOR_BGR2GRAY)

        _, binary = threshold(image, 127, 255, THRESH_BINARY_INV + THRESH_OTSU)

        contours, _ = findContours(binary, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)

        for index, contour in enumerate(contours):
            x, y, w, h = boundingRect(contour)
            if w > 10 and h > 10:
                resized = process_image(binary, x, y, w, h)
                images.append(array(resized).astype(float32))
    vector_map[category] = images

def trainModel():
    samples = []
    labels = []

    for label, imgs in vector_map.items():
        label_int = int(label)
        for img in imgs:
            flat = img.flatten().astype(float32)
            samples.append(flat)
            labels.append(label_int)

    samples = array(samples)
    labels = array(labels).reshape(-1, 1).astype(int32)

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(samples, labels.ravel())

    return knn


numbers = listdir("data/")
for category in numbers:
    preProcess(category, f"data/{category}")
model = trainModel()
dump(model, 'model/number_classifier.joblib')