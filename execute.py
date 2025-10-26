from joblib import load
from cv2 import imread, cvtColor, threshold, THRESH_OTSU, THRESH_BINARY_INV, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE, \
    COLOR_BGR2GRAY, findContours, boundingRect, imshow, waitKey, destroyAllWindows
from numpy import array, float32
from process import process_image

def showImage(image):
    imshow("Image", image)
    waitKey(0)
    destroyAllWindows()

def evaluateImage(model, image_path, show=True):
    text = []
    image = imread(image_path)
    image = cvtColor(image, COLOR_BGR2GRAY)

    _, binary = threshold(image, 127, 255, THRESH_BINARY_INV + THRESH_OTSU)

    contours, _ = findContours(binary, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)

    for contour in contours:
        x, y, w, h = boundingRect(contour)

        if w > 10 and h > 10:
            resized = process_image(binary, x, y, w, h)
            if show:
                showImage(resized)
            pred = model.predict_proba(array(resized).reshape(1, -1).astype(float32))
            if max(pred[0]) > 0.50:
                text.append(model.classes_[pred.argmax()].__str__())
    return text

model = load("model/number_classifier.joblib")
for image in ["teste.png", "num.webp"]:
    print(evaluateImage(model, "test/"+image))