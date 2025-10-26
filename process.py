from cv2 import resize

def process_image(binary, x, y, w, h):
    x_buffer = 5 if x > 5 else 0
    w_buffer = 5 if w > 5 else 0
    y_buffer = 5 if y > 5 else 0
    h_buffer = 5 if h > 5 else 0
    roi = binary[y - y_buffer:y + h + h_buffer, x - x_buffer:x + w + w_buffer]
    resized = resize(roi, (20, 20))
    return resized