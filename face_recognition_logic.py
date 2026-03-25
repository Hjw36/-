import face_recognition
import cv2
import numpy as np
from PIL import Image
import os

def load_known_faces(known_faces_dir="known_faces"):
    known_encodings = []
    known_names = []

    if not os.path.exists(known_faces_dir):
        os.makedirs(known_faces_dir)
        return known_encodings, known_names

    for filename in os.listdir(known_faces_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            path = os.path.join(known_faces_dir, filename)
            img = face_recognition.load_image_file(path)
            encs = face_recognition.face_encodings(img)
            if len(encs) > 0:
                known_encodings.append(encs[0])
                known_names.append(os.path.splitext(filename)[0])

    return known_encodings, known_names

def detect_and_recognize_faces(image_array, known_encodings, known_names):
    rgb_image = image_array.copy()

    face_locs = face_recognition.face_locations(rgb_image)
    face_encs = face_recognition.face_encodings(rgb_image, face_locs)

    face_names = []
    for e in face_encs:
        name = "Unknown"
        if len(known_encodings) > 0:
            matches = face_recognition.compare_faces(known_encodings, e)
            dists = face_recognition.face_distance(known_encodings, e)
            idx = np.argmin(dists)
            if matches[idx]:
                name = known_names[idx]
        face_names.append(name)

    draw_img = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    for (t, r, b, l), n in zip(face_locs, face_names):
        cv2.rectangle(draw_img, (l, t), (r, b), (0, 255, 0), 2)
        cv2.rectangle(draw_img, (l, b-35), (r, b), (0, 255, 0), -1)
        cv2.putText(draw_img, n, (l+6, b-6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 1)

    return cv2.cvtColor(draw_img, cv2.COLOR_BGR2RGB), face_names