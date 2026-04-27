import cv2
import numpy as np
import time
import pyttsx3
import threading
from tensorflow.keras.models import load_model
import pygame

# ---------- BOX ----------
def draw_neon_box(frame, x, y, w, h, color):
    for i in range(1, 6):
        cv2.rectangle(frame, (x-i, y-i), (x+w+i, y+h+i), color, 1)

pygame.mixer.init()

# ---------- INIT ----------
engine = pyttsx3.init()

def speak_async(text):
    def run():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run, daemon=True).start()

# ---------- SONG ----------
def play_song():
    try:
        song_path = r"D:\Emotion_detection_Project\happy.mp3"
        pygame.mixer.music.load(song_path)
        pygame.mixer.music.play()
    except Exception as e:
        print("Song error:", e)

# ---------- MODEL ----------
emotion_model = load_model(
    'model/fer2013_mini_XCEPTION.102-0.66.hdf5',
    compile=False
)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# ---------- MESSAGE ----------
def get_message(emotion):
    return {
        "Happy": "You look so happy, keep smiling",
        "Sad": "It's Okay, things will get better",
        "Angry": "Take a deep breath and relax",
        "Fear": "You are safe,everything is okay",
        "Surprise": "That was unexpected, right?",
        "Disgust": "Hmm, something feels off, take it easy",
        "Neutral": "You look calm and relaxed"
    }[emotion]

# ---------- CAMERA ----------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not working")
    exit()

last_emotion = ""
score = 0
last_score_time = 0
is_song_playing = False   

cv2.namedWindow("Final Emotion Detector", cv2.WINDOW_NORMAL)

# ---------- LOOP ----------
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (800, 600))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    current_time = time.time()

    for (x, y, w, h) in faces[:1]:

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (64, 64))
        face = face / 255.0
        face = np.reshape(face, (1, 64, 64, 1))

        prediction = emotion_model.predict(face, verbose=0)
        emotion = emotion_labels[np.argmax(prediction)]
        if emotion != last_emotion:
            speak_async(get_message(emotion))
            last_emotion = emotion

        print("Detected:", emotion)

        # ---------- SCORE UPDATE (FIXED) ----------
        if current_time - last_score_time > 2:   # every 2 seconds

            if emotion == "Happy":
                score += 2
            elif emotion == "Sad":
                score -= 1
            elif emotion == "Angry":
                score -= 1
            elif emotion == "Fear":
                score -= 1
            elif emotion == "Disgust":
                score -= 2
            elif emotion == "Surprise":
                score -= 1
            elif emotion == "Neutral":
                score -= 0
            # MESSAGE (always repeat)
            

            # 🎵 SONG
            if emotion == "Happy":
              if not is_song_playing:
                 play_song()
                 is_song_playing = True
            else:
              if is_song_playing:
                 pygame.mixer.music.stop()
                 is_song_playing = False

            last_score_time = current_time

        # ---------- UI ----------
        if emotion == "Happy":
            color = (255, 182, 193)
        elif emotion == "Sad":
            color = (200, 200, 255)
        elif emotion == "Angry":
            color = (255, 150, 150)
        else:
            color = (230, 200, 255)

        draw_neon_box(frame, x, y, w, h, color)

        cv2.putText(frame, emotion,
                    (x, y-10),
                    cv2.FONT_HERSHEY_COMPLEX,
                    0.9, color, 2)

        cv2.putText(frame, f"Score: {score}",
                    (x+10, y+h+25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2)

    cv2.putText(frame, "Emotion Detector",
                (225, 50),
                cv2.FONT_HERSHEY_COMPLEX,
                1.2, (255, 182, 193), 3)

    cv2.imshow("Final Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()