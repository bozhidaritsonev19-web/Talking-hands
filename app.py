import cv2
import mediapipe as mp
import time
import math
from flask import Flask, render_template, Response, jsonify, request

app = Flask(__name__)

# Настройки за MediaPipe (разпознаване на ръце)
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Глобални променливи за състоянието на приложението
current_sentence = ""
last_detected_letter = ""
letter_start_time = 0.0
current_mode = "BGE"  # BGE (Български жестов) или KJR (Калкираща реч)


def dist(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def recognize_gesture(landmarks, mode):
    """
    Разпознава букви от българската дактилна азбука и знаци в режим КЖР
    по ключовите точки на ръката от MediaPipe.
    """
    wrist = landmarks[0]

    thumb_ip = landmarks[3]
    thumb_tip = landmarks[4]

    index_mcp = landmarks[5]
    index_pip = landmarks[6]
    index_dip = landmarks[7]
    index_tip = landmarks[8]

    middle_mcp = landmarks[9]
    middle_pip = landmarks[10]
    middle_tip = landmarks[12]

    ring_pip = landmarks[14]
    ring_tip = landmarks[16]

    pinky_pip = landmarks[18]
    pinky_tip = landmarks[20]

    palm_size = max(dist(wrist, middle_mcp), 0.05)

    # Проверка кои пръсти са изпънати
    index_up = (index_tip.y < index_pip.y - 0.015) and (dist(wrist, index_tip) > dist(wrist, index_pip))
    middle_up = (middle_tip.y < middle_pip.y - 0.015) and (dist(wrist, middle_tip) > dist(wrist, middle_pip))
    ring_up = (ring_tip.y < ring_pip.y - 0.015) and (dist(wrist, ring_tip) > dist(wrist, ring_pip))
    pinky_up = (pinky_tip.y < pinky_pip.y - 0.015) and (dist(wrist, pinky_tip) > dist(wrist, pinky_pip))

    # Показалец свит като кукичка
    index_hook = (index_tip.y > index_dip.y) and (dist(wrist, index_pip) > palm_size * 0.72)

    # Палец
    thumb_extended = dist(thumb_tip, middle_mcp) > palm_size * 0.70
    thumb_index_dist = dist(thumb_tip, index_tip) / palm_size
    thumb_middle_dist = dist(thumb_tip, middle_tip) / palm_size

    # Кръстосване на среден пръст върху показалец (Р / Я)
    crossed_fingers = (
        index_up and middle_up and not ring_up and not pinky_up
        and abs(middle_tip.x - index_tip.x) < palm_size * 0.25
        and dist(middle_tip, index_dip) < palm_size * 0.35
    )

    # 1. Кръг между палец и показалец (О / Ф / Ю)
    if thumb_index_dist < 0.35:
        if pinky_up and not middle_up and not ring_up:
            return "Ю"
        if middle_up and ring_up and pinky_up:
            return "Ф"
        return "О"

    # 2. Буква "У" - палец и кутре изпънати
    if thumb_extended and pinky_up and not index_up and not middle_up and not ring_up:
        return "У"

    # 3. Буква "К"
    if index_up and middle_up and not ring_up and not pinky_up and thumb_middle_dist < 0.42:
        return "К"

    # 4. Кръстосани показалец и среден пръст (Р / Я)
    if crossed_fingers:
        return "Я" if thumb_extended else "Р"

    # 5. Буква "И" - показалец и среден пръст вдигнати
    if index_up and middle_up and not ring_up and not pinky_up:
        return "И"

    # 6. Буква "Н" - показалец и безименен вдигнати
    if index_up and not middle_up and ring_up and not pinky_up:
        return "Н"

    # 7. Буква "М" / "Т" - три пръста вдигнати
    if index_up and middle_up and ring_up and not pinky_up:
        return "Т" if thumb_extended else "М"

    # 8. Буква "Г" - показалец нагоре + палец встрани
    if index_up and not middle_up and not ring_up and not pinky_up and thumb_extended:
        return "Г"

    # 9. Буква "Б" - само показалец нагоре
    if index_up and not middle_up and not ring_up and not pinky_up and not thumb_extended:
        return "Б"

    # 10. Буква "Х" - показалец свит като кукичка
    if index_hook and not middle_up and not ring_up and not pinky_up:
        return "Х"

    # 11. Четири пръста вдигнати (В / Ш / ЗДРАВЕЙ)
    if index_up and middle_up and ring_up and pinky_up:
        if mode == "KJR" and thumb_extended:
            return " ЗДРАВЕЙ "
        return "Ш" if thumb_extended else "В"

    # 12. Свит юмрук (А / Ъ / ДА)
    if not index_up and not middle_up and not ring_up and not pinky_up:
        if mode == "KJR":
            return " ДА "
        if thumb_tip.y < index_pip.y - 0.04 and thumb_extended:
            return "Ъ"
        return "А"

    return ""


def generate_frames():
    global current_sentence, last_detected_letter, letter_start_time

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)

    while True:
        success, frame = cap.read()
        if not success or frame is None:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        detected_now = ""

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(56, 189, 248), thickness=2, circle_radius=4),
                    mp_draw.DrawingSpec(color=(241, 245, 249), thickness=2)
                )

                detected_now = recognize_gesture(hand_landmarks.landmark, current_mode)

        now = time.time()
        progress = 0.0

        if detected_now != "":
            if detected_now == last_detected_letter:
                elapsed = now - letter_start_time
                progress = min(elapsed / 1.0, 1.0)
                if elapsed >= 1.0:
                    current_sentence += detected_now
                    letter_start_time = now + 0.85
                    progress = 1.0
            else:
                last_detected_letter = detected_now
                letter_start_time = now
        else:
            last_detected_letter = ""
            letter_start_time = now

        cv2.rectangle(frame, (12, 12), (340, 88), (14, 34, 64), -1)
        cv2.rectangle(frame, (12, 12), (340, 88), (56, 189, 248), 2)

        label_text = f"Znak: {detected_now}" if detected_now else "Pokazhi znak s ryka"
        cv2.putText(frame, label_text, (24, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (56, 189, 248), 2)

        bar_w = int(292 * progress)
        cv2.rectangle(frame, (24, 58), (316, 74), (7, 19, 38), -1)
        if bar_w > 0:
            cv2.rectangle(frame, (24, 58), (24 + bar_w, 74), (34, 197, 94), -1)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/get_sentence')
def get_sentence():
    return jsonify({
        "sentence": current_sentence,
        "current_letter": last_detected_letter,
        "mode": current_mode
    })


@app.route('/update_sentence', methods=['POST'])
def update_sentence():
    global current_sentence
    action = request.json.get('action')
    if action == 'space':
        current_sentence += " "
    elif action == 'backspace':
        current_sentence = current_sentence[:-1]
    elif action == 'clear':
        current_sentence = ""
    return jsonify({"sentence": current_sentence})


@app.route('/switch_language', methods=['POST'])
def switch_language():
    global current_mode, current_sentence
    new_mode = request.json.get('mode')
    if new_mode in ["BGE", "KJR"]:
        current_mode = new_mode
        current_sentence = ""
    return jsonify({"mode": current_mode})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
