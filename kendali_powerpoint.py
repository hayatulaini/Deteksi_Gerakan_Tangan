
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import pyautogui
import pygetwindow as gw
import time
import math

# Memuat model hasil pelatihan
model = joblib.load("model_gerakan_tangan.pkl")


# Fungsi mengaktifkan PowerPoint dan mengirim tombol
def kirim_perintah(tombol):
    try:
        daftar_jendela = gw.getWindowsWithTitle("PowerPoint Slide Show")

        if not daftar_jendela:
            print("PowerPoint Slide Show tidak ditemukan!")
            return False

        jendela = daftar_jendela[0]

        if jendela.isMinimized:
            jendela.restore()

        jendela.activate()
        time.sleep(1)

        pyautogui.press(tombol)
        time.sleep(0.2)

        print("Perintah berhasil dikirim:", tombol)
        return True

    except Exception as e:
        print("Gagal mengirim perintah:", e)
        return False


# Pengaturan MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

# Membuka kamera
kamera = cv2.VideoCapture(0)

# Pengaturan kestabilan gerakan
jumlah_stabil = 0
gerakan_sebelumnya = ""

# Status kendali
siap = True
status_sistem = "SISTEM SIAP"

print("================================")
print("KENDALI POWERPOINT DENGAN TANGAN")
print("================================")
print("JEMPOL  : Slide berikutnya")
print("PEACE   : Slide sebelumnya")
print("TELAPAK : Pause kendali")
print("MENGEPAL: Mengaktifkan kembali sistem")
print("Tekan Q pada jendela kamera untuk berhenti.")
print("================================")

while kamera.isOpened():

    berhasil, frame = kamera.read()

    if not berhasil:
        print("Kamera tidak dapat dibaca.")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    waktu_ms = int(time.time() * 1000)
    hasil = landmarker.detect_for_video(mp_image, waktu_ms)

    gerakan = "TIDAK TERDETEKSI"
    confidence = 0

    if hasil.hand_landmarks:

        tangan = hasil.hand_landmarks[0]
        wrist = tangan[0]

        ukuran = math.sqrt(
            (tangan[9].x - wrist.x) ** 2 +
            (tangan[9].y - wrist.y) ** 2
        )

        if ukuran > 0:

            fitur = []

            for titik in tangan:
                fitur.append(
                    (titik.x - wrist.x) / ukuran
                )
                fitur.append(
                    (titik.y - wrist.y) / ukuran
                )
                fitur.append(
                    (titik.z - wrist.z) / ukuran
                )

            data_baru = pd.DataFrame(
                [fitur],
                columns=model.feature_names_in_
            )

            # Prediksi gerakan
            prediksi = model.predict(data_baru)[0]
            gerakan = prediksi

            probabilitas = model.predict_proba(data_baru)[0]
            confidence = np.max(probabilitas) * 100

            # Menampilkan titik tangan
            for titik in tangan:
                x = int(titik.x * frame.shape[1])
                y = int(titik.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # Menghitung kestabilan gerakan
            if gerakan == gerakan_sebelumnya:
                jumlah_stabil += 1
            else:
                gerakan_sebelumnya = gerakan
                jumlah_stabil = 1

            # Menjalankan perintah setelah gerakan stabil
            if jumlah_stabil >= 5:

                if gerakan == "TELAPAK" and siap:
                    siap = False
                    status_sistem = "KENDALI DIJEDA"
                    print("Kendali dijeda.")

                elif gerakan == "MENGEPAL" and not siap:
                    siap = True
                    status_sistem = "SISTEM SIAP"
                    print("Kendali diaktifkan kembali.")

                elif siap and gerakan == "JEMPOL":
                    berhasil_kirim = kirim_perintah("right")

                    if berhasil_kirim:
                        siap = False
                        status_sistem = "SLIDE BERIKUTNYA"
                    else:
                        status_sistem = "GAGAL MENGIRIM PERINTAH"

                elif siap and gerakan == "PEACE":
                    berhasil_kirim = kirim_perintah("left")

                    if berhasil_kirim:
                        siap = False
                        status_sistem = "SLIDE SEBELUMNYA"
                    else:
                        status_sistem = "GAGAL MENGIRIM PERINTAH"

    else:
        jumlah_stabil = 0
        gerakan_sebelumnya = ""

    # Menampilkan prediksi gerakan
    cv2.putText(
        frame,
        f"{gerakan} ({confidence:.1f}%)",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Menampilkan status sistem yang tetap
    cv2.putText(
        frame,
        status_sistem,
        (10, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow(
        "Kendali PowerPoint dengan Gerakan Tangan",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

kamera.release()
landmarker.close()
cv2.destroyAllWindows()

print("Program kendali PowerPoint dihentikan.")
