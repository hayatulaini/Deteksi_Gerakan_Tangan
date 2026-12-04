
import cv2
import mediapipe as mp
import time
import joblib
import pandas as pd

# Memuat model Random Forest
print("Memuat model Machine Learning...")

model = joblib.load("model_gerakan_tangan.pkl")

print("Model berhasil dimuat!")

# Pengaturan MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "hand_landmarker.task"

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)


# Mengubah titik tangan menjadi fitur
def ambil_fitur(tangan):

    fitur = []

    pergelangan = tangan[0]

    ukuran = (
        (tangan[9].x - pergelangan.x) ** 2
        + (tangan[9].y - pergelangan.y) ** 2
    ) ** 0.5

    if ukuran < 0.0001:
        return None

    for titik in tangan:

        fitur.extend([
            (titik.x - pergelangan.x) / ukuran,
            (titik.y - pergelangan.y) / ukuran,
            (titik.z - pergelangan.z) / ukuran
        ])

    return fitur


# Membuka kamera
kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera tidak dapat dibuka!")
    exit()

print("Program deteksi gerakan tangan dimulai.")
print("Tekan Q untuk keluar.")

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        berhasil, frame = kamera.read()

        if not berhasil:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(time.monotonic() * 1000)

        hasil = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        gerakan = "TANGAN TIDAK TERDETEKSI"
        keyakinan = 0

        if hasil.hand_landmarks:

            for tangan in hasil.hand_landmarks:

                # Mengambil fitur tangan
                fitur = ambil_fitur(tangan)

                if fitur is not None:

                    # Menyesuaikan nama kolom dengan model
                    data_baru = pd.DataFrame(
                        [fitur],
                        columns=model.feature_names_in_
                    )

                    # Prediksi menggunakan Random Forest
                    gerakan = model.predict(data_baru)[0]

                    keyakinan = max(
                        model.predict_proba(data_baru)[0]
                    ) * 100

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

        # Menampilkan hasil prediksi
        cv2.putText(
            frame,
            "GERAKAN: " + gerakan,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"KEYAKINAN: {keyakinan:.2f}%",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "DETEKSI GERAKAN TANGAN - RANDOM FOREST",
            frame
        )

        # Keluar jika Q ditekan
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        # Keluar jika jendela ditutup
        if cv2.getWindowProperty(
            "DETEKSI GERAKAN TANGAN - RANDOM FOREST",
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break

kamera.release()
cv2.destroyAllWindows()

print("Program selesai.")
