
import cv2
import mediapipe as mp
import csv
import os
import time

# Pengaturan MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "hand_landmarker.task"
FILE_DATASET = "dataset_gerakan.csv"

JUMLAH_TARGET = 200

LABEL_GERAKAN = {
    ord("1"): "TELAPAK",
    ord("2"): "MENGEPAL",
    ord("3"): "PEACE",
    ord("4"): "JEMPOL"
}

# Membuat nama kolom untuk 21 titik tangan
kolom = []

for i in range(21):
    kolom.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])

kolom.append("label")


def ambil_fitur(tangan):
    fitur = []

    # Menggunakan pergelangan tangan sebagai titik acuan
    pergelangan = tangan[0]

    # Menghitung ukuran telapak sebagai normalisasi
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


# Membuat file dataset jika belum tersedia
file_baru = not os.path.exists(FILE_DATASET)

with open(FILE_DATASET, "a", newline="") as file:
    penulis = csv.writer(file)

    if file_baru:
        penulis.writerow(kolom)


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera tidak dapat dibuka!")
    exit()

jumlah_data = {
    label: 0 for label in LABEL_GERAKAN.values()
}

label_aktif = None
waktu_sampel = 0

print("PROGRAM PENGUMPULAN DATASET")
print("Tekan tombol:")
print("1 = TELAPAK TERBUKA")
print("2 = TANGAN MENGEPAL")
print("3 = DUA JARI / PEACE")
print("4 = JEMPOL KE ATAS")
print("Q = KELUAR")

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        berhasil, frame = kamera.read()

        if not berhasil:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(time.monotonic() * 1000)

        hasil = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        jumlah_tangan = 0

        if hasil.hand_landmarks:
            jumlah_tangan = len(hasil.hand_landmarks)

            for tangan in hasil.hand_landmarks:

                # Menampilkan titik tangan
                for titik in tangan:
                    x = int(titik.x * frame.shape[1])
                    y = int(titik.y * frame.shape[0])

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 255, 0),
                        -1
                    )

                # Mengumpulkan data setiap 0,1 detik
                if (
                    label_aktif is not None
                    and jumlah_data[label_aktif] < JUMLAH_TARGET
                    and time.time() - waktu_sampel >= 0.1
                ):

                    fitur = ambil_fitur(tangan)

                    if fitur is not None:
                        with open(
                            FILE_DATASET,
                            "a",
                            newline=""
                        ) as file:

                            penulis = csv.writer(file)
                            penulis.writerow(
                                fitur + [label_aktif]
                            )

                        jumlah_data[label_aktif] += 1
                        waktu_sampel = time.time()

        # Informasi pada layar
        cv2.putText(
            frame,
            "PENGUMPULAN DATASET",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        status = label_aktif if label_aktif else "PILIH GERAKAN"

        cv2.putText(
            frame,
            "Gerakan: " + status,
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        posisi_y = 110

        for label, jumlah in jumlah_data.items():
            tulisan = f"{label}: {jumlah}/{JUMLAH_TARGET}"

            cv2.putText(
                frame,
                tulisan,
                (20, posisi_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

            posisi_y += 30

        cv2.putText(
            frame,
            "Tekan 1-4 untuk memilih gerakan",
            (20, frame.shape[0] - 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            "Tekan Q untuk keluar",
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.imshow("PENGUMPULAN DATASET TANGAN", frame)

        tombol = cv2.waitKey(1) & 0xFF

        if tombol == ord("q"):
            break

        if tombol in LABEL_GERAKAN:
            label_baru = LABEL_GERAKAN[tombol]

            if jumlah_data[label_baru] < JUMLAH_TARGET:
                label_aktif = label_baru
                waktu_sampel = 0
                print("Mengumpulkan data:", label_aktif)
            else:
                label_aktif = None
                print("Data", label_baru, "sudah mencapai target.")

        if cv2.getWindowProperty(
            "PENGUMPULAN DATASET TANGAN",
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break

kamera.release()
cv2.destroyAllWindows()

print("Pengumpulan dataset selesai.")
print("Jumlah data yang terkumpul:")

for label, jumlah in jumlah_data.items():
    print(label, ":", jumlah)

print("Dataset tersimpan di:", FILE_DATASET)
