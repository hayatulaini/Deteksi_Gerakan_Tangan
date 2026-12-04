
import cv2
import mediapipe as mp
import time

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


def kenali_gerakan(tangan):

    telunjuk = tangan[8].y < tangan[6].y
    tengah = tangan[12].y < tangan[10].y
    manis = tangan[16].y < tangan[14].y
    kelingking = tangan[20].y < tangan[18].y

    jumlah_jari = sum([
        telunjuk, tengah, manis, kelingking
    ])

    # Deteksi jempol ke atas
    ibu_jari_ke_atas = (
        tangan[4].y < tangan[3].y
        and tangan[3].y < tangan[2].y
    )

    if (
        ibu_jari_ke_atas
        and not telunjuk
        and not tengah
        and not manis
        and not kelingking
    ):
        return "JEMPOL KE ATAS"

    elif jumlah_jari == 4:
        return "TELAPAK TERBUKA"

    elif jumlah_jari == 0:
        return "TANGAN MENGEPAL"

    elif (
        telunjuk
        and tengah
        and not manis
        and not kelingking
    ):
        return "DUA JARI / PEACE"

    else:
        return "GERAKAN LAIN"


kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera tidak dapat dibuka!")
    exit()

print("Program pengenalan gerakan tangan dimulai.")
print("Tekan Q atau klik X untuk keluar.")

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
            mp_image, timestamp
        )

        gerakan = "TANGAN TIDAK TERDETEKSI"

        if hasil.hand_landmarks:

            for tangan in hasil.hand_landmarks:

                gerakan = kenali_gerakan(tangan)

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

        cv2.putText(
            frame,
            gerakan,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "PENGENALAN GERAKAN TANGAN",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        if cv2.getWindowProperty(
            "PENGENALAN GERAKAN TANGAN",
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break

kamera.release()
cv2.destroyAllWindows()

print("Program selesai.")
