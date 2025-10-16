import os, time, argparse, cv2, numpy as np
from tensorflow.keras.models import load_model

from common import MODEL_PATH, ID2LABEL
from preprocess import preprocess_frame

def main(args):
    print("Reading video stream ...\n")
    src = 0 if str(args.source) == "0" else str(args.source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video source. Use --source path/to/video.mp4")

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    model = load_model(MODEL_PATH)

    start, last_ts = time.time(), -1
    while True:
        ret, frame = cap.read()
        if not ret: break
        now_s = int(time.time() - start)
        if now_s != last_ts:   # раз в секунду
            last_ts = now_s
            print("Preprocessing ...")
            proc = preprocess_frame(frame, face_cascade)
            if proc is None: continue
            x = (proc.astype("float32")/255.0).reshape(1,48,48,1)
            probs = model.predict(x, verbose=0)[0]
            cls = int(np.argmax(probs))
            prob = int(round(100*float(probs[cls])))
            t = time.strftime("%H:%M:%Ss", time.gmtime(now_s))
            print(f"{t} : {ID2LABEL[cls]} , {prob}%\n")
            if args.max_seconds and now_s >= int(args.max_seconds): break
    cap.release()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="0 = webcam, or path to video file")
    parser.add_argument("--max_seconds", default=None)
    args = parser.parse_args()
    main(args)
