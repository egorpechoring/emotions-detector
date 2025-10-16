import os, time, argparse, cv2, numpy as np
from common import PREP_DIR

def detect_largest_face(gray, face_cascade):
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
    if len(faces) == 0: return None
    x,y,w,h = max(faces, key=lambda b: b[2]*b[3])
    return (x,y,w,h)

def preprocess_frame(frame, face_cascade):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face = detect_largest_face(gray, face_cascade)
    if face is None: return None
    x,y,w,h = face
    m = int(0.15*max(w,h))
    x0,y0 = max(0,x-m), max(0,y-m)
    x1,y1 = min(gray.shape[1], x+w+m), min(gray.shape[0], y+h+m)
    crop = gray[y0:y1, x0:x1]
    crop = cv2.resize(crop, (48,48), interpolation=cv2.INTER_AREA)
    return crop

def main(args):
    os.makedirs(PREP_DIR, exist_ok=True)
    src = 0 if str(args.source) == "0" else str(args.source)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video source. Use --source path/to/video.mp4")

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    saved, start, last_ts = 0, time.time(), -1
    while True:
        ret, frame = cap.read()
        if not ret: break
        elapsed = int(time.time() - start)
        if elapsed != last_ts:  # ~1 кадр в секунду
            last_ts = elapsed
            proc = preprocess_frame(frame, face_cascade)
            if proc is not None:
                out = os.path.join(PREP_DIR, f"image{saved}.png")
                cv2.imwrite(out, proc)
                saved += 1
                if saved >= 21: break
    cap.release()
    print(f"Saved {saved} preprocessed frames to {PREP_DIR}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="0 = webcam, or path to video file")
    args = parser.parse_args()
    main(args)
