import argparse
from pathlib import Path

import cv2

parser = argparse.ArgumentParser(description="Collect face images using webcam")
parser.add_argument("--name", required=True, help="Player folder name, e.g. virat_kohli")
parser.add_argument("--count", type=int, default=30, help="Number of images to capture")
args = parser.parse_args()

output_dir = Path("dataset") / args.name
output_dir.mkdir(parents=True, exist_ok=True)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

saved = 0

print("Look at the camera. Press Q to quit.")

while saved < args.count:
    success, frame = camera.read()

    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100),
    )

    for (x, y, w, h) in faces[:1]:
        face = frame[y:y + h, x:x + w]

        file_path = output_dir / f"{saved + 1:03d}.jpg"
        cv2.imwrite(str(file_path), face)

        saved += 1

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"Saved: {saved}/{args.count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        break

    cv2.imshow("Face Dataset Collector - Press Q to quit", frame)

    if cv2.waitKey(120) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print(f"Saved {saved} images in {output_dir}")
