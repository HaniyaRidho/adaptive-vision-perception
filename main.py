import time
from pathlib import Path
import cv2
import pandas as pd
from ultralytics import YOLO

CONFIDENCE_THRESHOLD = 0.65
FOCAL_LENGTH_PX = 600.0  # Approximate webcam focal length in pixels
KNOWN_OBJECT_WIDTH_CM = 8.0  # e.g., standard cup/bottle width


def estimate_distance_cm(box_width_px: float) -> float:
    """Estimate distance from camera using basic pinhole camera geometry."""
    if box_width_px <= 0:
        return 0.0
    return (KNOWN_OBJECT_WIDTH_CM * FOCAL_LENGTH_PX) / box_width_px


def run_perception_pipeline(source: int | str = 0, max_frames: int = 300) -> None:
    """Run real-time object detection with adaptive confidence logging."""
    model = YOLO("yolov8n.pt")  # Lightweight nano model downloads automatically
    cap = cv2.VideoCapture(source)
    logs = []

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    frame_count = 0
    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]
        for box in results.boxes:
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            width_px = x2 - x1
            dist_cm = estimate_distance_cm(width_px)
            status = "CONFIDENT" if conf >= CONFIDENCE_THRESHOLD else "LOW_CONFIDENCE_REPOSITION"

            color = (0, 200, 0) if status == "CONFIDENT" else (0, 140, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{label} ({conf:.2f}) ~{dist_cm:.1f}cm | {status}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

            logs.append({
                "frame": frame_count,
                "object": label,
                "confidence": round(conf, 3),
                "est_distance_cm": round(dist_cm, 1),
                "action_flag": status,
            })

        cv2.imshow("Adaptive Robotic Perception Prototype", frame)
        if frame_count == 30:
            cv2.imwrite("sample_output.png", frame)  # Saves screenshot for your README

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()

    if logs:
        df = pd.DataFrame(logs)
        df.to_csv("perception_log.csv", index=False)
        print(f"Saved {len(df)} detections to perception_log.csv")


if __name__ == "__main__":
    run_perception_pipeline(source=0)