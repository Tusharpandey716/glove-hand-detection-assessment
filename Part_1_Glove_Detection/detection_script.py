import os
import json
import cv2
from ultralytics import YOLO
import argparse

def run_detection(input_folder, output_folder, log_folder, model_path, conf_thresh):
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(log_folder, exist_ok=True)

    model = YOLO(model_path)

    images = [f for f in os.listdir(input_folder) if f.endswith(".jpg")]

    for img_name in images:
        img_path = os.path.join(input_folder, img_name)
        image = cv2.imread(img_path)

        results = model(image)[0]

        detections_list = []

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            if conf < conf_thresh:
                continue

            label = model.names[cls]

            detections_list.append({
                "label": label,
                "confidence": round(conf, 2),
                "bbox": [int(x1), int(y1), int(x2), int(y2)]
            })

            # Draw box
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
            cv2.putText(image, f"{label} {conf:.2f}", (int(x1), int(y1)-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        # Save annotated image
        cv2.imwrite(os.path.join(output_folder, img_name), image)

        # Save JSON log
        log_data = {
            "filename": img_name,
            "detections": detections_list
        }

        json_path = os.path.join(log_folder, img_name.replace(".jpg", ".json"))
        with open(json_path, "w") as f:
            json.dump(log_data, f, indent=2)

    print("Detection complete. Results saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input folder of jpg images")
    parser.add_argument("--output", default="output", help="Output folder")
    parser.add_argument("--logs", default="logs", help="Logs folder")
    parser.add_argument("--model", default="best.pt", help="Path to trained model")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold")

    args = parser.parse_args()

    run_detection(args.input, args.output, args.logs, args.model, args.confidence)



