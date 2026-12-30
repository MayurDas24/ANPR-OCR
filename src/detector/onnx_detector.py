from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class ONNXPlateDetector:
    """YOLO26 single-class plate detector using ONNX Runtime."""

    def __init__(
        self,
        model_path,
        image_size=960,
        confidence=0.25,
        iou=0.70,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(self.model_path)

        self.image_size = image_size
        self.confidence = confidence
        self.iou = iou

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )

        self.input_name = self.session.get_inputs()[0].name

        print(f"YOLO ONNX detector loaded: {self.model_path.name}")

    def _letterbox(self, image):
        h, w = image.shape[:2]
        size = self.image_size

        scale = min(size / h, size / w)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        resized = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_LINEAR,
        )

        pad_w = size - new_w
        pad_h = size - new_h

        left = int(round(pad_w / 2 - 0.1))
        right = int(round(pad_w / 2 + 0.1))
        top = int(round(pad_h / 2 - 0.1))
        bottom = int(round(pad_h / 2 + 0.1))

        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )

        return padded, scale, left, top

    def detect(self, image_bgr):
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("A valid image is required.")

        original_h, original_w = image_bgr.shape[:2]

        padded, scale, pad_x, pad_y = self._letterbox(image_bgr)

        # Ultralytics preprocessing: BGR -> RGB, HWC -> CHW.
        tensor = padded[:, :, ::-1].transpose(2, 0, 1)
        tensor = np.ascontiguousarray(
            tensor[None],
            dtype=np.float32,
        ) / 255.0

        output = self.session.run(
            None,
            {self.input_name: tensor},
        )[0]

        predictions = np.asarray(output)[0].T

        if predictions.shape[1] != 5:
            raise ValueError(
                f"Expected 5 output channels, got {predictions.shape}"
            )

        boxes_xywh = predictions[:, :4]
        scores = predictions[:, 4]

        valid = np.isfinite(predictions).all(axis=1)
        valid &= scores >= self.confidence

        boxes_xywh = boxes_xywh[valid]
        scores = scores[valid]

        if len(boxes_xywh) == 0:
            return []

        # Convert center-x, center-y, width, height to xywh
        # where x/y represent the top-left corner (OpenCV NMS).
        boxes = []
        for cx, cy, width, height in boxes_xywh:
            x = float(cx - width / 2)
            y = float(cy - height / 2)
            boxes.append([x, y, float(width), float(height)])

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores.astype(float).tolist(),
            self.confidence,
            self.iou,
        )

        if len(indices) == 0:
            return []

        results = []

        for index in np.asarray(indices).reshape(-1):
            x, y, width, height = boxes[int(index)]

            x1 = (x - pad_x) / scale
            y1 = (y - pad_y) / scale
            x2 = (x + width - pad_x) / scale
            y2 = (y + height - pad_y) / scale

            x1 = float(np.clip(x1, 0, original_w))
            y1 = float(np.clip(y1, 0, original_h))
            x2 = float(np.clip(x2, 0, original_w))
            y2 = float(np.clip(y2, 0, original_h))

            if x2 <= x1 or y2 <= y1:
                continue

            results.append({
                "box": [x1, y1, x2, y2],
                "confidence": float(scores[int(index)]),
            })

        results.sort(
            key=lambda item: item["confidence"],
            reverse=True,
        )
        return results
