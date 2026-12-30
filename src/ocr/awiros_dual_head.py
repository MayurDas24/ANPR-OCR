
import copy
import sys
from pathlib import Path

import cv2
import numpy as np
import paddle
from safetensors.numpy import load_file


# ============================================================
# PATHS AND IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models" / "ocr" / "awiros-anpr-ocr"
PADDLE_DIR = MODEL_DIR / "PaddleOCR"

DEFAULT_FINETUNED_CHECKPOINT = (
    ROOT / "runs" / "ocr_finetune" / "pilot" / "best.pdckpt"
)

sys.path.insert(0, str(PADDLE_DIR))
sys.path.insert(0, str(MODEL_DIR))

from ppocr.modeling.architectures import build_model
from ppocr.postprocess import build_post_process
from test import MODEL_CONFIG, IMAGE_SHAPE, preprocess


# ============================================================
# AWIROS DUAL-HEAD OCR
# ============================================================

class AwirosDualHeadOCR:
    """
    Awiros OCR inference using both recognition heads.

    Features:
        - CTC recognition
        - NRTR recognition
        - Shared backbone computation
        - Separate confidence scores
        - Optional explicit prediction selection
        - Original safetensors weight support
        - Fine-tuned Paddle checkpoint support

    The original model weights remain unchanged.
    """

    def __init__(
        self,
        device="gpu",
        selection="none",
        checkpoint_path=None,
    ):

        if selection not in ("none", "ctc", "nrtr"):
            raise ValueError(
                "selection must be 'none', 'ctc', or 'nrtr'"
            )

        self.selection = selection

        # ----------------------------------------------------
        # DEVICE
        # ----------------------------------------------------

        if device == "gpu" and not paddle.is_compiled_with_cuda():
            print("CUDA unavailable. Falling back to CPU.")
            device = "cpu"

        paddle.set_device(device)
        self.device = device

        # ----------------------------------------------------
        # BUILD MODEL
        # ----------------------------------------------------

        config = copy.deepcopy(MODEL_CONFIG)

        self.model = build_model(config["Architecture"])

        # ----------------------------------------------------
        # LOAD WEIGHTS
        # ----------------------------------------------------

        if checkpoint_path is not None:

            weights_path = Path(checkpoint_path)

            if not weights_path.is_absolute():
                weights_path = ROOT / weights_path

            if not weights_path.exists():
                raise FileNotFoundError(
                    f"Fine-tuned checkpoint not found: {weights_path}"
                )

            checkpoint = paddle.load(str(weights_path))

            if not isinstance(checkpoint, dict) or "model" not in checkpoint:
                raise ValueError(
                    "Invalid fine-tuned checkpoint: "
                    "expected a dictionary containing 'model'."
                )

            # Fine-tuned checkpoint stores model parameters
            # inside checkpoint["model"].
            self.model.set_state_dict(checkpoint["model"])

            print(
                f"Loaded fine-tuned checkpoint: {weights_path}"
            )

            if "epoch" in checkpoint:
                print(
                    f"Checkpoint epoch: {checkpoint['epoch']}"
                )

            if "metrics" in checkpoint:
                print(
                    f"Checkpoint metrics: {checkpoint['metrics']}"
                )

            self.checkpoint_path = weights_path

        else:

            weights_path = MODEL_DIR / "model.safetensors"

            if not weights_path.exists():
                raise FileNotFoundError(
                    f"Original Awiros weights not found: {weights_path}"
                )

            state = load_file(str(weights_path))

            self.model.set_state_dict({
                key: paddle.to_tensor(value)
                for key, value in state.items()
            })

            print(
                f"Loaded original Awiros weights: {weights_path}"
            )

            self.checkpoint_path = weights_path

        self.model.eval()

        # ----------------------------------------------------
        # INITIALIZE DECODERS
        # ----------------------------------------------------

        dict_path = str(MODEL_DIR / "en_dict.txt")

        self.ctc_decoder = build_post_process({
            "name": "CTCLabelDecode",
            "character_dict_path": dict_path,
            "use_space_char": True,
        })

        self.nrtr_decoder = build_post_process({
            "name": "NRTRLabelDecode",
            "character_dict_path": dict_path,
            "use_space_char": True,
        })

        print(
            f"Awiros dual-head OCR loaded on "
            f"{self.device.upper()}."
        )

    # ========================================================
    # FORMAT DECODER OUTPUT
    # ========================================================

    @staticmethod
    def _format_prediction(decoded):

        if isinstance(decoded, (list, tuple)) and len(decoded) > 0:

            text, confidence = decoded[0]

            return {
                "text": str(text).strip().upper(),
                "confidence": float(confidence),
            }

        return {
            "text": "",
            "confidence": 0.0,
        }

    # ========================================================
    # PREDICT
    # ========================================================

    def predict(self, image_bgr):
        """
        Run CTC and NRTR on an OpenCV BGR image.

        The backbone is computed only once.

        Returns:
            {
                "ctc": {
                    "text": "...",
                    "confidence": 0.0
                },
                "nrtr": {
                    "text": "...",
                    "confidence": 0.0
                },
                "selected": None,
                "selection_reason": "..."
            }
        """

        # ----------------------------------------------------
        # VALIDATE INPUT
        # ----------------------------------------------------

        if image_bgr is None or not isinstance(image_bgr, np.ndarray):
            raise ValueError(
                "A valid OpenCV image is required."
            )

        if image_bgr.size == 0:
            raise ValueError(
                "Input image is empty."
            )

        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(
                "Input image must be a 3-channel BGR image."
            )

        # ----------------------------------------------------
        # PREPROCESS
        # ----------------------------------------------------

        input_array = preprocess(
            image_bgr,
            IMAGE_SHAPE
        )

        tensor = paddle.to_tensor(
            np.expand_dims(input_array, axis=0)
        )

        # ----------------------------------------------------
        # SHARED BACKBONE + BOTH HEADS
        # ----------------------------------------------------

        with paddle.no_grad():

            head = self.model.head

            # Extract backbone features once.
            features = self.model.backbone(tensor)

            # Apply optional pooling.
            if head.use_pool:

                features = head.pool(
                    features.reshape(
                        [0, 3, -1, head.in_channels]
                    ).transpose([0, 3, 1, 2])
                )

            # ------------------------------------------------
            # CTC BRANCH
            # ------------------------------------------------

            ctc_encoder = head.ctc_encoder(features)

            ctc_output = head.ctc_head(ctc_encoder)

            ctc_decoded = self.ctc_decoder(
                ctc_output.numpy()
            )

            ctc_result = self._format_prediction(
                ctc_decoded
            )

            # ------------------------------------------------
            # NRTR BRANCH
            # ------------------------------------------------

            nrtr_features = head.before_gtc(features)

            nrtr_output = head.gtc_head(nrtr_features)

            nrtr_decoded = self.nrtr_decoder(
                nrtr_output
            )

            nrtr_result = self._format_prediction(
                nrtr_decoded
            )

        # ----------------------------------------------------
        # EXPLICIT SELECTION
        # ----------------------------------------------------

        selected_result = None

        selection_reason = (
            "No automatic selection configured."
        )

        if self.selection == "ctc":

            selected_result = ctc_result["text"]

            selection_reason = (
                "CTC explicitly selected."
            )

        elif self.selection == "nrtr":

            selected_result = nrtr_result["text"]

            selection_reason = (
                "NRTR explicitly selected."
            )

        # ----------------------------------------------------
        # RETURN RESULT
        # ----------------------------------------------------

        return {
            "ctc": ctc_result,
            "nrtr": nrtr_result,
            "selected": selected_result,
            "selection_reason": selection_reason,
        }


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    image_path = (
        MODEL_DIR
        / "images"
        / "two_row-set-1_1_1420_.jpg"
    )

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    ocr = AwirosDualHeadOCR(
        device="gpu",
        selection="none",
        checkpoint_path=DEFAULT_FINETUNED_CHECKPOINT,
    )

    result = ocr.predict(image)

    print("\n" + "=" * 55)
    print("AWIROS FINE-TUNED DUAL-HEAD OCR RESULT")
    print("=" * 55)

    print(
        f"\nCTC Prediction: "
        f"{result['ctc']['text']}"
    )

    print(
        f"CTC Confidence: "
        f"{result['ctc']['confidence']:.4f}"
    )

    print(
        f"\nNRTR Prediction: "
        f"{result['nrtr']['text']}"
    )

    print(
        f"NRTR Confidence: "
        f"{result['nrtr']['confidence']:.4f}"
    )

    print(
        f"\nSelected Prediction: "
        f"{result['selected']}"
    )

    print(
        f"Selection Reason: "
        f"{result['selection_reason']}"
    )

    print("\n" + "=" * 55)
