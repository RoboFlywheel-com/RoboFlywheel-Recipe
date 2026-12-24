"""Text-prompted SAM3 hand detection shared by the box and pose operators."""

from __future__ import annotations

import math
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from recipe.common.core.stage_runtime import ModelAssetSpec

SAM3_CODE_REVISION = "f1647e8d0c1d280991f4d1b7d974c2704537fe66"
SAM3_TIMM_VERSION = "1.0.17"
SAM3_DEPENDENCIES = (
    "torch==2.8.0",
    "torchvision==0.23.0",
    "sam3==0.1.0",
    f"timm=={SAM3_TIMM_VERSION}",
)


def sam3_model_asset() -> ModelAssetSpec:
    from recipe.common.core.stage_runtime import ModelAssetSpec, ModelFileSpec

    return ModelAssetSpec(
        name="sam3",
        files=(
            ModelFileSpec(
                name="sam3.pt",
                sha256="9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e",
                source="hf://facebook/sam3/sam3.pt",
                revision="3c879f39826c281e95690f02c7821c4de09afae7",
            ),
        ),
    )


class Sam3HandDetector:
    """Run the image model on a BGR frame and return original-pixel XYXY candidates."""

    def __init__(self, checkpoint: Path, threshold: float, *, include_masks: bool = True) -> None:
        self.torch = import_module("torch")
        if not self.torch.cuda.is_available() or not self.torch.cuda.is_bf16_supported():
            raise RuntimeError("SAM3 hand detection requires a CUDA GPU with BF16 support")
        self.cv2 = import_module("cv2")
        self.image = import_module("PIL.Image")
        self.threshold = threshold
        self.include_masks = include_masks
        tf32 = self.torch.backends.cuda.matmul.allow_tf32, self.torch.backends.cudnn.allow_tf32
        try:
            build = import_module("sam3.model_builder").build_sam3_image_model
            processor = import_module("sam3.model.sam3_image_processor").Sam3Processor
            model = build(
                checkpoint_path=str(checkpoint),
                device="cuda",
                load_from_HF=False,
                enable_inst_interactivity=False,
            )
            self.processor = processor(model, confidence_threshold=threshold)
        finally:
            self.torch.backends.cuda.matmul.allow_tf32, self.torch.backends.cudnn.allow_tf32 = tf32

    def detect(self, frame: Any) -> list[dict[str, Any]]:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("SAM3 hand detection requires a three-channel BGR frame")
        height, width = frame.shape[:2]
        candidates: list[dict[str, Any]] = []
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
            state = self.processor.set_image(self.image.fromarray(rgb))
            for side in ("left", "right"):
                result = self.processor.set_text_prompt(prompt=f"{side} hand", state=state)
                boxes = result["boxes"].float().cpu().tolist()
                scores = result["scores"].float().cpu().tolist()
                masks = None
                if self.include_masks:
                    masks = result["masks"]
                    if (
                        masks.shape != (len(scores), 1, height, width)
                        or masks.dtype != self.torch.bool
                    ):
                        raise ValueError("SAM3 masks do not match the original image")
                for index, (box, score) in enumerate(zip(boxes, scores, strict=True)):
                    if (
                        len(box) != 4
                        or not all(math.isfinite(value) for value in box)
                        or box[2] <= box[0]
                        or box[3] <= box[1]
                        or not 0 <= score <= 1
                    ):
                        raise ValueError("SAM3 returned an invalid hand box or confidence")
                    if score > self.threshold:
                        candidate = {"side": side, "xyxy": box, "confidence": score}
                        if masks is not None:
                            candidate["mask"] = masks[index, 0]
                        candidates.append(candidate)
        return candidates
