"""the CNN detector that predicts lesion boxes and disease labels.
separate instances will be trained on original images and HSV-masked images.
"""

from __future__ import annotations

import torch

#imports the detector architecture and its pretrained weights
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

#imports the detector type and the prediction head we'll use
from torchvision.models.detection.faster_rcnn import (
    FasterRCNN,
    FastRCNNPredictor,
)


#these numbers label individual boxes, not the entire image
#0 is reserved for background. healthy images have no lesion boxes.
CLASSES = (
    "background",
    "apple_scab",
    "black_rot",
    "cedar_apple_rust",
)


def build_detector(pretrained: bool = True) -> FasterRCNN:
    """Build Faster R-CNN with a MobileNetV3 backbone for our three diseases."""

    #loads pretrained detection weights unless we disable them for testing
    #the first use may download these weights
    weights = (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        if pretrained
        else None
    )

    #creates the full object detector
    #weights_backbone=None prevents a separate backbone download
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=weights,
        weights_backbone=None,
    )

    #gets the number of features entering the original classification layer
    predictor = model.roi_heads.box_predictor

    #checks the prediction head's type so Pylance recognizes its layers
    if not isinstance(predictor, FastRCNNPredictor):
        raise TypeError("expected a FastRCNNPredictor")

    in_features = predictor.cls_score.in_features

    #replaces the original prediction head with one for our four classes
    #the new head predicts both disease classes and box coordinates
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        len(CLASSES),
    )

    #returns the model. creating it doesn't train it.
    return model

def device() -> torch.device:
    """Use an NVIDIA CUDA GPU when available, otherwise use the CPU."""

    #this doesn't select Apple Metal; a Mac without CUDA uses the CPU
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )