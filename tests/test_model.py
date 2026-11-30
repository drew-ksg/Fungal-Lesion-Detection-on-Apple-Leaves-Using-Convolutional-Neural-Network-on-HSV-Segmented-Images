"""Check the detector setup without needing the actual dataset.
the tests use random model weights and a fake image.
"""

from pyexpat import model

from cv2 import transform
import torch

from src.cnn.model import CLASSES, build_detector
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.transform import GeneralizedRCNNTransform

def test_detector_has_four_outputs():
    #creates the detector without downloading pretrained weights
    model = build_detector(pretrained=False)

    #checks that the disease numbers stay in the expected order
    assert CLASSES == (
        "background",
        "apple_scab",
        "black_rot",
        "cedar_apple_rust",
    )

    #checks the head's type so Pylance recognizes its layers
    predictor = model.roi_heads.box_predictor
    assert isinstance(predictor, FastRCNNPredictor)

    #one classification score per class
    assert predictor.cls_score.out_features == 4

    #four coordinate adjustments per class
    assert predictor.bbox_pred.out_features == 16


def test_detector_predicts_boxes_on_fake_image():
    #uses random weights so the test doesn't require internet access
    model = build_detector(pretrained=False)

    transform = model.transform
    assert isinstance(transform, GeneralizedRCNNTransform)

    model.transform = GeneralizedRCNNTransform(
        min_size=64,
        max_size=64,
        image_mean=transform.image_mean,
        image_std=transform.image_std,
    )

    #switches from training mode to prediction mode
    model.eval()

    #creates a black RGB image with values between 0 and 1
    #the shape is channels, height, width
    image = torch.zeros((3, 64, 64))

    #disables gradient tracking because we're not training
    with torch.inference_mode():
        #the detector expects a list of images, even for one image
        predictions = model([image])

    #gets the result for the first image
    prediction = predictions[0]

    #checks that the detector returns the expected information
    assert set(prediction) == {"boxes", "labels", "scores"}

    #each predicted box should contain four coordinates
    assert prediction["boxes"].shape[1] == 4

    #each box should have a matching disease label and confidence score
    assert len(prediction["boxes"]) == len(prediction["labels"])
    assert len(prediction["labels"]) == len(prediction["scores"])