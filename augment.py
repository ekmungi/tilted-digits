"""Image transforms for MNIST: normalisation, a random rotation for training, and the fixed tilt of the validation
pictures.

The project asks how well a digit reader reads digits tilted by up to 45 degrees either way. Its validation pictures
are therefore each turned once, by an angle that depends only on the picture's number in the MNIST training file, so
every run is judged on exactly the same tilted pictures and the viewer Inferra can show those same pictures.

Reads: only the switches and limits passed by the caller.
Writes or returns: a torchvision transform that turns a picture into a normalised tensor, augmented when asked; the
fixed tilt angle of a picture; a picture turned by an angle.
Used by: data.py (the training, validation and test sets and the tilted validation pictures), export_cases.py (the
tilted pictures Inferra shows), notebooks/01_helpers.ipynb (helper 2 shows the augmentation),
tests/test_data_augment.py and tests/test_tilt.py.
"""
import random

from PIL import Image
from torchvision import transforms

# MNIST channel statistics, the standard normalisation for this dataset.
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

# The tilt of the validation pictures: up to this many degrees either way. The limit is the question's own choice. A 6
# and a 9 are still different at 45 degrees; they look alike when one of them is turned by about 90 degrees.
VALIDATION_TILT = 45.0
# The seed of the fixed angles; changing it changes which angle each validation picture gets, and so the measure.
TILT_SEED = 2026


def build_transform(augment_train=False, degrees=10.0):
    """Returns the transform pipeline; with augment_train=True it adds a random rotation up to `degrees` either
    way about the centre, and nothing else, so that a gain in training can only come from the rotation."""
    steps = []
    if augment_train:
        # 10 degrees keeps every digit readable; the project's improvement round widens it to the tilt it is judged on.
        # The blending of neighbouring pixels is the one tilt_picture uses, so training and scoring redraw a turned
        # picture the same way; the library's default would copy the nearest pixel instead.
        steps.append(transforms.RandomRotation(degrees, interpolation=transforms.InterpolationMode.BILINEAR, fill=0))
    steps += [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]
    return transforms.Compose(steps)


def tilt_angle(number, max_degrees, seed=TILT_SEED):
    """Returns the fixed angle, in degrees between -max_degrees and +max_degrees, of the picture with this number.

    The angle depends only on the seed and the number, so it is the same on every computer, in every run and in the
    Inferra export. A limit of 0 gives 0.
    """
    if not max_degrees:
        return 0.0
    # A string seed is hashed the same way in every Python process, unlike hash() of a tuple
    return random.Random(f"{seed}:{number}").uniform(-max_degrees, max_degrees)


def tilt_picture(picture, angle):
    """Returns the PIL picture turned about its centre by `angle` degrees (positive turns anticlockwise), with black
    filled in at the corners and the size kept; an angle of 0 returns the picture unchanged."""
    if not angle:
        return picture
    return picture.rotate(angle, resample=Image.BILINEAR, fillcolor=0)
