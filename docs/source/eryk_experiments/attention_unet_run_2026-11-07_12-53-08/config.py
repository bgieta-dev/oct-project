import os
import torch
from dotenv import load_dotenv

load_dotenv(override=True)

# Paths
DATA_DIR = r"C:\Users\Eryk\Documents\Studia\inzynierska\OCT_project\data_folder"
IMG_DIR = os.path.join(DATA_DIR, "cropped_images")
MASK_DIR = os.path.join(DATA_DIR, "cropped_masks")

# Model Configuration
MODEL_NAME = "attention_unet"
ENCODER_NAME = "resnet34"
ENCODER_WEIGHTS = "imagenet"
DECODER_ATTENTION_TYPE = "scse"

IN_CHANNELS = 3       # 2D OCT grayscale
NUM_LABELS = 4           # Background + IRF + SRF + PED
NUM_CLASSES = 4

USE_MULTIMODAL = False
USE_25D = IN_CHANNELS > 1

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training Hyperparameters
LR = 1e-4
EPOCHS = 100
OPTIMIZER_TYPE = "AdamW"
WEIGHT_DECAY = 1e-4

USE_AMP = True
VAL_INTERVAL = 1
EARLY_STOPPING_PATIENCE = 20

# Loss: Dice + BCE
USE_DYNAMIC_WEIGHTS = True
USE_DICE_BCE = True

CLASS_WEIGHTS = [
    0.2,   # Background
    5.0,   # IRF
    2.0,   # SRF
    2.0    # PED
]

# Image preprocessing
USE_CLAHE = False

# Post-processing
MIN_REGION_SIZE = 0

# Class Definitions
CLASS_NAMES = {
    0: "Background",
    1: "IRF",
    2: "SRF",
    3: "PED"
}

# Evaluation
USE_TTA = False
TTA_SCALES = [0.8, 1.0, 1.2]

# Augmentation Settings — zachowane jak w SegFormerze
AUG_SIZE = (512, 512)
AUG_SCALE = (0.8, 1.0)

AUG_PROBS = {
    "flip": 0.5,
    "rotate": 0.5,
    "brightness": 0.2,
    "noise": 0.2
}

# Notifications



# Fixed training configuration
BATCH_SIZE = 32
ACCUMULATION_STEPS = 1
EFFECTIVE_BATCH_SIZE = BATCH_SIZE * ACCUMULATION_STEPS