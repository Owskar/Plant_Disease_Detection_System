# Plant Disease Detection System

Train and run a plant-leaf disease detector in the browser. A Gradio app wraps Detectron2 so you can upload a COCO-format dataset, train a Faster R-CNN, RetinaNet or Mask R-CNN model, evaluate it and run detection on new leaf images, all without writing code.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Detectron2](https://img.shields.io/badge/Detectron2-4B32C3)
![Gradio](https://img.shields.io/badge/Gradio-F97316?logo=gradio&logoColor=white)

## How it works

The app (`plant_disease.py`) has four tabs:

1. **Dataset Setup:** upload a zipped COCO dataset; the app finds the `_annotations.coco.json` files, registers the train and test splits and previews annotated samples.
2. **Model Training:** choose Faster R-CNN, RetinaNet or Mask R-CNN from the Detectron2 model zoo and hyperparameters (iterations, learning rate, batch size) and train with a live progress bar.
3. **Disease Detection:** upload a leaf image, set a confidence threshold and see the detected disease regions drawn on the image.
4. **Help & Information:** usage notes.

Evaluation uses Detectron2's `COCOEvaluator` on the test split.

## Dataset

`train/`, `valid/` and `test/` hold a leaf-disease dataset exported from Roboflow Universe in COCO format, licensed CC BY 4.0. See `README.dataset.txt` and `README.roboflow.txt` for attribution.

## Run locally

A CUDA GPU is strongly recommended for training.

```bash
git clone https://github.com/Owskar/Plant_Disease_Detection_System.git
cd Plant_Disease_Detection_System
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install 'git+https://github.com/facebookresearch/detectron2.git'
python plant_disease.py
```

Gradio prints a local URL (and a temporary public link) to open the app.
