import os
import torch
import cv2
import gradio as gr
import random
import tempfile
import zipfile
import json
import shutil
import time
import numpy as np
from detectron2.utils.logger import setup_logger
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader

# Setup detectron2 logger
setup_logger()


def recursively_find_directories(root_dir, target_dirs=None):
    """
    Recursively search for target directories within a zip file extraction.
    This helps handle various zip file structures, where train/test might be
    nested within other directories.
    """
    if target_dirs is None:
        target_dirs = {}

    for item in os.listdir(root_dir):
        item_path = os.path.join(root_dir, item)

        # Check if this is a directory
        if os.path.isdir(item_path):
            # Check if this directory name is 'train' or 'test'
            if item.lower() == "train" and "train" not in target_dirs:
                target_dirs["train"] = item_path
            elif item.lower() == "test" and "test" not in target_dirs:
                target_dirs["test"] = item_path

            # Continue searching in subdirectories
            recursively_find_directories(item_path, target_dirs)

    return target_dirs


def find_json_files(directory, filename="_annotations.coco.json"):
    """Find JSON annotation files in the given directory"""
    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower() == filename.lower():
                return os.path.join(root, file)
    return None


def extract_and_register_dataset(zip_file_path):
    """Extract uploaded zip file and register the COCO dataset with improved directory finding"""
    temp_dir = tempfile.mkdtemp()

    try:
        # Verify and extract the zip file
        with zipfile.ZipFile(zip_file_path, "r") as zip_ref:
            # Check if the zip file is valid
            if zip_ref.testzip() is not None:
                return None, 0, "Invalid zip file"

            # Extract the contents
            zip_ref.extractall(temp_dir)

        # Recursively find train and test directories
        directories = recursively_find_directories(temp_dir)

        if "train" not in directories:
            return (
                None,
                0,
                "Could not find 'train' directory in the zip file. Please check your zip structure.",
            )
        if "test" not in directories:
            return (
                None,
                0,
                "Could not find 'test' directory in the zip file. Please check your zip structure.",
            )

        train_dir = directories["train"]
        test_dir = directories["test"]

        # Find annotation files (more flexible approach)
        train_annotations = find_json_files(train_dir)
        test_annotations = find_json_files(test_dir)

        if not train_annotations:
            return (
                None,
                0,
                "Missing '_annotations.coco.json' in train directory. Please check your dataset format.",
            )
        if not test_annotations:
            return (
                None,
                0,
                "Missing '_annotations.coco.json' in test directory. Please check your dataset format.",
            )

        # Unregister if already registered (to prevent duplicates)
        for dataset_name in ["my_dataset_train", "my_dataset_test"]:
            if dataset_name in DatasetCatalog.list():
                DatasetCatalog.remove(dataset_name)
                MetadataCatalog.remove(dataset_name)

        # Register datasets
        register_coco_instances("my_dataset_train", {}, train_annotations, train_dir)
        register_coco_instances("my_dataset_test", {}, test_annotations, test_dir)

        # Get class information from annotations
        try:
            with open(train_annotations, "r") as f:
                annotations = json.load(f)
                categories = annotations.get("categories", [])
                num_classes = len(categories)
                class_names = [category["name"] for category in categories]

                # Check if we have valid class information
                if num_classes == 0:
                    return (
                        None,
                        0,
                        "No classes found in the dataset. Please check your annotations.",
                    )

                # Store class names in metadata
                metadata = MetadataCatalog.get("my_dataset_train")
                metadata.thing_classes = class_names

                MetadataCatalog.get("my_dataset_test").thing_classes = class_names

                class_info = ", ".join(class_names)
                return (
                    temp_dir,
                    num_classes,
                    f"Dataset processed successfully! Found {num_classes} classes: {class_info}",
                )

        except Exception as e:
            return None, 0, f"Error processing annotation file: {str(e)}"

    except zipfile.BadZipFile:
        return (
            None,
            0,
            "File is not a valid zip file. Please upload a proper ZIP archive.",
        )
    except Exception as e:
        return None, 0, f"Error extracting zip file: {str(e)}"


def visualize_training_data():
    """Visualize sample images from the training dataset with improved error handling"""
    try:
        dataset_dicts = DatasetCatalog.get("my_dataset_train")
        if not dataset_dicts:
            return [], "No images found in the dataset."

        my_dataset_metadata = MetadataCatalog.get("my_dataset_train")

        # Select up to 5 random samples
        sample_count = min(5, len(dataset_dicts))
        if sample_count == 0:
            return [], "No images found in the dataset."

        sample_images = []
        for d in random.sample(dataset_dicts, sample_count):
            img_path = d["file_name"]

            # Check if file exists
            if not os.path.exists(img_path):
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue  # Skip if image cannot be read

            # Draw annotations on image
            visualizer = Visualizer(
                img[:, :, ::-1], metadata=my_dataset_metadata, scale=0.8
            )
            vis = visualizer.draw_dataset_dict(d)
            sample_images.append(vis.get_image()[:, :, ::-1])

        if not sample_images:
            return (
                [],
                "Could not load sample images. Check file permissions and image formats.",
            )

        return (
            sample_images,
            f"Showing {len(sample_images)} sample images with annotations",
        )

    except Exception as e:
        return [], f"Error visualizing training data: {str(e)}"


class ProgressTrainer(DefaultTrainer):
    """Custom trainer with progress reporting capabilities"""

    def __init__(self, cfg, progress_callback=None):
        super().__init__(cfg)
        self.progress_callback = progress_callback
        self.max_iter = cfg.SOLVER.MAX_ITER
        self.start_time = time.time()

    def after_step(self):
        super().after_step()
        # Update progress
        if self.progress_callback and self.iter % 5 == 0:  # Update every 5 iterations
            progress = self.iter / self.max_iter
            elapsed_time = time.time() - self.start_time

            # Calculate ETA
            if self.iter > 0:
                time_per_iter = elapsed_time / self.iter
                remaining_iters = self.max_iter - self.iter
                eta_seconds = remaining_iters * time_per_iter
                eta_min = int(eta_seconds / 60)
                eta_sec = int(eta_seconds % 60)

                message = f"Iteration {self.iter}/{self.max_iter} ({progress:.1%}) - ETA: {eta_min}m {eta_sec}s"
            else:
                message = f"Iteration {self.iter}/{self.max_iter} ({progress:.1%})"

            self.progress_callback(progress, message)


def train_model(
    model_arch,
    learning_rate,
    max_iter,
    batch_size_per_image,
    num_classes,
    progress=gr.Progress(),
):
    """Train the model with specified parameters and improved progress reporting"""
    cfg = get_cfg()

    # Set model architecture
    if model_arch == "Faster R-CNN":
        cfg.merge_from_file(
            model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
        )
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
            "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
        )
    elif model_arch == "RetinaNet":
        cfg.merge_from_file(
            model_zoo.get_config_file("COCO-Detection/retinanet_R_50_FPN_3x.yaml")
        )
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
            "COCO-Detection/retinanet_R_50_FPN_3x.yaml"
        )
    elif model_arch == "Mask R-CNN":
        cfg.merge_from_file(
            model_zoo.get_config_file(
                "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
            )
        )
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        )
    else:  # Default to Faster R-CNN
        cfg.merge_from_file(
            model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
        )
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
            "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
        )

    # Dataset configuration
    cfg.DATASETS.TRAIN = ("my_dataset_train",)
    cfg.DATASETS.TEST = ("my_dataset_test",)
    cfg.DATALOADER.NUM_WORKERS = 2

    # Solver configuration
    cfg.SOLVER.IMS_PER_BATCH = 2
    cfg.SOLVER.BASE_LR = float(learning_rate)
    cfg.SOLVER.MAX_ITER = int(max_iter)
    cfg.SOLVER.STEPS = []  # No learning rate decay

    # ROI configuration
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = int(batch_size_per_image)
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes

    # Output directory
    output_dir = os.path.join(tempfile.gettempdir(), "detectron2_output")
    os.makedirs(output_dir, exist_ok=True)
    cfg.OUTPUT_DIR = output_dir

    progress(0, desc="Initializing training...")

    # Progress update callback
    def update_progress(value, message):
        progress(value, desc=message)

    # Create trainer and start training
    trainer = ProgressTrainer(cfg, update_progress)
    trainer.resume_or_load(resume=False)

    try:
        trainer.train()
        progress(1.0, desc="Training complete!")
        return cfg, "Training completed successfully!"
    except Exception as e:
        progress(1.0, desc="Training failed!")
        return None, f"Error during training: {str(e)}"


def evaluate_model(cfg):
    """Evaluate the trained model on test data with more comprehensive metrics"""
    if cfg is None:
        return "No trained model found. Please train a model first."

    try:
        model_path = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")
        if not os.path.exists(model_path):
            return "Model file not found. Training may have failed."

        cfg.MODEL.WEIGHTS = model_path
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # Set threshold for this model
        predictor = DefaultPredictor(cfg)

        # Evaluation metrics
        evaluator = COCOEvaluator("my_dataset_test", output_dir=cfg.OUTPUT_DIR)
        val_loader = build_detection_test_loader(cfg, "my_dataset_test")
        eval_results = inference_on_dataset(predictor.model, val_loader, evaluator)

        # Prepare results for display with better formatting
        result_text = "📊 Evaluation Results:\n" + "=" * 40 + "\n"

        if not eval_results:
            return "Evaluation completed but no results were produced. Check your test dataset."

        for task, metrics in eval_results.items():
            result_text += f"\n🔍 {task}:\n" + "-" * 40 + "\n"

            # AP metrics first
            ap_metrics = {k: v for k, v in metrics.items() if k.startswith("AP")}
            for metric_name, metric_value in ap_metrics.items():
                result_text += f"  {metric_name}: {metric_value:.4f}\n"

            # Other metrics
            other_metrics = {k: v for k, v in metrics.items() if not k.startswith("AP")}
            for metric_name, metric_value in other_metrics.items():
                result_text += f"  {metric_name}: {metric_value:.4f}\n"

        return result_text

    except Exception as e:
        return f"Error during evaluation: {str(e)}"


def predict_image(cfg, image, confidence_threshold=0.5):
    """Run inference on a single image with adjustable confidence threshold"""
    if cfg is None:
        return None, "No trained model found. Please train a model first."

    try:
        # Load model with the trained weights
        model_path = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")
        if not os.path.exists(model_path):
            return None, "Model file not found. Training may have failed."

        cfg.MODEL.WEIGHTS = model_path
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = confidence_threshold
        predictor = DefaultPredictor(cfg)

        # Convert PIL Image to OpenCV format
        img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        # Run prediction
        outputs = predictor(img)

        # Visualize the results
        v = Visualizer(
            img[:, :, ::-1],
            metadata=MetadataCatalog.get("my_dataset_test"),
            scale=1.0,
            instance_mode=ColorMode.IMAGE_BW,  # Better visualization with B&W instances
        )
        result = v.draw_instance_predictions(outputs["instances"].to("cpu"))

        # Get detection details
        instances = outputs["instances"].to("cpu")
        num_instances = len(instances)

        # Create detection details text
        class_names = MetadataCatalog.get("my_dataset_test").thing_classes
        details = f"🔍 Detection Results:\n" + "=" * 30 + "\n"
        details += f"Found {num_instances} instances\n\n"

        if num_instances > 0:
            pred_classes = instances.pred_classes.numpy()
            pred_scores = instances.scores.numpy()

            # Group by class for better readability
            class_counts = {}
            for i in range(num_instances):
                class_id = pred_classes[i]
                class_name = (
                    class_names[class_id]
                    if class_id < len(class_names)
                    else f"Class {class_id}"
                )
                score = pred_scores[i]

                if class_name not in class_counts:
                    class_counts[class_name] = []
                class_counts[class_name].append(score)

            # Display results grouped by class
            for class_name, scores in class_counts.items():
                avg_score = sum(scores) / len(scores)
                details += f"• {class_name} ({len(scores)})\n"
                details += f"  - Average confidence: {avg_score:.2%}\n"
                details += (
                    f"  - Score range: {min(scores):.2%} to {max(scores):.2%}\n\n"
                )

        return result.get_image()[:, :, ::-1], details

    except Exception as e:
        return None, f"Error during prediction: {str(e)}"


def cleanup(temp_dir):
    """Clean up temporary files"""
    if temp_dir and os.path.exists(temp_dir):
        try:
            shutil.rmtree(temp_dir)
            return True
        except Exception as e:
            print(f"Error cleaning up temp directory: {str(e)}")
            return False
    return True


# Define Gradio interface with improved UI
def create_interface():
    with gr.Blocks(
        title="Plant Disease Detection System", theme=gr.themes.Soft()
    ) as app:
        # Global state variables
        temp_dir_state = gr.State(None)
        num_classes_state = gr.State(0)
        trained_cfg_state = gr.State(None)

        # Header
        with gr.Row():
            with gr.Column():
                gr.Markdown(
                    """
                    # 🌿 Plant Disease Detection System
                    
                    ### An AI-powered tool for detecting plant diseases using computer vision
                    
                    This application helps you train a custom model to detect plant diseases from images.
                    Follow the three steps below:
                    
                    1. Upload your dataset
                    2. Train a custom detection model
                    3. Detect diseases in new plant images
                    """
                )

        # Main navigation tabs
        with gr.Tabs() as tabs:
            # Dataset Tab
            with gr.Tab("1️⃣ Dataset Setup", id="dataset_tab"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown(
                            """
                            ### Upload Your Dataset
                            
                            The dataset should be in COCO format, containing:
                            - A `train` directory with training images and annotations
                            - A `test` directory with testing images and annotations
                            - Each directory should contain a `_annotations.coco.json` file
                            
                            Package everything in a ZIP file and upload it below.
                            """
                        )

                        upload_input = gr.File(
                            label="Upload Dataset (ZIP file)",
                            file_types=[".zip"],
                            file_count="single",
                        )

                        with gr.Row():
                            upload_button = gr.Button(
                                "Process Dataset", variant="primary", size="lg"
                            )
                            view_samples_button = gr.Button(
                                "View Sample Images", size="lg"
                            )

                        upload_output = gr.Textbox(
                            label="Dataset Status",
                            placeholder="Upload and process a dataset to see status...",
                            interactive=False,
                        )

                        dataset_info = gr.Markdown("")

                with gr.Row():
                    sample_view = gr.Gallery(
                        label="Sample Training Images",
                        columns=[3],
                        height="auto",
                        object_fit="contain",
                    )
                    sample_status = gr.Textbox(label="Sample Status", visible=False)

            # Training Tab
            with gr.Tab("2️⃣ Model Training", id="training_tab"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown(
                            """
                            ### Model Configuration
                            
                            Select the model architecture and training parameters.
                            Adjust these based on your dataset size and available computing resources.
                            """
                        )

                        model_arch = gr.Dropdown(
                            ["Faster R-CNN", "RetinaNet", "Mask R-CNN"],
                            label="Model Architecture",
                            value="Faster R-CNN",
                            info="Faster R-CNN is generally a good starting point",
                        )

                        learning_rate = gr.Slider(
                            minimum=0.0001,
                            maximum=0.01,
                            step=0.0001,
                            value=0.0025,
                            label="Learning Rate",
                            info="Controls how quickly the model parameters are updated",
                        )

                        max_iter = gr.Slider(
                            minimum=100,
                            maximum=5000,
                            step=100,
                            value=1000,
                            label="Max Iterations",
                            info="More iterations generally improve results but take longer to train",
                        )

                        batch_size = gr.Slider(
                            minimum=32,
                            maximum=512,
                            step=32,
                            value=128,
                            label="Batch Size Per Image",
                            info="Larger batch sizes can improve training stability",
                        )

                        train_button = gr.Button(
                            "Train Model", variant="primary", size="lg"
                        )

                    with gr.Column(scale=1):
                        gr.Markdown("### Training Progress")

                        training_output = gr.Textbox(
                            label="Training Status",
                            placeholder="Start training to see progress...",
                            interactive=False,
                            lines=10,
                        )

                        with gr.Row():
                            training_progress = gr.Textbox(
                                label="Current Progress",
                                value="Ready to train",
                                interactive=False,
                            )

                with gr.Row():
                    evaluate_button = gr.Button("Evaluate Model", size="lg")
                    evaluation_output = gr.Textbox(
                        label="Evaluation Results",
                        placeholder="Evaluate the model to see metrics...",
                        interactive=False,
                        lines=15,
                    )

            # Detection Tab
            with gr.Tab("3️⃣ Disease Detection", id="detection_tab"):
                gr.Markdown(
                    """
                    ### Detect Diseases in Plant Images
                    
                    Upload an image of a plant to detect diseases and other conditions.
                    The model will analyze the image and highlight any detected issues.
                    """
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        image_input = gr.Image(
                            label="Upload Plant Image", type="pil", tool="select"
                        )

                        confidence_threshold = gr.Slider(
                            minimum=0.1,
                            maximum=0.9,
                            step=0.05,
                            value=0.5,
                            label="Confidence Threshold",
                            info="Lower values detect more objects but may increase false positives",
                        )

                        predict_button = gr.Button(
                            "Detect Diseases", variant="primary", size="lg"
                        )

                    with gr.Column(scale=1):
                        image_output = gr.Image(label="Detection Result", type="numpy")

                        prediction_details = gr.Textbox(
                            label="Detection Details",
                            placeholder="Upload an image and click 'Detect Diseases' to analyze...",
                            interactive=False,
                            lines=10,
                        )

            # Help Tab
            with gr.Tab("❓ Help & Information", id="help_tab"):
                gr.Markdown(
                    r"""
                    # Help & Information
                    
                    ## About This Application
                    
                    This is a plant disease detection system built with Detectron2 and Gradio. It allows you to:
                    
                    - Upload your own custom dataset in COCO format
                    - Train a state-of-the-art object detection model
                    - Detect plant diseases in new images
                    
                    ## Dataset Requirements
                    
                    Your dataset should be organized in COCO format:
                    
                    ```
                    dataset_zip/
                    ├── train/
                    │   ├── image1.jpg
                    │   ├── image2.jpg
                    │   └── _annotations.coco.json
                    ├── test/
                    │   ├── image1.jpg
                    │   ├── image2.jpg
                    │   └── _annotations.coco.json
                    ```
                    
                    The annotation files should follow the COCO JSON format with categories, images, and annotations.
                    
                    ## Model Selection Guide
                    
                    - **Faster R-CNN**: Good balance of accuracy and speed, suitable for most plant disease detection tasks
                    - **RetinaNet**: Focused on improving detection of small objects, may be slower
                    - **Mask R-CNN**: Can generate segmentation masks along with bounding boxes, useful for precise disease area identification
                    
                    ## Troubleshooting
                    
                    Common issues:
                    
                    1. **"Missing directory" errors**: Ensure your ZIP file contains the correct directory structure
                    2. **Model training failures**: Try reducing batch size or max iterations
                    3. **Poor detection results**: Try adjusting the confidence threshold or training for more iterations
                    
                    ## Citation
                    
                    If you use this application in your research, please cite:
                    
                    ```
                    Detectron2:
                    @misc{wu2019detectron2,
                      author =       {Yuxin Wu and Alexander Kirillov and Francisco Massa and
                                      Wan-Yen Lo and Ross Girshick},
                      title =        {Detectron2},
                      howpublished = {\url{https://github.com/facebookresearch/detectron2}},
                      year =         {2019}
                    }
                    ```
                    """
                )

        # Define interface logic
        def process_dataset_wrapper(zip_file, temp_dir_state, num_classes_state):
            if zip_file is None:
                return (
                    "Please upload a dataset zip file.",
                    temp_dir_state,
                    num_classes_state,
                    "No dataset uploaded.",
                )

            try:
                # Clean up previous dataset if exists
                if temp_dir_state is not None:
                    cleanup(temp_dir_state)

                temp_dir, num_classes, message = extract_and_register_dataset(
                    zip_file.name
                )

                if temp_dir is None:
                    return (
                        f"❌ {message}",
                        temp_dir_state,
                        num_classes_state,
                        "Dataset processing failed.",
                    )

                class_info = ""
                if num_classes > 0:
                    class_names = MetadataCatalog.get("my_dataset_train").thing_classes
                    class_info = f"""
                    ## Dataset Information
                    
                    - **Classes:** {num_classes}
                    - **Class Names:** {', '.join(class_names)}
                    - **Directories:** Train and Test successfully located
                    - **Status:** Ready for training
                    
                    You can click "View Sample Images" to see examples from your dataset.
                    """

                return f"✅ {message}", temp_dir, num_classes, class_info

            except Exception as e:
                return (
                    f"❌ Error processing dataset: {str(e)}",
                    temp_dir_state,
                    num_classes_state,
                    "Dataset processing failed.",
                )

        def view_samples_wrapper(temp_dir_state):
            if temp_dir_state is None:
                return [], "Please upload and process a dataset first."

            try:
                sample_images, message = visualize_training_data()
                return sample_images, message
            except Exception as e:
                return [], f"Error viewing samples: {str(e)}"

        def train_model_wrapper(
            model_arch,
            learning_rate,
            max_iter,
            batch_size,
            num_classes_state,
            trained_cfg_state,
            progress=gr.Progress(),
        ):
            if num_classes_state is None or num_classes_state < 1:
                return (
                    "❌ Please upload and process a valid dataset first.",
                    trained_cfg_state,
                    "No dataset available",
                )

            try:
                progress(0, desc="Initializing training...")

                train_start = (
                    "🚀 Starting training with the following configuration:\n\n"
                )
                train_start += f"- Model: {model_arch}\n"
                train_start += f"- Learning Rate: {learning_rate}\n"
                train_start += f"- Max Iterations: {max_iter}\n"
                train_start += f"- Batch Size: {batch_size}\n"
                train_start += f"- Classes: {num_classes_state}\n\n"
                train_start += "Training has started. This may take a while depending on your settings...\n"

                yield train_start, trained_cfg_state, "Training initialized..."

                trained_cfg, message = train_model(
                    model_arch,
                    learning_rate,
                    max_iter,
                    batch_size,
                    num_classes_state,
                    progress,
                )

                if trained_cfg is None:
                    yield f"❌ {message}", trained_cfg_state, "Training failed"
                else:
                    complete_message = (
                        train_start
                        + f"\n✅ {message}\n\nYou can now evaluate the model or detect diseases in plant images."
                    )
                    yield complete_message, trained_cfg, "Training completed!"

            except Exception as e:
                yield f"❌ Error during training: {str(e)}", trained_cfg_state, "Training error occurred"

        def evaluate_model_wrapper(trained_cfg_state):
            if trained_cfg_state is None:
                return "❌ Please train a model first."

            try:
                return evaluate_model(trained_cfg_state)
            except Exception as e:
                return f"❌ Error during evaluation: {str(e)}"

        def predict_wrapper(image, confidence, trained_cfg_state):
            if trained_cfg_state is None:
                return None, "❌ Please train a model first."
            if image is None:
                return None, "❌ Please upload an image."

            try:
                result_img, details = predict_image(
                    trained_cfg_state, image, confidence
                )
                return result_img, details
            except Exception as e:
                return None, f"❌ Error during prediction: {str(e)}"

        # Connect interface components
        upload_button.click(
            process_dataset_wrapper,
            inputs=[upload_input, temp_dir_state, num_classes_state],
            outputs=[upload_output, temp_dir_state, num_classes_state, dataset_info],
        )

        view_samples_button.click(
            view_samples_wrapper,
            inputs=[temp_dir_state],
            outputs=[sample_view, sample_status],
        )

        train_button.click(
            train_model_wrapper,
            inputs=[
                model_arch,
                learning_rate,
                max_iter,
                batch_size,
                num_classes_state,
                trained_cfg_state,
            ],
            outputs=[training_output, trained_cfg_state, training_progress],
        )
        evaluate_button.click(
            evaluate_model_wrapper,
            inputs=[trained_cfg_state],
            outputs=[evaluation_output],
        )

        predict_button.click(
            predict_wrapper,
            inputs=[image_input, confidence_threshold, trained_cfg_state],
            outputs=[image_output, prediction_details],
        )

        # Tab navigation suggestions
        upload_button.click(
            lambda: gr.update(selected="training_tab"),
            outputs=tabs,
        )

        train_button.click(
            lambda: gr.update(selected="detection_tab"),
            outputs=tabs,
        )

        # Cleanup on app closure
        app.load(lambda: None, inputs=None, outputs=None)

    # Launch the app
    return app


if __name__ == "__main__":
    app = create_interface()
    app.queue()  # Enable queuing
    app.launch(share=True)
