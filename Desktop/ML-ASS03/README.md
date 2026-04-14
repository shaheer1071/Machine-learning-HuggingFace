# Vision Transformer (ViT) Image Classifier

An image classification app built with Hugging Face Transformers and Streamlit, using Google's `vit-base-patch16-224` model trained on ImageNet-1k.

## Model

- **Model:** `google/vit-base-patch16-224`
- **Architecture:** Vision Transformer (ViT)
- **Dataset:** ImageNet-1k (1000 classes)
- **Task:** Image Classification

## Project Structure

```
├── app.py           # Streamlit web UI
├── test_model.py    # Script to test the model via URL
└── README.md
```

## Setup

1. Clone the repo and install dependencies:

```bash
pip install transformers torch torchvision streamlit pillow requests tf-keras
```

2. Run the test script:

```bash
python test_model.py
```

3. Launch the web app:

```bash
streamlit run app.py
```

## Usage

- Open the app in your browser (default: `http://localhost:8501`)
- Upload any `.jpg`, `.jpeg`, or `.png` image
- The model returns the top 5 predicted classes with confidence scores

## Example Output

For an image of Minar-e-Pakistan:

```
- Flagpole, flagstaff: 0.4821
- Drilling platform, offshore rig: 0.1023
- Airship, dirigible: 0.0812
- Balloon: 0.0754
- Pole: 0.0601
```

> Note: The model is limited to ImageNet classes. It won't recognize landmarks or custom objects by name — it matches the closest visual pattern it was trained on.

## Notes

- First run downloads the model (~350MB) to your local Hugging Face cache
- Requires `tf-keras` for Transformers compatibility with Keras 3
