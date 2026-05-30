# Explainable Plant Disease Classification Using Fine Tuned Deep Learning Models

## Live Demo

Live app: https://huggingface.co/spaces/Musfirah1/plant-disease-classifier

## Project Overview

This project is an AI based plant disease classification system that predicts plant disease categories from leaf images. The system uses three fine tuned deep learning models and provides individual predictions, confidence scores, top three predictions, weighted ensemble output and Grad CAM visual explanation.

## Dataset

A balanced subset of the New Plant Diseases Dataset was used.

| Split | Images |
|---|---:|
| Training | 17,480 |
| Validation | 3,724 |
| Test | 3,800 |
| Total | 25,004 |

The dataset contains 38 healthy and diseased plant leaf classes.

## Models Used

| Model | Test Accuracy | Macro F1 Score | Weighted F1 Score |
|---|---:|---:|---:|
| MobileNetV3Large | 97.47% | 97.48% | 97.48% |
| EfficientNetV2B0 | 96.55% | 96.54% | 96.54% |
| ConvNeXtTiny | 97.18% | 97.17% | 97.17% |

## Weighted Ensemble

The final prediction is generated using a weighted ensemble:

| Model | Weight |
|---|---:|
| MobileNetV3Large | 0.40 |
| ConvNeXtTiny | 0.35 |
| EfficientNetV2B0 | 0.25 |

## Main Features

1. Leaf image upload
2. Prediction from three fine tuned models
3. Weighted ensemble prediction
4. Confidence scores
5. Top three predictions
6. Grad CAM visual explanation
7. Streamlit based user interface
8. Docker deployment on Hugging Face Spaces

## Technologies Used

Python, TensorFlow, Keras, Streamlit, NumPy, Pandas, Matplotlib, PIL, Docker and Hugging Face Spaces.

## How to Run Locally

The trained model files are not included in this GitHub repository because of their size. They are used in the live Hugging Face deployment.

To run locally, place the trained models inside a `models` folder:

```text
models/
    MobileNetV3Large_25000_final.keras
    EfficientNetV2B0_25000_final.keras
    ConvNeXtTiny_25000_final.keras
    class_names.json