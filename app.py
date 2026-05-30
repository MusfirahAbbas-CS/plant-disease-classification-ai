import os
import json

import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="Plant Disease Classifier",
    page_icon="🌿",
    layout="wide"
)


IMG_SIZE = 224
MODEL_DIR = "models"

MOBILENET_PATH = os.path.join(MODEL_DIR, "MobileNetV3Large_25000_final.keras")
EFFICIENTNET_PATH = os.path.join(MODEL_DIR, "EfficientNetV2B0_25000_final.keras")
CONVNEXT_PATH = os.path.join(MODEL_DIR, "ConvNeXtTiny_25000_final.keras")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")


st.markdown(
    """
    <style>
    .main {
        background-color: #f7faf7;
    }

    .title-box {
        background: linear-gradient(135deg, #1b5e20, #43a047);
        padding: 28px;
        border-radius: 22px;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0px 4px 18px rgba(0,0,0,0.12);
    }

    .title-box h1 {
        color: white;
        font-size: 42px;
        margin-bottom: 5px;
    }

    .title-box p {
        color: #e8f5e9;
        font-size: 18px;
        margin-top: 0px;
    }

    .result-card {
        background-color: white;
        padding: 20px;
        border-radius: 18px;
        box-shadow: 0px 4px 14px rgba(0,0,0,0.08);
        border-left: 7px solid #43a047;
        margin-bottom: 15px;
    }

    .ensemble-card {
        background: linear-gradient(135deg, #e8f5e9, #ffffff);
        padding: 24px;
        border-radius: 20px;
        box-shadow: 0px 4px 16px rgba(0,0,0,0.10);
        border: 2px solid #43a047;
        margin-bottom: 18px;
    }

    .small-heading {
        font-size: 22px;
        font-weight: 700;
        color: #1b5e20;
        margin-bottom: 10px;
    }

    .model-name {
        font-size: 20px;
        font-weight: 700;
        color: #1b5e20;
    }

    .prediction-text {
        font-size: 18px;
        font-weight: 600;
        color: #263238;
    }

    .confidence-text {
        font-size: 26px;
        font-weight: 800;
        color: #2e7d32;
    }

    .upload-box {
        background-color: white;
        padding: 22px;
        border-radius: 18px;
        box-shadow: 0px 4px 14px rgba(0,0,0,0.08);
        margin-bottom: 20px;
    }

    .stDataFrame {
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_resource
def load_models():
    mobilenet_model = tf.keras.models.load_model(MOBILENET_PATH, compile=False)
    efficientnet_model = tf.keras.models.load_model(EFFICIENTNET_PATH, compile=False)
    convnext_model = tf.keras.models.load_model(CONVNEXT_PATH, compile=False)
    return mobilenet_model, efficientnet_model, convnext_model


@st.cache_data
def load_class_names():
    with open(CLASS_NAMES_PATH, "r") as file:
        class_names = json.load(file)
    return class_names


def clean_class_name(class_name):
    return class_name.replace("___", "  |  ").replace("_", " ")


def preprocess_image(uploaded_image):
    image = Image.open(uploaded_image).convert("RGB")
    image_resized = image.resize((IMG_SIZE, IMG_SIZE))
    image_array = np.array(image_resized)
    image_batch = np.expand_dims(image_array, axis=0)
    return image, image_batch


def predict_single_model(model, image_batch, class_names):
    probabilities = model.predict(image_batch, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index])

    top_3_indices = np.argsort(probabilities)[-3:][::-1]

    top_3_results = []

    for index in top_3_indices:
        top_3_results.append(
            {
                "Class": clean_class_name(class_names[int(index)]),
                "Confidence": f"{float(probabilities[index]) * 100:.2f}%"
            }
        )

    return predicted_index, predicted_class, confidence, probabilities, top_3_results


def create_ensemble_prediction(
    mobilenet_probs,
    efficientnet_probs,
    convnext_probs,
    class_names
):
    mobilenet_weight = 0.40
    convnext_weight = 0.35
    efficientnet_weight = 0.25

    ensemble_probs = (
        mobilenet_weight * mobilenet_probs
        +
        convnext_weight * convnext_probs
        +
        efficientnet_weight * efficientnet_probs
    )

    predicted_index = int(np.argmax(ensemble_probs))
    predicted_class = class_names[predicted_index]
    confidence = float(ensemble_probs[predicted_index])

    top_3_indices = np.argsort(ensemble_probs)[-3:][::-1]

    top_3_results = []

    for index in top_3_indices:
        top_3_results.append(
            {
                "Class": clean_class_name(class_names[int(index)]),
                "Confidence": f"{float(ensemble_probs[index]) * 100:.2f}%"
            }
        )

    return predicted_index, predicted_class, confidence, top_3_results


def find_base_model_layer(model):
    for index, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            if len(layer.layers) > 20:
                try:
                    if len(layer.output.shape) == 4:
                        return index, layer
                except Exception:
                    continue

    raise ValueError("No nested pretrained base model found.")


def find_last_conv_layer(base_model):
    for layer in reversed(base_model.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer.name
        except Exception:
            continue

    raise ValueError("No suitable convolutional feature layer found inside the base model.")


def generate_gradcam(model, image_batch, class_index):
    base_index, base_model = find_base_model_layer(model)

    last_conv_layer_name = find_last_conv_layer(base_model)
    last_conv_layer = base_model.get_layer(last_conv_layer_name)

    feature_model = tf.keras.models.Model(
        inputs=base_model.inputs,
        outputs=[last_conv_layer.output, base_model.output]
    )

    image_tensor = tf.convert_to_tensor(image_batch, dtype=tf.float32)

    x = image_tensor

    for layer in model.layers[1:base_index]:
        x = layer(x, training=False)

    with tf.GradientTape() as tape:
        conv_outputs, base_outputs = feature_model(x, training=False)

        y = base_outputs

        for layer in model.layers[base_index + 1:]:
            y = layer(y, training=False)

        class_score = y[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)

    if gradients is None:
        raise ValueError("Gradients could not be calculated for Grad CAM.")

    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_gradients[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)

    if max_value == 0:
        return np.zeros((IMG_SIZE, IMG_SIZE))

    heatmap = heatmap / max_value

    return heatmap.numpy()


def overlay_gradcam(original_image, heatmap, alpha=0.45):
    heatmap = np.uint8(255 * heatmap)

    heatmap_image = Image.fromarray(heatmap).resize(original_image.size)
    heatmap_array = np.array(heatmap_image)

    colormap = plt.get_cmap("jet")
    colored_heatmap = colormap(heatmap_array / 255.0)
    colored_heatmap = np.uint8(255 * colored_heatmap[:, :, :3])

    colored_heatmap_image = Image.fromarray(colored_heatmap)

    overlay_image = Image.blend(
        original_image.convert("RGB"),
        colored_heatmap_image,
        alpha
    )

    return overlay_image


def show_result_card(model_name, predicted_class, confidence):
    st.markdown(
        f"""
        <div class="result-card">
            <div class="model-name">{model_name}</div>
            <div class="prediction-text">{clean_class_name(predicted_class)}</div>
            <div class="confidence-text">{confidence * 100:.2f}%</div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.markdown(
    """
    <div class="title-box">
        <h1>🌿 Plant Disease Classifier</h1>
        <p>Upload a leaf image and get prediction results instantly</p>
    </div>
    """,
    unsafe_allow_html=True
)


st.markdown('<div class="upload-box">', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload leaf image",
    type=["jpg", "jpeg", "png"]
)

st.markdown("</div>", unsafe_allow_html=True)


if uploaded_file is not None:
    try:
        class_names = load_class_names()
        mobilenet_model, efficientnet_model, convnext_model = load_models()

        original_image, image_batch = preprocess_image(uploaded_file)

        left_col, right_col = st.columns([1, 1.4])

        with left_col:
            st.markdown('<div class="small-heading">Input Image</div>', unsafe_allow_html=True)
            st.image(original_image, use_container_width=True)

        with right_col:
            st.markdown('<div class="small-heading">Output Results</div>', unsafe_allow_html=True)

            mobilenet_index, mobilenet_class, mobilenet_confidence, mobilenet_probs, mobilenet_top3 = predict_single_model(
                mobilenet_model,
                image_batch,
                class_names
            )

            efficientnet_index, efficientnet_class, efficientnet_confidence, efficientnet_probs, efficientnet_top3 = predict_single_model(
                efficientnet_model,
                image_batch,
                class_names
            )

            convnext_index, convnext_class, convnext_confidence, convnext_probs, convnext_top3 = predict_single_model(
                convnext_model,
                image_batch,
                class_names
            )

            ensemble_index, ensemble_class, ensemble_confidence, ensemble_top3 = create_ensemble_prediction(
                mobilenet_probs,
                efficientnet_probs,
                convnext_probs,
                class_names
            )

            st.markdown(
                f"""
                <div class="ensemble-card">
                    <div class="model-name">Final Ensemble Prediction</div>
                    <div class="prediction-text">{clean_class_name(ensemble_class)}</div>
                    <div class="confidence-text">{ensemble_confidence * 100:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            card_col1, card_col2, card_col3 = st.columns(3)

            with card_col1:
                show_result_card(
                    "MobileNetV3Large",
                    mobilenet_class,
                    mobilenet_confidence
                )

            with card_col2:
                show_result_card(
                    "EfficientNetV2B0",
                    efficientnet_class,
                    efficientnet_confidence
                )

            with card_col3:
                show_result_card(
                    "ConvNeXtTiny",
                    convnext_class,
                    convnext_confidence
                )

        st.markdown("## Top 3 Predictions")

        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "Ensemble",
                "MobileNetV3Large",
                "EfficientNetV2B0",
                "ConvNeXtTiny"
            ]
        )

        with tab1:
            st.dataframe(pd.DataFrame(ensemble_top3), use_container_width=True)

        with tab2:
            st.dataframe(pd.DataFrame(mobilenet_top3), use_container_width=True)

        with tab3:
            st.dataframe(pd.DataFrame(efficientnet_top3), use_container_width=True)

        with tab4:
            st.dataframe(pd.DataFrame(convnext_top3), use_container_width=True)

        st.markdown("## Grad CAM Output")

        gradcam_option = st.selectbox(
            "Select model",
            [
                "MobileNetV3Large",
                "EfficientNetV2B0",
                "ConvNeXtTiny"
            ]
        )

        if gradcam_option == "MobileNetV3Large":
            selected_model = mobilenet_model
            selected_class_index = mobilenet_index
            selected_class_name = mobilenet_class

        elif gradcam_option == "EfficientNetV2B0":
            selected_model = efficientnet_model
            selected_class_index = efficientnet_index
            selected_class_name = efficientnet_class

        else:
            selected_model = convnext_model
            selected_class_index = convnext_index
            selected_class_name = convnext_class

        heatmap = generate_gradcam(
            selected_model,
            image_batch,
            selected_class_index
        )

        gradcam_image = overlay_gradcam(
            original_image,
            heatmap,
            alpha=0.45
        )

        grad_col1, grad_col2 = st.columns(2)

        with grad_col1:
            st.image(
                original_image,
                caption="Original Image",
                use_container_width=True
            )

        with grad_col2:
            st.image(
                gradcam_image,
                caption=f"Grad CAM: {clean_class_name(selected_class_name)}",
                use_container_width=True
            )

    except Exception as error:
        st.error("An error occurred while processing the image.")
        st.write(error)

else:
    st.info("Upload a leaf image to view prediction results.")