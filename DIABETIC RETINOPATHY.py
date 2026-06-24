import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model
import tensorflow_probability as tfp
import numpy as np
import cv2
import torch
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Load EfficientNet as Base Model
def build_efficientnet():
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False  # Freeze base model layers
    
    inputs = Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(5, activation='softmax')(x)  # 5-class classification
    
    model = Model(inputs, x)
    return model

# Monte Carlo Dropout for Uncertainty Estimation
def monte_carlo_uncertainty(model, img, num_samples=20):
    f_model = tf.keras.models.Model(model.input, model.output)
    f_model.training = True  # Force dropout layers to be active during inference
    preds = np.array([f_model(img, training=True).numpy() for _ in range(num_samples)])
    mean_pred = preds.mean(axis=0)
    uncertainty = preds.std(axis=0)
    return mean_pred, uncertainty

# Grad-CAM for Explainability
def grad_cam(model, img_array, layer_name='top_conv'):
    grad_model = Model(inputs=model.input, outputs=[model.get_layer(layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_array)
        class_idx = np.argmax(predictions[0])
        loss = predictions[:, class_idx]
    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_output), axis=-1)[0]
    heatmap = np.maximum(heatmap, 0) / np.max(heatmap)
    return heatmap

# GAN-based Data Augmentation (Using PyTorch)
class SimpleGAN(torch.nn.Module):
    def __init__(self):
        super(SimpleGAN, self).__init__()
        self.generator = models.resnet18(pretrained=True)
        self.generator.fc = torch.nn.Linear(self.generator.fc.in_features, 224 * 224 * 3)

    def forward(self, x):
        x = self.generator(x)
        return x.view(-1, 3, 224, 224)

def generate_synthetic_images(generator, real_images):
    generator.eval()
    with torch.no_grad():
        fake_images = generator(real_images)
    return fake_images

# Data Preprocessing and Loading
def load_datasets(dataset_paths, batch_size=32):
    datagens = {dataset: ImageDataGenerator(rescale=1./255, validation_split=0.2) for dataset in dataset_paths}
    train_generators = {}
    val_generators = {}
    for dataset, datagen in datagens.items():
        train_generators[dataset] = datagen.flow_from_directory(
            dataset_paths[dataset], target_size=(224, 224), batch_size=batch_size, class_mode='sparse', subset='training')
        val_generators[dataset] = datagen.flow_from_directory(
            dataset_paths[dataset], target_size=(224, 224), batch_size=batch_size, class_mode='sparse', subset='validation')
    return train_generators, val_generators

# Example Usage
if __name__ == "__main__":
    dataset_paths = {
        "DRIVE": "C:\\datasets\\DRIVE",
        "HRF": "C:\\datasets\\HRF",
        "STARE": "C:\\datasets\\STARE",
    }
    train_data, val_data = load_datasets(dataset_paths)
    
    model = build_efficientnet()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    for dataset in dataset_paths.keys():
        print(f"Training on {dataset} dataset...")
        model.fit(train_data[dataset], validation_data=val_data[dataset], epochs=10)
