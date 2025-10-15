
import tensorflow as tf
import os
from tensorflow.keras.preprocessing import image
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt


# Function to load a limited number of images from a folder structure like:
# images/train/class_name/image.jpg
def load_images_from_folder(folder_path, target_size=(224, 224), max_images_per_class=10):
    images = []  # list to store all image arrays
    labels = []  # list to store numeric labels corresponding to each image
    class_names = sorted(os.listdir(folder_path))  # get class folder names in alphabetical order

    print(f"Found {len(class_names)} classes: {class_names}")

    # Loop through each class folder (e.g., 'happy', 'sad')
    for class_index, class_name in enumerate(class_names):
        class_folder = os.path.join(folder_path, class_name)
        if not os.path.isdir(class_folder):
            continue  # skip if not a directory

        print(f"Loading images from {class_name}...")
        image_count = 0
        
        # Loop through each file in the class folder
        for filename in os.listdir(class_folder):
            if image_count >= max_images_per_class:
                break  # limit images per class
                
            if filename.endswith(('.jpg', '.png')):  # only process image files
                img_path = os.path.join(class_folder, filename)  # full path to the image

                try:
                    # Load the image and resize it to the target size (e.g., 224x224)
                    img = image.load_img(img_path, target_size=target_size)

                    # Convert the image to a NumPy array
                    img_array = image.img_to_array(img)

                    # Normalize pixel values to the range [0, 1] (important for neural networks)
                    img_array /= 255.0

                    # Add the processed image to the images list
                    images.append(img_array)

                    # Add the numeric label for this class (0 for first class, 1 for second, etc.)
                    labels.append(class_index)
                    
                    image_count += 1
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
                    continue

    # Convert lists to NumPy arrays for efficient computation
    return np.array(images), np.array(labels), class_names

# Example usage: load a small subset for testing
train_images, train_labels, class_names = load_images_from_folder('images/train', max_images_per_class=300)



# Get the number of classes from your dataset
num_classes = len(class_names)

# Build a simple Convolutional Neural Network (CNN)
model = Sequential([
    # First convolutional layer
    Conv2D(
        32,              # number of filters (features to detect)
        (3, 3),          # size of the filter (3x3 pixels)
        activation='relu', # ReLU activation makes network nonlinear
        input_shape=(224, 224, 3) # input image size and color channels
    ),
    MaxPooling2D(2, 2),  # 2x2 max pooling reduces spatial size by taking the max value

    # Second convolutional layer
    Conv2D(64, (3,3), activation='relu'), # 64 filters to detect more complex features
    MaxPooling2D(2,2),                    # another 2x2 max pooling

    # Flatten layer to convert 2D features to 1D vector
    Flatten(),

    # Fully connected (dense) layer
    Dense(128, activation='relu'),  # 128 neurons with ReLU activation
    Dropout(0.5),                   # randomly drops 50% of neurons to prevent overfitting

    # Output layer
    Dense(num_classes, activation='softmax') # outputs probabilities for each class
])

# Compile the model
model.compile(
    optimizer='adam',                      # optimizer adjusts weights efficiently
    loss='sparse_categorical_crossentropy',# loss function for multi-class classification
    metrics=['accuracy']                   # track accuracy during training
)

# Show model architecture and number of parameters in each layer
model.summary()

history = model.fit(
    train_images,          # input images
    train_labels,          # corresponding labels
    batch_size=32,         # number of images per training step (adjustable)
    epochs=40,             # number of times the model will see the entire dataset
    validation_split=0.2,  # 20% of data used to check performance during training
    shuffle=True           # shuffle the dataset each epoch for better learning
)

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()


model.save("emotion_model.h5")
print("Model saved successfully!")