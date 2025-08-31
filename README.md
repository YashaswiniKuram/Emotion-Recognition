# Real-time Emotion Recognition System

This project implements a real-time emotion recognition system using deep learning and computer vision. The system can detect faces in a video stream and predict the emotion being displayed (angry, disgust, scared, happy, sad, surprised, or neutral) with a probability score.

## Features

- Real-time face detection using Haar Cascades
- Emotion classification using a pre-trained Convolutional Neural Network (CNN)
- Real-time emotion probability visualization
- Simple and efficient implementation

## Demo

![Emotion Recognition Demo](output.jpg)

## Requirements

- Python 3.6+
- OpenCV
- Keras 2.3.1
- TensorFlow (backend for Keras)
- NumPy
- Pandas
- scikit-learn
- imutils

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd Emotion-recognition
   ```

2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the real-time emotion detection:
   ```bash
   python real_time_video.py
   ```

2. The application will open your webcam and start detecting faces and emotions in real-time.

3. Press 'q' to quit the application.

## Project Structure

- `real_time_video.py`: Main script for real-time emotion detection
- `load_and_process.py`: Utility functions for loading and preprocessing data
- `models/`: Contains the pre-trained CNN model
  - `_mini_XCEPTION.102-0.66.hdf5`: Pre-trained weights
  - `cnn.py`: CNN model definition
- `haarcascade_files/`: Contains Haar Cascade classifiers for face detection
  - `haarcascade_frontalface_default.xml`
  - `haarcascade_eye.xml`
- `output.jpg`: Sample output of the emotion detection

## How It Works

1. The system captures video frames from the webcam
2. For each frame, it detects faces using Haar Cascade classifier
3. Each detected face is preprocessed and passed through the emotion classification model
4. The model predicts the emotion probabilities
5. The results are displayed in real-time with bounding boxes and probability bars

## Dataset

The model is trained on the FER2013 dataset, which consists of 35,887 grayscale, 48x48 sized face images with seven emotions (angry, disgust, fear, happy, sad, surprise, neutral).

### Downloading the Dataset

1. Download the dataset from [Kaggle FER2013](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data)
2. Extract the downloaded file
3. Place the `fer2013.csv` file in the project directory under `fer2013/fer2013/fer2013.csv`

## Training the Model

To train your own model:

1. Ensure you have the dataset in the correct location (see above)
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the training script:
   ```bash
   python train_emotion_classifier.py
   ```

### Training Parameters
- The model uses data augmentation (rotation, shifting, zooming)
- Training stops early if validation loss doesn't improve for 50 epochs (patience=50)
- Learning rate is reduced by a factor of 0.1 if validation loss plateaus
- Best model weights are saved to `models/_mini_XCEPTION.{epoch:02d}-{val_acc:.2f}.hdf5`
- Training logs are saved to `models/_emotion_training.log`

### Expected Output
- The script will display training progress including loss and accuracy for both training and validation sets
- Model checkpoints are saved after each epoch with improved validation accuracy
- The training process can be stopped early using Ctrl+C

## License

This project is licensed under the MIT License - see the [LICENSE](license.txt) file for details.

## Note

For best results, ensure good lighting conditions and face the camera directly. The model works best with clear frontal face images.
