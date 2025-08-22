# app.py

import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import img_to_array
import logging

# Set up logging to avoid verbose output from libraries
logging.getLogger("streamlit_webrtc").setLevel(logging.WARNING)
logging.getLogger("aiortc").setLevel(logging.WARNING)

# --- Define the Model Architecture ---
# This function defines the CNN structure. The model.h5 file
# you have only contains the weights for this specific structure.
def create_model():
    """Creates the CNN model architecture for emotion detection."""
    model = Sequential()
    
    # Block 1
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # Block 2
    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # Flatten and Dense layers for classification
    model.add(Flatten())
    model.add(Dense(1024, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(7, activation='softmax')) # 7 classes for emotions

    return model

# --- Configuration and Model Loading ---
@st.cache_resource
def load_resources():
    """
    Loads the pre-trained Keras model weights and Haar cascade classifier.
    This function is cached to prevent reloading on every user interaction.
    """
    try:
        # Create the model architecture first
        emotion_model = create_model()
        
        # Load the weights from the provided .h5 file
        emotion_model.load_weights('model.h5')
        
        # Load the OpenCV Haar cascade classifier for face detection
        face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        return emotion_model, face_classifier
    except Exception as e:
        st.error(f"Error loading model or classifier: {e}")
        st.warning("""
        Please ensure you have the following files in the same directory as this script:
        1. `emotion_model.h5`: A pre-trained Keras model weights file.
        2. `haarcascade_frontalface_default.xml`: The OpenCV Haar cascade classifier.
        """)
        return None, None

# Load the resources at the start of the app
emotion_model, face_classifier = load_resources()
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# --- Video Transformer Class ---
# This class processes each video frame in real-time
class FaceEmotionDetector(VideoTransformerBase):
    """
    A video transformer that processes frames to detect faces and classify emotions.
    """
    def transform(self, frame):
        """
        Transforms a single video frame.

        Args:
            frame: An av.VideoFrame object from the webcam stream.

        Returns:
            The processed frame as a NumPy array with emotion labels.
        """
        # Convert the frame to a NumPy array in BGR format
        img = frame.to_ndarray(format="bgr24")
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect faces in the grayscale frame
        faces = face_classifier.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Draw a rectangle around the detected face
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Extract the Region of Interest (ROI) for the face
            roi_gray = gray[y:y+h, x:x+w]
            
            try:
                # Resize and normalize the ROI for the model
                roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
                roi = roi_gray.astype('float32') / 255.0
                roi = img_to_array(roi)
                roi = np.expand_dims(roi, axis=0) # Add a batch dimension
                
                # Make a prediction
                prediction = emotion_model.predict(roi, verbose=0)[0]
                
                # Get the emotion label with the highest probability
                emotion_label = emotion_labels[np.argmax(prediction)]
                
                # Add the emotion label to the frame
                cv2.putText(img, emotion_label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
            except Exception as e:
                # If an error occurs during processing (e.g., tiny ROI), display a message
                cv2.putText(img, "Processing Error", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        # Return the modified frame (NumPy array)
        return img

# --- Streamlit UI ---
def app_ui():
    """Main function to run the Streamlit application UI."""
    st.title("Real-Time Face Expression Detection")
    st.markdown("This application detects facial expressions (e.g., happy, sad, angry) from your live webcam feed.")
    
    if emotion_model and face_classifier:
        webrtc_streamer(
            key="emotion-detector",
            video_transformer_factory=FaceEmotionDetector,
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            media_stream_constraints={"video": True, "audio": False}
        )
    else:
        st.error("Model files are missing. Please upload or place the required files.")

if __name__ == "__main__":
    app_ui()
