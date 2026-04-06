import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# The Configuration
PROCESSED_DATA_DIR = "processed_data"
MODEL_DIR = "models"

def main():
    print("LOADING PREPROCESSED DATA...")
    # 1: Load the arrays built in Phase 1
    X = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_features.npy'))
    y_raw = np.load(os.path.join(PROCESSED_DATA_DIR, 'y_labels.npy'))
    
    print(f"Loaded {len(X)} total gestures.")

    # 2: Encode Labels (THE AI needs the numbers, not the words like 'FistClenchSTOP')
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)
    y_categorical = to_categorical(y_encoded) # One-hot encoding
    
    num_classes = len(label_encoder.classes_)
    print(f"Detected {num_classes} unique gestures: {label_encoder.classes_}")

    # 3: Split the data: 80% to train, 20% to test/grade the AI
    X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

    # THE BRAIN: THIS IS THE 1D CNN ARCHITECTURE
    print("\n--- BUILDING THE NEURAL NETWORK ---")
    model = Sequential([
        # Slide a window of 3 time-steps across the 100 rows, looking for patterns
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(100, 6)),
        MaxPooling1D(pool_size=2), # Compress the data to keep only the strongest signals
        
        Conv1D(filters=128, kernel_size=3, activation='relu'),
        MaxPooling1D(pool_size=2),
        Dropout(0.5),# Randomly turn off neurons to prevent overfitting to your specific hands
        
        Flatten(),# Flatten the 2D arrays into a 1D list
        Dense(64, activation='relu'),
        # Output layer: One neuron for every gesture, outputs a percentage (e.g. 99% Fist Clench)
        Dense(num_classes, activation='softmax') 
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    # THE TRAINING
    print("\n--- STARTING TRAINING ---")
    # Will Stop training early if the AI stops improving, so it doesn't over-memorize 
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        epochs=50, # Max number of times it will study the data
        batch_size=16,
        validation_data=(X_test, y_test),
        callbacks=[early_stop]
    )

    # THE FINAL EXAM OF THE DATA
    print("\n--- FINAL EXAM (TEST DATA) ---")
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Final Model Accuracy: {accuracy * 100:.2f}%")

    # SAVE THE MODEL
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        
    model.save(os.path.join(MODEL_DIR, 'drone_gesture_brain.h5'))
    
    # We MUST save the label classes so the live script knows which number means which gesture
    np.save(os.path.join(MODEL_DIR, 'gesture_classes.npy'), label_encoder.classes_)
    
    print("\nSUCCESS: Model saved to 'models/drone_gesture_brain.h5'")
    print("Ready for live flight testing!")

if __name__ == "__main__":
    main()