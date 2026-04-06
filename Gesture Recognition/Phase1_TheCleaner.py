import os
import glob
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


RAW_DATA_DIR = "raw_data"
PROCESSED_DATA_DIR = "processed_data"
TARGET_ROWS = 100  # We want every gesture to be exactly 100 time-steps long

# Acc and Gyro data are in columns D through I (Indexes 3 to 8)
SENSOR_COLUMNS = [3, 4, 5, 6, 7, 8] 
COLUMN_NAMES = ['AccX', 'AccY', 'AccZ', 'GyrX', 'GyrY', 'GyrZ']

def process_csv(filepath):
    """Reads a CSV without headers, extracts sensor data, and resamples to exactly 100 rows."""
    try:
        # Load The CSV, explicitly stating there are no headers
        df = pd.read_csv(filepath, header=None)
        # Extract only the 6 columns we care about
        sensor_data = df.iloc[:, SENSOR_COLUMNS].values
        
        original_length = len(sensor_data)
        if original_length < 10:
            print(f"Skipping {filepath}: Too short ({original_length} rows)")
            return None

        # Time series Resampling
        # This stretches a fast 50-row gesture or squashes a slow 150-row gesture into exactly 100 rows
        old_indices = np.linspace(0, 1, original_length)
        new_indices = np.linspace(0, 1, TARGET_ROWS)
        
        interpolator = interp1d(old_indices, sensor_data, axis=0, kind='linear')
        standardized_data = interpolator(new_indices)
        
        return standardized_data

    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return None

def main():
    if not os.path.exists(PROCESSED_DATA_DIR):
        os.makedirs(PROCESSED_DATA_DIR)

    X_data = [] # This will hold all the 100-row arrays
    y_labels = [] # This will hold the text labels ("FistClenchSTOP")

    # Looks through every folder inside raw_data (FistClenchSTOP, FlatHandHover)
    gesture_folders = [f.path for f in os.scandir(RAW_DATA_DIR) if f.is_dir()]
    
    for folder in gesture_folders:
        gesture_name = os.path.basename(folder)
        print(f"\nProcessing folder: {gesture_name}...")
        
        # Find all CSVs in this folder, including subfolders like 'First 10'
        csv_files = glob.glob(os.path.join(folder, '**', '*.csv'), recursive=True)
        
        success_count = 0
        for csv_file in csv_files:
            clean_data = process_csv(csv_file)
            
            if clean_data is not None:
                X_data.append(clean_data)
                y_labels.append(gesture_name) # Label the data with the folder name
                success_count += 1
                
        print(f"  -> Successfully cleaned {success_count} files.")

    # Convert everything to clean NumPy arrays for the AI model
    X_array = np.array(X_data)
    y_array = np.array(y_labels)

    print("\n--- FINAL DATASET SHAPE ---")
    print(f"X (Features): {X_array.shape}  -> (Total Files, {TARGET_ROWS} rows, 6 sensors)")
    print(f"y (Labels):   {y_array.shape}")

    # Saves the processed arrays so Phase 2 can use them instantly
    np.save(os.path.join(PROCESSED_DATA_DIR, 'X_features.npy'), X_array)
    np.save(os.path.join(PROCESSED_DATA_DIR, 'y_labels.npy'), y_array)
    print(f"\nSaved standardized data to the '{PROCESSED_DATA_DIR}' folder!")

if __name__ == "__main__":
    main()