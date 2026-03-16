# =============================================================================
#  SENIOR DESIGN: DRONE FLIGHT INTERFACE (INFERENCE MODULE)
#  File: flight_inference.py (Execution Layer)
# =============================================================================
#  SYSTEM OVERVIEW:
#  1. PURPOSE: This script loads the "trained brain" (checkpoint) so we can
#     make real-time decisions without retraining.
#  2. OPERATION:
#     - Builds the Transformer architecture (1D or 2D) based on config.
#     - Loads the 'model.chkpt' file (saved from Folder 2).
#     - Returns a ready-to-use model object.
#  3. DRONE CONNECTION:
#     - The Main Flight Loop calls this function once at startup.
#     - During flight: Live Sensor Data -> This Model -> Gesture Command -> DJI SDK.
# =============================================================================
#  ORIGINAL SOURCE: Zhou et al. (Transfer Learning Project)
#  MODIFIED FOR: CSU Senior Design Spring 2026
# =============================================================================
import pandas as pd
import numpy as np
import os

def load_app_data(filename):
    """
    Reads the CSV file exported from the OmniRing App.
    Columns expected: PPG (3), Acc (3), Gyr (3), Mag (3), Temp, Time
    """
    
    # 1. Construct the path (assumes file is in the same folder)
    current_folder = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(current_folder, filename)

    print(f"--- ATTEMPTING TO LOAD: {filename} ---")
    
    try:
        # 2. Load the CSV Data
        data = pd.read_csv(file_path)
        
        # 3. Extract specific sensors for Gesture Control (Acc + Gyro)
        # The app manuals says Acc is columns 4-6 and Gyro is 7-9
        acc_data = data[['AccX', 'AccY', 'AccZ']].values
        gyro_data = data[['GyrX', 'GyrY', 'GyrZ']].values
        
        print("SUCCESS: File Loaded!")
        print(f"Total Data Points: {len(data)} rows")
        
        # 4. Preview the Data for the Team
        print("\n--- PREVIEW: ACCELEROMETER DATA (Input for Model) ---")
        print(acc_data[:5]) # Show first 5 rows
        
        return acc_data, gyro_data

    except FileNotFoundError:
        print("ERROR: File not found. Make sure 'test_gesture.csv' is in the folder.")
        return None, None

if __name__ == "__main__":
    # This simulates receiving a file from the app
    acc, gyro = load_app_data("Test_gesture.csv")