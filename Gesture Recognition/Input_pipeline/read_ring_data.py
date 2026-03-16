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
# =============================================================================
#  SYSTEM OVERVIEW:
#  1. PURPOSE: Reads CSV data exported from the OmniRing App.
#  2. OPERATION: Extracts Accel/Gyro data and visualizes it for reliability.
# =============================================================================
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt # <--- MAKE SURE THIS IS HERE

def load_app_data(filename):
    """
    Reads the CSV file exported from the OmniRing App.
    """
    current_folder = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(current_folder, filename)

    print(f"--- ATTEMPTING TO LOAD: {filename} ---")
    
    try:
        data = pd.read_csv(file_path)
        
        # Extract specific sensors for Gesture Control (Acc + Gyro)
        acc_data = data[['AccX', 'AccY', 'AccZ']].values
        gyro_data = data[['GyrX', 'GyrY', 'GyrZ']].values
        
        print("SUCCESS: File Loaded!")
        print(f"Total Data Points: {len(data)} rows")
        
        return acc_data, gyro_data

    except FileNotFoundError:
        print(f"ERROR: File '{filename}' not found.")
        return None, None

def plot_gesture_reliability(filename):
    """
    Visualizes the consistency and reliability of a gesture file.
    """
    current_folder = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(current_folder, filename)
    
    try:
        data = pd.read_csv(file_path)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        
        # Plotting Accel
        for col in ['AccX', 'AccY', 'AccZ']:
            ax1.plot(data[col], label=col)
        ax1.set_title(f'Reliability Check: Accelerometer ({filename})')
        ax1.set_ylabel('m/s²')
        ax1.legend()
        ax1.grid(True)
        
        # Plotting Gyro
        for col in ['GyrX', 'GyrY', 'GyrZ']:
            ax2.plot(data[col], label=col)
        ax2.set_title(f'Reliability Check: Gyroscope ({filename})')
        ax2.set_ylabel('rad/s')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()
        print("Graph displayed successfully.")
    except Exception as e:
        print(f"Error plotting: {e}")

# --- THE EXECUTION BLOCK ---
if __name__ == "__main__":
    target_file = "Test_gesture.csv"
    
    # 1. Load the data
    acc, gyro = load_app_data(target_file)
    
    # 2. Show the reliability graph if load was successful
    if acc is not None:
        plot_gesture_reliability(target_file)