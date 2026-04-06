import asyncio
import struct
import socket
import numpy as np
from bleak import BleakClient
from tensorflow.keras.models import load_model
from collections import deque

# CONFIGURATION
MODEL_PATH = "models/drone_gesture_brain.h5"
CLASSES_PATH = "models/gesture_classes.npy"
RING_MAC_ADDRESS = "FEE8F83F-AF7D-EFC9-EFE6-665FB7F086CD"
# Since I am on Mac OS The actual MAC address is hidden ill give a randomized UUID Run the script FindRing.py to get the actual MAC address 
TXD_CHARACTERISTIC_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E" 

TARGET_ROWS = 100
CONFIDENCE_THRESHOLD = 0.85 

# JAY'S UDP ANDROID DISPATCHER CONFIG
ANDROID_IP   = "192.168.1.100"
ANDROID_PORT = 9090              
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# GLOBALS
data_buffer = deque(maxlen=TARGET_ROWS) 
model = None
gesture_classes = None

# JAY'S TRANSLATION ENGINE 
GESTURE_MAP = {
    "FistClenchSTOP":       "EMERGENCY_STOP",
    "FlatHandHover":        "HOVER",
    "HandTwistLeftTurn":    "MOVE_LEFT",   # Maps to rolling left
    "HandTwistRightTurn":   "MOVE_RIGHT",  # Maps to rolling right
    "SwipeDownLandDescend": "LAND",
    "SwipeUptakeoff":       "TAKEOFF"
}

COMMAND_VALUES = {
    "TAKEOFF":        (   0.0,   0.0,   0.0,   +1.0  ),
    "LAND":           (   0.0,   0.0,   0.0,   -1.0  ),
    "HOVER":          (   0.0,   0.0,   0.0,    0.0  ),
    "MOVE_FORWARD":   (  +1.0,   0.0,   0.0,    0.0  ),
    "MOVE_BACKWARD":  (  -1.0,   0.0,   0.0,    0.0  ),
    "MOVE_LEFT":      (   0.0,  -1.0,   0.0,    0.0  ),
    "MOVE_RIGHT":     (   0.0,  +1.0,   0.0,    0.0  ),
    "EMERGENCY_STOP": (   0.0,   0.0,   0.0,    0.0  ),
} # This might have to be changed and have to be overall tweaked on the drone side. 

def process_sensor_data(sender, data):
    global data_buffer, model, gesture_classes
    
    try:
        if len(data) >= 24:
            sensor_values = struct.unpack('<ffffff', data[:24]) 
            data_buffer.append(sensor_values)

            if len(data_buffer) == TARGET_ROWS:
                current_window = np.array(data_buffer).reshape(1, TARGET_ROWS, 6)
                predictions = model.predict(current_window, verbose=0)[0]
                best_guess_index = np.argmax(predictions)
                confidence = predictions[best_guess_index]
                
                if confidence >= CONFIDENCE_THRESHOLD:
                    detected_gesture = gesture_classes[best_guess_index]
                    
                    if detected_gesture != "FlatHandHover":
                        print(f"AI DETECTED: {detected_gesture} ({confidence*100:.1f}%)")
                        
                        # JAY'S TRANSLATION & DISPATCH LOGIC
                        command = GESTURE_MAP.get(detected_gesture, "HOVER")
                        params = COMMAND_VALUES.get(command, (0.0, 0.0, 0.0, 0.0))
                        pitch, roll, yaw, throttle = params
                        
                        # the packet exactly how the Android app expects it
                        packet = f"{pitch:.4f},{roll:.4f},{yaw:.4f},{throttle:.4f},0\n"
                        sock.sendto(packet.encode("utf-8"), (ANDROID_IP, ANDROID_PORT))
                        print(f"Sent to Android: {packet.strip()} (Command: {command})")
                        
                        data_buffer.clear()
                        
    except Exception as e:
        print(f"Data parsing error: {e}")

async def live_flight_loop():
    global model, gesture_classes
    print("Loading AI Brain...")
    model = load_model(MODEL_PATH)
    gesture_classes = np.load(CLASSES_PATH)
    
    print(f"Connecting to OmniRing ({RING_MAC_ADDRESS})...")
    async with BleakClient(RING_MAC_ADDRESS) as client:
        if client.is_connected:
            print("Connected To Stream! Ready for flight gestures.")
            await client.start_notify(TXD_CHARACTERISTIC_UUID, process_sensor_data)
            while True:
                await asyncio.sleep(1)

if __name__ == "__main__":
    asyncio.run(live_flight_loop())