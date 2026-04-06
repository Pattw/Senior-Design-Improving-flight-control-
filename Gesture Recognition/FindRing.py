import asyncio
from bleak import BleakScanner

async def scan_for_ring():
    print("Scanning for Bluetooth devices...")
    devices = await BleakScanner.discover()
    for d in devices:
        if d.name and "OmniRing" in d.name:
            print("-" * 50)
            print("It's been FOUND!")
            print(f"Device Name: {d.name}")
            print(f"Copy this into Phase 3: RING_MAC_ADDRESS = '{d.address}'")
            print("-" * 50)
            return
    print("Could not find the OmniRing.. Make sure it's blinking and not connected to your app or any other software!!")

asyncio.run(scan_for_ring())