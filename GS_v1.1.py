#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FINAL_GS_5.py - COMPLETE TRASH SORTER SYSTEM (FROZEN VERSION)
================================================================
Features:
- 4 Servos (plastic_bottle, plastic, can, paper)
- 5 Bin sensors (ultrasonic)
- 1 Entry sensor (for future shredder automation)
- 1 SHREDDER Relay (GPIO 18 - Pin 12) - MANUAL TOGGLE (ACTIVE LOW)
- 1 CONVEYOR Relay (GPIO 8 - Pin 24) - ON when camera sees trash (ACTIVE LOW)
- GSM/SIM800L SMS alerts (bin full + gas detection)
- MQ-135 Gas sensor via ADS1115 (smbus2)
- UV Light control (GPIO 4 - Pin 7) - auto-on when organic gas detected
- Camera classification (rpicam-vid streaming - OPTIMIZED)
- Auto-training mode
- Auto-retraining with corrections
- 4 HORIZONTAL ZONES stacked vertically (patong-patong)
- All zones focused on the MIDDLE 1/3 of the camera horizontally
- Camera rotated 180° (for upside-down mounting)

Version: 5.2
Date: 2024-07-15
Status: ✅ FROZEN - Stable Release
"""

import cv2
import numpy as np
import os
import time
import subprocess
import tempfile
import joblib
import traceback
import threading
import sys
import serial
import math
from datetime import datetime
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

# ============================================================
# VERSION INFO
# ============================================================
VERSION = "5.2"
RELEASE_DATE = "2024-07-15"
STATUS = "FROZEN - Stable Release"

print("="*70)
print(f"🚀 FINAL_GS_{VERSION}")
print(f"   {STATUS}")
print(f"   Date: {RELEASE_DATE}")
print("="*70)

# ============================================================
# CONFIGURATION
# ============================================================

# ----------------------------
# MQ-135 / ADS1115 CONFIGURATION (smbus2)
# ----------------------------
try:
    import smbus2
    SMBUS_AVAILABLE = True
    print("✅ smbus2 available")
except ImportError:
    SMBUS_AVAILABLE = False
    print("⚠️ smbus2 not available - Simulation mode")

MQ_SENSOR_ENABLED = True
MQ_SENSOR_CHANNEL = 0
MQ_SENSOR_ADDRESS = 0x48
MQ_SENSOR_BUS = 1
AIR_QUALITY_INTERVAL = 5.0
GAS_SMS_COOLDOWN = 600  # 10 minutes between alerts
GAS_SMS_ENABLED = True

# ----------------------------
# UV LIGHT CONFIGURATION - GPIO 4 (Pin 7)
# ----------------------------
UV_LIGHT_PIN = 4           # GPIO 4 - Pin 7
UV_AUTO_ENABLED = True
UV_AUTO_DURATION = 300  # 5 minutes

# ----------------------------
# RELAY CONFIGURATION (ACTIVE LOW / PULL-DOWN)
# ----------------------------
SHREDDER_RELAY_PIN = 18   # GPIO 18 - Pin 12 (Shredder relay - MANUAL TOGGLE)
CONVEYOR_RELAY_PIN = 8    # GPIO 8 - Pin 24 (Conveyor relay - auto by camera)
RELAY_ACTIVE_LOW = True   # True = active LOW (pull-down relay)

# ----------------------------
# GSM / SIM800L CONFIGURATION
# ----------------------------
SMS_PHONE_NUMBER = "+639060662722"
SMS_ENABLED = True
SIM800L_PORT = "/dev/ttyAMA0"
SIM800L_BAUDRATE = 9600
sms_sent_flags = {}
sms_cooldown = 300

# ----------------------------
# FRAME RATE CONTROL
# ----------------------------
FRAME_INTERVAL = 0.05  # Process every 50ms = 20 FPS

# ----------------------------
# GPIO SETUP
# ----------------------------
try:
    import RPi.GPIO as GPIO
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO_AVAILABLE = True
    print("✅ RPi.GPIO available")
except ImportError:
    GPIO_AVAILABLE = False
    print("⚠️ RPi.GPIO not available - Simulation mode")

# Servo control with pigpio
try:
    import pigpio
    PIGPIO_AVAILABLE = True
    pi = pigpio.pi()
    if not pi.connected:
        print("⚠️ pigpio daemon not running! Starting it...")
        os.system("sudo pigpiod")
        time.sleep(1)
        pi = pigpio.pi()
        if not pi.connected:
            print("❌ Failed to connect to pigpio daemon")
            PIGPIO_AVAILABLE = False
except ImportError:
    PIGPIO_AVAILABLE = False
    pi = None
    print("⚠️ pigpio not installed")

# ----------------------------
# ULTRASONIC SENSOR CONFIGURATION
# ----------------------------
BIN_SENSORS = {
    'plastic_bottle': {'trig': 5, 'echo': 6},      # GPIO 5, 6 - Pins 29, 31
    'plastic': {'trig': 13, 'echo': 19},           # GPIO 13, 19 - Pins 33, 35
    'can': {'trig': 26, 'echo': 16},               # GPIO 26, 16 - Pins 37, 36
    'paper': {'trig': 20, 'echo': 21},             # GPIO 20, 21 - Pins 38, 40
    'other': {'trig': 25, 'echo': 24}              # GPIO 25, 24 - Pins 22, 18
}

# Entry sensor for future shredder automation
ENTRY_SENSOR = {'trig': 9, 'echo': 10}             # GPIO 9, 10 - Pins 21, 19

# Distance thresholds
BIN_FULL_THRESHOLD = 15
ENTRY_TRIGGER_DISTANCE = 30

# Sensor polling interval
SENSOR_POLL_INTERVAL = 0.1

# Conveyor idle timeout (turn off after no trash detected)
CONVEYOR_IDLE_TIMEOUT = 5.0  # 5 seconds of no trash = conveyor off

# ----------------------------
# SERVO PINS - 4 SERVOS
# ----------------------------
SERVO_PINS = {
    'plastic_bottle': 17,   # GPIO 17 - Pin 11
    'plastic': 27,          # GPIO 27 - Pin 13
    'can': 22,              # GPIO 22 - Pin 15
    'paper': 23             # GPIO 23 - Pin 16
}

SERVO_MIN_ANGLE = 0
SERVO_MAX_ANGLE = 180
SERVO_OPEN_DURATION = 2.0
PULSE_MIN = 500
PULSE_MAX = 2500

# ----------------------------
# CAMERA CONFIGURATION - 4 HORIZONTAL ZONES (stacked vertically)
# ----------------------------
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Focus on the MIDDLE 1/3 of the camera horizontally
# This is where the conveyor belt is centered
FOCUS_START_X = CAMERA_WIDTH // 3      # 213px
FOCUS_END_X = CAMERA_WIDTH * 2 // 3    # 427px
FOCUS_WIDTH = FOCUS_END_X - FOCUS_START_X  # 214px

# 4 HORIZONTAL ZONES stacked vertically (patong-patong)
# Each zone takes 1/4 of the vertical space
ZONE_HEIGHT = CAMERA_HEIGHT // 4  # 120px per zone

# Map vertical zones to horizontal display
# The zones are stacked top to bottom
CONVEYOR_ZONES = {
    'plastic_bottle': {
        'start_y': 0,
        'end_y': ZONE_HEIGHT,
        'bin_number': 1,
        'color': (0, 255, 0),  # Green
        'servo_pin': SERVO_PINS['plastic_bottle'],
        'has_servo': True,
        'label': 'PLASTIC BTL',
        'display_y': 60  # For text placement
    },
    'plastic': {
        'start_y': ZONE_HEIGHT,
        'end_y': ZONE_HEIGHT * 2,
        'bin_number': 2,
        'color': (0, 255, 255),  # Cyan
        'servo_pin': SERVO_PINS['plastic'],
        'has_servo': True,
        'label': 'PLASTIC',
        'display_y': 180
    },
    'can': {
        'start_y': ZONE_HEIGHT * 2,
        'end_y': ZONE_HEIGHT * 3,
        'bin_number': 3,
        'color': (255, 0, 0),  # Blue
        'servo_pin': SERVO_PINS['can'],
        'has_servo': True,
        'label': 'CAN',
        'display_y': 300
    },
    'paper': {
        'start_y': ZONE_HEIGHT * 3,
        'end_y': CAMERA_HEIGHT,
        'bin_number': 4,
        'color': (255, 255, 0),  # Yellow
        'servo_pin': SERVO_PINS['paper'],
        'has_servo': True,
        'label': 'PAPER',
        'display_y': 420
    }
}

# Training categories (4 categories)
TRAINING_CATEGORIES = ['plastic_bottle', 'plastic', 'can', 'paper']

MAX_TRACKING_AGE = 30
MIN_MATCH_IOU = 0.3

MOG_HISTORY = 500
MOG_VAR_THRESHOLD = 25
MOG_DETECT_SHADOWS = False
MOG_LEARNING_RATE = 0.01
FG_MIN_AREA = 400
FALLBACK_MIN_AREA = 500
PAD_PX = 20
FULL_FRAME_IGNORE_RATIO = 0.92

# ============================================================
# CLASSES
# ============================================================

# ----------------------------
# GSM / SIM800L CLASS
# ----------------------------
class SIM800L:
    def __init__(self, port=SIM800L_PORT, baudrate=SIM800L_BAUDRATE):
        self.port = port
        self.baudrate = baudrate
        self.serial = None
        self.is_connected = False
        
        if not SMS_ENABLED:
            print("📱 SMS alerts DISABLED")
            return
        
        try:
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=2
            )
            print(f"📱 SIM800L connected on {self.port}")
            self.is_connected = True
            self.init_gsm()
            
        except Exception as e:
            print(f"❌ SIM800L connection error: {e}")
            self.is_connected = False
    
    def send_command(self, command, wait_time=1):
        if not self.is_connected:
            return ""
        try:
            self.serial.write((command + '\r\n').encode())
            time.sleep(wait_time)
            response = ""
            while self.serial.in_waiting:
                response += self.serial.read(self.serial.in_waiting).decode('utf-8', errors='ignore')
            return response
        except Exception as e:
            print(f"❌ Send command error: {e}")
            return ""
    
    def init_gsm(self):
        if not self.is_connected:
            return False
        
        print("\n📱 Initializing SIM800L...")
        commands = ['AT', 'ATE0', 'AT+CMGF=1', 'AT+CNMI=1,2,0,0,0']
        for cmd in commands:
            resp = self.send_command(cmd, 1)
            if 'OK' in resp:
                print(f"   {cmd}: OK")
            else:
                print(f"   {cmd}: {resp[:50] if resp else 'No response'}")
        
        resp = self.send_command("AT+CPIN?", 2)
        if "READY" in resp:
            print("   ✅ SIM Ready")
        else:
            print(f"   ⚠️ SIM Status: {resp}")
        
        resp = self.send_command("AT+CREG?", 2)
        if "+CREG: 0,1" in resp or "+CREG: 0,5" in resp:
            print("   ✅ Registered to network")
        else:
            print(f"   ⚠️ Network registration: {resp}")
            # Try auto network selection
            self.send_command("AT+COPS=0", 3)
            time.sleep(5)
            resp = self.send_command("AT+CREG?", 2)
            if "+CREG: 0,1" in resp or "+CREG: 0,5" in resp:
                print("   ✅ Registered to network after auto selection")
        
        resp = self.send_command("AT+CSQ", 2)
        if "CSQ" in resp:
            print(f"   📶 Signal: {resp}")
        else:
            print(f"   ⚠️ Signal: {resp}")
        
        print("✅ SIM800L initialized")
        return True
    
    def send_sms(self, phone_number, message):
        if not self.is_connected or not SMS_ENABLED:
            print(f"📱 SMS would send to {phone_number}: {message[:30]}...")
            return False
        
        try:
            print(f"📱 Sending SMS to {phone_number}...")
            self.send_command('AT+CMGF=1', 1)
            cmd = f'AT+CMGS="{phone_number}"'
            self.serial.write((cmd + '\r\n').encode())
            time.sleep(1)
            self.serial.write((message + '\x1A').encode())
            
            response = ""
            timeout = time.time() + 5
            while time.time() < timeout:
                if self.serial.in_waiting:
                    response += self.serial.read(self.serial.in_waiting).decode('utf-8', errors='ignore')
                time.sleep(0.1)
            
            if "OK" in response or "SENT" in response or "CMGS" in response:
                print(f"✅ SMS sent successfully to {phone_number}")
                return True
            else:
                print(f"❌ SMS send failed: {response[:100] if response else 'No response'}")
                return False
                
        except Exception as e:
            print(f"❌ SMS send error: {e}")
            return False
    
    def cleanup(self):
        if self.serial and self.serial.is_open:
            self.serial.close()
            print("📱 SIM800L disconnected")

# ----------------------------
# UV LIGHT CLASS
# ----------------------------
class UVLight:
    def __init__(self, pin=UV_LIGHT_PIN):
        self.pin = pin
        self.is_on = False
        self.auto_mode = UV_AUTO_ENABLED
        self.last_trigger_time = 0
        self.trigger_duration = UV_AUTO_DURATION
        
        if GPIO_AVAILABLE:
            GPIO.setup(self.pin, GPIO.OUT)
            GPIO.output(self.pin, GPIO.LOW)
            print(f"✅ UV Light on GPIO {pin} (Pin 7) initialized (OFF)")
        else:
            print(f"🔔 SIM: UV Light on GPIO {pin}")
    
    def turn_on(self):
        if GPIO_AVAILABLE:
            GPIO.output(self.pin, GPIO.HIGH)
        self.is_on = True
        self.last_trigger_time = time.time()
        print(f"💡 UV Light ON (GPIO {self.pin} - Pin 7)")
    
    def turn_off(self):
        if GPIO_AVAILABLE:
            GPIO.output(self.pin, GPIO.LOW)
        self.is_on = False
        print(f"💡 UV Light OFF (GPIO {self.pin} - Pin 7)")
    
    def toggle(self):
        if self.is_on:
            self.turn_off()
        else:
            self.turn_on()
    
    def update(self):
        if self.is_on and self.auto_mode:
            elapsed = time.time() - self.last_trigger_time
            if elapsed > self.trigger_duration:
                self.turn_off()
    
    def trigger_gas_detected(self, duration=None):
        if duration is None:
            duration = self.trigger_duration
        self.turn_on()
        self.trigger_duration = duration
        self.last_trigger_time = time.time()
        print(f"☢️ UV Light triggered by organic gas detection (ON for {duration}s)")
    
    def cleanup(self):
        if GPIO_AVAILABLE:
            GPIO.output(self.pin, GPIO.LOW)
        self.is_on = False

# ----------------------------
# RELAY CONTROL CLASS (ACTIVE LOW)
# ----------------------------
class RelayController:
    def __init__(self, shredder_pin=SHREDDER_RELAY_PIN, conveyor_pin=CONVEYOR_RELAY_PIN):
        self.shredder_pin = shredder_pin
        self.conveyor_pin = conveyor_pin
        self.shredder_status = False
        self.conveyor_status = False
        
        if GPIO_AVAILABLE:
            GPIO.setup(self.shredder_pin, GPIO.OUT)
            GPIO.output(self.shredder_pin, GPIO.HIGH)
            print(f"✅ Shredder Relay on GPIO {shredder_pin} (Pin 12) initialized (OFF)")
            
            GPIO.setup(self.conveyor_pin, GPIO.OUT)
            GPIO.output(self.conveyor_pin, GPIO.HIGH)
            print(f"✅ Conveyor Relay on GPIO {conveyor_pin} (Pin 24) initialized (OFF)")
        else:
            print(f"🔔 SIM: Relays initialized")
    
    def _relay_on(self, pin):
        if GPIO_AVAILABLE:
            GPIO.output(pin, GPIO.LOW)
    
    def _relay_off(self, pin):
        if GPIO_AVAILABLE:
            GPIO.output(pin, GPIO.HIGH)
    
    def shredder_on(self):
        self._relay_on(self.shredder_pin)
        self.shredder_status = True
        print(f"🔄 SHREDDER: ON (GPIO {self.shredder_pin} = LOW)")
    
    def shredder_off(self):
        self._relay_off(self.shredder_pin)
        self.shredder_status = False
        print(f"⏹️ SHREDDER: OFF (GPIO {self.shredder_pin} = HIGH)")
    
    def shredder_toggle(self):
        if self.shredder_status:
            self.shredder_off()
        else:
            self.shredder_on()
    
    def conveyor_on(self):
        self._relay_on(self.conveyor_pin)
        self.conveyor_status = True
        print(f"🔄 CONVEYOR: ON (GPIO {self.conveyor_pin} = LOW)")
    
    def conveyor_off(self):
        self._relay_off(self.conveyor_pin)
        self.conveyor_status = False
        print(f"⏹️ CONVEYOR: OFF (GPIO {self.conveyor_pin} = HIGH)")
    
    def update_conveyor(self, trash_detected):
        if trash_detected:
            self.conveyor_on()
        else:
            self.conveyor_off()
    
    def cleanup(self):
        if GPIO_AVAILABLE:
            GPIO.output(self.shredder_pin, GPIO.HIGH)
            GPIO.output(self.conveyor_pin, GPIO.HIGH)
        self.shredder_status = False
        self.conveyor_status = False
        print("✅ All relays OFF")

# ----------------------------
# MQ-135 SENSOR CLASS
# ----------------------------
class MQ135Sensor:
    def __init__(self, channel=0, bus_num=1, address=0x48):
        self.channel = channel
        self.address = address
        self.bus_num = bus_num
        self.bus = None
        self.r0 = 10.0
        self.rl = 10.0
        self.vcc = 5.0
        self.is_connected = False
        self.last_raw = 0
        self.last_voltage = 0
        self.gas_detected = False
        self.detected_gas = None
        self.air_quality_percentage = 0
        self.gas_level = "clean"
        self.gas_detection_count = 0
        self.uv_light = None
        self.last_gas_alert_time = 0
        self.is_calibrated = False
        self.sensor_name = "MQ-135"
        
        try:
            self.bus = smbus2.SMBus(bus_num)
            self.bus.read_byte(address)
            self.is_connected = True
            print(f"✅ MQ-135: ADS1115 found at address 0x{address:02X}")
            self.calibrate()
            self.heating()
            
        except Exception as e:
            print(f"⚠️ MQ-135: {e}")
            print("   Running in simulation mode")
            self.is_connected = False
    
    def set_uv_light(self, uv_light):
        self.uv_light = uv_light
    
    def read_adc(self, channel=0):
        if not self.is_connected:
            import random
            return random.randint(100, 800), random.uniform(0.1, 2.5)
        
        try:
            config = 0x0000
            config |= 0x8000
            
            if channel == 0:
                config |= 0x4000
            elif channel == 1:
                config |= 0x5000
            elif channel == 2:
                config |= 0x6000
            elif channel == 3:
                config |= 0x7000
            
            config |= 0x0200
            config |= 0x0000
            config |= 0x0080
            
            self.bus.write_i2c_block_data(self.address, 0x01, 
                                         [(config >> 8) & 0xFF, config & 0xFF])
            
            time.sleep(0.1)
            
            data = self.bus.read_i2c_block_data(self.address, 0x00, 2)
            value = (data[0] << 8) | data[1]
            voltage = value * 4.096 / 32768.0
            
            self.last_raw = value
            self.last_voltage = voltage
            return value, voltage
            
        except Exception as e:
            print(f"⚠️ MQ-135 read error: {e}")
            return 0, 0
    
    def read_voltage(self, channel=0, samples=5):
        if not self.is_connected:
            import random
            return random.uniform(0.1, 2.5)
        
        voltages = []
        for _ in range(samples):
            _, voltage = self.read_adc(channel)
            voltages.append(voltage)
            time.sleep(0.05)
        
        return np.mean(voltages) if voltages else 0
    
    def calculate_rs(self, voltage):
        if voltage <= 0 or voltage >= self.vcc:
            return float('inf')
        return self.rl * ((self.vcc / voltage) - 1)
    
    def calculate_ratio(self, rs):
        if rs == float('inf') or self.r0 == 0:
            return float('inf')
        return rs / self.r0
    
    def calibrate(self, samples=30):
        if not self.is_connected:
            self.r0 = 10.0
            self.is_calibrated = True
            print(f"📡 MQ-135: Simulation R0 = {self.r0:.2f} kΩ")
            return self.r0
        
        print("\n📡 Calibrating MQ-135 in clean air...")
        print("   (Make sure no gas/smoke is near the sensor)")
        
        voltages = []
        for i in range(samples):
            voltage = self.read_voltage(channel=0, samples=3)
            voltages.append(voltage)
            
            progress = int((i + 1) / samples * 30)
            bar = "█" * progress + "░" * (30 - progress)
            print(f"\r  [{bar}] {i+1}/{samples} samples", end='', flush=True)
            time.sleep(0.1)
        
        print()
        
        avg_voltage = np.mean(voltages)
        print(f"   Average Voltage: {avg_voltage:.4f} V")
        
        if avg_voltage > 0:
            self.r0 = self.rl * ((self.vcc / avg_voltage) - 1)
            print(f"   R0 = {self.r0:.2f} kΩ")
            self.is_calibrated = True
            return self.r0
        else:
            self.r0 = 10.0
            self.is_calibrated = True
            print(f"   ⚠️ Using default R0 = {self.r0:.2f} kΩ")
            return self.r0
    
    def heating(self):
        if not self.is_connected:
            print("📡 MQ-135: Simulation heating (3s)")
            time.sleep(3)
            return
        
        print("\n🔥 Pre-heating MQ-135 sensor...")
        print("   (Important for accurate readings)")
        
        for i in range(10, 0, -1):
            print(f"\r  Warm-up: {i} seconds remaining", end='', flush=True)
            time.sleep(1)
        print("\r  Warm-up complete!          ")
    
    def read_air_quality(self, channel=0):
        if not self.is_connected or not self.is_calibrated:
            import random
            voltage = random.uniform(0.1, 2.0)
            rs = self.calculate_rs(voltage)
            ratio = self.calculate_ratio(rs)
            
            if voltage < 0.3:
                quality = "Clean"
                status = "✅ Clean Air"
                ppm = 0
                gas_detected = False
                gas_type = None
            elif voltage < 0.8:
                quality = "Moderate"
                status = "⚠️ Moderate"
                ppm = 50
                gas_detected = True
                gas_type = "organic_waste_low"
            elif voltage < 1.5:
                quality = "Poor"
                status = "⚠️ Poor"
                ppm = 150
                gas_detected = True
                gas_type = "organic_waste_high"
            else:
                quality = "Hazardous"
                status = "🚨 HAZARDOUS!"
                ppm = 500
                gas_detected = True
                gas_type = "organic_waste_critical"
        else:
            voltage = self.read_voltage(channel, samples=5)
            rs = self.calculate_rs(voltage)
            ratio = self.calculate_ratio(rs)
            
            if voltage < 0.3:
                quality = "Clean"
                status = "✅ Clean Air"
                ppm = 0
                gas_detected = False
                gas_type = None
            elif voltage < 0.6:
                quality = "Good"
                status = "✅ Good Air Quality"
                ppm = 0
                gas_detected = False
                gas_type = None
            elif voltage < 1.0:
                quality = "Moderate"
                status = "⚠️ Moderate Air Quality"
                ppm = 50
                gas_detected = True
                gas_type = "organic_waste_low"
            elif voltage < 1.5:
                quality = "Poor"
                status = "⚠️ Poor Air Quality"
                ppm = 100
                gas_detected = True
                gas_type = "organic_waste_high"
            elif voltage < 2.5:
                quality = "Unhealthy"
                status = "❌ Unhealthy"
                ppm = 200
                gas_detected = True
                gas_type = "organic_waste_severe"
            else:
                quality = "Hazardous"
                status = "🚨 HAZARDOUS!"
                ppm = 500
                gas_detected = True
                gas_type = "organic_waste_dangerous"
        
        self.gas_detected = gas_detected
        self.detected_gas = gas_type
        self.last_voltage = voltage
        
        if quality == "Clean":
            self.air_quality_percentage = 0
        elif quality == "Good":
            self.air_quality_percentage = 10
        elif quality == "Moderate":
            self.air_quality_percentage = 30
        elif quality == "Poor":
            self.air_quality_percentage = 50
        elif quality == "Unhealthy":
            self.air_quality_percentage = 75
        else:
            self.air_quality_percentage = 100
        
        if gas_detected:
            self.gas_detection_count += 1
            if self.gas_detection_count >= 3 and self.uv_light and not self.uv_light.is_on:
                print(f"☢️ UV Light triggered by organic gas: {gas_type}")
                self.uv_light.trigger_gas_detected(self.uv_light.trigger_duration)
                self.gas_detection_count = 0
        else:
            self.gas_detection_count = 0
        
        return {
            'voltage': voltage,
            'rs': rs,
            'ratio': ratio,
            'quality': quality,
            'status': status,
            'ppm_estimate': ppm,
            'gas_detected': gas_detected,
            'gas_type': gas_type,
            'percentage': self.air_quality_percentage,
            'timestamp': datetime.now().strftime("%H:%M:%S")
        }
    
    def check_gas(self):
        data = self.read_air_quality()
        return data['gas_detected'], data['gas_type'], data['voltage']
    
    def get_air_quality_status(self):
        if self.air_quality_percentage == 0:
            return "🟢 CLEAN"
        elif self.air_quality_percentage < 30:
            return "🟡 MODERATE"
        elif self.air_quality_percentage < 50:
            return "🟠 POOR"
        elif self.air_quality_percentage < 70:
            return "🔴 BAD"
        else:
            return "🚨 DANGEROUS"
    
    def get_gas_message(self):
        if not self.gas_detected or not self.detected_gas:
            return None
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        gas_name = self.detected_gas.upper().replace('_', ' ')
        voltage = self.last_voltage
        level = self.get_air_quality_status()
        
        return f"""⚠️ ORGANIC WASTE GAS DETECTED!

Gas: {gas_name}
Level: {level}
Voltage: {voltage:.2f}V
Time: {timestamp}
Air Quality: {self.air_quality_percentage:.1f}%

☢️ UV Light Activated for sterilization
⚠️ Check organic waste bin for decomposition"""
    
    def close(self):
        if self.bus:
            try:
                self.bus.close()
            except:
                pass

# ----------------------------
# ULTRASONIC SENSOR CLASS
# ----------------------------
class UltrasonicSensor:
    def __init__(self, trig_pin, echo_pin, name="Sensor"):
        self.trig = trig_pin
        self.echo = echo_pin
        self.name = name
        self.last_distance = 999
        
        if GPIO_AVAILABLE:
            GPIO.setup(self.trig, GPIO.OUT)
            GPIO.setup(self.echo, GPIO.IN)
            GPIO.output(self.trig, GPIO.LOW)
            time.sleep(0.1)
    
    def get_distance(self):
        if not GPIO_AVAILABLE:
            import random
            return random.randint(10, 100)
        
        try:
            GPIO.output(self.trig, GPIO.HIGH)
            time.sleep(0.00001)
            GPIO.output(self.trig, GPIO.LOW)
            
            pulse_start = time.time()
            pulse_end = time.time()
            timeout = time.time() + 0.1
            
            while GPIO.input(self.echo) == 0:
                pulse_start = time.time()
                if time.time() > timeout:
                    return 999
            
            while GPIO.input(self.echo) == 1:
                pulse_end = time.time()
                if time.time() > timeout:
                    return 999
            
            pulse_duration = pulse_end - pulse_start
            distance = pulse_duration * 17150
            distance = round(distance, 2)
            
            if distance > 400:
                return 999
            
            self.last_distance = distance
            return distance
            
        except Exception as e:
            return 999

# ----------------------------
# SENSOR MANAGER
# ----------------------------
class SensorManager:
    def __init__(self, gsm_module=None):
        self.bin_sensors = {}
        self.entry_sensor = None
        self.bin_status = {}
        self.bin_was_full = {}
        self.gsm = gsm_module
        
        for name, pins in BIN_SENSORS.items():
            sensor = UltrasonicSensor(pins['trig'], pins['echo'], name)
            self.bin_sensors[name] = sensor
            self.bin_status[name] = False
            self.bin_was_full[name] = False
        
        self.entry_sensor = UltrasonicSensor(
            ENTRY_SENSOR['trig'], 
            ENTRY_SENSOR['echo'], 
            "Entry"
        )
        
        print("\n📡 Ultrasonic Sensors Initialized:")
        print("   Bin Sensors (5):")
        for name, sensor in self.bin_sensors.items():
            print(f"      {name}: TRIG={sensor.trig}, ECHO={sensor.echo}")
        print(f"   Entry Sensor: TRIG={self.entry_sensor.trig}, ECHO={self.entry_sensor.echo}")
    
    def send_bin_full_alert(self, bin_name, distance):
        if not self.gsm or not self.gsm.is_connected:
            print(f"📱 SMS alert for {bin_name} would be sent (GSM not connected)")
            return
        
        cooldown_key = f"bin_full_{bin_name}"
        if cooldown_key in sms_sent_flags:
            elapsed = time.time() - sms_sent_flags[cooldown_key]
            if elapsed < sms_cooldown:
                print(f"⏳ SMS cooldown for {bin_name}: {int(sms_cooldown - elapsed)}s remaining")
                return
        
        display_name = bin_name.upper().replace('_', ' ')
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        message = f"""🚨 BIN FULL ALERT 🚨

Bin: {display_name}
Distance: {distance:.1f}cm
Time: {timestamp}
Status: BIN IS FULL - Needs emptying!

Please empty the {display_name} bin."""
        
        success = self.gsm.send_sms(SMS_PHONE_NUMBER, message)
        if success:
            sms_sent_flags[cooldown_key] = time.time()
    
    def update_bins(self):
        for name, sensor in self.bin_sensors.items():
            distance = sensor.get_distance()
            is_full = distance < BIN_FULL_THRESHOLD and distance > 0
            self.bin_status[name] = is_full
            
            if is_full and not self.bin_was_full[name]:
                display_name = name.upper().replace('_', ' ')
                print(f"⚠️ BIN FULL: {display_name} ({distance:.1f}cm) - SENDING SMS")
                self.send_bin_full_alert(name, distance)
            
            self.bin_was_full[name] = is_full
        
        return self.bin_status
    
    def get_entry_distance(self):
        return self.entry_sensor.get_distance()
    
    def is_trash_at_entry(self):
        distance = self.entry_sensor.get_distance()
        return distance < ENTRY_TRIGGER_DISTANCE and distance > 0
    
    def get_bin_status(self, zone_name):
        return self.bin_status.get(zone_name, False)
    
    def cleanup(self):
        if GPIO_AVAILABLE:
            for sensor in self.bin_sensors.values():
                GPIO.output(sensor.trig, GPIO.LOW)
            GPIO.output(self.entry_sensor.trig, GPIO.LOW)

# ----------------------------
# SERVO FUNCTIONS
# ----------------------------
def angle_to_pulse(angle):
    return int(PULSE_MIN + (angle / 180.0) * (PULSE_MAX - PULSE_MIN))

def setup_servos():
    if not PIGPIO_AVAILABLE:
        print("⚠️ pigpio not available - Servo simulation mode")
        return
    
    print("\n🔄 Initializing servos...")
    for name, pin in SERVO_PINS.items():
        pi.set_servo_pulsewidth(pin, angle_to_pulse(SERVO_MIN_ANGLE))
        print(f"   {name.upper()} (GPIO {pin}) → CLOSED")
    time.sleep(0.5)
    print("✅ Servos initialized")

def open_servo(pin):
    if not PIGPIO_AVAILABLE:
        return
    pi.set_servo_pulsewidth(pin, angle_to_pulse(SERVO_MAX_ANGLE))

def close_servo(pin):
    if not PIGPIO_AVAILABLE:
        return
    pi.set_servo_pulsewidth(pin, angle_to_pulse(SERVO_MIN_ANGLE))

def trigger_servo(zone_name, pin, duration=SERVO_OPEN_DURATION):
    def servo_thread():
        print(f"\n{'='*50}")
        print(f"🔴 {zone_name.upper()} ZONE ACTIVE!")
        print(f"   Servo GPIO {pin} OPENING...")
        print(f"{'='*50}\n")
        open_servo(pin)
        time.sleep(duration)
        close_servo(pin)
        print(f"⚫ {zone_name.upper()} zone complete - Servo CLOSED")
    
    thread = threading.Thread(target=servo_thread)
    thread.daemon = True
    thread.start()

def test_servos():
    if not PIGPIO_AVAILABLE:
        return
    print("\n🔌 Testing all servos...")
    for zone, pin in SERVO_PINS.items():
        print(f"   Testing {zone.upper()} (GPIO {pin})")
        open_servo(pin)
        time.sleep(0.8)
        close_servo(pin)
        time.sleep(0.2)
    print("✅ Servo test complete\n")

def cleanup_servos():
    if PIGPIO_AVAILABLE and pi.connected:
        for pin in SERVO_PINS.values():
            pi.set_servo_pulsewidth(pin, 0)
        pi.stop()

# ----------------------------
# UTILITY FUNCTIONS
# ----------------------------
def save_model_bundle(path, model, scaler, labels, accuracy=None, avg_confidence=None):
    bundle = {'model': model, 'scaler': scaler, 'labels': labels, 'accuracy': accuracy, 'avg_confidence': avg_confidence}
    joblib.dump(bundle, path)

def load_model_bundle(path):
    return joblib.load(path)

def persist_buffer(path, features_list, labels_idx_list):
    np.savez_compressed(path, X=np.array(features_list), y=np.array(labels_idx_list))

def load_buffer(path):
    if not os.path.exists(path):
        return np.zeros((0,)), np.zeros((0,))
    try:
        d = np.load(path)
        return d['X'], d['y']
    except:
        return np.zeros((0,)), np.zeros((0,))

# ----------------------------
# FEATURE EXTRACTION (80-dim)
# ----------------------------
def extract_features(image):
    image = cv2.resize(image, (224, 224))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = []
    for channel in range(3):
        channel_data = image[:, :, channel]
        features.extend([np.mean(channel_data), np.std(channel_data), np.median(channel_data), np.min(channel_data), np.max(channel_data)])

    h_mean, h_std = np.mean(hsv[:, :, 0]), np.std(hsv[:, :, 0])
    s_mean, s_std = np.mean(hsv[:, :, 1]), np.std(hsv[:, :, 1])
    v_mean, v_std = np.mean(hsv[:, :, 2]), np.std(hsv[:, :, 2])
    features.extend([h_mean, h_std, s_mean, s_std, v_mean, v_std])

    l_mean, l_std = np.mean(lab[:, :, 0]), np.std(lab[:, :, 0])
    a_mean, a_std = np.mean(lab[:, :, 1]), np.std(lab[:, :, 1])
    b_mean, b_std = np.mean(lab[:, :, 2]), np.std(lab[:, :, 2])
    features.extend([l_mean, l_std, a_mean, a_std, b_mean, b_std])

    edges = cv2.Canny(gray, 50, 150)
    features.append(np.sum(edges > 0) / edges.size)

    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    gradient_magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
    features.extend([np.mean(gradient_magnitude), np.std(gradient_magnitude)])

    for i in range(3):
        hist = cv2.calcHist([image], [i], None, [16], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        features.extend(hist.tolist())

    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        features.extend([cv2.contourArea(largest), cv2.arcLength(largest, True)])
    else:
        features.extend([0, 0])

    if len(features) != 80:
        if len(features) < 80:
            features.extend([0] * (80 - len(features)))
        else:
            features = features[:80]

    return np.array(features, dtype=float)

# ----------------------------
# CAMERA - OPTIMIZED WITH rpicam-vid STREAMING + ROTATION
# ----------------------------
class ConveyorCamera:
    def __init__(self, resolution=(640, 480)):
        self.resolution = resolution
        width, height = resolution
        self.frame_size = width * height * 3 // 2
        self.process = None
        
        cmd = [
            "rpicam-vid",
            "-t", "0",
            "--width", str(width),
            "--height", str(height),
            "--framerate", "30",
            "--codec", "yuv420",
            "--denoise", "cdn_off",
            "--awb", "auto",
            "--exposure", "normal",
            "-o", "-",
            "--nopreview"
        ]
        
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        print("📷 Camera streaming started (rpicam-vid)")

    def capture_frame(self):
        """Returns (success, frame) from video stream - rotated 180°"""
        try:
            raw = self.process.stdout.read(self.frame_size)
            if len(raw) != self.frame_size:
                return False, None
            
            yuv = np.frombuffer(raw, dtype=np.uint8).reshape((self.resolution[1] * 3 // 2, self.resolution[0]))
            frame = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
            
            # ROTATE 180 DEGREES (for upside-down camera mounting)
            frame = cv2.rotate(frame, cv2.ROTATE_180)
            
            return True, frame
        except Exception as e:
            return False, None

    def cleanup(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except:
                self.process.kill()
            print("📷 Camera stopped")

# ----------------------------
# TRAINING MODE - 4 CATEGORIES
# ----------------------------
class TrainingMode:
    def __init__(self):
        self.DATASET_DIR = "trash_dataset"
        self.MODEL_PATH = "trash_model_enhanced.pkl"
        self.CATEGORIES = ['plastic_bottle', 'plastic', 'can', 'paper']  # 4 categories
        self.camera = ConveyorCamera()
        self.current_category = self.CATEGORIES[0]
        self.captured_count = {cat: 0 for cat in self.CATEGORIES}
        
        for category in self.CATEGORIES:
            os.makedirs(os.path.join(self.DATASET_DIR, category), exist_ok=True)
    
    def run(self):
        print("\n" + "="*60)
        print("📸 TRAINING MODE - Auto-Capture (4 Categories)")
        print("   Categories: plastic_bottle, plastic, can, paper")
        print("="*60)
        
        print("\n📁 AUTO-CAPTURE MODE:")
        print("   Press '1-4' to select category AND capture instantly")
        print("   Press 'c' to manual capture")
        print("   Press 't' to train and exit")
        print("   Press 'q' to quit")
        print("   💡 Take 20-30 photos of EACH category")
        print("\n" + "="*60 + "\n")
        
        try:
            while True:
                ret, frame = self.camera.capture_frame()
                if not ret or frame is None:
                    time.sleep(0.05)
                    continue
                
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (50, 50), (w-50, h-50), (0, 255, 0), 3)
                
                cv2.putText(frame, "AUTO-CAPTURE TRAINING (4 Cats)", (w-320, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, f"CATEGORY: {self.current_category.upper()}", (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Captured: {self.captured_count[self.current_category]}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                y = 100
                for i, cat in enumerate(self.CATEGORIES, 1):
                    color = (0, 255, 0) if cat == self.current_category else (150, 150, 150)
                    cv2.putText(frame, f"[{i}] {cat.upper()}: {self.captured_count[cat]}", (10, y),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    y += 20
                
                cv2.putText(frame, "1-4:Auto-Capture | C:Manual | T:Train | Q:Quit", (10, h-20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                cv2.imshow("Training Mode", frame)
                
                key = cv2.waitKey(100) & 0xFF
                if key == ord('q'):
                    return False
                elif key == ord('t'):
                    total = sum(self.captured_count.values())
                    if total < 10:
                        print(f"\n⚠️ Only {total} images. Need at least 10.")
                        continue
                    return True
                elif key == ord('c'):
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    filename = f"{self.current_category}_{timestamp}.jpg"
                    filepath = os.path.join(self.DATASET_DIR, self.current_category, filename)
                    cv2.imwrite(filepath, frame)
                    self.captured_count[self.current_category] += 1
                    print(f"✅ Captured: {self.current_category} #{self.captured_count[self.current_category]}")
                elif ord('1') <= key <= ord('4'):
                    idx = key - ord('1')
                    if idx < len(self.CATEGORIES):
                        new_category = self.CATEGORIES[idx]
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                        filename = f"{new_category}_{timestamp}.jpg"
                        filepath = os.path.join(self.DATASET_DIR, new_category, filename)
                        cv2.imwrite(filepath, frame)
                        self.captured_count[new_category] += 1
                        self.current_category = new_category
                        print(f"✅ Auto-captured: {self.current_category} #{self.captured_count[self.current_category]}")
        
        except KeyboardInterrupt:
            return False
        finally:
            self.camera.cleanup()
            cv2.destroyAllWindows()
        
        return False
    
    def train_model(self):
        print("\n" + "="*60)
        print("🧠 Training Model...")
        print("="*60)
        
        X = []
        y = []
        
        for category in self.CATEGORIES:
            category_path = os.path.join(self.DATASET_DIR, category)
            images = [f for f in os.listdir(category_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            print(f"   Loading {category}: {len(images)} images")
            
            for img_file in images:
                img_path = os.path.join(category_path, img_file)
                img = cv2.imread(img_path)
                if img is not None:
                    features = extract_features(img)
                    X.append(features)
                    y.append(category)
        
        if len(X) < 10:
            print(f"❌ Only {len(X)} images. Need at least 10.")
            return False
        
        X = np.array(X)
        y = np.array(y)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n📈 Training Accuracy: {accuracy:.3f}")
        
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test_scaled)
            avg_conf = np.mean(np.max(probs, axis=1))
        else:
            avg_conf = accuracy
        
        bundle = {
            'model': model,
            'scaler': scaler,
            'labels': self.CATEGORIES,
            'accuracy': accuracy,
            'avg_confidence': avg_conf
        }
        joblib.dump(bundle, self.MODEL_PATH)
        
        print(f"\n✅ Model saved to: {self.MODEL_PATH}")
        return True

# ----------------------------
# CLASSIFIER
# ----------------------------
class HighConfidenceTrashClassifier:
    def __init__(self, model_path='trash_model_enhanced.pkl', buffer_path='retrain_buffer.npz'):
        self.model_path = model_path
        self.buffer_path = buffer_path

        self.model_data = load_model_bundle(model_path)
        self.model = self.model_data['model']
        self.scaler = self.model_data.get('scaler', None)
        self.labels = list(self.model_data.get('labels', []))
        self.avg_confidence = self.model_data.get('avg_confidence', 0.7)

        Xbuf, ybuf = load_buffer(self.buffer_path)
        if Xbuf.size == 0:
            self.corr_features = []
            self.corr_labels = []
        else:
            self.corr_features = list(Xbuf)
            self.corr_labels = list(ybuf.astype(int))

        print("✅ ML Model loaded!")
        print(f"   Categories: {self.labels}")

    def predict(self, image, min_confidence=0.7):
        try:
            features = extract_features(image)
            if self.scaler is not None:
                features_scaled = self.scaler.transform([features])
            else:
                features_scaled = np.array([features])

            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(features_scaled)[0]
                max_prob = np.max(probs)
                pred_idx = int(np.argmax(probs))
            else:
                pred = self.model.predict(features_scaled)[0]
                max_prob = 0.7
                pred_idx = self.labels.index(pred)

            if max_prob >= min_confidence:
                return self.labels[pred_idx], float(max_prob), features
            else:
                return "uncertain", float(max_prob), features
        except Exception as e:
            return "uncertain", 0.0, np.zeros(80)

    def add_correction(self, features, label_idx):
        self.corr_features.append(features)
        self.corr_labels.append(int(label_idx))
        persist_buffer(self.buffer_path, self.corr_features, self.corr_labels)

    def retrain(self):
        if len(self.corr_features) < 10:
            return False
        X = np.array(self.corr_features)
        y = np.array(self.corr_labels)
        
        if self.scaler is None:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        new_model = SGDClassifier(max_iter=1000, tol=1e-3)
        new_model.fit(X_scaled, y)
        self.model = new_model
        self.corr_features = []
        self.corr_labels = []
        return True

# ----------------------------
# OBJECT DETECTION
# ----------------------------
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=MOG_HISTORY,
    varThreshold=MOG_VAR_THRESHOLD,
    detectShadows=MOG_DETECT_SHADOWS
)

def extract_objects(frame, min_area=FALLBACK_MIN_AREA, pad_px=PAD_PX, focus_only=True):
    global bg_subtractor
    objects = []

    try:
        if focus_only:
            x1, x2 = FOCUS_START_X, FOCUS_END_X
            y1, y2 = 0, frame.shape[0]
            roi = frame[y1:y2, x1:x2]
            roi_h, roi_w = roi.shape[:2]
        else:
            roi = frame
            roi_h, roi_w = frame.shape[:2]
            x1 = y1 = 0

        fgmask = bg_subtractor.apply(roi, learningRate=MOG_LEARNING_RATE)
        kernel = np.ones((5, 5), np.uint8)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel, iterations=1)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel, iterations=2)
        _, fgmask = cv2.threshold(fgmask, 127, 255, cv2.THRESH_BINARY)

        contours_info = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours_info[0] if len(contours_info) == 2 else contours_info[1]

        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if bw >= FULL_FRAME_IGNORE_RATIO * roi_w or bh >= FULL_FRAME_IGNORE_RATIO * roi_h:
                continue
            if cv2.contourArea(c) >= min_area:
                x1p = max(0, x - pad_px)
                y1p = max(0, y - pad_px)
                x2p = min(roi_w, x + bw + pad_px)
                y2p = min(roi_h, y + bh + pad_px)
                cropped = roi[y1p:y2p, x1p:x2p].copy()
                objects.append((cropped, (x1 + x1p, y1 + y1p, x2p - x1p, y2p - y1p)))

    except Exception:
        pass

    return objects


def has_objects(frame):
    objects = extract_objects(frame, min_area=FALLBACK_MIN_AREA)
    return len(objects) > 0

# ----------------------------
# TRACKER - UPDATED FOR VERTICAL ZONES
# ----------------------------
@dataclass
class TrackedObject:
    id: int
    bbox: Tuple[int, int, int, int]
    centroid_x: int
    centroid_y: int
    first_seen: float
    last_seen: float
    category: str = ""
    confidence: float = 0.0
    features_raw: Optional[np.ndarray] = None
    sorted_status: str = "pending"
    wrong_zone_reported: bool = False

class Tracker:
    def __init__(self):
        self.next_id = 0
        self.objects: Dict[int, TrackedObject] = {}
        
    def iou(self, bbox1, bbox2):
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        intersection = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0
    
    def update(self, detections: List, timestamp: float) -> Dict[int, TrackedObject]:
        updated_ids = set()
        
        for detection in detections:
            bbox, features_raw, confidence, category = detection
            
            best_match = None
            best_iou = MIN_MATCH_IOU
            
            for obj_id, obj in self.objects.items():
                if obj_id in updated_ids or obj.sorted_status != "pending":
                    continue
                iou_score = self.iou(obj.bbox, bbox)
                if iou_score > best_iou:
                    best_iou = iou_score
                    best_match = obj_id
            
            if best_match is not None:
                obj = self.objects[best_match]
                obj.bbox = bbox
                obj.centroid_x = bbox[0] + bbox[2] // 2
                obj.centroid_y = bbox[1] + bbox[3] // 2
                obj.last_seen = timestamp
                if features_raw is not None:
                    obj.features_raw = features_raw
                if confidence > 0:
                    obj.confidence = confidence
                if category:
                    obj.category = category
                updated_ids.add(best_match)
            else:
                self.objects[self.next_id] = TrackedObject(
                    id=self.next_id,
                    bbox=bbox,
                    centroid_x=bbox[0] + bbox[2] // 2,
                    centroid_y=bbox[1] + bbox[3] // 2,
                    first_seen=timestamp,
                    last_seen=timestamp,
                    category=category,
                    confidence=confidence,
                    features_raw=features_raw
                )
                updated_ids.add(self.next_id)
                self.next_id += 1
        
        to_remove = []
        for obj_id, obj in self.objects.items():
            if obj_id not in updated_ids:
                if timestamp - obj.last_seen > 1.0:
                    to_remove.append(obj_id)
        
        for obj_id in to_remove:
            del self.objects[obj_id]
            
        return self.objects

# ----------------------------
# PREDICTION MODE - 4 HORIZONTAL ZONES (STACKED VERTICALLY)
# ----------------------------
class PredictionMode:
    def __init__(self, gsm_module=None):
        self.MODEL_PATH = "trash_model_enhanced.pkl"
        self.BUFFER_PATH = "retrain_buffer.npz"
        self.camera = ConveyorCamera()
        self.tracker = Tracker()
        self.gsm = gsm_module
        self.sensors = SensorManager(gsm_module=self.gsm)
        self.relays = RelayController()
        self.classifier = None
        self.confidence_threshold = 0.7
        self.sort_stats = {zone: 0 for zone in CONVEYOR_ZONES.keys()}
        self.wrong_zone_count = 0
        self.uncertain_count = 0
        self.total_sorted = 0
        self.active_servos = {zone: False for zone in CONVEYOR_ZONES.keys()}
        self.bin_full_blocks = {zone: False for zone in CONVEYOR_ZONES.keys()}
        self.sensor_thread_running = True
        self.last_sensor_update = time.time()
        self.trash_detected = False
        self.last_trash_time = time.time()
        self.conveyor_status = False
        self.last_time = 0
        self.fps_history = deque(maxlen=30)
        
        # Initialize UV Light
        self.uv_light = UVLight()
        
        # Initialize MQ-135 sensor
        self.mq_sensor = MQ135Sensor()
        self.mq_sensor.set_uv_light(self.uv_light)
        self.mq_thread_running = True
        self.mq_last_alert_time = 0
        
        # Start sensor polling thread
        self.sensor_thread = threading.Thread(target=self._poll_sensors)
        self.sensor_thread.daemon = True
        self.sensor_thread.start()
        
        # Start MQ sensor polling thread
        self.mq_thread = threading.Thread(target=self._poll_mq_sensor)
        self.mq_thread.daemon = True
        self.mq_thread.start()
        
        if os.path.exists(self.MODEL_PATH):
            self.classifier = HighConfidenceTrashClassifier(self.MODEL_PATH, self.BUFFER_PATH)
            test_servos()
        else:
            print("❌ No model found! Please train first.")
    
    def _poll_sensors(self):
        while self.sensor_thread_running:
            self.sensors.update_bins()
            time.sleep(SENSOR_POLL_INTERVAL)
    
    def _poll_mq_sensor(self):
        while self.mq_thread_running:
            try:
                data = self.mq_sensor.read_air_quality()
                gas_detected = data['gas_detected']
                gas_type = data['gas_type']
                voltage = data['voltage']
                
                if gas_detected and GAS_SMS_ENABLED:
                    current_time = time.time()
                    if current_time - self.mq_last_alert_time > GAS_SMS_COOLDOWN:
                        message = self.mq_sensor.get_gas_message()
                        if message and self.gsm and self.gsm.is_connected:
                            self.gsm.send_sms(SMS_PHONE_NUMBER, message)
                            self.mq_last_alert_time = current_time
                            print(f"📱 Organic gas alert SMS sent: {gas_type}")
                
                if self.uv_light:
                    self.uv_light.update()
                
                time.sleep(AIR_QUALITY_INTERVAL)
                
            except Exception as e:
                print(f"MQ sensor thread error: {e}")
                time.sleep(5)
    
    def get_display_name(self, category):
        names = {'plastic_bottle': 'PLASTIC BTL', 'plastic': 'PLASTIC', 'can': 'CAN', 'paper': 'PAPER'}
        return names.get(category, category.upper())
    
    def run(self):
        if self.classifier is None:
            print("❌ No classifier loaded. Train model first!")
            return "train"
        
        print("\n" + "="*60)
        print("🏭 PREDICTION MODE - 4 Horizontal Zones (Stacked Vertically)")
        print("   Categories: plastic_bottle, plastic, can, paper")
        print("   All zones focused on the MIDDLE 1/3 of the camera")
        print("   UV Light: GPIO 4 (Pin 7) - Auto ON when organic gas detected")
        print("   Shredder Relay: GPIO 18 (Pin 12) - MANUAL TOGGLE (Press 'R')")
        print("   Conveyor Relay: GPIO 8 (Pin 24) - AUTO by Camera")
        print("   GSM: SMS alerts for bin full + gas detection")
        print("="*60)
        
        print(f"\n🎯 Zones (4 Horizontal Zones - patong-patong):")
        for zone_name, zone_info in CONVEYOR_ZONES.items():
            display = self.get_display_name(zone_name)
            servo_status = "✅" if zone_info['has_servo'] else "❌"
            print(f"   {display:12} → Y: {zone_info['start_y']:3}-{zone_info['end_y']:3}px (Bin {zone_info['bin_number']}) {servo_status}")
        
        print(f"\n📍 Focus Area: X={FOCUS_START_X} to {FOCUS_END_X} (Middle 1/3)")
        
        print(f"\n🎮 Controls:")
        print("   Q:Quit | T:Train | R:Toggle Shredder | U:UV Toggle")
        print("   V:UV 30s | M:Conveyor Manual | S:Stop Conveyor | Space:Reset Stats")
        print(f"⚡ Target FPS: {1.0/FRAME_INTERVAL:.0f}")
        print("\n" + "="*60 + "\n")
        
        try:
            while True:
                # Frame rate limiting
                if time.time() - self.last_time < FRAME_INTERVAL:
                    continue
                self.last_time = time.time()
                
                start_time = time.time()
                
                # Update bin status
                for zone_name in CONVEYOR_ZONES.keys():
                    if self.sensors.get_bin_status(zone_name):
                        self.bin_full_blocks[zone_name] = True
                    else:
                        self.bin_full_blocks[zone_name] = False
                
                ret, frame = self.camera.capture_frame()
                if not ret or frame is None:
                    continue
                
                # Draw the middle focus area on the frame (visual guide)
                # Draw a transparent box showing the focus area
                overlay_focus = frame.copy()
                cv2.rectangle(overlay_focus, (FOCUS_START_X, 0), (FOCUS_END_X, CAMERA_HEIGHT), (0, 255, 255), -1)
                cv2.addWeighted(overlay_focus, 0.05, frame, 0.95, 0, frame)
                
                # Draw focus area border
                cv2.rectangle(frame, (FOCUS_START_X, 0), (FOCUS_END_X, CAMERA_HEIGHT), (0, 255, 255), 2)
                cv2.putText(frame, "FOCUS AREA", (FOCUS_START_X + 10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                # Check if there are objects in frame (for conveyor control)
                objects = extract_objects(frame)
                self.trash_detected = bool(objects)
                
                if self.trash_detected:
                    self.last_trash_time = time.time()
                    self.relays.conveyor_on()
                else:
                    if time.time() - self.last_trash_time > CONVEYOR_IDLE_TIMEOUT:
                        self.relays.conveyor_off()
                
                detections = []
                for cropped_bgr, bbox in objects:
                    if cropped_bgr.size > 0:
                        frame_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
                        category, confidence, features = self.classifier.predict(frame_rgb, self.confidence_threshold)
                        detections.append((bbox, features, confidence, category))
                
                tracked = self.tracker.update(detections, time.time())
                display = frame.copy()
                
                # Draw the 4 horizontal zones (stacked vertically)
                overlay = display.copy()
                for zone_name, zone_info in CONVEYOR_ZONES.items():
                    start_y = zone_info['start_y']
                    end_y = zone_info['end_y']
                    color = zone_info['color']
                    display_name = self.get_display_name(zone_name)
                    
                    # Draw zone background on the focus area only
                    # Zone box is only in the middle 1/3
                    is_full = self.bin_full_blocks.get(zone_name, False)
                    if is_full:
                        full_color = (0, 0, 255)
                        cv2.rectangle(overlay, (FOCUS_START_X, start_y), (FOCUS_END_X, end_y), full_color, -1)
                        cv2.putText(display, "FULL!", (FOCUS_START_X + 10, (start_y + end_y)//2), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    else:
                        cv2.rectangle(overlay, (FOCUS_START_X, start_y), (FOCUS_END_X, end_y), color, -1)
                    
                    # Draw zone borders
                    cv2.line(display, (FOCUS_START_X, start_y), (FOCUS_END_X, start_y), color, 2)
                    cv2.line(display, (FOCUS_START_X, end_y), (FOCUS_END_X, end_y), color, 2)
                    cv2.line(display, (FOCUS_START_X, start_y), (FOCUS_START_X, end_y), color, 2)
                    cv2.line(display, (FOCUS_END_X, start_y), (FOCUS_END_X, end_y), color, 2)
                    
                    # Zone label on the left side of focus area
                    center_y = (start_y + end_y) // 2
                    
                    if zone_info['has_servo']:
                        icon = "🔄" if self.active_servos.get(zone_name, False) else "⏸️"
                    else:
                        icon = "📦"
                    
                    if is_full:
                        icon = "🔴"
                    
                    cv2.putText(display, f"{display_name} {icon}", (FOCUS_START_X + 5, center_y + 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                    cv2.putText(display, f"Bin {zone_info['bin_number']}", (FOCUS_START_X + 5, center_y + 22), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1)
                
                cv2.addWeighted(overlay, 0.15, display, 0.85, 0, display)
                
                # Relay Status Display
                relay_y = CAMERA_HEIGHT - 210
                cv2.rectangle(display, (CAMERA_WIDTH - 240, relay_y - 5), (CAMERA_WIDTH - 5, relay_y + 50), (0, 0, 0), -1)
                
                shredder_status = "🔴 SHREDDER: ON" if self.relays.shredder_status else "⚫ SHREDDER: OFF"
                shredder_color = (0, 255, 0) if self.relays.shredder_status else (100, 100, 100)
                cv2.putText(display, shredder_status, (CAMERA_WIDTH - 230, relay_y + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, shredder_color, 1)
                
                conveyor_status = "🟢 CONVEYOR: ON" if self.relays.conveyor_status else "⚫ CONVEYOR: OFF"
                conveyor_color = (0, 255, 0) if self.relays.conveyor_status else (100, 100, 100)
                cv2.putText(display, conveyor_status, (CAMERA_WIDTH - 230, relay_y + 32),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, conveyor_color, 1)
                
                trash_icon = "📦" if self.trash_detected else "⏳"
                cv2.putText(display, f"TRASH: {trash_icon}", (CAMERA_WIDTH - 230, relay_y + 48),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
                
                cv2.putText(display, "RELAYS: GPIO LOW = ON", (CAMERA_WIDTH - 230, relay_y + 62),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.25, (100, 100, 100), 1)
                
                # MQ-135 and UV Status
                mq_y = CAMERA_HEIGHT - 180
                cv2.rectangle(display, (CAMERA_WIDTH - 240, mq_y - 5), (CAMERA_WIDTH - 5, mq_y + 80), (0, 0, 0), -1)
                
                mq_voltage = self.mq_sensor.last_voltage
                mq_status = self.mq_sensor.get_air_quality_status()
                mq_gas = self.mq_sensor.detected_gas
                
                cv2.putText(display, "MQ-135 AIR QUALITY:", (CAMERA_WIDTH - 230, mq_y + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                
                if "CLEAN" in mq_status:
                    color = (0, 255, 0)
                elif "MODERATE" in mq_status:
                    color = (0, 255, 255)
                elif "POOR" in mq_status:
                    color = (0, 165, 255)
                else:
                    color = (0, 0, 255)
                
                cv2.putText(display, f"Status: {mq_status}", (CAMERA_WIDTH - 230, mq_y + 32),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
                
                if mq_gas:
                    cv2.putText(display, f"Gas: {mq_gas.upper().replace('_', ' ')}", (CAMERA_WIDTH - 230, mq_y + 48),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
                    cv2.putText(display, f"Voltage: {mq_voltage:.2f}V", (CAMERA_WIDTH - 230, mq_y + 63),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1)
                
                uv_status = "☢️ UV: ON" if self.uv_light.is_on else "☢️ UV: OFF"
                uv_color = (0, 255, 0) if self.uv_light.is_on else (100, 100, 100)
                cv2.putText(display, uv_status, (CAMERA_WIDTH - 230, mq_y + 78),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, uv_color, 1)
                
                # Bin status
                cv2.putText(display, "BIN STATUS:", (10, CAMERA_HEIGHT - 115),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                y_pos = CAMERA_HEIGHT - 95
                for name, is_full in self.bin_full_blocks.items():
                    display_name = self.get_display_name(name)
                    status = "🔴FULL" if is_full else "🟢OK"
                    cv2.putText(display, f"{display_name}: {status}", (15, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1)
                    y_pos += 15
                
                # GSM status
                if self.gsm and self.gsm.is_connected:
                    gsm_status = "📱ON"
                else:
                    gsm_status = "📱OFF"
                cv2.putText(display, f"GSM: {gsm_status}", 
                           (CAMERA_WIDTH - 120, CAMERA_HEIGHT - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0) if self.gsm and self.gsm.is_connected else (255, 0, 0), 1)
                
                cv2.putText(display, "PREDICTION MODE - 4 Horizontal Zones", (CAMERA_WIDTH - 310, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                cv2.putText(display, "Middle 1/3 Focus", (CAMERA_WIDTH - 200, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
                
                # Process objects - Check which zone they're in (by Y position)
                for obj_id, obj in tracked.items():
                    if obj.sorted_status != "pending":
                        continue
                    
                    x, y, w, h = obj.bbox
                    centroid_y = obj.centroid_y
                    centroid_x = obj.centroid_x
                    
                    # Check if object is in the focus area (middle 1/3 horizontally)
                    if centroid_x < FOCUS_START_X or centroid_x > FOCUS_END_X:
                        # Object outside focus area - ignore
                        cv2.rectangle(display, (x, y), (x + w, y + h), (100, 100, 100), 1)
                        cv2.putText(display, "IGNORED", (x, y - 5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1)
                        continue
                    
                    # Determine which zone the object is in (by Y position)
                    current_zone = None
                    for zone_name, zone_info in CONVEYOR_ZONES.items():
                        if zone_info['start_y'] <= centroid_y <= zone_info['end_y']:
                            current_zone = zone_name
                            break
                    
                    if obj.category in CONVEYOR_ZONES:
                        if current_zone == obj.category:
                            if self.bin_full_blocks.get(obj.category, False):
                                obj.sorted_status = "sorted"
                                print(f"⛔ CANNOT SORT: {obj.category.upper()} - Bin FULL!")
                                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 0, 255), 3)
                                cv2.putText(display, "BIN FULL!", (x, y - 5), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                            else:
                                obj.sorted_status = "sorted"
                                self.sort_stats[obj.category] += 1
                                self.total_sorted += 1
                                
                                zone_info = CONVEYOR_ZONES[obj.category]
                                
                                if zone_info['has_servo'] and zone_info['servo_pin'] is not None:
                                    self.active_servos[obj.category] = True
                                    trigger_servo(obj.category, zone_info['servo_pin'], SERVO_OPEN_DURATION)
                                    
                                    def reset_servo():
                                        time.sleep(SERVO_OPEN_DURATION + 0.5)
                                        self.active_servos[obj.category] = False
                                    threading.Thread(target=reset_servo, daemon=True).start()
                                    
                                    display_name = self.get_display_name(obj.category)
                                    print(f"✅ SORTED: {display_name} (Conf: {obj.confidence:.2f}) → Bin {zone_info['bin_number']}")
                                else:
                                    display_name = self.get_display_name(obj.category)
                                    print(f"📦 SORTED: {display_name} (Conf: {obj.confidence:.2f}) → Bin {zone_info['bin_number']}")
                                
                                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 3)
                                cv2.putText(display, f"SORTED: {self.get_display_name(obj.category)}", (x, y - 5), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 2)
                                
                                if obj.features_raw is not None and obj.category in self.classifier.labels:
                                    label_idx = self.classifier.labels.index(obj.category)
                                    self.classifier.add_correction(obj.features_raw, label_idx)
                        
                        elif current_zone and current_zone != obj.category and not obj.wrong_zone_reported:
                            obj.wrong_zone_reported = True
                            self.wrong_zone_count += 1
                            print(f"⚠️ WRONG ZONE: {self.get_display_name(obj.category)} in {self.get_display_name(current_zone)} zone")
                            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 0, 255), 2)
                            cv2.putText(display, "WRONG ZONE", (x, y - 5), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                        
                        else:
                            color = CONVEYOR_ZONES[obj.category]['color']
                            cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
                            cv2.putText(display, self.get_display_name(obj.category), (x, y - 5), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    
                    elif obj.category == "uncertain":
                        if obj.centroid_y > CAMERA_HEIGHT - 50 and not obj.wrong_zone_reported:
                            obj.sorted_status = "sorted"
                            self.uncertain_count += 1
                            print(f"❓ UNCERTAIN (Conf: {obj.confidence:.2f})")
                        cv2.rectangle(display, (x, y), (x + w, y + h), (128, 128, 128), 2)
                        cv2.putText(display, "UNCERTAIN", (x, y - 5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)
                    
                    cv2.putText(display, f"ID:{obj_id}", (x, y + h + 15), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1)
                    if current_zone:
                        cv2.putText(display, f"Zone: {current_zone}", (x, y + h + 28), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1)
                
                # Calculate FPS
                elapsed = time.time() - start_time
                self.fps_history.append(1.0 / elapsed if elapsed > 0 else 0)
                avg_fps = sum(self.fps_history) / len(self.fps_history)
                
                # Stats
                stats_y = CAMERA_HEIGHT - 150
                cv2.rectangle(display, (5, stats_y - 5), (200, CAMERA_HEIGHT - 120), (0, 0, 0), -1)
                cv2.putText(display, f"SORTED: {self.total_sorted}", (10, stats_y + 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                cv2.putText(display, f"WRONG: {self.wrong_zone_count}", (10, stats_y + 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                cv2.putText(display, f"UNCERTAIN: {self.uncertain_count}", (10, stats_y + 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
                
                cv2.putText(display, f"{avg_fps:.1f} FPS", (CAMERA_WIDTH - 70, CAMERA_HEIGHT - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                
                cv2.imshow("Trash Sorter - 4 Horizontal Zones", display)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    return "quit"
                elif key == ord('t'):
                    return "train"
                elif key == ord('r'):
                    self.relays.shredder_toggle()
                    print(f"🔄 Shredder Relay: {'ON' if self.relays.shredder_status else 'OFF'}")
                elif key == ord('u'):
                    self.uv_light.toggle()
                    print(f"💡 UV Light: {'ON' if self.uv_light.is_on else 'OFF'}")
                elif key == ord('v'):
                    self.uv_light.trigger_gas_detected(30)
                    print("💡 UV Light triggered for 30 seconds")
                elif key == ord('m'):
                    self.relays.conveyor_on()
                    print("🔄 Conveyor manually started")
                elif key == ord('s'):
                    self.relays.conveyor_off()
                    print("⏹️ Conveyor manually stopped")
                elif key == ord(' '):
                    self.sort_stats = {zone: 0 for zone in CONVEYOR_ZONES.keys()}
                    self.wrong_zone_count = 0
                    self.uncertain_count = 0
                    self.total_sorted = 0
                    print("Stats reset")
                
                if len(self.classifier.corr_features) >= 20:
                    print("Auto-retraining...")
                    self.classifier.retrain()
        
        except KeyboardInterrupt:
            return "quit"
        finally:
            self.sensor_thread_running = False
            self.mq_thread_running = False
            self.camera.cleanup()
            cv2.destroyAllWindows()

# ----------------------------
# MAIN APPLICATION
# ----------------------------
class TrashSorterApp:
    def __init__(self):
        self.MODEL_PATH = "trash_model_enhanced.pkl"
        self.current_mode = "predict"
        self.running = True
        self.training = None
        self.prediction = None
        self.gsm = None
        
        print("\n" + "="*60)
        print("📱 Initializing GSM/SIM800L...")
        print("="*60)
        self.gsm = SIM800L()
        if self.gsm.is_connected:
            print("✅ GSM module ready")
        else:
            print("⚠️ GSM module not connected - SMS alerts disabled")
    
    def run(self):
        print("\n" + "="*60)
        print("♻️ ALL-IN-ONE TRASH SORTER v5.2")
        print("   Categories: plastic_bottle, plastic, can, paper")
        print("   Servos: 4 | UV Light: GPIO 4 (Pin 7) | GSM: SMS Alerts")
        print("   MQ-135: Organic Gas Detection | Ultrasonic: Bin Sensors")
        print("   Shredder: GPIO 18 (Pin 12) - Manual Toggle (Press 'R')")
        print("   Conveyor: GPIO 8 (Pin 24) - Auto by Camera")
        print("   Camera: Rotated 180° | 4 Horizontal Zones (Stacked Vertically)")
        print("   Focus: Middle 1/3 of camera only")
        print("   Relays: ACTIVE LOW (GPIO LOW = ON, HIGH = OFF)")
        print("="*60)
        
        setup_servos()
        
        if not os.path.exists(self.MODEL_PATH):
            print("\n⚠️ No model found! Starting in TRAINING mode...")
            self.current_mode = "train"
        else:
            print("\n✅ Model found! Starting in PREDICTION mode...")
            self.current_mode = "predict"
            print("   Press 'T' to switch to Training mode")
            print("   Press 'R' to toggle Shredder Relay")
        
        print("\n" + "="*60)
        
        while self.running:
            if self.current_mode == "train":
                self.training = TrainingMode()
                result = self.training.run()
                
                if result == "quit":
                    self.running = False
                    break
                elif result == "toggle" or result == "train":
                    total = sum(self.training.captured_count.values())
                    if total >= 10:
                        print(f"\n📸 Collected {total} images. Training model...")
                        success = self.training.train_model()
                        if success:
                            self.current_mode = "predict"
                            print("\n✅ Model trained! Switching to PREDICTION mode...")
                        else:
                            print("\n⚠️ Training failed. Need more images.")
                    else:
                        print(f"\n⚠️ Only {total} images. Need at least 10.")
                        self.current_mode = "predict"
                else:
                    print("\n👋 Exited training")
                    self.running = False
                    break
                
            else:
                self.prediction = PredictionMode(gsm_module=self.gsm)
                if self.prediction.classifier is None:
                    print("\n⚠️ No model loaded! Switching to TRAINING mode...")
                    self.current_mode = "train"
                    continue
                
                result = self.prediction.run()
                
                if result == "quit":
                    self.running = False
                    break
                elif result == "train":
                    print("\n🔄 Switching to TRAINING mode...")
                    self.current_mode = "train"
                    if self.prediction:
                        self.prediction.camera.cleanup()
                    cv2.destroyAllWindows()
        
        if self.prediction:
            self.prediction.sensor_thread_running = False
            self.prediction.mq_thread_running = False
            self.prediction.relays.cleanup()
        if self.gsm:
            self.gsm.cleanup()
        cleanup_servos()
        cv2.destroyAllWindows()
        print("\n👋 Goodbye!")

# ----------------------------
# ENTRY POINT
# ----------------------------
if __name__ == "__main__":
    try:
        app = TrashSorterApp()
        app.run()
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
        if 'app' in locals() and hasattr(app, 'prediction') and app.prediction:
            app.prediction.sensor_thread_running = False
            app.prediction.mq_thread_running = False
            app.prediction.relays.cleanup()
        if 'app' in locals() and hasattr(app, 'gsm') and app.gsm:
            app.gsm.cleanup()
        cleanup_servos()
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        traceback.print_exc()
        if 'app' in locals() and hasattr(app, 'prediction') and app.prediction:
            app.prediction.sensor_thread_running = False
            app.prediction.mq_thread_running = False
            app.prediction.relays.cleanup()
        if 'app' in locals() and hasattr(app, 'gsm') and app.gsm:
            app.gsm.cleanup()
        cleanup_servos()
        cv2.destroyAllWindows()