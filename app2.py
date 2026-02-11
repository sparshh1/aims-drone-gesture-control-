import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pyttsx3
import threading
import os
import json
from datetime import datetime
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "drone_model.h5")
CLASSES_PATH = os.path.join(BASE_DIR, "classes.npy")
try:
    import mediapipe.python.solutions.hands as mp_hands
    import mediapipe.python.solutions.drawing_utils as mp_draw
except ImportError:
    try:
        mp_hands = mp.solutions.hands
        mp_draw = mp.solutions.drawing_utils
    except AttributeError:
        from mediapipe import solutions
        mp_hands = solutions.hands
        mp_draw = solutions.drawing_utils

@st.cache_resource
def load_resources():
    if not os.path.exists(MODEL_PATH):
        st.error(f" Model not found at: {MODEL_PATH}")
        st.stop()

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    classes = np.load(CLASSES_PATH)
    return model, classes

try:
    model, class_names = load_resources()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

try:
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
except:
    pass

def speak_command(command):
    def _speak():
        try:
            eng = pyttsx3.init()
            eng.say(command)
            eng.runAndWait()
        except:
            pass
    thread = threading.Thread(target=_speak)
    thread.start()

hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7)

if 'recording_active' not in st.session_state:
    st.session_state.recording_active = False
if 'recorded_sequence' not in st.session_state:
    st.session_state.recorded_sequence = []
if 'playback_active' not in st.session_state:
    st.session_state.playback_active = False
if 'playback_index' not in st.session_state:
    st.session_state.playback_index = 0
if 'playback_delay' not in st.session_state:
    st.session_state.playback_delay = 0
if 'last_spoken' not in st.session_state:
    st.session_state.last_spoken = "dead"

st.title(" AIMS gesture drone controller")

col1, col2 = st.columns([3, 1])

with col2:
    st.metric(label="Drone Mode", value="ACTIVE")
    last_command_placeholder = st.empty()
    confidence_placeholder = st.empty()
    st.write("---")
    st.write("**Current Status:**")
    status_placeholder = st.empty()

st.sidebar.title("gesture recording")

col_rec1, col_rec2, col_rec3 = st.sidebar.columns(3)

with col_rec1:
    if st.button("REC" if not st.session_state.recording_active else "STOP"):
        if not st.session_state.recording_active:
            st.session_state.recording_active = True
            st.session_state.recorded_sequence = []
            st.sidebar.success("Recording started..")
        else:
            st.session_state.recording_active = False
            if len(st.session_state.recorded_sequence) > 0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"sequence_{timestamp}.json"
                with open(filename, 'w') as f:
                    json.dump(st.session_state.recorded_sequence, f, indent=2)
                st.sidebar.success(f"Saved {len(st.session_state.recorded_sequence)} gestures")
            else:
                st.sidebar.warning("no gestures recorded")

with col_rec2:
    if st.button("PLAY"):
        if len(st.session_state.recorded_sequence) > 0:
            st.session_state.playback_active = True
            st.session_state.playback_index = 0
            st.session_state.playback_delay = 0
            st.sidebar.info("playing sequence...")
        else:
            st.sidebar.warning("no sequence to play!")

with col_rec3:
    if st.button("CLEAR"):
        st.session_state.recorded_sequence = []
        st.sidebar.success("cleared sequence")

if st.session_state.recording_active:
    st.sidebar.error("RECORDING IN PROGRESS")
    st.sidebar.write(f"Captured.: {len(st.session_state.recorded_sequence)} gestures")
    
    if len(st.session_state.recorded_sequence) > 0:
        st.sidebar.write("Last 5 gestures:")
        recent = st.session_state.recorded_sequence[-5:]
        for i, g in enumerate(recent):
            st.sidebar.text(f"{i+1}. {g['gesture'].upper()} ({g['confidence']:.0%})")

elif st.session_state.playback_active:
    st.sidebar.info(f"▶PLAYBACK: {st.session_state.playback_index}/{len(st.session_state.recorded_sequence)}")
    
elif len(st.session_state.recorded_sequence) > 0:
    st.sidebar.success(f" Sequence ready: {len(st.session_state.recorded_sequence)} gestures")
    st.sidebar.write("**Sequence:**")
    gesture_chain = " → ".join([g['gesture'].upper() for g in st.session_state.recorded_sequence[:10]])
    if len(st.session_state.recorded_sequence) > 10:
        gesture_chain += "..."
    st.sidebar.text(gesture_chain)

st.sidebar.write("---")
st.sidebar.subheader("Saved Sequences")

sequence_files = sorted([f for f in os.listdir('.') if f.startswith('sequence_') and f.endswith('.json')], reverse=True)

if len(sequence_files) > 0:
    selected_file = st.sidebar.selectbox("Select sequence:", sequence_files)
    
    col_load1, col_load2 = st.sidebar.columns(2)
    
    with col_load1:
        if st.button("Load"):
            try:
                with open(selected_file, 'r') as f:
                    st.session_state.recorded_sequence = json.load(f)
                st.sidebar.success(f" Loaded {len(st.session_state.recorded_sequence)} gestures")
            except Exception as e:
                st.sidebar.error(f"Error loading: {e}")
    
    with col_load2:
        if st.button("Delete"):
            try:
                os.remove(selected_file)
                st.sidebar.success("File deleted")
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"Error: {e}")
else:
    st.sidebar.info("No saved sequences yet")

st.sidebar.write("---")
st.sidebar.subheader("Settings")
playback_speed = st.sidebar.slider("Playback Speed (frames between gestures)", 10, 100, 30)
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.5, 0.99, 0.85)

FRAME_WINDOW = col1.image([])
cap = cv2.VideoCapture(0)

run = st.checkbox(" Camera Active", value=True)

while run and cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        st.error(" Camera not found")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    gesture_name = "dead"
    confidence = 0.0
    
    if results.multi_hand_landmarks:
        left_hand = [0.0] * 63
        right_hand = [0.0] * 63

        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Handedness Logic
            if i < len(results.multi_handedness):
                label = results.multi_handedness[i].classification[0].label
                pts = []
                for lm in hand_landmarks.landmark:
                    pts.extend([lm.x, lm.y, lm.z])
                
                if label == "Left":
                    left_hand = pts
                else:
                    right_hand = pts

        input_data = np.array([left_hand + right_hand])
        prediction = model.predict(input_data, verbose=0)
        class_id = np.argmax(prediction)
        confidence = np.max(prediction)
        
        predicted_gesture = class_names[class_id]


        if confidence > confidence_threshold:
            gesture_name = predicted_gesture
            
            if gesture_name != "dead":
                cv2.putText(frame, f"CMD: {gesture_name.upper()}", (20, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

                if st.session_state.recording_active:
                    # Only record if gesture changed (avoid duplicates)
                    if (len(st.session_state.recorded_sequence) == 0 or 
                        st.session_state.recorded_sequence[-1]['gesture'] != gesture_name):
                        st.session_state.recorded_sequence.append({
                            'gesture': gesture_name,
                            'timestamp': datetime.now().isoformat(),
                            'confidence': float(confidence)
                        })

                    cv2.circle(frame, (30, 30), 10, (0, 0, 255), -1)
                    cv2.putText(frame, f"REC: {len(st.session_state.recorded_sequence)}", (50, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                if st.session_state.playback_active and len(st.session_state.recorded_sequence) > 0:
                    st.session_state.playback_delay += 1
                    
                    if st.session_state.playback_delay >= playback_speed:
                        st.session_state.playback_delay = 0
                        
                        if st.session_state.playback_index < len(st.session_state.recorded_sequence):
                            playback_gesture = st.session_state.recorded_sequence[st.session_state.playback_index]['gesture']

                            cv2.putText(frame, f"PLAYBACK: {playback_gesture.upper()}", (20, 100),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 165, 0), 3)
                            cv2.putText(frame, f"[{st.session_state.playback_index + 1}/{len(st.session_state.recorded_sequence)}]", 
                                        (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

                            speak_command(f"Drone {playback_gesture}")
                            st.session_state.playback_index += 1
                        else:
                            st.session_state.playback_active = False
                            st.sidebar.success(" Playback complete!")

                elif not st.session_state.playback_active:
                    if gesture_name != st.session_state.last_spoken:
                        speak_command(f"Drone {gesture_name}")
                        st.session_state.last_spoken = gesture_name
        else:
            gesture_name = "dead"

    FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    with col2:
        if gesture_name != "dead":
            last_command_placeholder.success(f"# {gesture_name.upper()}")
            confidence_placeholder.metric("Confidence", f"{confidence:.1%}")
        else:
            last_command_placeholder.info("Hovering...")
            confidence_placeholder.metric("Confidence", "—")

        if st.session_state.recording_active:
            status_placeholder.error("Recording...")
        elif st.session_state.playback_active:
            status_placeholder.info(f" Playing {st.session_state.playback_index}/{len(st.session_state.recorded_sequence)}")
        else:
            status_placeholder.success("Ready")

cap.release()
