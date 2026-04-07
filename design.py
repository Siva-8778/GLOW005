import streamlit as st
import asyncio
import speech_recognition as sr
import google.generativeai as genai
import os
import cv2
import pygame
from deepface import DeepFace
from googletrans import Translator
from dotenv import load_dotenv
from gtts import gTTS

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    st.error("Missing Gemini API Key. Please set it in your .env file.")
    st.stop()

genai.configure(api_key=GEMINI_API_KEY)

# Streamlit page config
st.set_page_config(page_title="EmoHeal AI", layout="wide")

# Centered and resized image
st.markdown(r'''
    <div style="display: flex; justify-content: center; margin-top: 20px;">
        <img src="https://images.unsplash.com/photo-1511671782779-c97d3d27a1d4?q=80&w=2070&auto=format&fit=crop&ixlib=rb-4.0.3&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D" 
        alt="Chat" width="300" height="300">
    </div>
    ''', unsafe_allow_html=True)

# Add some vertical space before the button
st.markdown("<br><br><br>", unsafe_allow_html=True)

# Center the button using Streamlit's columns
col1, col2, col3, col4, col5, col6 = st.columns([1, 1, 1, 2, 1, 1])  # Creates six columns
with col4:  # Place button in the middle column
    start_session = st.button("🎤 Start AI Therapy Session", key="start_button")

# Live emotion display placeholder
emotion_placeholder = st.empty()

# Face cascade classifier
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Translator setup
translator = Translator()

# Voice output function using gTTS and pygame
def speak(text):
    filename = "speech.mp3"
    try:
        tts = gTTS(text=text, lang='en')
        tts.save(filename)
        pygame.mixer.init()
        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            continue
        pygame.mixer.quit()
    except Exception as e:
        st.error(f"Error in speak function: {e}")

# Speech recognition function
def listen():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        listening_placeholder = st.empty()
        listening_placeholder.markdown("<h3 style='text-align: center;'>🎤 Listening...</h3>", unsafe_allow_html=True)
        recognizer.adjust_for_ambient_noise(source)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=8)
            user_input = recognizer.recognize_google(audio)
            listening_placeholder.empty()  # Remove "Listening" text
            return user_input
        except sr.UnknownValueError:
            listening_placeholder.empty()
            return "I couldn't understand that. Please try again."
        except sr.RequestError:
            listening_placeholder.empty()
            return "Speech recognition service is unavailable."
        except sr.WaitTimeoutError:
            listening_placeholder.empty()
            return None  # No speech detected, return None

# Real-time emotion detection
def detect_emotion():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Could not open webcam. Make sure your camera is connected.")
        return "neutral"
    
    ret, frame = cap.read()
    cap.release()  # Release the camera immediately after capturing

    if not ret:
        return "neutral"
    
    # Convert frame to grayscale for face detection
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))

    if len(faces) == 0:
        return "neutral"
    
    for (x, y, w, h) in faces:
        face_roi = frame[y:y + h, x:x + w]
        try:
            result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
            if result and isinstance(result, list) and 'dominant_emotion' in result[0]:
                return result[0]['dominant_emotion']
            else:
                return "neutral"
        except Exception as e:
            st.error(f"Error analyzing emotion: {e}")
    
    return "neutral"

# AI therapy response using Gemini
async def get_therapy_response(user_input, emotion):
    model = genai.GenerativeModel('gemini-2.0-flash')
    prompt = f"""
    You are a supportive and empathetic therapy assistant. 
    The user is currently experiencing {emotion}. 
    Respond with a comforting and therapeutic message.
    User says: {user_input}
    """
    
    try:
        response = model.generate_content(prompt)
        return response.text if hasattr(response, 'text') else "I'm here to support you."
    except Exception as e:
        st.error(f"Error fetching AI response: {e}")
        return "I'm here to support you."

if start_session:
    while True:
        # Detect and update emotion
        detected_emotion = detect_emotion()
        emotion_placeholder.markdown(f"<h3 style='text-align: center;'>😃 Detected Emotion: `{detected_emotion.capitalize()}`</h3>", unsafe_allow_html=True)
        
        # Get user input
        user_input = listen()
        if user_input:
            response = asyncio.run(get_therapy_response(user_input, detected_emotion))
            speak(response)
