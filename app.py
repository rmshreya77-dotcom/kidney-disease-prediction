import streamlit as st
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import pandas as pd
import os
import smtplib

from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders

from utils.history import save_patient_history, load_patient_history
from utils.report import generate_medical_report
from utils.appointment import save_appointment, load_appointments

# ------------------ CONFIG ------------------
st.set_page_config(page_title="Kidney Disease Detection", layout="wide")

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]

PRECAUTIONS = {
    "Normal": ["Maintain hydration", "Balanced diet", "Avoid excess salt"],
    "Cyst": ["Monitor cyst", "Avoid injury", "Consult doctor"],
    "Stone": ["Drink water", "Reduce salt", "Follow advice"],
    "Tumor": ["Immediate consultation", "Avoid smoking", "Follow treatment"]
}

# ------------------ EMAIL CONFIG ------------------
SENDER_EMAIL = "sindhusanvi38@gmail.com"
SENDER_PASSWORD = "rvgq vdyo idam nmde"

# ------------------ EMAIL FUNCTIONS ------------------
def send_simple_email(receiver, subject, body):
    try:
        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = receiver
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.send_message(msg)
        server.quit()
    except Exception as e:
        st.error(f"Email Error: {e}")


def send_report_email(receiver, file_path, patient_name):
    try:
        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = receiver
        msg["Subject"] = "Medical Report"

        body = f"Hello {patient_name},\n\nYour medical report is attached.\n\nThank you."
        msg.attach(MIMEText(body, "plain"))

        with open(file_path, "rb") as f:
            part = MIMEBase("application", "octet-stream")
            part.set_payload(f.read())

        encoders.encode_base64(part)
        part.add_header("Content-Disposition", f"attachment; filename={file_path}")
        msg.attach(part)

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.send_message(msg)
        server.quit()
    except Exception as e:
        st.error(f"Email Error: {e}")

# ------------------ LOGIN ------------------
LAB_USER = {"username": "lab", "password": "lab123"}

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "last_result" not in st.session_state:
    st.session_state.last_result = None

def login_page():
    st.title("🔐 Lab Technician Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == LAB_USER["username"] and password == LAB_USER["password"]:
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("❌ Invalid credentials")

# ------------------ MODEL ------------------
@st.cache_resource
def load_trained_model():
    return load_model("kidney_model.keras", compile=False)

model = load_trained_model()

def preprocess_image(image):
    h, w = model.input_shape[1], model.input_shape[2]
    img = np.array(image)
    img = cv2.resize(img, (w, h))
    img = img / 255.0
    return np.expand_dims(img, axis=0)

# ------------------ PREDICTION ------------------
def prediction_page():
    st.title("🧪 Kidney Disease Prediction")
    patient_name = st.text_input("Patient Name")
    uploaded = st.file_uploader("Upload CT Scan", type=["jpg","jpeg","png"])

    if uploaded and patient_name.strip() != "":
        image = Image.open(uploaded).convert("RGB")
        st.image(image, width=250)

        preds = model.predict(preprocess_image(image))[0]
        idx = np.argmax(preds)
        disease = CLASS_NAMES[idx]
        confidence = preds[idx]*100

        st.success(f"Diagnosis: {disease}")
        st.info(f"Confidence: {confidence:.2f}%")

        st.session_state.last_result = {
            "name": patient_name,
            "disease": disease,
            "confidence": confidence
        }

# ------------------ REPORT ------------------
def report_page():
    st.title("📄 Download Patient Report")

    if st.session_state.last_result is None:
        st.info("No prediction available")
        return

    data = st.session_state.last_result

    st.write(f"Name: {data['name']}")
    st.write(f"Disease: {data['disease']}")
    st.write(f"Confidence: {data['confidence']:.2f}%")

    patient_email = st.text_input("Enter Patient Email")

    if st.button("Generate & Download Report"):
        save_patient_history(data["name"], data["disease"], data["confidence"])

        path = generate_medical_report(data["name"], data["disease"], data["confidence"])

        with open(path, "rb") as f:
            st.download_button("⬇ Download PDF", f, file_name=path)

        if patient_email:
            send_report_email(patient_email, path, data["name"])
            st.success("📩 Report sent to email!")

# ------------------ HISTORY ------------------
def history_page():
    st.title("📁 Patient History")
    df = load_patient_history()

    if df.empty:
        st.info("No records")
    else:
        st.dataframe(df)

# ------------------ APPOINTMENT ------------------
def appointment_page():
    st.title("📅 Doctor Appointment Booking")

    name = st.text_input("Patient Name")
    patient_email = st.text_input("Patient Email")

    disease = st.session_state.last_result['disease'] if st.session_state.last_result else "Not Available"
    st.text_input("Detected Disease", value=disease, disabled=True)

    doctor = st.selectbox("Doctor", ["Dr. Rajesh", "Dr. Anjali", "Dr. Kumar"])
    date = st.date_input("Appointment Date")
    time = st.selectbox("Time Slot", ["10AM","12PM","3PM","5PM"])

    if st.button("Book Appointment"):
        if name.strip() == "":
            st.warning("Enter patient name")
        else:
            save_appointment(name, disease, doctor, date, time)

            if patient_email:
                msg = f"""
Hello {name},

Your appointment is confirmed.

Doctor: {doctor}
Date: {date}
Time: {time}
Disease: {disease}
"""
                send_simple_email(patient_email, "Appointment Confirmation", msg)

            st.success("✅ Appointment Booked Successfully")

# ------------------ MAIN ------------------
if not st.session_state.logged_in:
    login_page()
else:
    st.sidebar.title("Navigation")

    page = st.sidebar.radio("Go to", [
        "Prediction",
        "Precautions",
        "Download Report",
        "Doctor Appointment",
        "Patient History",
        "Logout"
    ])

    if page == "Prediction":
        prediction_page()

    elif page == "Precautions":
        st.title("Precautions")
        d = st.selectbox("Disease", CLASS_NAMES)
        for p in PRECAUTIONS[d]:
            st.write("✔", p)

    elif page == "Download Report":
        report_page()

    elif page == "Doctor Appointment":
        appointment_page()

    elif page == "Patient History":
        history_page()

    else:
        st.session_state.logged_in = False
        st.rerun()