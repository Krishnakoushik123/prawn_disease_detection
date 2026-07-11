import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np
from PIL import Image

st.set_page_config(page_title="Aquaculture Disease Detector", layout="wide")
st.title("🐟 Prawn & Fish Disease Real-Time Detection Dashboard")
st.write("Upload an image or turn on your camera to scan for aquatic health anomalies.")

# 1. Load Model safely using a Raw String (r"") or forward slashes
@st.cache_resource
def load_custom_model():
    # Adding the 'r' before the quotes forces Python to treat backslashes as plain text
    return YOLO(r"yolov8n.pt")
# Direct call to catch issues clearly
model = load_custom_model()

# 2. Sidebar Application Options
option = st.sidebar.selectbox("Choose Input Type", ("Image Upload", "Live Web Camera"))

if option == "Image Upload":
    uploaded_file = st.file_uploader("Upload Fish/Prawn Image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        
        results = model(img_array)
        for r in results:
            res_plotted = r.plot()
            
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original Uploaded Image", use_container_width=True)
        with col2:
            st.image(res_plotted, caption="AI Diagnosis Output", use_container_width=True)

elif option == "Live Web Camera":
    img_file_buffer = st.camera_input("Take a snapshot of the tank/pond")
    
    if img_file_buffer is not None:
        bytes_data = img_file_buffer.getvalue()
        cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
        
        results = model(cv2_img)
        for r in results:
            res_plotted = r.plot()
            
        res_plotted_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
        st.image(res_plotted_rgb, caption="Real-time Diagnostic Result", use_container_width=True)