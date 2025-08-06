import streamlit as st
import cv2 
import numpy as np
from ultralytics import YOLO
import supervision as sv

# Load model with caching
@st.cache_resource
def load_model():
    return YOLO("./best.pt")

# Minimal landing page with Space Grotesk font
def landing_page():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');
        
        * {
            font-family: 'Space Grotesk', sans-serif;
        }
        
        .main {
            background-color: #f8f9fa;
        }
        .header {
            padding: 2rem 1rem;
            text-align: center;
            background: white;
            margin-bottom: 2rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        .header h1 {
            font-size: 2.5rem;
            color: #2c3e50;
            margin-bottom: 0.5rem;
            font-weight: 700;
            letter-spacing: -0.5px;
        }
        .header p {
            font-size: 1.1rem;
            color: #7f8c8d;
            font-weight: 400;
        }
        .content {
            max-width: 800px;
            margin: 0 auto;
            padding: 0 1rem;
        }
        .cta-button {
            background-color: #3498db;
            color: white;
            border: none;
            padding: 0.8rem 2rem;
            font-size: 1rem;
            border-radius: 4px;
            cursor: pointer;
            margin-top: 1rem;
            transition: background-color 0.3s;
            font-weight: 500;
            letter-spacing: 0.5px;
        }
        .cta-button:hover {
            background-color: #2980b9;
        }
        h2 {
            font-weight: 600;
            letter-spacing: -0.3px;
            color: #2c3e50;
        }
        p {
            font-weight: 400;
            letter-spacing: 0.2px;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="header">
        <h1>LiverScan AI</h1>
        <p>Liver Tumor Detection Using Deep Learning</p>
    </div>
    
    <div class="content">
        <div style="text-align: center;">
            <img width="48" height="48" src="https://img.icons8.com/ink/48/FFFFFF/liver.png" alt="liver"/>
            <h2>Liver Tumor Detection</h2>
            <p style="font-size: 1.1rem; color: #555; margin-bottom: 2rem;">
                Our AI-powered system helps radiologists detect liver  tumors in MRI scans with high precision.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Simple button alternative for Streamlit
    if st.button("Get Started", key="start_button"):
        st.session_state.page = "app"
        st.rerun()

# Main Application (unchanged)
def main_app():
    model = load_model()
    st.title("Liver Tumor Detection")

    uploaded_file = st.file_uploader("Upload an MRI scan", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        if 'uploaded_image' not in st.session_state or st.session_state.get('file_id') != id(uploaded_file):
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            st.session_state.uploaded_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            st.session_state.file_id = id(uploaded_file)
        
        opencv_image = st.session_state.uploaded_image
        st.image(opencv_image, channels="BGR", caption="Uploaded MRI Scan", use_column_width=True)
        
        if st.button("Analyze Scan"):
            results = model(opencv_image)[0]
            detections = sv.Detections.from_ultralytics(results)
            
            mask_annotator = sv.MaskAnnotator()
            label_annotator = sv.LabelAnnotator(text_position=sv.Position.TOP_LEFT)
            corner_annotator = sv.BoxCornerAnnotator()
            
            annotated_image = mask_annotator.annotate(
                scene=opencv_image.copy(), detections=detections)
            annotated_image = label_annotator.annotate(
                scene=annotated_image, detections=detections)
            annotated_image = corner_annotator.annotate(
                scene=annotated_image, detections=detections)
            
            annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
            
            st.subheader("Analysis Results")
            col1, col2 = st.columns(2)
            with col1:
                st.image(opencv_image, channels="BGR", 
                        caption="Original Scan", use_container_width=True)
            with col2:
                st.image(annotated_image_rgb, 
                        caption="Detected Tumor Regions", use_container_width=True)
            
            if len(detections) > 0:
                st.success(f"Detected {len(detections)} potential tumor regions")
            else:
                st.info("No tumors detected in this scan")

# App navigation
if 'page' not in st.session_state:
    st.session_state.page = "landing"

if st.session_state.page == "landing":
    landing_page()
else:
    main_app()
