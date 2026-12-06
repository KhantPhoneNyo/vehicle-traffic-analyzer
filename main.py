
import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from ultralytics import YOLO
from collections import defaultdict
import time
import pandas as pd
import io
from contextlib import redirect_stdout

# Set Streamlit page configuration for a modern wide layout
st.set_page_config(
    page_title="YOLO Vehicle Detection and Counter (Optimized)",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Global Initialization & Setup ---
# Using the smaller, faster model as per your optimization
MODEL_PATH = 'yolo11s.pt' 
if not os.path.exists(MODEL_PATH):
    st.error(f"Error: YOLO model file '{MODEL_PATH}' not found.")
    st.info("Please download the 'yolo11s.pt' model weights and place it in the same directory as this script.")
    st.stop()

# Initialize YOLO model with caching for speed
@st.cache_resource
def load_yolo_model():
    """Load the YOLO model with caching."""
    try:
        model = YOLO(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Failed to load YOLO model: {e}")
        st.stop()

model = load_yolo_model()
class_list = model.names

# Vehicle Class IDs and Emojis (COCO dataset classes)
VEHICLE_CLASSES_MAP = {
    "Car 🚗": 2, "Truck 🚛": 7, "Bus 🚌": 5,
    "Motorcycle 🏍️": 3, "Bicycle 🚲": 1, "Train 🚆": 6
}
VEHICLE_EMOJIS = {
    2: "🚗", 7: "🚛", 5: "🚌",
    3: "🏍️", 1: "🚲", 6: "🚆"
}

# --- Image Detection Function ---

def process_image(image_file, classes_to_track):
    """Processes a single image for object detection."""
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    # The 'stream' argument should be used for file-like objects, but since we decode it manually,
    # we just pass the numpy array for prediction.
    results = model.predict(image, classes=classes_to_track, verbose=False)
    
    if not results or len(results[0].boxes) == 0:
        return image, None, 0

    res = results[0]
    boxes = res.boxes.xyxy.cpu()
    classes = res.boxes.cls.int().cpu().tolist()
    
    detected_counts = defaultdict(int)
    total_detected = 0

    for box, class_idx in zip(boxes, classes):
        x1, y1, x2, y2 = map(int, box)
        class_name = class_list[class_idx]
        
        detected_counts[class_name] += 1
        total_detected += 1
        
        emoji = VEHICLE_EMOJIS.get(class_idx, "❓")
        label = f"{emoji} {class_name}"
        
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 100, 0), 2) 
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
        
    return image, detected_counts, total_detected

# ----------------------------------------------------------------------
# --- MODIFIED: Video Detection Function to capture full log history ---
# ----------------------------------------------------------------------
def process_video(video_path, line_y_red, classes_to_track, frame_skip_rate, progress_bar, status_container, metrics_container, log_container):
    """Processes the video for object detection and counting with frame skipping and continuous verbose logging."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error(f"Could not open video file: {video_path}")
        return None, None, None 

    # Get Video Properties
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_count_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # VideoWriter setup
    temp_output_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    output_path = temp_output_file.name
    temp_output_file.close() # Crucial: Close the file handle before VideoWriter uses the path!
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    # Dictionaries and sets for counting
    class_counts = defaultdict(int)
    crossed_ids = set()
    frame_number = 0
    total_vehicles = 0
    last_boxes = None 

    video_placeholder = st.empty()
    start_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1
        
        is_detection_frame = (frame_number % frame_skip_rate == 0)
        
        current_boxes = None
        current_track_ids = None
        current_class_indices = None

        if is_detection_frame:
            # CAPTURE YOLO LOGS by redirecting standard output
            f = io.StringIO()
            with redirect_stdout(f):
                # Run full YOLO Tracking with verbose=True
                results = model.track(frame, persist=True, classes=classes_to_track, verbose=True)

            log_output = f.getvalue().strip()
            
            # Append the full log output to the session state history
            if log_output:
                # Add two newlines to separate the current detection/speed pair from the next
                st.session_state.yolo_log_history += log_output + "\n\n"

                # Update the log container with the ENTIRE history string
                log_container.code(st.session_state.yolo_log_history, language="text")

            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                last_boxes = results[0].boxes 
                current_boxes = last_boxes.xyxy.cpu()
                current_track_ids = last_boxes.id.int().cpu().tolist() if last_boxes.id is not None else [None] * len(current_boxes)
                current_class_indices = last_boxes.cls.int().cpu().tolist()
                
        # Use last detection boxes for intermediate frames (if not detecting in this frame)
        elif last_boxes is not None and len(last_boxes) > 0 and last_boxes.id is not None:
             # Need to re-run prediction to get updated box coordinates for tracking consistency, 
             # even if we skip full detection. However, since the goal is optimization, 
             # we'll just use the last known bounding boxes and track IDs.
             # NOTE: Re-running results = model(frame, persist=True) might be better 
             # but we'll stick to the original logic for now.
             
             # The tracking logic persists the *model* state (last_boxes is just a copy of the result).
             # We need to run model.track for every frame if we want the tracker to update positions.
             # Since we only run model.track on detection frames, we must assume the positions 
             # for skipped frames are the same as the last detection.
             current_boxes = last_boxes.xyxy.cpu()
             current_track_ids = last_boxes.id.int().cpu().tolist()
             current_class_indices = last_boxes.cls.int().cpu().tolist()


        # --- DRAWING AND COUNTING ---
        if current_boxes is not None:
            # Draw Red Line
            line_start_x = int(frame_width * 0.40)
            line_end_x = int(frame_width * 0.70)
            # The line position needs to be scaled to the actual video height if frame_ref_height 
            # was used in the sidebar. Since the slider max is 720, we use that for a relative calculation.
            scaled_line_y_red = int(line_y_red * (frame_height / 720.0)) if frame_height != 720 else line_y_red
            
            cv2.line(frame, (line_start_x, scaled_line_y_red), (line_end_x, scaled_line_y_red), (0, 0, 255), 3)
            cv2.putText(frame, 'COUNT LINE', (line_start_x, scaled_line_y_red - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # Loop Through Detections
            for box, track_id, class_idx in zip(current_boxes, current_track_ids, current_class_indices):
                x1, y1, x2, y2 = map(int, box)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                class_name = class_list[class_idx]
                
                # Draw Detection Box & ID
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                
                label = f"ID: {track_id} {class_name}" if track_id is not None else class_name
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Check if Object Crossed the Red Line (from above the line, crossing down)
                if track_id is not None and cy > scaled_line_y_red and track_id not in crossed_ids:
                    # In a real-world tracker, you'd check if the previous Y was ABOVE the line.
                    # Since we don't store previous Y, we count it the moment it passes the line 
                    # and ensure we only count its ID once (`track_id not in crossed_ids`).
                    # We only count when a full detection/tracking run is performed to avoid 
                    # counting during skipped frames if the tracker isn't updating position smoothly.
                    if is_detection_frame: 
                        crossed_ids.add(track_id)
                        class_counts[class_name] += 1
                        total_vehicles += 1

        # --- Update Streamlit UI Metrics (Real-time) ---
        with metrics_container:
            cols = st.columns(len(class_counts) + 1)
            
            # Total Count
            cols[0].metric(label="Total Vehicles 🚦", value=total_vehicles)
            
            # Individual Counts
            i = 1
            # Sort for consistent display order
            for class_name, count in sorted(class_counts.items(), key=lambda item: item[1], reverse=True):
                # Find the class ID dynamically since the map uses emojis in keys
                try:
                    class_id = next(k for k, v in class_list.items() if v == class_name)
                    emoji = VEHICLE_EMOJIS.get(class_id, "❓")
                    cols[i].metric(label=f"{emoji} {class_name}", value=count)
                    i += 1
                except StopIteration:
                    # Should not happen if class_list matches the model's output
                    pass 

        # Write Frame to Output Video
        out.write(frame)

        # Update Streamlit video feed
        display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        video_placeholder.image(display_frame, channels="RGB", use_container_width=True)

        # Update progress and status
        progress_val = frame_number / frame_count_total if frame_count_total else 0
        progress_bar.progress(progress_val)
        
        elapsed_time = time.time() - start_time
        fps_est = frame_number / elapsed_time if elapsed_time > 0 else 0
        status_container.text(f"Processing Frame: {frame_number}/{frame_count_total} | **Live FPS**: {fps_est:.2f} | **Skip Rate**: 1 out of {frame_skip_rate} frames")
        
    # Release Resources
    # THESE ARE THE CRITICAL LINES
    cap.release()
    out.release()
    
    video_placeholder.empty()

    return output_path, class_counts, total_vehicles


# --- Streamlit UI Layout ---

st.title("⚡  Vehicle Traffic Analyzer ")
st.markdown("This application performs **object detection** on images and **optimized tracking/counting** on videos.")

# --- Sidebar Controls (Configuration) ---
st.sidebar.header("⚙️ Traffic Settings")

# Media Type Uploader
uploaded_file = st.sidebar.file_uploader(
    "Upload Image or Video File", 
    type=['mp4', 'mov', 'avi', 'jpg', 'jpeg', 'png']
)

# Extract file type
media_type = 'none'
if uploaded_file is not None:
    file_extension = uploaded_file.name.split('.')[-1].lower()
    if file_extension in ['mp4', 'mov', 'avi']:
        media_type = 'video'
    elif file_extension in ['jpg', 'jpeg', 'png']:
        media_type = 'image'

# Conditional Sidebar Parameters
classes_to_track = []
frame_skip_rate = 1
line_y_red = 0

with st.sidebar:
    st.subheader("Vehicle Selection")
    
    selected_options = st.multiselect(
        "Select Vehicle Types to Track/Detect",
        options=list(VEHICLE_CLASSES_MAP.keys()),
        default=["Car 🚗", "Truck 🚛", "Bus 🚌", "Motorcycle 🏍️"],
    )
    classes_to_track = [VEHICLE_CLASSES_MAP[name] for name in selected_options]
    
    if media_type == 'video':
        st.subheader("Video Optimization & Counting")
        
        frame_skip_rate = st.slider(
            "Detection Frame Skip Rate",
            min_value=1, max_value=10, value=3, step=1,
            help="Check the YOLO model on 1 out of every N frames. Higher skip rate = faster processing, lower accuracy."
        )
        
        frame_ref_height = 720 
        line_y_red = st.slider(
            "Red Line Vertical Position (y-coordinate)",
            min_value=50, max_value=frame_ref_height, value=int(frame_ref_height * 0.6), step=10,
            help=f"Adjust the Y-coordinate of the counting line (based on a max video height of {frame_ref_height})."
        )


# --- Main Content Logic ---

if uploaded_file is None:
    st.info("⬆️ Please upload an **Image** or **Video** file in the sidebar to begin analysis.")
elif not classes_to_track:
    st.warning("Please select at least one vehicle type to track/detect in the sidebar.")
else:
    if media_type == 'image':
        st.header("🖼️ Image Detection Results")
        if st.button("Start Image Detection", type="primary"):
            with st.spinner('Running detection on image...'):
                try:
                    # Image processing doesn't create permanent temp files, just uses the file in memory
                    processed_image, final_counts, total_detected = process_image(uploaded_file, classes_to_track)
                    
                    st.success("✅ Image processing complete!")
                    
                    st.image(cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB), caption="Processed Image with Detections", use_container_width=True)

                    st.markdown("---")
                    st.subheader(f"Total Vehicles Detected: {total_detected}")
                    
                    if final_counts:
                        # Sort for consistent display
                        sorted_counts = dict(sorted(final_counts.items(), key=lambda item: item[1], reverse=True))
                        counts_data = {
                            "Vehicle Type": [k.split(' ')[0] for k in sorted_counts.keys()],
                            "Count": list(sorted_counts.values())
                        }
                        counts_df = pd.DataFrame(counts_data)
                        st.dataframe(counts_df, use_container_width=True, hide_index=True)
                        st.bar_chart(counts_df.set_index('Vehicle Type'))
                    else:
                        st.info("No selected vehicles were detected in the image.")
                        
                except Exception as e:
                    st.error(f"An error occurred during image processing: {e}")

    elif media_type == 'video':
        st.header("🎥 Video Tracking and Counting")
        
        # Initialize log history in session state
        if 'yolo_log_history' not in st.session_state:
            st.session_state.yolo_log_history = ""

        # --- Preparation for video processing ---
        video_path = None
        tfile = None
        try:
            # Save uploaded video to a temporary location
            with st.spinner('Preparing video for processing...'):
                tfile = tempfile.NamedTemporaryFile(delete=False)
                tfile.write(uploaded_file.read())
                tfile.close() # CRITICAL FIX 1: Close the file handle used to write the input video
                video_path = tfile.name
        except Exception as e:
            st.error(f"Error saving uploaded file: {e}")
            
        # --- UI for running tracking ---
        with st.expander("▶️ Live Video Tracking & Counts", expanded=True):
            st.markdown("### Vehicle Metrics")
            metrics_container = st.empty() 

            st.markdown("### Video Feed")
            status_text = st.empty()
            progress_bar = st.progress(0)
            
            st.markdown("### YOLO Tracking Logs")
            log_container = st.empty()
            
            if st.button("Start Tracking and Counting", type="primary"):
                # Clear the log history before starting
                st.session_state.yolo_log_history = "" 

                if video_path:
                    try:
                        processed_output_path, final_counts, total_vehicles_counted = process_video(
                            video_path, line_y_red, classes_to_track, frame_skip_rate, 
                            progress_bar, status_text, metrics_container, log_container
                        )
                        
                        # Clear live containers after completion
                        progress_bar.empty()
                        status_text.empty()
                        metrics_container.empty()
                        log_container.empty()
                        
                        if processed_output_path:
                            st.success("✅ Video processing complete!")

                            # --- Results Section ---
                            st.markdown("---")
                            st.header("Results Summary")

                            col_summary, col_download = st.columns([1, 1])

                            with col_summary:
                                st.subheader(f"Total Vehicles Counted: {total_vehicles_counted}")
                                
                                if final_counts:
                                    # Sort for consistent display
                                    sorted_counts = dict(sorted(final_counts.items(), key=lambda item: item[1], reverse=True))
                                    counts_data = {
                                        "Vehicle Type": [k.split(' ')[0] for k in sorted_counts.keys()],
                                        "Count": list(sorted_counts.values())
                                    }
                                    counts_df = pd.DataFrame(counts_data)
                                    st.dataframe(counts_df, use_container_width=True, hide_index=True)
                                    st.bar_chart(counts_df.set_index('Vehicle Type'))
                                else:
                                    st.info("No vehicles were counted crossing the line.")
                                    
                            with col_download:
                                st.subheader("Output Video")
                                # Display the processed video using the path
                                st.video(processed_output_path)
                                
                                # Download button
                                with open(processed_output_path, 'rb') as f:
                                    st.download_button(
                                        label="⬇️ Download Processed Video (.mp4)",
                                        data=f.read(),
                                        file_name=f"{uploaded_file.name.split('.')[0]}_counted_optimized.mp4",
                                        mime="video/mp4",
                                        key='download_button_final'
                                    )
                                    
                                # Cleanup temporary output file immediately after download/display
                                try:
                                    os.unlink(processed_output_path)
                                except Exception as e:
                                    st.warning(f"Could not delete temporary output file: {e}")

                    except Exception as e:
                        st.error(f"An error occurred during video processing: {e}")
                    finally:
                        # Ensure temporary input file cleanup always happens
                        if video_path and os.path.exists(video_path):
                            try:
                                # The file handle was closed in the setup block (CRITICAL FIX 1)
                                # Now we can safely unlink it (CRITICAL FIX 2)
                                os.unlink(video_path) 
                            except Exception as e:
                                st.error(f"Failed to delete temporary input file {video_path}: {e}")
                
    else:
        st.warning("Uploaded file format is not supported (only MP4, MOV, AVI, JPG, JPEG, PNG).")

st.markdown("---")
st.caption("Powered by YOLOv11 and Streamlit. Ensure `yolo11s.pt` is available.")
