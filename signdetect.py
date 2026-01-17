import cv2
import numpy as np
import os

def load_sign_templates(template_directory):
    """Load tất cả templates từ các thư mục con trong template_directory."""
    templates = {}

    for sign_label in os.listdir(template_directory):
        label_path = os.path.join(template_directory, sign_label)
        if not os.path.isdir(label_path):
            continue

        templates[sign_label] = []

        for filename in os.listdir(label_path):
            file_path = os.path.join(label_path, filename)
            if os.path.splitext(filename)[1].lower() in ['.jpg', '.jpeg', '.png']:
                template_image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                templates[sign_label].append(template_image)

    return templates

def preprocess_image(input_image):
    """Chuyển ảnh sang xám, làm mượt và cân bằng histogram."""
    gray_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY)
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(blurred_image)

def match_sign_region(roi_image, templates):
    """So khớp ROI với các templates, resize phù hợp, ngưỡng 50%."""
    processed_roi = preprocess_image(roi_image)
    best_match_label = None
    best_match_score = 0

    for label, template_list in templates.items():
        for template in template_list:
            resized_template = cv2.resize(template, (processed_roi.shape[1], processed_roi.shape[0]))
            result = cv2.matchTemplate(processed_roi, resized_template, cv2.TM_CCOEFF_NORMED)
            score = np.max(result)

            if score > best_match_score:
                best_match_score = score
                best_match_label = label

    if best_match_label and best_match_score > 0.5:
        return best_match_label, best_match_score
    return None, 0

def detect_and_annotate_signs(frame, templates):
    """Phát hiện biển báo và annotate lên frame."""
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hsv_frame = cv2.GaussianBlur(hsv_frame, (5, 5), 0)

    color_thresholds = [
        (np.array([120, 55, 110]), np.array([180, 225, 255]), 'Red'),
        (np.array([100, 165, 120]), np.array([140, 225, 225]), 'Blue'),
        (np.array([20, 100, 100]), np.array([30, 255, 255]), 'Yellow'),
    ]

    for lower_bound, upper_bound, color_name in color_thresholds:
        mask = cv2.inRange(hsv_frame, lower_bound, upper_bound)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            if cv2.contourArea(contour) > 500:
                x, y, width, height = cv2.boundingRect(contour)
                roi = frame[y:y+height, x:x+width]

                label, confidence = match_sign_region(roi, templates)
                if label:
                    cv2.rectangle(frame, (x, y), (x+width, y+height), (0, 255, 0), 2)
                    annotation_text = f"{label} ({confidence:.2f})"

                    text_size = cv2.getTextSize(annotation_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                    text_x = x + (width - text_size[0]) // 2
                    text_y = y + height + 20
                    cv2.putText(frame, annotation_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

def get_fourcc_for_extension(extension):
    """Select suitable codec based on file extension."""
    extension = extension.lower()
    if extension == '.avi':
        return cv2.VideoWriter_fourcc(*'XVID')
    elif extension == '.mp4':
        return cv2.VideoWriter_fourcc(*'mp4v')
    else:
        return cv2.VideoWriter_fourcc(*'mp4v')  # Default fallback

def process_batch_videos(video_paths, template_directory, student_id):
    """Process a list of videos: detect signs, annotate, and save with Student ID."""
    templates = load_sign_templates(template_directory)

    for video_path in video_paths:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Cannot open video: {video_path}")
            continue

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        basename = os.path.splitext(os.path.basename(video_path))[0]
        extension = os.path.splitext(video_path)[1]
        
        # Correct output filename: must have Student IDs inside!
        output_filename = f"{student_id}_{basename}{extension}"
        fourcc = get_fourcc_for_extension(extension)

        out = cv2.VideoWriter(output_filename, fourcc, fps, (frame_width, frame_height))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Insert Student ID in the frame (top-left)
            cv2.putText(frame, student_id, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Detect and annotate traffic signs
            detect_and_annotate_signs(frame, templates)

            out.write(frame)

        cap.release()
        out.release()
        print(f"Finished processing: {output_filename}")

if __name__ == "__main__":
    input_video_paths = ['video1.mp4','video2.mp4']
    sign_template_directory = 'pattern'
    student_identifier = '518H0282_522H0165_522H0095'

    process_batch_videos(input_video_paths, sign_template_directory, student_identifier)