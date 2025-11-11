import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
from io import BytesIO

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# Allowed extensions
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

# Settings from your working Kaggle code
FRAME_COUNT = 10
FRAME_SIZE = (224, 224)
COLORMAP = cv2.COLORMAP_JET

# Load model exactly like in your Kaggle code
print("🔄 Loading Deepfake Detection Model...")
try:
    MODEL = load_model('models/deepfake_resnet50_v2.keras')
    print("✅ Model loaded successfully!")
    print(f"📊 Model input shape: {MODEL.input_shape}")
    print(f"📊 Model output shape: {MODEL.output_shape}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    MODEL = None

# Face detection - same as your Kaggle code
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def plot_to_base64():
    """Convert matplotlib plot to base64 string"""
    buffer = BytesIO()
    plt.savefig(buffer, format='png', bbox_inches='tight', dpi=100, facecolor='white')
    buffer.seek(0)
    image_png = buffer.getvalue()
    buffer.close()
    return base64.b64encode(image_png).decode('utf-8')

@app.route('/')
def index():
    return render_template('index.html')

# ===============================
# EXACT SAME FUNCTIONS AS YOUR KAGGLE CODE
# ===============================

def extract_face(frame):
    """EXACT same as your Kaggle code"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    if len(faces) == 0:
        return None

    (x, y, w, h) = faces[0]
    face = frame[y:y+h, x:x+w]
    return cv2.resize(face, FRAME_SIZE)

def get_frames(video_path, num_frames=FRAME_COUNT):
    """EXACT same as your Kaggle code"""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    idx_list = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []

    for idx in idx_list:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        face = extract_face(frame)
        if face is not None:
            frames.append(face)

    cap.release()
    return frames

def find_target_conv_layer(model):
    """EXACT same as your Kaggle code"""
    candidate_names = ['conv5_block3_out', 'conv5_block3_3_conv', 'conv5_block3_3_conv_bn', 'conv5_block3_3_conv_relu']
    for name in candidate_names:
        try:
            layer = model.get_layer(name)
            return layer.name
        except Exception:
            continue
    for layer in reversed(model.layers):
        if 'conv' in layer.name.lower() or isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return model.layers[-1].name

def make_gradcam_heatmap(img_tensor, class_index=None, layer_name=None):
    """
    FIXED Grad-CAM function - handles list predictions
    """
    if layer_name is None:
        layer_name = find_target_conv_layer(MODEL)

    try:
        # Get the actual input tensor from the model
        if isinstance(MODEL.input, list):
            model_input = MODEL.input[0]
        else:
            model_input = MODEL.input
        
        # Create grad model with proper input
        grad_model = tf.keras.models.Model(
            inputs=[model_input], 
            outputs=[MODEL.get_layer(layer_name).output, MODEL.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_tensor)
            
            # FIX: Handle list predictions by converting to tensor
            if isinstance(predictions, list):
                predictions = predictions[0]
            
            # Handle different output types
            if len(predictions.shape) == 1 or predictions.shape[-1] == 1:
                # single sigmoid output
                loss = predictions[:, 0] if len(predictions.shape) > 1 else predictions
            else:
                # multi-class: pick predicted class
                if class_index is None:
                    class_index = tf.argmax(predictions[0])
                loss = predictions[:, class_index]

        # gradients of the target (loss) wrt conv layer outputs
        grads = tape.gradient(loss, conv_outputs)
        
        if grads is None:
            print(f"⚠️ Gradients are None for layer {layer_name}")
            return np.zeros((img_tensor.shape[1], img_tensor.shape[2]))
            
        # compute channel-wise mean of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]  # (Hc, Wc, channels)
        pooled_grads = pooled_grads.numpy()
        conv_outputs = conv_outputs.numpy()

        # weight channels by corresponding pooled grads
        for i in range(pooled_grads.shape[-1]):
            conv_outputs[:, :, i] *= pooled_grads[i]

        # create heatmap: mean across channels
        heatmap = np.mean(conv_outputs, axis=-1)

        # relu and normalize
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) == 0:
            return np.zeros((img_tensor.shape[1], img_tensor.shape[2]))
        heatmap = heatmap / np.max(heatmap)

        # resize to original image size
        heatmap = cv2.resize(heatmap, (img_tensor.shape[2], img_tensor.shape[1]))
        return heatmap
        
    except Exception as e:
        print(f"❌ Grad-CAM error: {str(e)}")
        import traceback
        traceback.print_exc()
        return np.zeros((img_tensor.shape[1], img_tensor.shape[2]))

def make_layercam_heatmap(img_tensor, class_index=None, layer_name=None):
    """
    FIXED Layer-CAM function - handles list predictions
    """
    if layer_name is None:
        layer_name = find_target_conv_layer(MODEL)

    try:
        # Get the actual input tensor from the model
        if isinstance(MODEL.input, list):
            model_input = MODEL.input[0]
        else:
            model_input = MODEL.input
        
        # Create grad model with proper input
        grad_model = tf.keras.models.Model(
            inputs=[model_input], 
            outputs=[MODEL.get_layer(layer_name).output, MODEL.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_tensor)
            
            # FIX: Handle list predictions by converting to tensor
            if isinstance(predictions, list):
                predictions = predictions[0]
                
            if len(predictions.shape) == 1 or predictions.shape[-1] == 1:
                loss = predictions[:, 0] if len(predictions.shape) > 1 else predictions
            else:
                if class_index is None:
                    class_index = tf.argmax(predictions[0])
                loss = predictions[:, class_index]

        grads = tape.gradient(loss, conv_outputs)  # shape (1,Hc,Wc,C)
        
        if grads is None:
            print(f"⚠️ Gradients are None for layer {layer_name}")
            return np.zeros((img_tensor.shape[1], img_tensor.shape[2]))
            
        conv_outputs = conv_outputs[0].numpy()     # (Hc,Wc,C)
        grads = grads[0].numpy()                   # (Hc,Wc,C)

        # take only positive gradients (as LayerCAM suggests)
        positive_grads = np.maximum(grads, 0)

        # element-wise multiply
        weighted_maps = conv_outputs * positive_grads

        # sum across channels to get pixel-wise importance
        cam = np.sum(weighted_maps, axis=-1)

        # relu + normalize
        cam = np.maximum(cam, 0)
        if np.max(cam) == 0:
            return np.zeros((img_tensor.shape[1], img_tensor.shape[2]))
        cam = cam / np.max(cam)

        # upsample to image size
        cam = cv2.resize(cam, (img_tensor.shape[2], img_tensor.shape[1]))
        return cam
        
    except Exception as e:
        print(f"❌ Layer-CAM error: {str(e)}")
        import traceback
        traceback.print_exc()
        return np.zeros((img_tensor.shape[1], img_tensor.shape[2]))

def apply_colormap_on_image(org_img, activation, colormap=COLORMAP, alpha=0.4):
    """
    IMPROVED overlay function - better visibility
    org_img: uint8 BGR image (H,W,3)
    activation: 2D float map normalized 0..1 (H,W)
    returns overlayed BGR image (uint8)
    """
    heatmap = np.uint8(255 * activation)
    heatmap = cv2.applyColorMap(heatmap, colormap)  # BGR
    
    # IMPROVED: Better blending for visibility
    overlay = cv2.addWeighted(org_img, 0.7, heatmap, 0.3, 0)
    return overlay

def process_video_flask(video_path):
    """Adapted from your Kaggle predict function for Flask"""
    if MODEL is None:
        raise Exception("Model not loaded")
    
    frames = get_frames(video_path, FRAME_COUNT)

    if len(frames) == 0:
        raise Exception("No faces detected in video.")

    # Find target conv layer
    target_layer = find_target_conv_layer(MODEL)
    print(f"🔎 Using conv layer for CAMs: {target_layer}")

    # Convert frames to numpy array and preprocess
    frames_array = np.array(frames)
    print(f"📊 Frames array shape: {frames_array.shape}")
    
    # Preprocess frames exactly like Kaggle
    preprocessed = tf.keras.applications.resnet50.preprocess_input(frames_array.astype(np.float32))
    
    # Get predictions
    preds = MODEL.predict(preprocessed, verbose=0)
    print(f"📊 Predictions shape: {preds.shape}")
    print(f"📊 Predictions: {preds}")
    
    # Handle predictions exactly like Kaggle
    if preds.ndim == 1:
        raw_preds = preds
    else:
        # If multi-dimensional, take appropriate column
        if preds.shape[-1] > 1:
            raw_preds = preds[:, 1]  # Assuming class 1 is "real"
        else:
            raw_preds = preds[:, 0]

    avg_score = float(np.mean(raw_preds))
    real_conf = float(avg_score * 100)
    fake_conf = float((1 - avg_score) * 100)

    print(f"📊 Average score: {avg_score}")
    print(f"📊 Real confidence: {real_conf}%")
    print(f"📊 Fake confidence: {fake_conf}%")

    # Process each frame for visualization
    processed_frames = []
    
    for i, (frame, score) in enumerate(zip(frames, raw_preds)):
        img = frame.copy()
        img_bgr_uint8 = img.astype(np.uint8)

        # Prepare tensor EXACTLY like Kaggle - ensure correct shape
        img_tensor = np.expand_dims(img.astype(np.float32), axis=0)
        img_tensor = tf.keras.applications.resnet50.preprocess_input(img_tensor)
        
        print(f"📊 Frame {i} tensor shape: {img_tensor.shape}")

        # Generate CAMs with error handling
        gcam = make_gradcam_heatmap(img_tensor, class_index=None, layer_name=target_layer)
        lcam = make_layercam_heatmap(img_tensor, class_index=None, layer_name=target_layer)
        
        print(f"✅ Grad-CAM shape: {gcam.shape}, min: {gcam.min():.3f}, max: {gcam.max():.3f}")
        print(f"✅ Layer-CAM shape: {lcam.shape}, min: {lcam.min():.3f}, max: {lcam.max():.3f}")

        # Create overlays
        g_overlay = apply_colormap_on_image(img_bgr_uint8, gcam, alpha=0.4)
        l_overlay = apply_colormap_on_image(img_bgr_uint8, lcam, alpha=0.4)

        # Convert to RGB for display
        processed_frames.append({
            'original': cv2.cvtColor(img_bgr_uint8, cv2.COLOR_BGR2RGB),
            'grad_cam': cv2.cvtColor(g_overlay, cv2.COLOR_BGR2RGB),
            'layer_cam': cv2.cvtColor(l_overlay, cv2.COLOR_BGR2RGB),
            'score': float(score)
        })

    # Convert all numpy values to native Python types for JSON serialization
    result_data = {
        'frames': processed_frames,
        'predictions': [float(p) for p in raw_preds],
        'avg_score': avg_score,
        'real_confidence': real_conf,
        'fake_confidence': fake_conf,
        'result': 'REAL' if avg_score > 0.5 else 'FAKE'
    }
    
    print(f"✅ Processing completed. Result: {result_data['result']}")
    return result_data

def generate_visualization(results):
    """Generate visualization for web display"""
    frames = results['frames']
    predictions = results['predictions']
    avg_score = results['avg_score']
    
    n_frames = len(frames)
    if n_frames == 0:
        # Create empty plot if no frames
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, 'No frames to display', ha='center', va='center', transform=ax.transAxes, fontsize=16)
        ax.axis('off')
        return fig
    
    cols = 3  # Original, Grad-CAM, Layer-CAM
    rows = n_frames
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    
    # Handle single frame case
    if n_frames == 1:
        axes = np.array([axes])
    
    for i in range(n_frames):
        frame_data = frames[i]
        
        # Original frame
        axes[i, 0].imshow(frame_data['original'])
        axes[i, 0].set_title(f"Frame {i+1}\nScore: {predictions[i]:.3f}")
        axes[i, 0].axis('off')
        
        # Grad-CAM
        axes[i, 1].imshow(frame_data['grad_cam'])
        axes[i, 1].set_title("Grad-CAM Heatmap")
        axes[i, 1].axis('off')
        
        # Layer-CAM
        axes[i, 2].imshow(frame_data['layer_cam'])
        axes[i, 2].set_title("Layer-CAM Heatmap")
        axes[i, 2].axis('off')
    
    result_text = "REAL" if avg_score > 0.5 else "FAKE"
    confidence = avg_score * 100 if avg_score > 0.5 else (1 - avg_score) * 100
    
    plt.suptitle(f"Deepfake Analysis - Result: {result_text} ({confidence:.1f}% confidence)\n"
                f"Average Score: {avg_score:.3f}", 
                fontsize=16, y=0.98)
    plt.tight_layout()
    plt.subplots_adjust(top=0.94)
    
    return fig

@app.route('/upload', methods=['POST'])
def upload_file():
    if MODEL is None:
        return jsonify({'error': 'Model not loaded properly. Please check server logs.'}), 500
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file selected'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filepath = None
        try:
            # Save uploaded file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            print(f"📁 Processing: {filename}")
            
            # Process video using your proven Kaggle code
            results = process_video_flask(filepath)
            
            # Generate visualization
            fig = generate_visualization(results)
            visualization_url = plot_to_base64()
            plt.close(fig)
            
            # Clean up uploaded file
            if os.path.exists(filepath):
                os.remove(filepath)
            
            # Convert images to base64 for JSON serialization
            serializable_results = {
                'frames': [],
                'predictions': results['predictions'],
                'avg_score': results['avg_score'],
                'real_confidence': results['real_confidence'],
                'fake_confidence': results['fake_confidence'],
                'result': results['result']
            }
            
            # Convert each frame to base64 - FIXED: No color conversion needed
            for frame in results['frames']:
                serializable_frame = {}
                for key, img in frame.items():
                    if key == 'score':
                        serializable_frame[key] = img
                    else:
                        # FIXED: Convert RGB image directly to PNG (no BGR conversion)
                        _, buffer = cv2.imencode('.png', img)
                        img_str = base64.b64encode(buffer).decode('utf-8')
                        serializable_frame[key] = f"data:image/png;base64,{img_str}"
                serializable_results['frames'].append(serializable_frame)
            
            response_data = {
                'success': True,
                'filename': filename,
                'results': serializable_results,
                'visualization': f"data:image/png;base64,{visualization_url}"
            }
            
            return jsonify(response_data)
            
        except Exception as e:
            print(f"❌ Processing error: {str(e)}")
            # Clean up on error
            if filepath and os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': f'Processing error: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type. Please upload MP4, AVI, MOV, or MKV.'}), 400

if __name__ == '__main__':
    # Create upload folder if it doesn't exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    print("🌐 Starting Deepfake Detection Web Server...")
    print("📧 Access the application at: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)