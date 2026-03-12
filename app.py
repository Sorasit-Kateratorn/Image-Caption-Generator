from flask import Flask, request, render_template, jsonify, send_from_directory
import os
import json
from werkzeug.utils import secure_filename
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max request size

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
CAPTIONS_FILE = 'captions.json'

# Create upload directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


processor = None
model = None


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model():
    """Load the BLIP base model and processor"""
    global processor, model
    try:
        logger.info("Loading BLIP model...")

        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        if processor is None:
            raise Exception("Failed to load processor")
        logger.info("Processor loaded successfully")

        model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        if model is None:
            raise Exception("Failed to load model")
        logger.info("Model loaded successfully")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        logger.info(f"Model moved to device: {device}")

    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        processor = None
        model = None
        raise


def generate_caption(image_path):
    """Generate caption for an image"""
    global model, processor

    try:
        if model is None or processor is None:
            load_model()
            if model is None or processor is None:
                return "Error: Model not loaded properly"

        if not os.path.exists(image_path):
            return "Error: Image file not found"

        image = Image.open(image_path).convert('RGB')
        inputs = processor(images=image, return_tensors="pt")

        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            out = model.generate(**inputs, max_length=50, num_beams=5)

        caption = processor.decode(out[0], skip_special_tokens=True)
        return caption if caption else "No caption generated"

    except Exception as e:
        logger.error(f"Unexpected error in generate_caption: {str(e)}")
        return f"Unexpected error: {str(e)}"


def load_captions():
    """Load captions from JSON file"""
    if not os.path.exists(CAPTIONS_FILE):
        return {}
    try:
        with open(CAPTIONS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading captions: {str(e)}")
        return {}


def save_captions(captions):
    """Save captions to JSON file"""
    try:
        with open(CAPTIONS_FILE, 'w', encoding='utf-8') as f:
            json.dump(captions, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Error saving captions: {str(e)}")


def get_unique_filename(filename):
    """Prevent overwriting files with same name"""
    base, ext = os.path.splitext(filename)
    counter = 1
    new_filename = filename

    while os.path.exists(os.path.join(app.config['UPLOAD_FOLDER'], new_filename)):
        new_filename = f"{base}_{counter}{ext}"
        counter += 1

    return new_filename


@app.route('/')
def index():
    """Main page with gallery"""
    captions = load_captions()
    gallery_items = []

    try:
        files = os.listdir(app.config['UPLOAD_FOLDER'])
        for filename in sorted(files, reverse=True):
            if allowed_file(filename):
                gallery_items.append({
                    'filename': filename,
                    'caption': captions.get(filename, 'No caption available')
                })
    except Exception as e:
        logger.error(f"Error loading gallery: {str(e)}")

    return render_template('index.html', gallery=gallery_items)


@app.route('/upload', methods=['POST'])
def upload_files():
    """Handle multiple file upload and generate captions"""
    if 'files' not in request.files:
        return jsonify({'error': 'No files selected'}), 400

    files = request.files.getlist('files')
    if not files or all(file.filename == '' for file in files):
        return jsonify({'error': 'No files selected'}), 400

    captions = load_captions()
    uploaded_results = []

    try:
        for file in files:
            if not file or file.filename == '':
                continue

            if not allowed_file(file.filename):
                continue

            filename = secure_filename(file.filename)
            filename = get_unique_filename(filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

            file.save(filepath)
            caption = generate_caption(filepath)

            captions[filename] = caption
            uploaded_results.append({
                'filename': filename,
                'caption': caption,
                'image_url': f'/uploads/{filename}'
            })

        save_captions(captions)

        return jsonify({
            'success': True,
            'results': uploaded_results
        })

    except Exception as e:
        logger.error(f"Error processing upload: {str(e)}")
        return jsonify({'error': f'Error processing image(s): {str(e)}'}), 500


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/delete/<filename>', methods=['POST'])
def delete_file(filename):
    """Delete image from gallery"""
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if os.path.exists(filepath):
            os.remove(filepath)

        captions = load_captions()
        if filename in captions:
            del captions[filename]
            save_captions(captions)

        return jsonify({'success': True})

    except Exception as e:
        logger.error(f"Error deleting file: {str(e)}")
        return jsonify({'error': f'Error deleting file: {str(e)}'}), 500


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'processor_loaded': processor is not None,
        'torch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available()
    })


# HTML Template (embedded for simplicity)
html_template = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Personal Gallery with Image Captioning</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container {
            max-width: 1100px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }

        .header {
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }

        .header h1 {
            font-size: 2.3em;
            margin-bottom: 10px;
            font-weight: 300;
        }

        .header p {
            font-size: 1.05em;
            opacity: 0.95;
        }

        .content {
            padding: 30px;
        }

        .upload-area {
            border: 3px dashed #ddd;
            border-radius: 10px;
            padding: 35px;
            text-align: center;
            margin-bottom: 25px;
            transition: all 0.3s ease;
            cursor: pointer;
        }

        .upload-area:hover {
            border-color: #4facfe;
            background: #f8fbff;
        }

        .upload-area.dragover {
            border-color: #4facfe;
            background: #f0f8ff;
            transform: scale(1.01);
        }

        .upload-icon {
            font-size: 3em;
            color: #ddd;
            margin-bottom: 15px;
        }

        .upload-text {
            font-size: 1.2em;
            color: #666;
            margin-bottom: 15px;
        }

        .upload-note {
            margin-top: 10px;
            color: #888;
            font-size: 0.95em;
        }

        .file-input {
            display: none;
        }

        .btn {
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            color: white;
            border: none;
            padding: 12px 28px;
            border-radius: 25px;
            font-size: 1em;
            cursor: pointer;
            transition: all 0.3s ease;
        }

        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(79, 172, 254, 0.3);
        }

        .btn.delete-btn {
            background: linear-gradient(135deg, #ff6b6b 0%, #ee5253 100%);
            padding: 8px 18px;
            font-size: 0.9em;
        }

        .btn.delete-btn:hover {
            box-shadow: 0 8px 16px rgba(238, 82, 83, 0.3);
        }

        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }

        .spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #4facfe;
            border-radius: 50%;
            width: 34px;
            height: 34px;
            animation: spin 1s linear infinite;
            margin: 0 auto 15px;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .error {
            display: none;
            background: #ffe6e6;
            color: #d8000c;
            padding: 15px;
            border-radius: 8px;
            margin-top: 20px;
            border-left: 4px solid #d8000c;
        }

        .file-info {
            display: none;
            background: #e8f4f8;
            padding: 15px;
            border-radius: 8px;
            margin-top: 15px;
            font-size: 0.95em;
            color: #555;
        }

        .section-title {
            margin: 20px 0 18px;
            font-size: 1.5em;
            color: #333;
        }

        .gallery {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
            gap: 20px;
            margin-top: 15px;
        }

        .card {
            background: #f8f9fa;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 8px 20px rgba(0,0,0,0.08);
            transition: transform 0.2s ease;
        }

        .card:hover {
            transform: translateY(-4px);
        }

        .card img {
            width: 100%;
            height: 220px;
            object-fit: cover;
            display: block;
            background: #e9ecef;
        }

        .card-body {
            padding: 16px;
        }

        .filename {
            font-weight: 600;
            color: #333;
            margin-bottom: 10px;
            word-break: break-word;
        }

        .caption-box {
            background: white;
            padding: 14px;
            border-radius: 8px;
            border-left: 4px solid #4facfe;
            color: #333;
            line-height: 1.5;
            margin-bottom: 14px;
            min-height: 78px;
        }

        .empty-gallery {
            background: #f8f9fa;
            border-radius: 10px;
            padding: 30px;
            text-align: center;
            color: #666;
            margin-top: 10px;
        }

        .success-message {
            display: none;
            background: #e8fff0;
            color: #1b8a4b;
            padding: 15px;
            border-radius: 8px;
            margin-top: 20px;
            border-left: 4px solid #1b8a4b;
        }

        @media (max-width: 768px) {
            .header h1 {
                font-size: 1.8em;
            }

            .content {
                padding: 20px;
            }

            .gallery {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Personal Gallery with BLIP Captioning</h1>
            <p>Upload multiple images and let AI generate captions while you browse them</p>
        </div>

        <div class="content">
            <form id="uploadForm" enctype="multipart/form-data">
                <div class="upload-area" id="uploadArea">
                    <div class="upload-icon">+</div>
                    <div class="upload-text">Click to select images or drag and drop</div>
                    <input type="file" id="fileInput" class="file-input" accept="image/*" multiple>
                    <button type="button" class="btn" onclick="document.getElementById('fileInput').click()">
                        Choose Images
                    </button>
                    <div class="upload-note">You can upload multiple image files at once</div>
                </div>

                <div id="fileInfo" class="file-info"></div>

                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p>Generating captions... This may take a few moments.</p>
                </div>

                <div id="successMessage" class="success-message"></div>
                <div id="error" class="error"></div>
            </form>

            <h2 class="section-title">Gallery</h2>

            <div id="galleryContainer">
                {% if gallery %}
                    <div class="gallery" id="gallery">
                        {% for item in gallery %}
                            <div class="card" id="card-{{ item.filename }}">
                                <img src="/uploads/{{ item.filename }}" alt="{{ item.filename }}">
                                <div class="card-body">
                                    <div class="filename">{{ item.filename }}</div>
                                    <div class="caption-box">{{ item.caption }}</div>
                                    <button class="btn delete-btn" onclick="deleteImage('{{ item.filename }}')">
                                        Delete
                                    </button>
                                </div>
                            </div>
                        {% endfor %}
                    </div>
                {% else %}
                    <div class="empty-gallery" id="emptyGallery">
                        No images uploaded yet.
                    </div>
                    <div class="gallery" id="gallery" style="display:none;"></div>
                {% endif %}
            </div>
        </div>
    </div>

    <script>
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');
        const fileInfo = document.getElementById('fileInfo');
        const loading = document.getElementById('loading');
        const error = document.getElementById('error');
        const successMessage = document.getElementById('successMessage');
        const gallery = document.getElementById('gallery');

        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFileSelect(files);
            }
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFileSelect(e.target.files);
            }
        });

        function handleFileSelect(files) {
            const validFiles = [];
            let names = [];

            for (let file of files) {
                if (!file.type.startsWith('image/')) {
                    showError('Please select only image files.');
                    return;
                }

                if (file.size > 16 * 1024 * 1024) {
                    showError(`File "${file.name}" is larger than 16MB.`);
                    return;
                }

                validFiles.push(file);
                names.push(file.name);
            }

            fileInfo.innerHTML = `
                <strong>Selected ${validFiles.length} file(s):</strong><br>
                ${names.join('<br>')}
            `;
            fileInfo.style.display = 'block';

            uploadFiles(validFiles);
        }

        function uploadFiles(files) {
            const formData = new FormData();
            for (let file of files) {
                formData.append('files', file);
            }

            loading.style.display = 'block';
            error.style.display = 'none';
            successMessage.style.display = 'none';

            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                loading.style.display = 'none';

                if (data.success) {
                    addImagesToGallery(data.results);
                    successMessage.textContent = `Uploaded ${data.results.length} image(s) successfully.`;
                    successMessage.style.display = 'block';
                    fileInput.value = '';
                } else {
                    showError(data.error || 'An error occurred while processing the image(s).');
                }
            })
            .catch(err => {
                loading.style.display = 'none';
                showError('Network error. Please try again.');
                console.error('Error:', err);
            });
        }

        function addImagesToGallery(results) {
            const emptyGallery = document.getElementById('emptyGallery');
            if (emptyGallery) {
                emptyGallery.style.display = 'none';
            }

            gallery.style.display = 'grid';

            for (let item of results) {
                const card = document.createElement('div');
                card.className = 'card';
                card.id = `card-${item.filename}`;

                card.innerHTML = `
                    <img src="${item.image_url}" alt="${item.filename}">
                    <div class="card-body">
                        <div class="filename">${item.filename}</div>
                        <div class="caption-box">${item.caption}</div>
                        <button class="btn delete-btn" onclick="deleteImage('${item.filename}')">
                            Delete
                        </button>
                    </div>
                `;

                gallery.prepend(card);
            }
        }

        function deleteImage(filename) {
            fetch(`/delete/${filename}`, {
                method: 'POST'
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    const card = document.getElementById(`card-${filename}`);
                    if (card) {
                        card.remove();
                    }

                    if (gallery.children.length === 0) {
                        let emptyGallery = document.getElementById('emptyGallery');
                        if (!emptyGallery) {
                            emptyGallery = document.createElement('div');
                            emptyGallery.id = 'emptyGallery';
                            emptyGallery.className = 'empty-gallery';
                            emptyGallery.textContent = 'No images uploaded yet.';
                            document.getElementById('galleryContainer').prepend(emptyGallery);
                        }
                        emptyGallery.style.display = 'block';
                        gallery.style.display = 'none';
                    }
                } else {
                    showError(data.error || 'Failed to delete image.');
                }
            })
            .catch(err => {
                showError('Network error while deleting image.');
                console.error('Error:', err);
            });
        }

        function showError(message) {
            error.textContent = message;
            error.style.display = 'block';
            successMessage.style.display = 'none';
        }
    </script>
</body>
</html>
'''

# Create templates directory and save template
templates_dir = 'templates'
os.makedirs(templates_dir, exist_ok=True)

try:
    with open(os.path.join(templates_dir, 'index.html'), 'w', encoding='utf-8') as f:
        f.write(html_template)
except UnicodeEncodeError:
    clean_template = html_template.encode('ascii', 'ignore').decode('ascii')
    with open(os.path.join(templates_dir, 'index.html'), 'w', encoding='utf-8') as f:
        f.write(clean_template)

if __name__ == '__main__':
    try:
        load_model()
        print("Starting Flask application...")
        print("Model loaded successfully!")
        print("Open http://localhost:5000 in your browser")
        app.run(debug=True, host='0.0.0.0', port=5000)
    except Exception as e:
        print(f"Failed to start application: {str(e)}")
        print("Make sure you have the required dependencies installed:")
        print("pip install flask torch transformers pillow")