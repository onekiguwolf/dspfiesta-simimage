import os
import uuid
from werkzeug.utils import secure_filename
from flask import Flask, jsonify, request, render_template, redirect, url_for, send_file
import cv2
import numpy as np
import shutil
import random
import io
import base64
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__, static_url_path='/static')

# Directory under `static/` used to store temporary session images
TEMP_DIR = os.path.join(app.static_folder, 'temp')
os.makedirs(TEMP_DIR, exist_ok=True)


@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_image():
    if 'imageUpload' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['imageUpload']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    if file:
        filename = secure_filename(file.filename)
        session_id = uuid.uuid4().hex
        session_folder = os.path.join(TEMP_DIR, session_id)
        os.makedirs(session_folder, exist_ok=True)
        # Save original and current working copy
        ext = os.path.splitext(filename)[1] or '.png'
        original_path = os.path.join(session_folder, 'original' + ext)
        current_path = os.path.join(session_folder, 'current' + ext)
        file.save(original_path)
        # initialize current image as a copy of original
        img = cv2.imread(original_path)
        cv2.imwrite(current_path, img)
        return redirect(url_for('edit_image', session_id=session_id))
    return jsonify({"error": "File upload failed"}), 500


def apply_edits(img, brightness=50, grayscale=0, blur=0, sharpen=0, noise=0):
    # brightness: 0-100 (50 = no change)
    beta = int((int(brightness) - 50) * 2.55)
    img = cv2.convertScaleAbs(img, alpha=1.0, beta=beta)

    # grayscale: 0-100 percent blend
    g = int(grayscale)
    if g > 0:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        w = g / 100.0
        img = cv2.addWeighted(gray_bgr, w, img, 1 - w, 0)

    # blur: kernel size 0-50 (0 = no blur)
    k = int(blur)
    if k > 0:
        k = max(1, k)
        if k % 2 == 0:
            k += 1
        img = cv2.GaussianBlur(img, (k, k), 0)

    # sharpen: 0-100 (0 = no sharpen)
    s = int(sharpen)
    if s > 0:
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]]) / 9.0 * (s / 50.0)
        kernel[1, 1] = 1 + (s / 50.0)
        img = cv2.filter2D(img, -1, kernel)

    # noise: 0-100 (0 = no noise)
    n = int(noise)
    if n > 0:
        noise_img = np.random.normal(0, (n / 100.0) * 50, img.shape)
        img = cv2.add(img, noise_img.astype(np.uint8))

    return img


@app.route('/edit/<session_id>', methods=['GET', 'POST'])
def edit_image(session_id):
    session_folder = os.path.join(TEMP_DIR, session_id)
    if not os.path.isdir(session_folder):
        return "Session not found", 404

    # find current image file (original ext preserved)
    files = os.listdir(session_folder)
    current_file = None
    for f in files:
        if f.startswith('current'):
            current_file = f
            break
    if current_file is None:
        return "Image not found", 404

    current_path = os.path.join(session_folder, current_file)

    if request.method == 'POST':
        # read form values and apply edits
        brightness = request.form.get('brightness', 50)
        grayscale = request.form.get('grayscale', 0)
        blur = request.form.get('blur', 0)
        sharpen = request.form.get('sharpen', 0)
        noise = request.form.get('noise', 0)
        # load current; save a previous snapshot before overwriting
        img = cv2.imread(current_path)
        if img is None:
            return jsonify({"error": "Failed to open image"}), 500
        # save previous snapshot
        ext = os.path.splitext(current_file)[1]
        prev_path = os.path.join(session_folder, 'previous' + ext)
        try:
            if os.path.exists(current_path):
                shutil.copy2(current_path, prev_path)
        except Exception:
            pass
        # apply edits and overwrite current
        img = apply_edits(img, brightness=brightness, grayscale=grayscale, blur=blur, sharpen=sharpen, noise=noise)
        cv2.imwrite(current_path, img)
        return redirect(url_for('edit_image', session_id=session_id))

    # GET: render editor with image URL
    image_url = f"temp/{session_id}/{current_file}"
    return render_template('edit.html', session_id=session_id, image_url=image_url)


@app.route('/reset/<session_id>', methods=['POST'])
def reset_session(session_id):
    session_folder = os.path.join(TEMP_DIR, session_id)
    if not os.path.isdir(session_folder):
        return "Session not found", 404
    # find original and current files
    files = os.listdir(session_folder)
    original_file = None
    current_file = None
    for f in files:
        if f.startswith('original'):
            original_file = f
        if f.startswith('current'):
            current_file = f
    if not original_file:
        return "Original not found", 404
    orig_path = os.path.join(session_folder, original_file)
    cur_path = os.path.join(session_folder, current_file) if current_file else os.path.join(session_folder, 'current' + os.path.splitext(original_file)[1])
    try:
        # save previous snapshot if current exists
        if os.path.exists(cur_path):
            ext = os.path.splitext(cur_path)[1]
            prev_path = os.path.join(session_folder, 'previous' + ext)
            try:
                shutil.copy2(cur_path, prev_path)
            except Exception:
                pass
        shutil.copy2(orig_path, cur_path)
    except Exception:
        return jsonify({"error": "Failed to reset image"}), 500
    return redirect(url_for('edit_image', session_id=session_id))


@app.route('/cleanup/<session_id>', methods=['POST'])
def cleanup_session(session_id):
    session_folder = os.path.join(TEMP_DIR, session_id)
    if not os.path.isdir(session_folder):
        return "Session not found", 404
    try:
        shutil.rmtree(session_folder)
    except Exception:
        return jsonify({"error": "Failed to remove session files"}), 500
    return redirect(url_for('home'))


@app.route('/download/<session_id>')
def download_image(session_id):
    """Download edited image with watermark footer"""
    session_folder = os.path.join(TEMP_DIR, session_id)
    if not os.path.isdir(session_folder):
        return "Session not found", 404
    
    files = os.listdir(session_folder)
    current_file = None
    for f in files:
        if f.startswith('current'):
            current_file = f
            break
    if not current_file:
        return "Image not found", 404
    
    current_path = os.path.join(session_folder, current_file)
    img = cv2.imread(current_path)
    
    # Convert BGR to RGB for PIL
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    
    # Add white footer
    footer_height = 80
    new_img = Image.new('RGB', (pil_img.width, pil_img.height + footer_height), (255, 255, 255))
    new_img.paste(pil_img, (0, 0))
    
    draw = ImageDraw.Draw(new_img)
    # Try to use default font; fallback if unavailable
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    # Draw text on bottom left
    text = "DSP Fiesta 2026 - Made by SimImage (4-6)"
    draw.text((10, pil_img.height + 15), text, fill=(0, 0, 0), font=font)
    
    # Add tent.png on bottom right
    tent_path = os.path.join(app.static_folder, 'tent.png')
    if os.path.exists(tent_path):
        tent = Image.open(tent_path).convert('RGBA')
        tent.thumbnail((60, 60))
        new_img.paste(tent, (pil_img.width - 70, pil_img.height + 10), tent)
    
    # Save to bytes
    img_io = io.BytesIO()
    new_img.save(img_io, 'PNG')
    img_io.seek(0)
    
    return send_file(img_io, mimetype='image/png', as_attachment=True, download_name=f'edited_{current_file}')


@app.route('/original/<session_id>')
def get_original(session_id):
    """Get original image path for comparison"""
    session_folder = os.path.join(TEMP_DIR, session_id)
    if not os.path.isdir(session_folder):
        return jsonify({"error": "Session not found"}), 404
    
    files = os.listdir(session_folder)
    for f in files:
        if f.startswith('original'):
            return jsonify({"url": f"temp/{session_id}/{f}"})
    return jsonify({"error": "Original not found"}), 404


@app.route('/signal/<session_id>/<effect>')
def signal_graph(session_id, effect):
    """Generate signal graph for specified effect applied only to the original image.
    Accepts optional query parameters for the effect values (brightness, grayscale, blur, sharpen, noise).
    """
    try:
        session_folder = os.path.join(TEMP_DIR, session_id)
        if not os.path.isdir(session_folder):
            return jsonify({"error": "Session not found"}), 404

        files = os.listdir(session_folder)
        original_file = None
        for f in files:
            if f.startswith('original'):
                original_file = f

        if not original_file:
            return jsonify({"error": "Original not found"}), 404

        orig_path = os.path.join(session_folder, original_file)

        # Read original in color for effect application
        orig_color = cv2.imread(orig_path)
        if orig_color is None:
            return jsonify({"error": "Failed to read original image"}), 500

        # detect previous/current snapshots if present
        prev_file = None
        curr_file = None
        for f in os.listdir(session_folder):
            if f.startswith('previous'):
                prev_file = f
            if f.startswith('current'):
                curr_file = f

        # If previous snapshot exists, show before vs after (previous vs current)
        if prev_file and curr_file:
            prev_path = os.path.join(session_folder, prev_file)
            curr_path = os.path.join(session_folder, curr_file)
            prev_color = cv2.imread(prev_path)
            curr_color = cv2.imread(curr_path)
            if prev_color is None or curr_color is None:
                return jsonify({"error": "Failed to read snapshot images"}), 500

            prev_gray = cv2.cvtColor(prev_color, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(curr_color, cv2.COLOR_BGR2GRAY)

            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle('Signal Analysis: Before vs After (last apply)', fontsize=16)

            axes[0, 0].imshow(prev_gray, cmap='gray')
            axes[0, 0].set_title('Before (previous)')
            axes[0, 0].axis('off')

            axes[0, 1].imshow(curr_gray, cmap='gray')
            axes[0, 1].set_title('After (current)')
            axes[0, 1].axis('off')

            hist_prev = cv2.calcHist([prev_gray], [0], None, [256], [0, 256])
            hist_curr = cv2.calcHist([curr_gray], [0], None, [256], [0, 256])

            axes[1, 0].plot(hist_prev, color='blue', label='Before')
            axes[1, 0].set_title('Before Histogram')
            axes[1, 0].set_xlabel('Pixel Value')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].legend()

            axes[1, 1].plot(hist_curr, color='red', label='After')
            axes[1, 1].set_title('After Histogram')
            axes[1, 1].set_xlabel('Pixel Value')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].legend()

            img_io = io.BytesIO()
            plt.savefig(img_io, format='png', bbox_inches='tight', dpi=80)
            img_io.seek(0)
            plt.close(fig)
            return send_file(img_io, mimetype='image/png')

        # If no previous snapshot, continue with effect-only or cumulative logic
        # If user requested the cumulative/current graph, load the current image
        curr_path = None
        if effect == 'current' or effect == 'cumulative':
            for f in os.listdir(session_folder):
                if f.startswith('current'):
                    curr_path = os.path.join(session_folder, f)
                    break
            if not curr_path or not os.path.exists(curr_path):
                return jsonify({"error": "Current image not found"}), 404
            curr_color = cv2.imread(curr_path)
            if curr_color is None:
                return jsonify({"error": "Failed to read current image"}), 500

        # Read optional parameters from query string, provide defaults
        b = int(request.args.get('brightness', 50))
        g = int(request.args.get('grayscale', 0))
        bl = int(request.args.get('blur', 0))
        s = int(request.args.get('sharpen', 0))
        n = int(request.args.get('noise', 0))

        # Build parameter set where only the requested effect uses the provided value,
        # others are set to neutral defaults.
        params = {
            'brightness': 50,
            'grayscale': 0,
            'blur': 0,
            'sharpen': 0,
            'noise': 0
        }
        if effect == 'brightness':
            params['brightness'] = b
        elif effect == 'grayscale':
            params['grayscale'] = g
        elif effect == 'blur':
            params['blur'] = bl
        elif effect == 'sharpen':
            params['sharpen'] = s
        elif effect == 'noise':
            params['noise'] = n
        elif effect in ('current', 'cumulative'):
            # cumulative mode doesn't use params; leave defaults
            pass
        else:
            return jsonify({"error": "Unknown effect"}), 400

        # If cumulative/current mode, compare original vs current edited image
        if effect == 'current' or effect == 'cumulative':
            eff_color = curr_color
        else:
            # Apply only the selected effect to a copy of the original
            eff_color = apply_edits(orig_color.copy(), brightness=params['brightness'], grayscale=params['grayscale'], blur=params['blur'], sharpen=params['sharpen'], noise=params['noise'])

        # Convert to grayscale for plotting
        orig_img = cv2.cvtColor(orig_color, cv2.COLOR_BGR2GRAY)
        eff_img = cv2.cvtColor(eff_color, cv2.COLOR_BGR2GRAY)

        # Create figure comparing original vs effect-applied image
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        # include the numeric parameter value in the title so it's clear what was used
        param_value = params.get(effect, None)
        fig.suptitle(f'Signal Analysis (effect-only): {effect.capitalize()}', fontsize=16)
        if param_value is not None:
            fig.text(0.5, 0.96, f'{effect.capitalize()} value: {param_value}', ha='center', fontsize=12)

        axes[0, 0].imshow(orig_img, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(eff_img, cmap='gray')
        axes[0, 1].set_title(f'Original with {effect}')
        axes[0, 1].axis('off')

        hist_orig = cv2.calcHist([orig_img], [0], None, [256], [0, 256])
        hist_eff = cv2.calcHist([eff_img], [0], None, [256], [0, 256])

        axes[1, 0].plot(hist_orig, color='blue', label='Original')
        axes[1, 0].set_title('Original Histogram')
        axes[1, 0].set_xlabel('Pixel Value')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()

        axes[1, 1].plot(hist_eff, color='red', label='Effect-only')
        axes[1, 1].set_title('Effect Histogram')
        axes[1, 1].set_xlabel('Pixel Value')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()

        img_io = io.BytesIO()
        plt.savefig(img_io, format='png', bbox_inches='tight', dpi=80)
        img_io.seek(0)
        plt.close(fig)
        return send_file(img_io, mimetype='image/png')
    except Exception as e:
        print(f"Error in signal_graph: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/randomize/<session_id>', methods=['POST'])
def randomize_effects(session_id):
    """Apply random effects to image"""
    session_folder = os.path.join(TEMP_DIR, session_id)
    if not os.path.isdir(session_folder):
        return jsonify({"error": "Session not found"}), 404
    
    files = os.listdir(session_folder)
    current_file = None
    for f in files:
        if f.startswith('current'):
            current_file = f
            break
    if not current_file:
        return jsonify({"error": "Image not found"}), 404
    
    current_path = os.path.join(session_folder, current_file)
    img = cv2.imread(current_path)
    if img is None:
        return jsonify({"error": "Failed to open image"}), 500
    # save previous snapshot before overwriting current
    ext = os.path.splitext(current_file)[1]
    prev_path = os.path.join(session_folder, 'previous' + ext)
    try:
        if os.path.exists(current_path):
            shutil.copy2(current_path, prev_path)
    except Exception:
        pass
    
    # Randomize effects
    brightness = random.randint(30, 70)
    grayscale = random.choice([0, 0, random.randint(20, 100)])
    blur = random.choice([0, 0, random.randint(2, 20)])
    sharpen = random.choice([0, 0, random.randint(10, 50)])
    noise = random.choice([0, 0, random.randint(5, 30)])
    
    img = apply_edits(img, brightness=brightness, grayscale=grayscale, blur=blur, sharpen=sharpen, noise=noise)
    cv2.imwrite(current_path, img)
    
    return jsonify({
        "brightness": brightness,
        "grayscale": grayscale,
        "blur": blur,
        "sharpen": sharpen,
        "noise": noise
    })


if __name__ == '__main__':
    app.run(debug=True)