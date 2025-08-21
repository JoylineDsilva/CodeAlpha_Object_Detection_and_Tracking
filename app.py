from flask import Flask, render_template, request, Response, redirect, url_for
from detect import detect_objects_in_image
from camera import generate_frames
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['file']
    if file.filename != '':
        filename = file.filename
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(path)

        output_path, labels = detect_objects_in_image(path)  # Modify your detect function to return labels

        return render_template(
            'result.html',
            original_image=path,
            result_image=output_path,
            labels=labels
        )
    return redirect(url_for('index'))

@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)
