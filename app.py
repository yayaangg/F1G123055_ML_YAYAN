from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import base64
from io import BytesIO

app = Flask(__name__)

# ===== LOAD MODEL =====
# ganti ke .keras kalau kamu pakai itu
model = load_model('best_model.keras')

class_names = ['gajah', 'orang', 'semut']


# ===== PREPROCESS =====
def preprocess(img):
    img = img.resize((128,128))
    img = np.array(img)
    img = np.expand_dims(img, axis=0)
    return img


# ===== PREDICT =====
def predict_image(img):
    arr = preprocess(img)
    pred = model.predict(arr, verbose=0)

    idx = int(np.argmax(pred))
    conf = float(np.max(pred))

    probs = {
        class_names[i]: float(pred[0][i])
        for i in range(len(class_names))
    }

    return class_names[idx], conf, probs


# ===== RULE BASE =====
def tentukan_pemenang(p1, p2):
    if p1 == p2:
        return "SERI", f"{p1} vs {p2}"

    elif (p1 == 'gajah' and p2 == 'orang') or \
         (p1 == 'orang' and p2 == 'semut') or \
         (p1 == 'semut' and p2 == 'gajah'):
        return "Pemain 1", f"{p1} mengalahkan {p2}"

    else:
        return "Pemain 2", f"{p2} mengalahkan {p1}"


# ===== IMAGE TO BASE64 =====
def image_to_base64(img):
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()


# ===== ROUTE =====
@app.route('/', methods=['GET', 'POST'])
def index():
    result = None

    if request.method == 'POST':
        file1 = request.files.get('p1')
        file2 = request.files.get('p2')

        if file1 and file2:
            img1 = Image.open(file1).convert('RGB')
            img2 = Image.open(file2).convert('RGB')

            label1, conf1, prob1 = predict_image(img1)
            label2, conf2, prob2 = predict_image(img2)

            winner, rule = tentukan_pemenang(label1, label2)

            result = {
                'p1': {
                    'label': label1,
                    'conf': conf1,
                    'prob': prob1,
                    'img': image_to_base64(img1)
                },
                'p2': {
                    'label': label2,
                    'conf': conf2,
                    'prob': prob2,
                    'img': image_to_base64(img2)
                },
                'winner': winner,
                'rule': rule
            }

    return render_template('index.html', result=result)


if __name__ == '__main__':
    app.run(debug=True)