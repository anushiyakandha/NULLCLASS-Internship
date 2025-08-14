# task3_eval_multilingual.py
import os
import unicodedata
import google.generativeai as genai
from dotenv import load_dotenv
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# -----------------------------
# Load API Key
# -----------------------------
load_dotenv()
api_key = os.getenv("GENAI_API_KEY")
if not api_key:
    raise ValueError("Please set GENAI_API_KEY in your .env file")
genai.configure(api_key=api_key)

# -----------------------------
# 1. MULTILINGUAL TEXT CHAT EVALUATION
# -----------------------------
text_test_data = [
    ("Hola, ¿cómo estás?", "es"),
    ("Bonjour, comment ça va ?", "fr"),
    ("வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?", "ta"),
    ("नमस्ते, आप कैसे हैं?", "hi"),
]

def detect_lang_and_respond(prompt):
    model = genai.GenerativeModel("gemini-1.5-flash")
    detect_prompt = f"Detect the language of the following text and return only ISO 639-1 code: {prompt}"
    lang = model.generate_content(detect_prompt).text.strip().lower()
    return lang

y_true_text = []
y_pred_text = []

for text, expected_lang in text_test_data:
    pred_lang = detect_lang_and_respond(text)
    y_true_text.append(expected_lang)
    y_pred_text.append(pred_lang)
    print(f"Input: {text}")
    print(f"Expected Language: {expected_lang}, Predicted: {pred_lang}\n")

print("\n=== Task 3: Multilingual Text Chat Evaluation ===")
print(classification_report(y_true_text, y_pred_text))
print(confusion_matrix(y_true_text, y_pred_text))
text_acc = np.mean([yt == yp for yt, yp in zip(y_true_text, y_pred_text)])
print(f"Text Accuracy: {text_acc*100:.2f}%")

# -----------------------------
# 2. MULTILINGUAL IMAGE ANALYSIS EVALUATION (IMPROVED)
# -----------------------------

# Synonyms dictionary for more robust matching
expected_keywords = {
    "pomme": ["pomme", "apple", "manzana"],
    "perro": ["perro", "perrito", "cachorro", "golden retriever", "can", "mascota", "dog"],
    "carro": ["carro", "auto", "automóvil", "vehículo", "mahindra thar", "coche", "car"]
}

def normalize_text(text):
    """Lowercase and remove accents for easier matching."""
    text = text.lower()
    return ''.join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )

def matches_expected(description, expected_label):
    """Check if description contains any synonym for expected label."""
    description_norm = normalize_text(description)
    for synonym in expected_keywords.get(expected_label, [expected_label]):
        if normalize_text(synonym) in description_norm:
            return True
    return False

image_test_data = [
    (r"C:\Users\ABINESH\OneDrive\Desktop\multilingual_chatbot\test_image\test.png", "pomme", "fr"),
    (r"C:\Users\ABINESH\OneDrive\Desktop\multilingual_chatbot\test_image\Dog_Breeds.jpg", "perro", "es"),
    (r"C:\Users\ABINESH\OneDrive\Desktop\multilingual_chatbot\test_image\car.jpg", "carro", "es"),
]

def analyze_image_in_language(image_path, lang_prompt):
    model = genai.GenerativeModel("gemini-1.5-flash")
    with open(image_path, "rb") as f:
        img_bytes = f.read()
    parts = [
        {"mime_type": "image/png", "data": img_bytes},
        f"Describe this image in {lang_prompt}."
    ]
    response = model.generate_content(parts)
    return response.text

y_true_img = []
y_pred_img = []

for img_path, expected_kw, lang in image_test_data:
    if not os.path.exists(img_path):
        print(f"Warning: {img_path} not found, skipping.")
        continue
    desc = analyze_image_in_language(img_path, lang)
    print(f"\nImage: {img_path}")
    print(f"Description: {desc}")
    print(f"Expected Keyword: {expected_kw}")

    if matches_expected(desc, expected_kw):
        predicted_kw = expected_kw
    else:
        predicted_kw = "other"

    y_true_img.append(expected_kw)
    y_pred_img.append(predicted_kw)
    print(f"Predicted: {predicted_kw}\n")

print("\n=== Task 3: Improved Multilingual Image Analysis Evaluation ===")
print(classification_report(y_true_img, y_pred_img))
print(confusion_matrix(y_true_img, y_pred_img))
img_acc = np.mean([yt == yp for yt, yp in zip(y_true_img, y_pred_img)])
print(f"Image Accuracy: {img_acc*100:.2f}%")

# -----------------------------
# OVERALL
# -----------------------------
overall_acc = (text_acc + img_acc) / 2
print(f"\nOverall Task 3 Accuracy: {overall_acc*100:.2f}%")

