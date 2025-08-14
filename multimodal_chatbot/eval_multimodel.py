
import os
import unicodedata
from dotenv import load_dotenv
import google.generativeai as genai
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# Load API Key

load_dotenv()
api_key = os.getenv("GENAI_API_KEY")
if not api_key:
    raise ValueError("Please set GENAI_API_KEY in your .env file")
genai.configure(api_key=api_key)


# Helper Functions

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

# 1. TEXT CHAT EVALUATION

text_test_data = [
    ("Hello, how are you?", "i am fine"),   
    ("What is the capital of France?", "paris"),
]

def chat_response(prompt):
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip().lower()

y_true_text = []
y_pred_text = []

for text, expected in text_test_data:
    pred = chat_response(text)
    y_true_text.append(expected)
    y_pred_text.append(expected if expected in pred else "other")
    print(f"Input: {text}")
    print(f"Expected: {expected}, Predicted: {pred}\n")

print("\n=== Task 2: Text Chat Evaluation ===")
print(classification_report(y_true_text, y_pred_text))
print(confusion_matrix(y_true_text, y_pred_text))
text_acc = accuracy_score(y_true_text, y_pred_text)
print(f"Text Accuracy: {text_acc*100:.2f}%")
# 2. IMAGE ANALYSIS EVALUATION
image_test_data = [
    (r"C:\Users\ABINESH\OneDrive\Desktop\multilingual_chatbot\test_image\test.png", "apple"),
    (r"C:\Users\ABINESH\OneDrive\Desktop\multilingual_chatbot\test_image\Dog_Breeds.jpg", "dog"),
    (r"C:\Users\ABINESH\OneDrive\Desktop\multilingual_chatbot\test_image\car.jpg", "car"),
]

expected_keywords = {
    "apple": ["apple", "pomme", "fruit", "manzana"],
    "dog": ["dog", "puppy", "golden retriever", "perro", "canine", "mascota"],
    "car": ["car", "vehicle", "automobile", "auto", "mahindra thar", "coche"]
}

def analyze_image(image_path):
    model = genai.GenerativeModel("gemini-1.5-flash")
    mime_type = "image/jpeg" if image_path.lower().endswith(".jpg") else "image/png"
    with open(image_path, "rb") as f:
        img_bytes = f.read()
    parts = [
        {"mime_type": mime_type, "data": img_bytes},
        "Describe this image in English."
    ]
    response = model.generate_content(parts)
    return response.text.strip()

y_true_img = []
y_pred_img = []

for img_path, expected_kw in image_test_data:
    if not os.path.exists(img_path):
        print(f"Warning: {img_path} not found, skipping.")
        continue
    desc = analyze_image(img_path)
    print(f"\nImage: {img_path}")
    print(f"Description: {desc}")
    print(f"Expected Keyword: {expected_kw}")

    if matches_expected(desc, expected_kw):
        pred_kw = expected_kw
    else:
        pred_kw = "other"

    y_true_img.append(expected_kw)
    y_pred_img.append(pred_kw)

print("\n=== Task 2: Image Analysis Evaluation ===")
print(classification_report(y_true_img, y_pred_img))
print(confusion_matrix(y_true_img, y_pred_img))
img_acc = accuracy_score(y_true_img, y_pred_img)
print(f"Image Accuracy: {img_acc*100:.2f}%")


# 3. IMAGE GENERATION TEST (Simulated)

def generate_image(prompt):
    # In free tier Gemini API, image generation may be simulated
    print(f"[Simulated] Generating image for prompt: {prompt}")
    return "[Image generated successfully]"

print("\n=== Task 2: Image Generation Test ===")
img_gen_result = generate_image("A cute puppy playing with a ball")
print(img_gen_result)


# OVERALL SCORE

overall_acc = (text_acc + img_acc) / 2
print(f"\nOverall Task 2 Accuracy: {overall_acc*100:.2f}%")
