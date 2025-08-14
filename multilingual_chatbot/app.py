import streamlit as st
from PIL import Image
import google.generativeai as genai

# --- Configure Gemini API Key ---
GENAI_API_KEY = "AIzaSyAGmOqtSVsxS1eeyZWbUGKRInihqmU3Ntk"
genai.configure(api_key=GENAI_API_KEY)

st.title("Multilingual Multi-Modal Chatbot (Gemini Only)")
st.write("""
Supports:
- Text chat (multilingual, culturally appropriate)
- Image analysis (Gemini multimodal)
- Image generation (simulated)
""")

# ----- Gemini Text Chat -----
def palm_multilingual_chat(prompt):
    model = genai.GenerativeModel("gemini-1.5-flash")
    full_prompt = (
        "You are a helpful chatbot. "
        "Detect the user's language automatically. "
        "Respond in the same language, using culturally appropriate expressions. "
        f"User: {prompt}"
    )
    response = model.generate_content(full_prompt)
    return response.text

# ----- Gemini Image Analysis -----
def gemini_image_analysis(image_data, prompt=None):
    model = genai.GenerativeModel("gemini-1.5-flash")
    parts = [{"mime_type": "image/png", "data": image_data}]
    if prompt:
        parts.append(prompt)
    response = model.generate_content(parts)
    return response.text

# ----- Simulated Image Generation -----
def gemini_image_generation(prompt):
    return f"[Simulated Image Generated for prompt:] **'{prompt}'**\n_(Actual image generation not supported in free Gemini API)_"

# ----- Streamlit UI -----
mode = st.radio("Choose Mode", ["Text Chat", "Image Analysis", "Generate Image"])

# ---- Text Chat ----
if mode == "Text Chat":
    text_input = st.text_input("Ask something:")
    if st.button("Send") and text_input:
        st.write("*Bot (Gemini multilingual):*", palm_multilingual_chat(text_input))

# ---- Image Analysis ----
elif mode == "Image Analysis":
    uploaded_image = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    prompt = st.text_input("Optional prompt for analysis")
    if st.button("Analyze") and uploaded_image:
        image_data = uploaded_image.read()
        result = gemini_image_analysis(image_data, prompt if prompt else None)
        st.image(uploaded_image, caption="Uploaded Image", use_column_width=True)
        st.write("*Bot (Gemini Analysis):*", result)

# ---- Image Generation ----
elif mode == "Generate Image":
    gen_prompt = st.text_input("Enter description for image generation:")
    if st.button("Generate") and gen_prompt:
        result = gemini_image_generation(gen_prompt)
        st.write(result)
        st.info("Note: Actual image generation requires Imagen API (not available in free Gemini).")
