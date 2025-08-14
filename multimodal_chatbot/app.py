
from dotenv import load_dotenv
import os
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GENAI_API_KEY"))

import streamlit as st
import google.generativeai as genai

#  API Key
genai.configure(api_key="AIzaSyCfT_mWbW_fCFSVeKPp4qRb94Xady5t03U")

st.title("Multi-Modal Chatbot (Palm + Gemini Simulation)")
st.write("""
This chatbot supports:
- *Text chat (Palm simulated via Gemini)*
- *Image analysis (Gemini multimodal)*
- *Image generation (Simulated)*
""")

# TEXT CHAT (Palm Simulated) 
def palm_text_chat(prompt):
    """
    Simulate Palm text-only model using Gemini API.
    PaLM API is deprecated; Gemini covers text tasks now.
    """
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    return response.text

# IMAGE ANALYSIS (Gemini Multimodal)
def gemini_image_analysis(image_data, prompt=None):
    """
    Analyze uploaded image using Gemini multimodal model.
    """
    model = genai.GenerativeModel("gemini-1.5-flash")
    parts = [{"mime_type": "image/png", "data": image_data}]
    if prompt:
        parts.append(prompt)
    response = model.generate_content(parts)
    return response.text

# IMAGE GENERATION (Simulated)
def gemini_image_generation(prompt):
    """
    Simulate image generation (text → image).
    Free Gemini API does not support image creation yet.
    """
    return f"[Simulated Image Generated for prompt:]** '{prompt}'\n_(This would be an image in full implementation.)_"

# MODE SELECTION 
mode = st.radio("Choose Mode", ["Text Chat (Palm)", "Image Analysis (Gemini)", "Generate Image (Simulated)"])

# TEXT CHAT
if mode == "Text Chat (Palm)":
    text_input = st.text_input("Ask something:")
    if st.button("Send") and text_input:
        st.write("*Bot (Palm simulated):*", palm_text_chat(text_input))

# IMAGE ANALYSIS
elif mode == "Image Analysis (Gemini)":
    uploaded_image = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    prompt = st.text_input("Optional prompt for analysis")
    if st.button("Analyze") and uploaded_image:
        image_data = uploaded_image.read()
        result = gemini_image_analysis(image_data, prompt if prompt else None)
        st.image(uploaded_image, caption="Uploaded Image", use_column_width=True)
        st.write("*Bot (Gemini Analysis):*", result)

#  IMAGE GENERATION (SIMULATION) 
elif mode == "Generate Image (Simulated)":
    gen_prompt = st.text_input("Enter a description for image generation:")
    if st.button("Generate") and gen_prompt:
        result = gemini_image_generation(gen_prompt)
        st.write(result)
        st.info("Note: Actual image generation requires Imagen API (not available in free Gemini).")