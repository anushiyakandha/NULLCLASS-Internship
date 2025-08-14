import os
from io import BytesIO
from PIL import Image
import google.generativeai as genai

# --- Configure Gemini API Key ---
GENAI_API_KEY = os.getenv("GENAI_API_KEY", "YOUR_API_KEY_HERE")
genai.configure(api_key=GENAI_API_KEY)

# ----- Gemini Text Chat (Multilingual) -----
def palm_multilingual_chat(prompt):
    """
    Gemini handles language detection and multilingual response.
    Instruction ensures culturally appropriate replies.
    """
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
def gemini_image_analysis(image_path, prompt=None):
    model = genai.GenerativeModel("gemini-1.5-flash")
    parts = []
    with open(image_path, "rb") as f:
        parts.append({"mime_type": "image/png", "data": f.read()})
    if prompt:
        parts.append(prompt)
    response = model.generate_content(parts)
    return response.text

# ----- Simulated Image Generation -----
def gemini_image_generation(prompt):
    return f"[Simulated Image Generated for prompt:] **'{prompt}'**\n_(Actual image generation not supported in free Gemini API)_"

# ----- CLI Chat Loop -----
if __name__ == "__main__":
    print("Multilingual Multi-Modal Chatbot (Gemini only). Type 'exit' to quit.")

    while True:
        mode = input("\nChoose mode: text / analyze-image / generate-image / exit: ").lower()

        if mode == "exit":
            break

        elif mode == "text":
            prompt = input("You: ")
            print("Bot (Gemini multilingual):", palm_multilingual_chat(prompt))

        elif mode == "analyze-image":
            path = input("Enter image file path: ")
            prompt = input("Optional prompt (Enter to skip): ")
            print("Bot (Gemini Analysis):", gemini_image_analysis(path, prompt if prompt else None))

        elif mode == "generate-image":
            prompt = input("Enter description for image generation: ")
            print("Bot (Gemini Generation):", gemini_image_generation(prompt))

        else:
            print("Invalid option. Type 'text', 'analyze-image', or 'generate-image'.")
