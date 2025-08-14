# multimodal.py
from dotenv import load_dotenv
import os
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure API key
API_KEY = os.getenv("GENAI_API_KEY") 
genai.configure(api_key=API_KEY)

# TEXT CHAT (PaLM simulated via Gemini)
def palm_text_chat(prompt):
    """Text-only chat using Gemini (simulating PaLM)."""
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    return response.text

# IMAGE ANALYSIS
def gemini_image_analysis(image_path, prompt=None):
    """Analyze an image with optional prompt."""
    with open(image_path, "rb") as f:
        image_data = f.read()

    model = genai.GenerativeModel("gemini-1.5-flash")
    parts = [{"mime_type": "image/png", "data": image_data}]
    if prompt:
        parts.append(prompt)

    response = model.generate_content(parts)
    return response.text

# IMAGE GENERATION (SIMULATION)
def gemini_image_generation(prompt):
    """Simulate image generation."""
    return f"🖼 Simulated Image for prompt: '{prompt}' (Imagen API needed for real output)."

#  MAIN LOOP 
def main():
    print("=== Multi-Modal Chatbot (Gemini) ===")
    print("1. Text Chat")
    print("2. Image Analysis")
    print("3. Generate Image (Simulated)")
    choice = input("Choose option (1/2/3): ").strip()

    if choice == "1":
        prompt = input("Enter your text: ")
        print("\nBot:", palm_text_chat(prompt))

    elif choice == "2":
        image_path = input("Enter image file path: ")
        prompt = input("Optional prompt for analysis (or press Enter): ")
        print("\nBot:", gemini_image_analysis(image_path, prompt if prompt else None))

    elif choice == "3":
        prompt = input("Enter description for image generation: ")
        print("\nBot:", gemini_image_generation(prompt))

    else:
        print("Invalid choice. Exiting.")

if __name__ == "__main__":
    main()


