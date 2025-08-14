

import google.generativeai as genai

# Configure API Key
genai.configure(api_key="AIzaSyCfT_mWbW_fCFSVeKPp4qRb94Xady5t03U")  # Replace with your actual API key

# Function to generate description with fallback to flash model
def generate_with_fallback(image_path):
    # Read local image file
    with open(image_path, "rb") as f:
        image_data = f.read()

    try:
        # Try Pro model first
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content([
            {"mime_type": "image/png", "data": image_data},
            "Describe this image in detail."
        ])
        return response.text

    except Exception as e:
        if "ResourceExhausted" in str(e):  # Quota exceeded error
            print("Quota exceeded for Pro model. Switching to Flash (free)...")
            # Use Flash model (higher free quota)
            model = genai.GenerativeModel("gemini-1.5-flash")
            response = model.generate_content([
                {"mime_type": "image/png", "data": image_data},
                "Describe this image in detail."
            ])
            return response.text
        else:
            raise  # Re-raise other unexpected errors

# ---- Usage ----
if __name__ == "__main__":
    image_path = r"C:\Users\ABINESH\OneDrive\Desktop\multimodal_chatbot\test.png"  # Change path if needed
    description = generate_with_fallback(image_path)
    print(description)
