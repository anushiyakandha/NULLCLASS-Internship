Multi-Modal Chatbot (Gemini + Simulated Image Generation)

Overview:
This project implements a multi-modal chatbot that can:

Understand and respond to text inputs (simulated Palm via Gemini API)

Analyze uploaded images and provide textual descriptions (Gemini multimodal)

Simulate image generation based on user prompts (free-tier, placeholder output)

Note: Actual image generation requires Google Imagen API or other paid solutions. This implementation uses a simulation to demonstrate functionality without paid API access.

Features:

Text Chat:

Users can enter text queries.

Responses are generated via Gemini API simulating PaLM capabilities.

Handles contextual and meaningful conversational replies.

Image Analysis:

Users can upload images in PNG, JPG, or JPEG formats.

Gemini multimodal API analyzes the image and provides a textual description.

Users can optionally provide prompts to guide analysis.

Image Generation (Simulated):

Users can enter text describing the desired image.

Outputs a text placeholder indicating the image would be generated in a full implementation.

Clearly communicates that real image generation is not available in free Gemini API.

Installation:

Clone the repository:
git clone 
cd multimodal_chatbot

Create a virtual environment (optional but recommended):
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

Install dependencies:
pip install -r requirements.txt

Add your API key in .env file:
GENAI_API_KEY=YOUR_GEMINI_API_KEY

Usage:

Run the app with Streamlit:
streamlit run app.py

Select mode:

Text Chat (Palm)

Image Analysis (Gemini)

Generate Image (Simulated)

Interact with the chatbot via the UI.

For image analysis, upload an image and optionally provide a prompt.

For simulated image generation, enter a description, and the app will return a placeholder text.

Folder Structure:

multimodal_chatbot/
??? app.py                  # Main chatbot application
??? requirements.txt        # Python dependencies
??? .env                    # API keys (not included in repo)
??? README.md               # Project documentation
??? assets/                 # Optional images for demo or testing

Notes:

Image Generation: Currently simulated due to free-tier API limitations. Actual generation requires paid Imagen or other services.

Multi-language support: Can be integrated in the future for task 3 of NullClass internship.

Dependencies: Make sure streamlit, Pillow, requests, and google-generativeai are installed.

Acknowledgements:

Google Gemini API for text and image analysis capabilities

Streamlit for interactive web interface

NullClass Internship Task 2 for project guidelines
