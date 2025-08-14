# Multilingual Multi-Modal Chatbot (Gemini Only)

## Overview
This project is a multilingual, multimodal chatbot built with Streamlit and Google Gemini API.  
It supports text chat in 100+ languages, automatic language detection, culturally appropriate responses, image analysis, and simulated image generation.

## Features
- **Text Chat**: Multilingual conversation with automatic language detection.
- **Image Analysis**: Upload an image and get detailed descriptions in the language of your prompt.
- **Simulated Image Generation**: Enter a description and simulate image creation (Gemini free tier limitation).
- **Culturally Aware**: Responses adapt to the tone and style of the user’s language.
- **Seamless Language Switching**: Converse in multiple languages without changing settings.

## Requirements
- Python 3.8+
- Google Gemini API key
- Dependencies:  
  ```bash
  pip install streamlit pillow google-generativeai python-dotenv