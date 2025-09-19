import os
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import google.generativeai as genai
from PIL import Image
import io

# --- Configuration ---
# Load environment variables from a .env file
load_dotenv(reload=True)

# Get your Gemini API key from the environment
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file.")

# Configure the Gemini client
genai.configure(api_key=GEMINI_API_KEY)

# Use the model that supports native image generation in a chat format
# Note: The exact model ID might change. Check the Google AI documentation for the latest.
MODEL_ID = "gemini-2.5-flash-torch-24k" # Or another suitable model with image generation

# Create the Generative Model instance
model = genai.GenerativeModel(MODEL_ID)

# --- FastAPI App ---
app = FastAPI(
    title="Gemini Image Generation Chat API",
    description="An API to generate and edit images conversationally using Gemini."
)

# This dictionary will store our active chat sessions in memory
# Key: session_id (str), Value: chat object
chat_sessions = {}

# --- Pydantic Models for Request Bodies ---
class GenerateRequest(BaseModel):
    session_id: str
    prompt: str

# --- Helper Function to Save Image ---
def save_image_from_response(response, session_id: str) -> str | None:
    """Extracts image data from a Gemini response and saves it to a file."""
    # Ensure a directory exists to store images
    output_dir = "generated_images"
    os.makedirs(output_dir, exist_ok=True)

    for chunk in response:
        for part in chunk.parts:
            if part.file_data:
                # We found image data
                content_type = part.file_data.mime_type
                if "image" not in content_type:
                    continue # Skip non-image file data

                # Create a unique filename
                file_extension = content_type.split("/")[-1]
                file_name = f"{session_id}_{uuid.uuid4()}.{file_extension}"
                file_path = os.path.join(output_dir, file_name)

                # Convert bytes to an image and save
                image_bytes = part.file_data.data
                image = Image.open(io.BytesIO(image_bytes))
                image.save(file_path)
                print(f"Image saved to: {file_path}")
                return file_path
    return None

# --- API Endpoints ---

@app.post("/start-chat", summary="Start a New Image Generation Chat")
async def start_chat():
    """
    Creates a new, empty chat session for image generation.
    Returns a unique session_id that you must use for subsequent requests.
    """
    session_id = str(uuid.uuid4())
    # Create a new chat session using the model's chat factory
    chat = model.start_chat()
    chat_sessions[session_id] = chat
    print(f"New chat session started: {session_id}")
    return {"session_id": session_id, "message": "New chat session created successfully."}


@app.post("/generate-image", summary="Generate or Edit an Image in a Session")
async def generate_image(request: GenerateRequest):
    """
    Takes a session_id and a prompt.
    Generates an initial image or edits a previous one based on the prompt.
    Returns the generated image as a file.
    """
    session_id = request.session_id
    prompt = request.prompt

    # Retrieve the correct chat session
    chat = chat_sessions.get(session_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Session ID not found. Please start a new chat.")

    try:
        print(f"Sending prompt to session {session_id}: '{prompt}'")
        # Send the prompt and stream the response
        response = chat.send_message(prompt, stream=True)

        # Process the response to find and save the image
        image_path = save_image_from_response(response, session_id)

        if image_path:
            # Return the saved image file
            return FileResponse(image_path)
        else:
            # Check for text response if no image was generated
            text_response = "".join(chunk.text for chunk in response if hasattr(chunk, 'text'))
            raise HTTPException(
                status_code=400,
                detail=f"Model did not generate an image. Response: {text_response or 'No text response.'}"
            )

    except Exception as e:
        print(f"An error occurred: {e}")
        raise HTTPException(status_code=500, detail=str(e))