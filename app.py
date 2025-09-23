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
load_dotenv(override=True)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file.")

genai.configure(api_key=GEMINI_API_KEY)

# gemini-2.0-flash-preview-image-generation
# config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"])
MODEL_ID = "gemini-2.0-flash-preview-image-generation"
model = genai.GenerativeModel(MODEL_ID)

# --- FastAPI App ---
app = FastAPI(
    title="Gemini Image Generation Chat API",
    description="An API to generate and edit images conversationally using Gemini."
)

chat_sessions = {}

# --- Pydantic Models for Request Bodies ---
class GenerateRequest(BaseModel):
    session_id: str
    prompt: str

# --- Helper Function to Save Image (MODIFIED) ---
def save_image_from_response(response, session_id: str) -> str | None:
    """
    Extracts image data from a Gemini response and saves it to a file.
    Saves images in a structured path: generated_images/{session_id}/image_{n}.png
    """
    # Define the session-specific output directory
    session_output_dir = os.path.join("generated_images", session_id)
    
    # Create the directory if it doesn't exist
    os.makedirs(session_output_dir, exist_ok=True)

    for chunk in response:
        for part in chunk.parts:
            if part.file_data:
                # We found image data
                content_type = part.file_data.mime_type
                if "image" not in content_type:
                    continue # Skip non-image file data

                # Determine the next image number by counting existing files
                try:
                    existing_files = len(os.listdir(session_output_dir))
                    image_number = existing_files + 1
                except FileNotFoundError:
                    image_number = 1

                # Create the new sequential filename
                file_extension = content_type.split("/")[-1]
                file_name = f"image_{image_number}.{file_extension}"
                file_path = os.path.join(session_output_dir, file_name)

                # Convert bytes to an image and save
                image_bytes = part.file_data.data
                image = Image.open(io.BytesIO(image_bytes))
                image.save(file_path)
                print(f"Image saved to: {file_path}")
                return file_path
    return None

# --- API Endpoints ---

@app.get("/start-chat", summary="Start a New Image Generation Chat")
async def start_chat():
    """
    Creates a new, empty chat session for image generation.
    Returns a unique session_id that you must use for subsequent requests.
    """
    session_id = str(uuid.uuid4())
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

    chat = chat_sessions.get(session_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Session ID not found. Please start a new chat.")

    try:
        print(f"Sending prompt to session {session_id}: '{prompt}'")
        response = chat.send_message(prompt, stream=True)
        image_path = save_image_from_response(response, session_id)

        if image_path:
            return FileResponse(image_path)
        else:
            text_response = "".join(chunk.text for chunk in response if hasattr(chunk, 'text'))
            raise HTTPException(
                status_code=400,
                detail=f"Model did not generate an image. Response: {text_response or 'No text response.'}"
            )
    except Exception as e:
        print(f"An error occurred: {e}")
        raise HTTPException(status_code=500, detail=str(e))