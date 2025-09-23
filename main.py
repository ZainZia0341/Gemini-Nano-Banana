import uvicorn
# Assuming your FastAPI application instance is named 'app'
# and is located in a file named 'app.py'
# You would import it here, but since the user is using uvicorn.run(),
# we just need to specify the path as a string.

def main():
    """
    This function can contain other setup or utility code if needed.
    """
    print("Hello from gemini-nano-banana!")


if __name__ == "__main__":
    # This block of code will only run when the script is executed directly.
    main()
    
    # Run the FastAPI application using uvicorn.
    # The first argument "app:app" specifies the path to your FastAPI application.
    # "app" is the module name (from app.py), and the second "app" is the 
    # FastAPI instance variable name within that module.
    # We set reload=True to enable hot reloading for development.
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
