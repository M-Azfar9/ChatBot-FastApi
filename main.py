from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from pydantic import BaseModel
import os
import json

# Load environment variables
load_dotenv()

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (CSS/JS)
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Templates folder
templates = Jinja2Templates(directory="app/templates")

# Initialize chatbot with streaming enabled
chatbot = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=1.4, streaming=True)

# Pydantic model for request body
class ChatMessage(BaseModel):
    message: str

# Home page (HTML)
@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# API endpoint for chat messages with streaming
@app.post("/chat")
async def chat(chat_message: ChatMessage):
    async def generate():
        try:
            # Stream the response from the chatbot
            async for chunk in chatbot.astream(chat_message.message):
                if chunk.content:
                    # Send each chunk as JSON
                    data = json.dumps({"content": chunk.content, "status": "streaming"})
                    yield f"data: {data}\n\n"
            
            # Send completion signal
            yield f"data: {json.dumps({'status': 'complete'})}\n\n"
            
        except Exception as e:
            error_data = json.dumps({"status": "error", "message": str(e)})
            yield f"data: {error_data}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")