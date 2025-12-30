from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from interjob_bot import InterJobBot

app = FastAPI(title="InterJob Enterprise Bot API", version="1.0.0")

# Allow all origins for now; tighten in production if needed
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    answer: str


# Single global bot instance so model and vector store load only once
bot = InterJobBot()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Simple non-streaming chat endpoint for the RAG bot."""
    answer = bot.query(req.query)
    return {"answer": answer}
