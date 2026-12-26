
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from app.services.rag_pipeline import RAGPipeline
from app.schemas.chat import ChatRequest, ChatResponse


# --------------------------------------------------
# 1. Application lifecycle
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Starting FinBase backend...")

    # Initialize the RAG pipeline only once
    app.state.rag_pipeline = RAGPipeline()

    print("FinBase backend is ready!")

    yield

    print("Shutting down FinBase backend...")


# --------------------------------------------------
# 2. Create FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="FinBase Customer Support Assistant",
    description="RAG-powered financial customer support API",
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# 3. Configure CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------------------------
# 4. Root endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to FinBase Customer Support Assistant",
        "status": "running"
    }


# --------------------------------------------------
# 5. Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "FinBase RAG API"
    }


# --------------------------------------------------
# 6. Chat endpoint
# --------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    http_request: Request
):

    try:

        rag_pipeline = http_request.app.state.rag_pipeline

        result = rag_pipeline.ask(
            query=request.question,
            retrieval_k=15,
            final_k=5
        )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        print("Chat API error:", str(error))

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing your question."
        )
