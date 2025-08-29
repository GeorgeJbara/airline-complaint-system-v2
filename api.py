#!/usr/bin/env python3
"""
FastAPI wrapper for Airline Complaint Processing System
This creates REST API endpoints that frontend developers can call
"""

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager
import logging
from datetime import datetime
import uuid

# Import our existing code
from langchain_core.messages import HumanMessage
from src.agents import build_complaint_graph
from src.models import TicketStatus

# ============================================
# LEARNING POINT: Setting up logging
# This helps us debug issues in production
# ============================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================
# LEARNING POINT: Global variables
# We store the graph and active sessions in memory
# In production, use Redis or a database
# ============================================
complaint_graph = None
active_sessions = {}  # Store thread states

# ============================================
# LEARNING POINT: Lifespan context manager (modern approach)
# This replaces the deprecated @app.on_event("startup")
# ============================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize resources on startup, cleanup on shutdown"""
    # Startup
    global complaint_graph
    try:
        logger.info("Initializing complaint processing graph...")
        complaint_graph = build_complaint_graph()
        logger.info("Graph initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize graph: {e}")
        raise
    
    yield  # Server runs
    
    # Shutdown (cleanup if needed)
    logger.info("Shutting down API...")

# ============================================
# LEARNING POINT: Create FastAPI instance with lifespan
# This is our main application object
# ============================================
app = FastAPI(
    title="Airline Complaint Processing API",
    description="API for processing airline customer complaints using AI",
    version="1.0.0",
    lifespan=lifespan  # Use the lifespan context manager
)

# ============================================
# LEARNING POINT: CORS Middleware
# This allows frontend apps to call our API from browsers
# Without this, browsers block the requests
# ============================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# LEARNING POINT: Pydantic Models
# These define what data we expect to receive and send
# FastAPI uses these for validation and documentation
# ============================================

class ComplaintStartRequest(BaseModel):
    """Request model for starting a new complaint"""
    message: str = Field(..., description="The initial complaint message", min_length=1)
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "I had a terrible experience on flight AA123. My luggage was lost!"
            }
        }

class ComplaintContinueRequest(BaseModel):
    """Request model for continuing an existing complaint conversation"""
    message: str = Field(..., description="The follow-up message", min_length=1)
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "My name is John Smith, email is john@example.com"
            }
        }

class ComplaintResponse(BaseModel):
    """Response model for complaint operations"""
    thread_id: str = Field(..., description="Unique conversation thread ID")
    response: str = Field(..., description="System response message")
    ticket_id: Optional[str] = Field(None, description="Ticket ID if created")
    status: str = Field(..., description="Current status of the conversation")
    awaiting_input: bool = Field(..., description="Whether system is waiting for more input")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional information")

class TicketStatusResponse(BaseModel):
    """Response model for ticket status queries"""
    ticket_id: str
    status: str
    created_at: Optional[datetime] = None
    priority: Optional[str] = None
    assigned_team: Optional[str] = None
    passenger_name: Optional[str] = None

class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    message: str
    timestamp: datetime

# ============================================
# LEARNING POINT: API Endpoints
# These are the functions that handle HTTP requests
# ============================================

@app.get("/", response_model=HealthResponse)
async def root():
    """
    Root endpoint - health check
    
    LEARNING POINT: This is useful for:
    - Checking if the API is running
    - Load balancers to verify health
    - Monitoring tools to track uptime
    """
    return HealthResponse(
        status="healthy",
        message="Airline Complaint Processing API is running",
        timestamp=datetime.now()
    )

@app.post("/api/v1/complaint/start", response_model=ComplaintResponse, status_code=status.HTTP_201_CREATED)
async def start_complaint(request: ComplaintStartRequest):
    """
    Start a new complaint conversation
    
    LEARNING POINT: POST endpoint for creating resources
    - Accepts JSON body with complaint message
    - Creates new thread ID
    - Returns initial response
    """
    try:
        # Generate unique thread ID
        thread_id = f"session_{uuid.uuid4().hex[:8]}"
        
        # Create initial state
        initial_state = {
            "messages": [HumanMessage(content=request.message)],
            "original_complaint": request.message,
            "info_complete": False,
            "missing_fields": [],
            "awaiting_input": False,
            "ticket_exists": False,
            "is_additional_info": False
        }
        
        # Process through graph
        config = {"configurable": {"thread_id": thread_id}}
        result = complaint_graph.invoke(initial_state, config)
        
        # Store session for continuation
        active_sessions[thread_id] = {
            "created_at": datetime.now(),
            "last_activity": datetime.now(),
            "ticket_id": result.get('ticket_id')
        }
        
        # Extract response message
        response_message = ""
        if result.get('messages'):
            response_message = result['messages'][-1].content
        
        return ComplaintResponse(
            thread_id=thread_id,
            response=response_message,
            ticket_id=result.get('ticket_id'),
            status="in_progress" if result.get('awaiting_input') else "completed",
            awaiting_input=result.get('awaiting_input', False),
            metadata={
                "category": str(result.get('category')) if result.get('category') else None,
                "priority": str(result.get('priority')) if result.get('priority') else None,
                "sentiment": str(result.get('sentiment')) if result.get('sentiment') else None
            }
        )
        
    except Exception as e:
        logger.error(f"Error starting complaint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process complaint: {str(e)}"
        )

@app.post("/api/v1/complaint/continue/{thread_id}", response_model=ComplaintResponse)
async def continue_complaint(thread_id: str, request: ComplaintContinueRequest):
    """
    Continue an existing complaint conversation
    
    LEARNING POINT: URL parameters and request body
    - {thread_id} comes from the URL path
    - request body contains the message
    """
    # Check if session exists
    if thread_id not in active_sessions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Thread {thread_id} not found. Please start a new complaint."
        )
    
    try:
        # Update session activity
        active_sessions[thread_id]["last_activity"] = datetime.now()
        
        # Continue conversation
        continuation_state = {
            "messages": [HumanMessage(content=request.message)]
        }
        
        config = {"configurable": {"thread_id": thread_id}}
        result = complaint_graph.invoke(continuation_state, config)
        
        # Update stored ticket ID if created
        if result.get('ticket_id'):
            active_sessions[thread_id]["ticket_id"] = result['ticket_id']
        
        # Extract response
        response_message = ""
        if result.get('messages'):
            response_message = result['messages'][-1].content
        
        return ComplaintResponse(
            thread_id=thread_id,
            response=response_message,
            ticket_id=result.get('ticket_id') or active_sessions[thread_id].get('ticket_id'),
            status="in_progress" if result.get('awaiting_input') else "completed",
            awaiting_input=result.get('awaiting_input', False),
            metadata={
                "category": str(result.get('category')) if result.get('category') else None,
                "priority": str(result.get('priority')) if result.get('priority') else None
            }
        )
        
    except Exception as e:
        logger.error(f"Error continuing complaint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to continue conversation: {str(e)}"
        )

@app.get("/api/v1/ticket/{ticket_id}", response_model=TicketStatusResponse)
async def get_ticket_status(ticket_id: str):
    """
    Get status of a specific ticket
    
    LEARNING POINT: GET endpoint with path parameter
    - Used for retrieving specific resources
    - ticket_id comes from the URL
    """
    # In a real app, query database
    # For now, return mock data
    return TicketStatusResponse(
        ticket_id=ticket_id,
        status="in_progress",
        created_at=datetime.now(),
        priority="MEDIUM",
        assigned_team="Customer Service",
        passenger_name="John Smith"
    )

@app.get("/api/v1/sessions/active")
async def get_active_sessions():
    """
    Get list of active sessions (for debugging/admin)
    
    LEARNING POINT: Admin endpoints
    - Useful for monitoring
    - Should be protected in production
    """
    return {
        "total_sessions": len(active_sessions),
        "sessions": [
            {
                "thread_id": tid,
                "created_at": data["created_at"],
                "last_activity": data["last_activity"],
                "ticket_id": data.get("ticket_id")
            }
            for tid, data in active_sessions.items()
        ]
    }

# ============================================
# LEARNING POINT: Error Handlers
# Custom error responses for better UX
# ============================================
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return {
        "error": "Not Found",
        "message": "The requested resource does not exist",
        "path": str(request.url)
    }

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return {
        "error": "Internal Server Error",
        "message": "An unexpected error occurred. Please try again later."
    }

# ============================================
# LEARNING POINT: Running the server
# This allows running with: python api.py
# ============================================
if __name__ == "__main__":
    import uvicorn
    
    # Run the server
    uvicorn.run(
        "api:app",        # Changed to string format for reload to work
        host="0.0.0.0",   # Listen on all network interfaces
        port=8000,        # Port number
        reload=True       # Auto-reload on code changes (dev only)
    )