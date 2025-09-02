#!/usr/bin/env python3
"""
Airline Complaint Processing System API
"""

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager
import logging
from datetime import datetime
import uuid
import io
import base64

from langchain_core.messages import HumanMessage
from src.agents import build_complaint_graph
from src.models import TicketStatus
from src.config import get_connection_string

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables
complaint_graph = None
active_sessions = {}
graph_image_base64 = None
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize resources on startup, cleanup on shutdown"""
    # Startup
    global complaint_graph, graph_image_base64
    try:
        logger.info("Initializing complaint processing graph...")
        complaint_graph = build_complaint_graph()
        
        # Generate graph visualization
        try:
            graph_png = complaint_graph.get_graph().draw_mermaid_png()
            graph_image_base64 = base64.b64encode(graph_png).decode('utf-8')
            logger.info("Graph visualization generated successfully")
        except Exception as e:
            logger.warning(f"Could not generate graph visualization: {e}")
            graph_image_base64 = None
        
        logger.info("Graph initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize graph: {e}")
        raise
    
    yield
    
    logger.info("Shutting down API...")

app = FastAPI(
    title="Airline Complaint Processing API",
    description="""
API for processing airline customer complaints using AI-powered agents.

## System Architecture

The system uses a graph-based workflow to process complaints through multiple stages:
- **Information Extraction**: Extracts passenger details from natural language
- **Completeness Checking**: Validates required information
- **Analysis**: Categorizes and prioritizes complaints
- **Team Assignment**: Routes to appropriate support teams
- **Ticket Creation**: Generates trackable support tickets
- **Ticket Updates**: Handles additional information for existing tickets

## Workflow

1. **Submit Complaint**: User sends initial complaint message
2. **Extract & Validate**: System extracts passenger info and checks completeness
3. **Request Missing Info**: If needed, asks for missing details
4. **Analyze & Prioritize**: AI categorizes complaint and sets priority
5. **Assign & Create**: Routes to team and creates trackable ticket
6. **Generate Response**: Sends confirmation with ticket reference

## Features

- Multi-turn conversation support
- Automatic information extraction
- Duplicate ticket prevention
- Session persistence
- Priority-based SLA assignment
""",
    version="1.0.0",
    lifespan=lifespan  # Use the lifespan context manager
)

# CORS Middleware - allows frontend apps to call our API from browsers
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic Models for request/response validation
class ComplaintRequest(BaseModel):
    """Unified request model for complaint processing"""
    message: str = Field(..., description="The complaint message", min_length=1)
    thread_id: Optional[str] = Field(None, description="Thread ID for continuing conversation. If not provided, starts new conversation")
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "I had a terrible experience on flight AA123. My luggage was lost!",
                "thread_id": "optional_session_id"
            }
        }

# Legacy models kept for backward compatibility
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

class TicketFullResponse(BaseModel):
    """Response model for full ticket details"""
    ticket_id: str
    passenger_name: Optional[str] = None
    passenger_email: Optional[str] = None
    passenger_phone: Optional[str] = None
    flight_number: Optional[str] = None
    booking_reference: Optional[str] = None
    travel_date: Optional[str] = None
    original_complaint: Optional[str] = None
    category: Optional[str] = None
    priority: Optional[str] = None
    sentiment: Optional[str] = None
    assigned_team: Optional[str] = None
    sla_deadline: Optional[datetime] = None
    status: str
    created_at: datetime
    updated_at: Optional[datetime] = None

class TicketsListResponse(BaseModel):
    """Response model for list of tickets"""
    tickets: List[TicketFullResponse]

class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    message: str
    timestamp: datetime

# API Endpoints
@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint - health check"""
    return HealthResponse(
        status="healthy",
        message="Airline Complaint Processing API is running",
        timestamp=datetime.now()
    )

@app.post("/api/v1/complaint/process", response_model=ComplaintResponse, 
          summary="Process Complaint (Unified)",
          description="Single endpoint for both starting and continuing complaints")
async def process_complaint(request: ComplaintRequest):
    """
    Unified endpoint for complaint processing.
    - If thread_id is provided: continues existing conversation
    - If thread_id is None/empty: starts new conversation
    """
    try:
        # Determine if this is a new or continuing conversation
        if request.thread_id:
            # Continue existing conversation
            thread_id = request.thread_id
            
            # Update session activity if it exists
            if thread_id in active_sessions:
                active_sessions[thread_id]["last_activity"] = datetime.now()
            
            # Create continuation state
            state = {
                "messages": [HumanMessage(content=request.message)]
            }
        else:
            # Start new conversation
            thread_id = f"session_{uuid.uuid4().hex[:8]}"
            
            # Create initial state
            state = {
                "messages": [HumanMessage(content=request.message)],
                "original_complaint": request.message,
                "info_complete": False,
                "missing_fields": [],
                "awaiting_input": False,
                "ticket_exists": False,
                "is_additional_info": False
            }
            
            # Store new session
            active_sessions[thread_id] = {
                "created_at": datetime.now(),
                "last_activity": datetime.now(),
                "ticket_id": None
            }
        
        # Process through graph
        config = {"configurable": {"thread_id": thread_id}}
        result = complaint_graph.invoke(state, config)
        
        # Update ticket ID if created
        if result.get('ticket_id') and thread_id in active_sessions:
            active_sessions[thread_id]["ticket_id"] = result['ticket_id']
        
        # Extract response message
        response_message = ""
        if result.get('messages'):
            response_message = result['messages'][-1].content
        
        # Get ticket_id from result or from active_sessions
        ticket_id = result.get('ticket_id')
        if not ticket_id and thread_id in active_sessions:
            ticket_id = active_sessions[thread_id].get('ticket_id')
        
        return ComplaintResponse(
            thread_id=thread_id,
            response=response_message,
            ticket_id=ticket_id,
            status="in_progress" if result.get('awaiting_input') else "completed",
            awaiting_input=result.get('awaiting_input', False),
            metadata={
                "category": str(result.get('category')) if result.get('category') else None,
                "priority": str(result.get('priority')) if result.get('priority') else None,
                "sentiment": str(result.get('sentiment')) if result.get('sentiment') else None
            }
        )
        
    except Exception as e:
        logger.error(f"Error processing complaint: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process complaint: {str(e)}"
        )

@app.get("/api/v1/graph/visualization", 
         summary="Get Graph Visualization",
         description="Returns the complaint processing workflow as a PNG image")
async def get_graph_visualization():
    """
    Get the graph visualization image
    
    Returns a PNG image showing the complaint processing workflow.
    This helps understand how complaints flow through the system.
    """
    if not complaint_graph:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Graph not initialized yet"
        )
    
    try:
        # Generate fresh graph image
        graph_png = complaint_graph.get_graph().draw_mermaid_png()
        return StreamingResponse(
            io.BytesIO(graph_png), 
            media_type="image/png",
            headers={"Content-Disposition": "inline; filename=graph.png"}
        )
    except Exception as e:
        logger.error(f"Error generating graph visualization: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate graph visualization"
        )

@app.post("/api/v1/complaint/start", response_model=ComplaintResponse, status_code=status.HTTP_201_CREATED)
async def start_complaint(request: ComplaintStartRequest):
    """Start a new complaint conversation"""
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
    """Continue an existing complaint conversation"""
    
    try:
        # Update session activity if it exists in memory (optional)
        if thread_id in active_sessions:
            active_sessions[thread_id]["last_activity"] = datetime.now()
        
        # Continue conversation
        continuation_state = {
            "messages": [HumanMessage(content=request.message)]
        }
        
        config = {"configurable": {"thread_id": thread_id}}
        result = complaint_graph.invoke(continuation_state, config)
        
        # Update stored ticket ID if created
        if result.get('ticket_id') and thread_id in active_sessions:
            active_sessions[thread_id]["ticket_id"] = result['ticket_id']
        
        # Extract response
        response_message = ""
        if result.get('messages'):
            response_message = result['messages'][-1].content
        
        # Get ticket_id from result or from active_sessions if available
        ticket_id = result.get('ticket_id')
        if not ticket_id and thread_id in active_sessions:
            ticket_id = active_sessions[thread_id].get('ticket_id')
        
        return ComplaintResponse(
            thread_id=thread_id,
            response=response_message,
            ticket_id=ticket_id,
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

@app.get("/api/v1/tickets", response_model=TicketsListResponse,
         summary="Get All Tickets",
         description="Fetch all tickets from database for table display")
async def get_all_tickets():
    """
    Get all tickets from the database for table display.
    Returns all tickets sorted by creation date (newest first).
    """
    import psycopg2
    from psycopg2.extras import RealDictCursor
    
    try:
        conn = psycopg2.connect(get_connection_string())
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            # Get all tickets sorted by newest first
            query = """
                SELECT 
                    ticket_id,
                    passenger_name,
                    passenger_email,
                    passenger_phone,
                    flight_number,
                    booking_reference,
                    travel_date,
                    original_complaint,
                    category,
                    priority,
                    sentiment,
                    assigned_team,
                    sla_deadline,
                    status,
                    created_at,
                    updated_at
                FROM tickets
                ORDER BY created_at DESC
            """
            
            cursor.execute(query)
            tickets_data = cursor.fetchall()
            
            # Convert to response models
            tickets = []
            for ticket in tickets_data:
                tickets.append(TicketFullResponse(
                    ticket_id=ticket['ticket_id'],
                    passenger_name=ticket.get('passenger_name'),
                    passenger_email=ticket.get('passenger_email'),
                    passenger_phone=ticket.get('passenger_phone'),
                    flight_number=ticket.get('flight_number'),
                    booking_reference=ticket.get('booking_reference'),
                    travel_date=ticket.get('travel_date'),
                    original_complaint=ticket.get('original_complaint'),
                    category=ticket.get('category'),
                    priority=ticket.get('priority'),
                    sentiment=ticket.get('sentiment'),
                    assigned_team=ticket.get('assigned_team'),
                    sla_deadline=ticket.get('sla_deadline'),
                    status=ticket.get('status', 'OPEN'),
                    created_at=ticket['created_at'],
                    updated_at=ticket.get('updated_at')
                ))
            
            return TicketsListResponse(tickets=tickets)
            
    except Exception as e:
        logger.error(f"Error fetching tickets: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch tickets: {str(e)}"
        )
    finally:
        if 'conn' in locals():
            conn.close()

@app.get("/api/v1/ticket/{ticket_id}", response_model=TicketFullResponse,
         summary="Get Single Ticket",
         description="Get detailed information about a specific ticket")
async def get_ticket_details(ticket_id: str):
    """Get full details of a specific ticket"""
    import psycopg2
    from psycopg2.extras import RealDictCursor
    
    try:
        conn = psycopg2.connect(get_connection_string())
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("""
                SELECT * FROM tickets WHERE ticket_id = %s
            """, (ticket_id,))
            
            ticket = cursor.fetchone()
            
            if not ticket:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Ticket {ticket_id} not found"
                )
            
            return TicketFullResponse(
                ticket_id=ticket['ticket_id'],
                passenger_name=ticket.get('passenger_name'),
                passenger_email=ticket.get('passenger_email'),
                passenger_phone=ticket.get('passenger_phone'),
                flight_number=ticket.get('flight_number'),
                booking_reference=ticket.get('booking_reference'),
                travel_date=ticket.get('travel_date'),
                original_complaint=ticket.get('original_complaint'),
                category=ticket.get('category'),
                priority=ticket.get('priority'),
                sentiment=ticket.get('sentiment'),
                assigned_team=ticket.get('assigned_team'),
                sla_deadline=ticket.get('sla_deadline'),
                status=ticket.get('status', 'OPEN'),
                created_at=ticket['created_at'],
                updated_at=ticket.get('updated_at')
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching ticket {ticket_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch ticket: {str(e)}"
        )
    finally:
        if 'conn' in locals():
            conn.close()

@app.get("/api/v1/sessions/current")
async def get_current_sessions():
    """Get list of currently active sessions (in memory - lost on restart)"""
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
        ],
        "note": "These are in-memory sessions only. For persistent conversations, use /api/v1/sessions/persistent"
    }

@app.get("/api/v1/sessions/persistent")
async def get_persistent_sessions():
    """Get list of all persistent conversations stored in PostgreSQL"""
    import psycopg2
    from psycopg2.extras import RealDictCursor
    
    try:
        conn = psycopg2.connect(get_connection_string())
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            # Get all conversations with their latest state
            cursor.execute("""
                SELECT 
                    thread_id,
                    COUNT(*) as checkpoint_count,
                    MAX(checkpoint_id) as latest_checkpoint_id,
                    MAX(CAST(checkpoint->>'ts' AS TIMESTAMP)) as last_updated
                FROM checkpoints
                GROUP BY thread_id
                ORDER BY MAX(CAST(checkpoint->>'ts' AS TIMESTAMP)) DESC
                LIMIT 100
            """)
            
            conversations = cursor.fetchall()
            
            # For each conversation, try to extract key info from latest checkpoint
            detailed_conversations = []
            for conv in conversations:
                cursor.execute("""
                    SELECT checkpoint
                    FROM checkpoints
                    WHERE thread_id = %s
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                """, (conv['thread_id'],))
                
                latest = cursor.fetchone()
                
                # Extract info from checkpoint
                passenger_name = None
                ticket_id = None
                priority = None
                
                if latest and 'checkpoint' in latest:
                    checkpoint_data = latest['checkpoint']
                    if 'channel_values' in checkpoint_data:
                        values = checkpoint_data['channel_values']
                        
                        # Get passenger info
                        if 'passenger_info' in values and values['passenger_info']:
                            passenger_name = values['passenger_info'].get('name')
                        
                        # Get ticket and priority
                        ticket_id = values.get('ticket_id')
                        priority = values.get('priority')
                
                detailed_conversations.append({
                    "thread_id": conv['thread_id'],
                    "checkpoint_count": conv['checkpoint_count'],
                    "last_updated": conv['last_updated'].isoformat() if conv['last_updated'] else None,
                    "passenger_name": passenger_name,
                    "ticket_id": ticket_id,
                    "priority": priority
                })
            
            return {
                "total_conversations": len(conversations),
                "conversations": detailed_conversations,
                "note": "These are persistent conversations stored in PostgreSQL"
            }
            
    except Exception as e:
        logger.error(f"Error fetching persistent sessions: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch persistent sessions: {str(e)}"
        )
    finally:
        if 'conn' in locals():
            conn.close()

@app.get("/api/v1/conversation/{thread_id}/checkpoints")
async def get_checkpoint_history(thread_id: str):
    """Get checkpoint history for a specific conversation thread"""
    import psycopg2
    from psycopg2.extras import RealDictCursor
    
    try:
        conn = psycopg2.connect(get_connection_string())
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            # Get all checkpoints for this thread
            cursor.execute("""
                SELECT 
                    checkpoint_id,
                    checkpoint,
                    metadata
                FROM checkpoints
                WHERE thread_id = %s
                ORDER BY checkpoint_id ASC
            """, (thread_id,))
            
            checkpoints = cursor.fetchall()
            
            if not checkpoints:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No conversation found with thread_id: {thread_id}"
                )
            
            # Process checkpoints to extract key information
            checkpoint_history = []
            for cp in checkpoints:
                checkpoint_data = cp['checkpoint']
                
                # Extract timestamp and node info
                timestamp = checkpoint_data.get('ts')
                channel_values = checkpoint_data.get('channel_values', {})
                
                # Get the last message if available
                messages = channel_values.get('messages', [])
                last_message = messages[-1]['content'] if messages else None
                
                checkpoint_history.append({
                    "checkpoint_id": cp['checkpoint_id'],
                    "timestamp": timestamp,
                    "message_count": len(messages),
                    "last_message": last_message[:200] if last_message else None,
                    "info_complete": channel_values.get('info_complete'),
                    "ticket_id": channel_values.get('ticket_id'),
                    "awaiting_input": channel_values.get('awaiting_input')
                })
            
            return {
                "thread_id": thread_id,
                "total_checkpoints": len(checkpoints),
                "checkpoints": checkpoint_history
            }
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching checkpoint history: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch checkpoint history: {str(e)}"
        )
    finally:
        if 'conn' in locals():
            conn.close()

@app.get("/api/v1/conversation/{thread_id}/history")
async def get_conversation_history(thread_id: str):
    """Get full conversation history including all messages and state"""
    import psycopg2
    from psycopg2.extras import RealDictCursor
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    
    try:
        conn = psycopg2.connect(get_connection_string())
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            # Get the latest checkpoint for this thread
            cursor.execute("""
                SELECT checkpoint
                FROM checkpoints
                WHERE thread_id = %s
                ORDER BY checkpoint_id DESC
                LIMIT 1
            """, (thread_id,))
            
            result = cursor.fetchone()
            
            if not result:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No conversation found with thread_id: {thread_id}"
                )
            
            checkpoint_data = result['checkpoint']
            channel_values = checkpoint_data.get('channel_values', {})
            
            # Get messages from checkpoint_writes table where they're actually stored
            cursor.execute("""
                SELECT blob, idx
                FROM checkpoint_writes
                WHERE thread_id = %s
                AND channel = 'messages'
                ORDER BY checkpoint_id DESC, idx ASC
            """, (thread_id,))
            
            message_writes = cursor.fetchall()
            
            # Deserialize messages - they're stored in msgpack format with JsonPlus encoding
            messages = []
            import msgpack
            
            for write in message_writes:
                if write['blob']:
                    try:
                        # Convert memoryview to bytes
                        blob_bytes = bytes(write['blob'])
                        
                        # Unpack the msgpack data
                        unpacked = msgpack.unpackb(blob_bytes, raw=False, strict_map_key=False)
                        
                        # The data is wrapped in a list with ExtType
                        if isinstance(unpacked, list) and len(unpacked) > 0:
                            # Get the ExtType data
                            ext_data = unpacked[0]
                            if hasattr(ext_data, 'data'):
                                # Deserialize the inner msgpack data
                                inner_data = msgpack.unpackb(ext_data.data, raw=False, strict_map_key=False)
                                
                                # Extract message details from the unpacked data
                                if isinstance(inner_data, list) and len(inner_data) >= 3:
                                    # Format: [module, class_name, data_dict]
                                    data_dict = inner_data[2] if len(inner_data) > 2 else {}
                                    
                                    if isinstance(data_dict, dict):
                                        content = data_dict.get('content', '')
                                        msg_type = data_dict.get('type', 'unknown')
                                        
                                        # Determine role based on type
                                        role = "human" if msg_type == "human" else "ai"
                                        
                                        if content:
                                            messages.append({
                                                "type": msg_type,
                                                "content": content,
                                                "role": role
                                            })
                    except Exception as e:
                        logger.warning(f"Could not deserialize message: {e}")
            
            # Extract passenger info
            passenger_info = channel_values.get('passenger_info', {})
            
            return {
                "thread_id": thread_id,
                "conversation": {
                    "messages": messages,
                    "total_messages": len(messages),
                    "passenger_info": passenger_info,
                    "ticket_id": channel_values.get('ticket_id'),
                    "category": channel_values.get('category'),
                    "priority": channel_values.get('priority'),
                    "sentiment": channel_values.get('sentiment'),
                    "assigned_team": channel_values.get('assigned_team'),
                    "status": {
                        "info_complete": channel_values.get('info_complete'),
                        "ticket_exists": channel_values.get('ticket_exists'),
                        "awaiting_input": channel_values.get('awaiting_input')
                    }
                },
                "timestamp": checkpoint_data.get('ts')
            }
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching conversation history: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch conversation history: {str(e)}"
        )
    finally:
        if 'conn' in locals():
            conn.close()

@app.delete("/api/v1/conversation/{thread_id}")
async def delete_conversation(thread_id: str):
    """Delete a specific conversation and all its checkpoints"""
    import psycopg2
    
    try:
        conn = psycopg2.connect(get_connection_string())
        with conn.cursor() as cursor:
            # Check if conversation exists
            cursor.execute("""
                SELECT COUNT(*) FROM checkpoints WHERE thread_id = %s
            """, (thread_id,))
            
            count = cursor.fetchone()[0]
            
            if count == 0:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No conversation found with thread_id: {thread_id}"
                )
            
            # Delete all checkpoints for this thread
            cursor.execute("""
                DELETE FROM checkpoints WHERE thread_id = %s
            """, (thread_id,))
            
            conn.commit()
            
            return {
                "message": f"Successfully deleted conversation {thread_id}",
                "checkpoints_deleted": count
            }
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting conversation: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete conversation: {str(e)}"
        )
    finally:
        if 'conn' in locals():
            conn.close()

@app.delete("/api/v1/checkpoints/cleanup")
async def cleanup_old_checkpoints(days_old: int = 30):
    """Delete checkpoints older than specified days"""
    import psycopg2
    from datetime import datetime, timedelta
    
    if days_old < 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="days_old must be at least 1"
        )
    
    try:
        conn = psycopg2.connect(get_connection_string())
        with conn.cursor() as cursor:
            # Calculate cutoff date
            cutoff_date = datetime.now() - timedelta(days=days_old)
            
            # Count checkpoints to be deleted
            cursor.execute("""
                SELECT COUNT(*) FROM checkpoints 
                WHERE CAST(checkpoint->>'ts' AS TIMESTAMP) < %s
            """, (cutoff_date,))
            
            count = cursor.fetchone()[0]
            
            if count == 0:
                return {
                    "message": f"No checkpoints older than {days_old} days found",
                    "checkpoints_deleted": 0
                }
            
            # Delete old checkpoints
            cursor.execute("""
                DELETE FROM checkpoints 
                WHERE CAST(checkpoint->>'ts' AS TIMESTAMP) < %s
            """, (cutoff_date,))
            
            conn.commit()
            
            return {
                "message": f"Successfully deleted checkpoints older than {days_old} days",
                "checkpoints_deleted": count,
                "cutoff_date": cutoff_date.isoformat()
            }
            
    except Exception as e:
        logger.error(f"Error cleaning up checkpoints: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to cleanup checkpoints: {str(e)}"
        )
    finally:
        if 'conn' in locals():
            conn.close()


# Error Handlers

@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={
            "error": "Not Found",
            "message": "The requested resource does not exist",
            "path": str(request.url)
        }
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred. Please try again later."
        }
    )

if __name__ == "__main__":
    import uvicorn
    
    # Run the server
    uvicorn.run(
        "api:app",        # Changed to string format for reload to work
        host="0.0.0.0",   # Listen on all network interfaces
        port=8000,        # Port number
        reload=True       # Auto-reload on code changes (dev only)
    )