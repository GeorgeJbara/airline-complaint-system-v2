from typing import TypedDict, Annotated, Optional, List
from datetime import datetime
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from .schemas import PassengerInfo
from .enums import Category, Sentiment, Priority, TicketStatus

def merge_passenger_info(existing: Optional[PassengerInfo], new: Optional[PassengerInfo]) -> Optional[PassengerInfo]:
    """Merge passenger info, preferring new non-null values to allow corrections"""
    if not existing:
        return new
    if not new:
        return existing
    
    # Start with existing data
    merged_dict = existing.model_dump()
    
    # Update with new non-null values
    # This allows corrections while preserving data not mentioned
    for key, value in new.model_dump().items():
        if value is not None:
            # New value provided - use it (allows corrections)
            merged_dict[key] = value
    
    return PassengerInfo(**merged_dict)

class ComplaintState(TypedDict):
    # Messages with built-in reducer
    messages: Annotated[list[AnyMessage], add_messages]
    
    # Core data
    original_complaint: str
    passenger_info: Annotated[Optional[PassengerInfo], merge_passenger_info]
    
    # Analysis results
    category: Optional[Category]
    sentiment: Optional[Sentiment]
    priority: Optional[Priority]
    
    # Ticket management
    ticket_id: Optional[str]
    assigned_team: Optional[str]
    sla_deadline: Optional[datetime]
    status: Optional[TicketStatus]
    
    # Control flow
    info_complete: bool
    missing_fields: List[str]
    awaiting_input: bool
    ticket_exists: bool  
    is_additional_info: bool 