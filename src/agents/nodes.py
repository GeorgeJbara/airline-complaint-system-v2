import uuid
import logging
from datetime import datetime, timedelta
from typing import Literal
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from ..models import (
    ComplaintState, PassengerInfo, ComplaintAnalysis,
    Priority, TicketStatus
)
from ..config import EXTRACTION_PROMPT, ANALYSIS_PROMPT, OPENAI_MODEL, MODEL_TEMPERATURE
from ..services import DatabaseManager

logger = logging.getLogger(__name__)

# Initialize LLM
llm = ChatOpenAI(model=OPENAI_MODEL, temperature=MODEL_TEMPERATURE)

def extract_info(state: ComplaintState) -> ComplaintState:
    """Extract passenger information from messages"""
    # Get the latest human message
    last_message = state['messages'][-1].content if state['messages'] else ""
    
    structured_llm = llm.with_structured_output(PassengerInfo)
    extracted = structured_llm.invoke([
        SystemMessage(content=EXTRACTION_PROMPT),
        HumanMessage(content=f"Extract info from: {last_message}")
    ])
    
    return {
        "passenger_info": extracted,
        "original_complaint": last_message if not state.get('original_complaint') else state['original_complaint']
    }

def check_completeness(state: ComplaintState) -> ComplaintState:
    """Check if we have enough information using RULE-BASED logic (no AI)"""
    p_info = state.get('passenger_info')
    
    # Rule-based validation
    missing = []
    
    # Rule 1: Must have a name
    if not p_info or not p_info.name:
        missing.append("your name")
    
    # Rule 2: Must have at least one contact method
    if not p_info or (not p_info.email and not p_info.phone):
        missing.append("contact information (email or phone)")
    
    # Rule 3: Must have some flight identification
    if not p_info or (not p_info.flight_number and not p_info.booking_reference):
        missing.append("flight number or booking reference")
    
    # Check if complete
    is_complete = len(missing) == 0
    
    # Generate follow-up message if needed
    if not is_complete:
        if len(missing) == 1:
            message = f"To process your complaint, I'll need {missing[0]}. Could you please provide this?"
        elif len(missing) == 2:
            message = f"To process your complaint, I'll need {missing[0]} and {missing[1]}. Could you please provide these details?"
        else:
            items_list = ", ".join(missing[:-1]) + f", and {missing[-1]}"
            message = f"To process your complaint, I'll need the following:\\n\\n• {items_list}\\n\\nCould you please provide these details?"
    else:
        message = None
    
    return {
        "info_complete": is_complete,
        "missing_fields": missing,
        "awaiting_input": not is_complete,
        "messages": [AIMessage(content=message)] if message else []
    }

def analyze_complaint(state: ComplaintState) -> ComplaintState:
    """Analyze complaint for categorization and priority"""
    complaint_text = state['original_complaint']
    
    structured_llm = llm.with_structured_output(ComplaintAnalysis)
    analysis = structured_llm.invoke([
        SystemMessage(content=ANALYSIS_PROMPT),
        HumanMessage(content=complaint_text)
    ])
    
    return {
        "category": analysis.category,
        "sentiment": analysis.sentiment,
        "priority": analysis.priority
    }

def assign_team(state: ComplaintState) -> ComplaintState:
    """Assign team based on priority and set SLA"""
    priority = state['priority']
    
    team_assignment = {
        Priority.CRITICAL: ("Emergency Response", timedelta(hours=2)),
        Priority.HIGH: ("Priority Support", timedelta(hours=6)),
        Priority.MEDIUM: ("Customer Service", timedelta(hours=24)),
        Priority.LOW: ("General Support", timedelta(hours=72))
    }
    
    team, sla_duration = team_assignment.get(priority, ("Customer Service", timedelta(hours=24)))
    
    return {
        "assigned_team": team,
        "sla_deadline": datetime.now() + sla_duration
    }

def create_ticket(state: ComplaintState, db_manager: DatabaseManager) -> ComplaintState:
    """Create ticket and save to database"""
    ticket_id = f"TCK-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    
    update = {
        "ticket_id": ticket_id,
        "status": TicketStatus.OPEN
    }
    
    # Save to database
    state_with_ticket = {**state, **update}
    db_success = db_manager.save_ticket(state_with_ticket)
    
    if db_success:
        logger.info(f"Ticket {ticket_id} created and saved to database")
    else:
        logger.warning(f"Ticket {ticket_id} created but database save failed")
    
    return update

def generate_response(state: ComplaintState) -> ComplaintState:
    """Generate customer response"""
    p_info = state.get('passenger_info')
    greeting = f"Dear {p_info.name}," if p_info and p_info.name else "Dear Valued Customer,"
    
    response = f"""{greeting}

Thank you for contacting us. Your complaint has been registered.

**Ticket Reference:** {state['ticket_id']}
**Priority:** {state['priority']}
**Assigned to:** {state['assigned_team']}

We will respond within our service level agreement timeframe.
You may reference this ticket number for any follow-up inquiries.

Best regards,
Customer Service Team"""
    
    return {
        "messages": [AIMessage(content=response)],
        "awaiting_input": False
    }

def request_missing_info(state: ComplaintState) -> ComplaintState:
    """Request missing information from user"""
    missing = state.get('missing_fields', [])
    
    if not missing:
        question = "Please provide your contact information and flight details."
    else:
        fields_text = ", ".join(missing)
        question = f"To process your complaint, we need the following information: {fields_text}. Could you please provide these details?"
    
    return {
        "messages": [AIMessage(content=question)],
        "awaiting_input": True
    }

def check_ticket_status(state: ComplaintState) -> ComplaintState:
    """Check if ticket already exists in current session"""
    has_ticket = state.get('ticket_id') is not None
    
    # If we have a ticket and received new input, it's additional info
    is_additional = has_ticket and len(state.get('messages', [])) > 0
    
    return {
        "ticket_exists": has_ticket,
        "is_additional_info": is_additional
    }

def update_ticket(state: ComplaintState, db_manager: DatabaseManager) -> ComplaintState:
    """Update existing ticket with additional information"""
    ticket_id = state.get('ticket_id')
    
    if not ticket_id:
        logger.warning("No ticket ID found for update")
        return {}
    
    # Save updated info to database
    db_success = db_manager.save_ticket(state)
    
    if db_success:
        logger.info(f"Ticket {ticket_id} updated successfully")
    else:
        logger.warning(f"Failed to update ticket {ticket_id} in database")
    
    # Generate update confirmation
    p_info = state.get('passenger_info')
    greeting = f"Dear {p_info.name}," if p_info and p_info.name else "Dear Valued Customer,"
    
    response = f"""{greeting}

Thank you for providing additional information. Your ticket has been updated.

**Ticket Reference:** {ticket_id}
**Status:** Information Updated

Your additional details have been added to your complaint record.

Best regards,
Customer Service Team"""
    
    return {
        "messages": [AIMessage(content=response)],
        "awaiting_input": False
    }

def route_completeness(state: ComplaintState) -> Literal["analyze", "request_info"]:
    """Route based on information completeness"""
    return "analyze" if state['info_complete'] else "request_info"

def route_after_extraction(state: ComplaintState) -> Literal["check_ticket", "check_complete"]:
    """Route to check if ticket exists or proceed normally"""
    # If we already have a ticket, check if this is additional info
    if state.get('ticket_id'):
        return "check_ticket"
    return "check_complete"

def route_ticket_flow(state: ComplaintState) -> Literal["update_ticket", "check_complete", "acknowledge"]:
    """Route based on whether ticket exists and if this is additional info"""
    if state.get('ticket_exists') and state.get('is_additional_info'):
        return "update_ticket"
    elif state.get('ticket_exists') and not state.get('is_additional_info'):
        return "acknowledge"  # Just acknowledge if no new info
    else:
        return "check_complete"  # Normal flow for new complaints

def acknowledge_input(state: ComplaintState) -> ComplaintState:
    """Acknowledge user input when ticket already exists but no new info provided"""
    ticket_id = state.get('ticket_id')
    
    response = f"""Your ticket {ticket_id} is already being processed. 
If you have additional information to add, please provide it now.
Otherwise, we will continue processing your existing complaint."""
    
    return {
        "messages": [AIMessage(content=response)],
        "awaiting_input": True
    }