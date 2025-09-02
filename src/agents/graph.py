import logging
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg_pool import ConnectionPool
from ..models import ComplaintState
from ..services import DatabaseManager
from ..config import get_connection_string
from .nodes import (
    extract_info, check_completeness, request_missing_info,
    analyze_complaint, assign_team, create_ticket, 
    generate_response, route_completeness, check_ticket_status,
    update_ticket, route_after_extraction, route_ticket_flow
)

logger = logging.getLogger(__name__)

def build_complaint_graph():
    """Build the complaint processing graph with persistent memory"""
    
    # Initialize database manager
    db_manager = DatabaseManager(get_connection_string())
    
    # Initialize PostgreSQL checkpointer for persistent memory
    connection_string = get_connection_string()
    
    # Create connection pool for better performance
    pool = ConnectionPool(
        connection_string,
        max_size=20,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
        }
    )
    
    # Create PostgreSQL checkpointer with JsonPlusSerializer for proper message handling
    checkpointer = PostgresSaver(pool, serde=JsonPlusSerializer())
    
    # Setup the checkpoint tables if they don't exist
    checkpointer.setup()
    
    logger.info("PostgreSQL checkpointer initialized for persistent memory")
    
    # Initialize graph with state schema
    graph = StateGraph(ComplaintState)
    
    # Add nodes
    graph.add_node("extract", extract_info)
    graph.add_node("check_ticket", check_ticket_status)
    graph.add_node("check_complete", check_completeness)
    graph.add_node("request_info", request_missing_info)
    graph.add_node("analyze", analyze_complaint)
    graph.add_node("assign", assign_team)
    graph.add_node("create_ticket", lambda state: create_ticket(state, db_manager))
    graph.add_node("update_ticket", lambda state: update_ticket(state, db_manager))
    graph.add_node("respond", generate_response)
    
    # Define flow
    graph.add_edge(START, "extract")
    
    # After extraction, check if ticket exists
    graph.add_conditional_edges(
        "extract",
        route_after_extraction,
        {
            "check_ticket": "check_ticket",
            "check_complete": "check_complete"
        }
    )
    
    # Route based on ticket status
    graph.add_conditional_edges(
        "check_ticket",
        route_ticket_flow,
        {
            "update_ticket": "update_ticket",
            "check_complete": "check_complete"
        }
    )
    
    # Conditional routing based on completeness
    graph.add_conditional_edges(
        "check_complete",
        route_completeness,
        {
            "analyze": "analyze",
            "request_info": "request_info"
        }
    )
    
    # Request info leads to END (wait for human input)
    graph.add_edge("request_info", END)
    graph.add_edge("update_ticket", END)
    
    # Main processing flow
    graph.add_edge("analyze", "assign")
    graph.add_edge("assign", "create_ticket")
    graph.add_edge("create_ticket", "respond")
    graph.add_edge("respond", END)
    
    # Compile with PostgreSQL checkpointer for persistent conversation memory
    return graph.compile(checkpointer=checkpointer)