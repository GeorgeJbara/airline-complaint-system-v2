#!/usr/bin/env python3
"""
Airline Complaint Processing System
Main entry point for the application
"""

import logging
from langchain_core.messages import HumanMessage
from src.agents import build_complaint_graph

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def process_complaint(graph, complaint_text: str, thread_id: str = "default", is_continuation: bool = False):
    """
    Process a customer complaint through the system
    
    Args:
        graph: The compiled complaint processing graph
        complaint_text: The customer's complaint message
        thread_id: Unique identifier for the conversation thread
        is_continuation: Whether this is a continuation of an existing conversation
    
    Returns:
        The system's response and processing results
    """
    # For continuation, just send the new message
    if is_continuation:
        initial_state = {
            "messages": [HumanMessage(content=complaint_text)]
        }
    else:
        # Create initial state with the complaint
        initial_state = {
            "messages": [HumanMessage(content=complaint_text)],
            "original_complaint": complaint_text,
            "info_complete": False,
            "missing_fields": [],
            "awaiting_input": False,
            "ticket_exists": False,
            "is_additional_info": False
        }
    
    # Process through the graph
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(initial_state, config)
    
    return result

def interactive_mode():
    """Run the system in interactive mode"""
    print("\n" + "="*60)
    print("Airline Complaint Processing System")
    print("="*60)
    print("\nType 'quit' to exit")
    print("Type 'new' to start a new complaint thread\n")
    
    # Build the graph once
    graph = build_complaint_graph()
    
    thread_id = "session_1"
    thread_counter = 1
    is_awaiting = False
    
    while True:
        try:
            user_input = input("\nEnter your complaint: ").strip()
            
            if user_input.lower() == 'quit':
                print("\nThank you for using our system. Goodbye!")
                break
            
            if user_input.lower() == 'new':
                thread_counter += 1
                thread_id = f"session_{thread_counter}"
                is_awaiting = False
                print(f"\nStarted new complaint thread: {thread_id}")
                continue
            
            if not user_input:
                print("Please enter a complaint or type 'quit' to exit.")
                continue
            
            # Process the complaint
            print("\nProcessing your complaint...")
            result = process_complaint(graph, user_input, thread_id, is_continuation=is_awaiting)
            
            # Display the response
            if result.get('messages'):
                last_message = result['messages'][-1].content
                print("\n" + "-"*60)
                print("System Response:")
                print("-"*60)
                print(last_message)
            
            # Show ticket info if created
            if result.get('ticket_id'):
                print(f"\n✓ Ticket Created: {result['ticket_id']}")
                print(f"  Priority: {result.get('priority')}")
                print(f"  Assigned Team: {result.get('assigned_team')}")
                is_awaiting = False  # Reset after ticket creation
            
            # If awaiting more info, continue in the same thread
            if result.get('awaiting_input'):
                is_awaiting = True
                print("\nPlease provide the requested information to continue...")
            else:
                is_awaiting = False
        
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            logger.error(f"Error processing complaint: {e}")
            print(f"\nAn error occurred: {e}")
            print("Please try again or contact support.")

if __name__ == "__main__":
    interactive_mode()