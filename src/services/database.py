import psycopg2
from psycopg2.extras import RealDictCursor
import logging
from typing import Optional, Dict
from ..models import ComplaintState, TicketStatus

logger = logging.getLogger(__name__)

class DatabaseManager:
    """Handles all database operations for ticket management"""
    
    def __init__(self, connection_string: str):
        self.connection_string = connection_string
        self._create_tables()
    
    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(self.connection_string)
    
    def _create_tables(self):
        """Create tickets table if it doesn't exist"""
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS tickets (
                            ticket_id VARCHAR(50) PRIMARY KEY,
                            passenger_name VARCHAR(255),
                            passenger_email VARCHAR(255),
                            passenger_phone VARCHAR(50),
                            flight_number VARCHAR(50),
                            booking_reference VARCHAR(50),
                            travel_date VARCHAR(50),
                            original_complaint TEXT,
                            category VARCHAR(50),
                            sentiment VARCHAR(50),
                            priority VARCHAR(50),
                            assigned_team VARCHAR(100),
                            sla_deadline TIMESTAMP,
                            status VARCHAR(50),
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        )
                    """)
                    conn.commit()
                    logger.info("Database tables initialized")
        except Exception as e:
            logger.error(f"Failed to create tables: {e}")
    
    def save_ticket(self, state: ComplaintState) -> bool:
        """Save or update ticket in database"""
        if not state.get('ticket_id'):
            return False
        
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cursor:
                    # Prepare data
                    p_info = state.get('passenger_info')
                    
                    # PostgreSQL UPSERT using INSERT ... ON CONFLICT
                    cursor.execute("""
                        INSERT INTO tickets (
                            ticket_id, passenger_name, passenger_email, passenger_phone,
                            flight_number, booking_reference, travel_date, original_complaint,
                            category, sentiment, priority, assigned_team, sla_deadline, status
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (ticket_id) DO UPDATE SET
                            passenger_name = EXCLUDED.passenger_name,
                            passenger_email = EXCLUDED.passenger_email,
                            passenger_phone = EXCLUDED.passenger_phone,
                            flight_number = EXCLUDED.flight_number,
                            booking_reference = EXCLUDED.booking_reference,
                            travel_date = EXCLUDED.travel_date,
                            original_complaint = EXCLUDED.original_complaint,
                            category = EXCLUDED.category,
                            sentiment = EXCLUDED.sentiment,
                            priority = EXCLUDED.priority,
                            assigned_team = EXCLUDED.assigned_team,
                            sla_deadline = EXCLUDED.sla_deadline,
                            status = EXCLUDED.status,
                            updated_at = CURRENT_TIMESTAMP
                    """, (
                        state['ticket_id'],
                        p_info.name if p_info else None,
                        p_info.email if p_info else None,
                        p_info.phone if p_info else None,
                        p_info.flight_number if p_info else None,
                        p_info.booking_reference if p_info else None,
                        p_info.travel_date if p_info else None,
                        state.get('original_complaint'),
                        str(state.get('category')) if state.get('category') else None,
                        str(state.get('sentiment')) if state.get('sentiment') else None,
                        str(state.get('priority')) if state.get('priority') else None,
                        state.get('assigned_team'),
                        state.get('sla_deadline'),
                        state.get('status', TicketStatus.OPEN.value)
                    ))
                    
                    conn.commit()
                    logger.info(f"Ticket {state['ticket_id']} saved successfully")
                    return True
                    
        except Exception as e:
            logger.error(f"Database error: {e}")
            return False
    
    def get_ticket(self, ticket_id: str) -> Optional[Dict]:
        """Retrieve ticket from database"""
        try:
            with self._get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    cursor.execute(
                        "SELECT * FROM tickets WHERE ticket_id = %s", 
                        (ticket_id,)
                    )
                    return cursor.fetchone()
                    
        except Exception as e:
            logger.error(f"Failed to retrieve ticket: {e}")
        
        return None