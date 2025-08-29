from typing import Optional, List
from pydantic import BaseModel, Field, ConfigDict
from .enums import Category, Sentiment, Priority

class PassengerInfo(BaseModel):
    model_config = ConfigDict(extra='forbid')
    
    name: Optional[str] = Field(None, description="Passenger full name")
    email: Optional[str] = Field(None, description="Contact email")
    phone: Optional[str] = Field(None, description="Contact phone")
    booking_reference: Optional[str] = Field(None, description="Booking/PNR code")
    flight_number: Optional[str] = Field(None, description="Flight number")
    travel_date: Optional[str] = Field(None, description="Travel date")

class ComplaintAnalysis(BaseModel):
    model_config = ConfigDict(extra='forbid')
    
    category: Category
    sentiment: Sentiment
    priority: Priority
    key_issues: List[str]
    requires_escalation: bool = Field(default=False)