EXTRACTION_PROMPT = """
Extract passenger information from the complaint text.
Only extract explicitly mentioned information.
Be precise and don't infer information that isn't clearly stated.
"""

ANALYSIS_PROMPT = """
Analyze the complaint and categorize it:
- Category: SAFETY (safety concerns), SERVICE (service issues), BAGGAGE (luggage problems), 
            BOOKING (reservation issues), REFUND (refund requests), OTHER
- Sentiment: VERY_NEGATIVE, NEGATIVE, NEUTRAL, POSITIVE based on tone
- Priority: CRITICAL (safety/urgent), HIGH (major disruption), MEDIUM (standard complaint), LOW (minor issue)
- Identify key issues and whether escalation is needed
"""