import os
from dotenv import load_dotenv

load_dotenv()

# OpenAI Configuration
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4.1-mini')
MODEL_TEMPERATURE = float(os.getenv('MODEL_TEMPERATURE', '0'))

# Database Configuration - PostgreSQL
# Use internal URL when deployed on Render, external URL for local development
DATABASE_URL = os.getenv('DATABASE_URL', 
    'postgresql://airline_complaints_db_user:YYpnKZXHOj1CRi3UZiNb4E7628U11o2M@dpg-d2omq5q4d50c73a4m56g-a.oregon-postgres.render.com/airline_complaints_db'
)

def get_connection_string():
    """Get PostgreSQL connection string"""
    return DATABASE_URL