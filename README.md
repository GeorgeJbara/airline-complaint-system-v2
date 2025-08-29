# Airline Complaint Processing System

AI-powered complaint management system using LangGraph and OpenAI.

## Features
- Automatic information extraction from complaints
- Intelligent categorization and priority assignment
- Ticket creation with SLA tracking
- PostgreSQL database integration

## Deployment to Render

### Prerequisites
1. GitHub account
2. Render account
3. OpenAI API key

### Environment Variables
Set these in Render dashboard:
- `OPENAI_API_KEY`: Your OpenAI API key (required)
- `DATABASE_URL`: Automatically set from linked PostgreSQL database
- `OPENAI_MODEL`: gpt-4.1-mini (already in render.yaml)
- `MODEL_TEMPERATURE`: 0 (already in render.yaml)

### Deployment Steps
1. Push code to GitHub
2. Create new Web Service on Render
3. Connect GitHub repository
4. Add OPENAI_API_KEY in environment variables
5. Deploy

## API Endpoints
- `GET /` - Health check
- `GET /docs` - Interactive API documentation
- `POST /api/v1/complaint/start` - Start new complaint
- `POST /api/v1/complaint/continue/{thread_id}` - Continue conversation
- `GET /api/v1/ticket/{ticket_id}` - Get ticket status

## Local Development
```bash
pip install -r requirements.txt
python api.py
```

Access at http://localhost:8000