# Airline Complaint Processing System

AI-powered system for processing airline customer complaints with persistent conversation memory.

## Features

- **Automated Information Extraction** - Extracts passenger details from natural language
- **Persistent Conversations** - Maintains history across server restarts using PostgreSQL
- **Intelligent Routing** - Categorizes complaints by priority (Critical/High/Medium/Low)
- **Ticket Management** - Creates trackable support tickets with SLA assignment
- **Multi-turn Conversations** - Handles incomplete information gracefully

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export OPENAI_API_KEY="your_key_here"

# Run the API
python api.py

# Access at http://localhost:8000/docs
```

### Testing

```bash
# Use the comprehensive notebook
jupyter notebook airline_system_toolkit.ipynb

# Or test persistence
python test_persistence.py
```

## API Endpoints

- `POST /api/v1/complaint/start` - Start new complaint
- `POST /api/v1/complaint/continue/{thread_id}` - Continue conversation
- `GET /api/v1/sessions/persistent` - View all stored conversations
- `GET /api/v1/ticket/{ticket_id}` - Get ticket details
- `GET /docs` - Interactive API documentation

## Deployment

### Deploy to Render

1. Push to GitHub
2. Connect repository to Render
3. Add `OPENAI_API_KEY` in environment variables
4. Deploy (PostgreSQL is auto-configured)

## Architecture

- **LangGraph** - Orchestrates complaint workflow
- **OpenAI GPT-4** - Natural language processing
- **FastAPI** - REST API framework
- **PostgreSQL** - Persistent storage
- **Render** - Cloud hosting platform