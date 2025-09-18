# Sentiment_Review
Build a full-stack application that analyzes sentiment from live or batch product reviews (e.g., Amazon, Yelp, or Twitter), displays insights on a dashboard, and allows users to interact with the model.
# Sentiment Analysis Application

A complete sentiment analysis solution with adversarial defense mechanisms.

## Features

- Sentiment analysis API with FastAPI
- Web interface for easy interaction
- Adversarial attack prevention
- Monitoring and logging
- Batch processing capabilities
- File upload support

## Project Structure

The project follows a modular architecture:
- `app/`: Main application code
- `data/`: Training and test data
- `models/`: Trained model files
- `notebooks/`: Jupyter notebooks for exploration
- `scripts/`: Training and utility scripts
- `tests/`: Unit and integration tests
- `web/`: Web interface files

## Setup and Installation

1. Clone the repository
2. Create a virtual environment: `python -m venv venv`
3. Activate the virtual environment:
   - Windows: `venv\Scripts\activate`
   - Unix/MacOS: `source venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Run the application: `uvicorn app.main:app --reload`

## API Documentation

Once the application is running, visit:
- API documentation: http://localhost:8000/docs
- ReDoc alternative: http://localhost:8000/redoc

## Model Training

To train the model with adversarial defense:
