import os
import json

# Define the project structure with file contents
project = {
    "requirements.txt": """# Core dependencies
fastapi==0.104.1
uvicorn==0.23.2
pydantic==2.4.2
python-multipart==0.0.6
jinja2==3.1.2

# ML dependencies
torch==2.1.0
transformers==4.34.1
datasets==2.14.5
numpy==1.26.0
pandas==2.1.1

# Monitoring and logging
prometheus-client==0.17.1
python-json-logger==2.0.7

# Testing
pytest==7.4.2
httpx==0.25.0

# Development
black==23.9.1
isort==5.12.0""",
    
    ".gitignore": """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
*.egg-info/
.installed.cfg
*.egg

# Virtual Environment
venv/
ENV/

# Jupyter Notebook
.ipynb_checkpoints

# Model files (may be large)
models/*.bin
models/*.pt
models/*.pth
models/*.onnx

# Data files
data/raw/*
data/processed/*
!data/raw/.gitkeep
!data/processed/.gitkeep

# Logs
logs/
*.log

# IDE specific files
.idea/
.vscode/
*.swp
*.swo

# OS specific files
.DS_Store""",
    
}