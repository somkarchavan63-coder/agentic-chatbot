@echo off
cd /d "%~dp0"
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
set BACKEND_URL=http://127.0.0.1:8000
streamlit run frontend\streamlit_app.py
pause
