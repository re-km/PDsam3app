@echo off
cd /d "%~dp0"
echo Starting SAM3 Photogrammetry Mask Generator...
streamlit run app.py
pause
