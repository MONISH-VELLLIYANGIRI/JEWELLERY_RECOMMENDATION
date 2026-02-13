@echo off
echo Starting Jewelry Recommendation System...

:: Start Backend
start "Backend Server" cmd /k "cd backend && python -m uvicorn app.main:app --reload"

:: Start Frontend
start "Frontend App" cmd /k "cd frontend && npm start"

echo.
echo Both servers are starting in new windows.
echo Backend: http://localhost:8000
echo Frontend: http://localhost:3000
echo.
pause
