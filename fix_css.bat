@echo off
echo Cleaning up frontend environment...
cd frontend
if exist node_modules (
    echo Deleting node_modules...
    rmdir /s /q node_modules
)
if exist package-lock.json (
    echo Deleting package-lock.json...
    del package-lock.json
)

echo Installing dependencies (Tailwind v3)...
call npm install

echo Starting frontend...
npm start
pause
