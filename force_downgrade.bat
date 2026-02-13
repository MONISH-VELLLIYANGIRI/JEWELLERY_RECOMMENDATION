@echo off
cd frontend
echo Cleaning up for forced downgrade...
rmdir /s /q node_modules
del package-lock.json

echo Installing EXACT versions...
call npm install

echo Verifying Tailwind version...
npm list tailwindcss

echo Starting server...
npm start
pause
