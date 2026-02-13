@echo off
echo Installing missing dependencies...
cd frontend
call npm install lucide-react framer-motion tailwindcss postcss autoprefixer
echo.
echo Dependencies installed! You can now run "npm start" again.
pause
