@echo off
cd frontend
echo Installing React dependencies...
call npm install
echo Starting Vite Frontend on http://localhost:5173 ...
call npm run dev
pause
