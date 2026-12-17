@echo off
rem UNTESTED against the real game. Menu for the real-game adapter (Windows).
rem Automating KartRider online play likely violates the publisher's terms of service (ToS).
rem Offline / time-trial only, at your own risk. F12 stops any live run and releases all keys.
setlocal
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "CFG=kartbot\real\my_config.json"
if not exist "%CFG%" copy /y "kartbot\real\config_example.json" "%CFG%" >nul

:menu
echo.
echo ==== KartBot real-game adapter: UNTESTED against the real game ====
echo ToS: automating online play likely violates the publisher's terms of service.
echo Offline / time-trial only, at your own risk. F12 stops everything.
echo.
echo   1  check           environment check (sends no keys)
echo   2  calibrate       from a screenshot PNG (writes an overlay to calib\)
echo   3  dryrun 60 s     live capture, prints what it WOULD press, sends nothing
echo   4  run steer-only  LIVE: you hold Up, the bot steers only, no drift or boost, 20 s
echo   5  record          YOU drive offline time-trial; sends NO keys; logs minimap + your presses
echo   6  fit             offline: calibration report from record logs (numbers only)
echo   7  quit
echo.
set "CHOICE="
set /p "CHOICE=Choose 1-7: "
if "%CHOICE%"=="1" goto check
if "%CHOICE%"=="2" goto calibrate
if "%CHOICE%"=="3" goto dryrun
if "%CHOICE%"=="4" goto run
if "%CHOICE%"=="5" goto record
if "%CHOICE%"=="6" goto fit
if "%CHOICE%"=="7" goto end
goto menu

:check
"%PY%" -m kartbot.real check
pause
goto menu

:calibrate
set "SHOT="
set /p "SHOT=Path to a screenshot PNG of the game: "
if "%SHOT%"=="" goto menu
"%PY%" -m kartbot.real calibrate --image "%SHOT%" --config "%CFG%"
echo Open the overlay in calib\ and check the road mask before any run.
pause
goto menu

:dryrun
"%PY%" -m kartbot.real dryrun --config "%CFG%" --driver pure_pursuit --seconds 60 --save-every 5
pause
goto menu

:run
echo Hold Up yourself in the game. The bot steers only. F12 stops it.
"%PY%" -m kartbot.real run --config "%CFG%" --driver pure_pursuit --steer-only --no-drift --max-seconds 20
pause
goto menu

:record
echo Drive a lap in the game yourself. Press F9 at each start line. F12 stops. The bot sends nothing.
"%PY%" -m kartbot.real record --config "%CFG%" --laps 2 --note "menu record"
pause
goto menu

:fit
set "LOGDIR="
set /p "LOGDIR=Path to a record run folder (runs\record_...): "
if "%LOGDIR%"=="" goto menu
"%PY%" -m kartbot.real fit "%LOGDIR%" --anchor sim-vmax
pause
goto menu

:end
endlocal
