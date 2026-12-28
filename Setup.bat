@echo off
rem Sets up the AOTR Macro. Double-click it once, in the unpacked folder of the macro. It is safe to run it again.
rem
rem It installs only what is missing, with winget, the installer that comes with Windows:
rem   1. Python 3.13                from python.org
rem   2. Tesseract                  from UB Mannheim, reads the text on the screen
rem   3. the Python packages        from pypi.org, listed in requirements.txt
rem If winget is missing or fails, it opens the official download page instead.

title AOTR Macro - Setup
cd /d "%~dp0"
if not exist "requirements.txt" goto not_unpacked

echo.
echo  AOTR Macro - Setup
echo  This can take a few minutes. Leave this window open until it says that it is done.
echo.

echo  [1 of 3] Python
call :find_python
if defined PY goto python_ok
call :winget Python.Python.3.13 --architecture x64 --override "/passive InstallAllUsers=0 InstallLauncherAllUsers=0 Include_launcher=1 PrependPath=1"
call :find_python
if defined PY goto python_ok
echo.
echo  Python could not be installed by itself. Its download page opens now.
echo  Download "Windows installer (64-bit)" of Python 3.13, open it, tick "Add python.exe to PATH"
echo  and press Install Now. Come back here when it is finished.
start "" "https://www.python.org/downloads/windows/"
pause
call :find_python
if not defined PY goto no_python
:python_ok
echo  Python is ready.
echo.

echo  [2 of 3] Tesseract, which reads the text on the screen
call :find_tesseract
if defined TESSERACT goto tesseract_ok
echo  Windows may ask if it can make changes. Press Yes.
call :winget UB-Mannheim.TesseractOCR
call :find_tesseract
if defined TESSERACT goto tesseract_ok
echo.
echo  Tesseract could not be installed by itself. Its download page opens now.
echo  Download the 64-bit installer, open it and leave every setting as it is.
echo  Come back here when it is finished.
start "" "https://github.com/UB-Mannheim/tesseract/wiki"
pause
call :find_tesseract
if not defined TESSERACT goto no_tesseract
:tesseract_ok
echo  Tesseract is ready.
echo.

echo  [3 of 3] Python packages
"%PY%" -m pip install --disable-pip-version-check --only-binary :all: -r requirements.txt
if errorlevel 1 goto no_packages
"%PY%" -c "import cv2, mss, numpy, pytesseract"
if errorlevel 1 goto no_packages

echo.
echo  Done. Everything is installed.
echo  Close this window and double-click "AOTR Macro" in this folder to open the macro.
echo.
pause
exit /b 0


rem ---- what went wrong ----

:not_unpacked
echo.
echo  The files of the macro are not next to this file.
echo  Right-click the ZIP, press "Extract All", and open Setup in the new folder.
goto failed

:no_python
echo.
echo  Python 3.11 or newer (64-bit) was still not found.
echo  Restart the PC and open Setup again.
goto failed

:no_tesseract
echo.
echo  Tesseract was still not found. Open Setup again to try once more.
goto failed

:no_packages
echo.
echo  The Python packages could not be installed. The reason is in the lines above.
echo  Check the internet connection and open Setup again.
goto failed

:failed
echo.
pause
exit /b 1


rem ---- helpers ----

rem Sets PY to the Python launcher when it opens a 64-bit Python 3.11 or newer. The launcher is also what opens .pyw files.
rem A new install is not on the PATH of this window yet, so the usual folders are looked at too.
:find_python
set "PY="
for /f "delims=" %%p in ('where py.exe 2^>nul') do call :try_python "%%p"
call :try_python "%LOCALAPPDATA%\Programs\Python\Launcher\py.exe"
call :try_python "%SystemRoot%\py.exe"
exit /b

:try_python
if defined PY exit /b
if not exist "%~1" exit /b
"%~1" -c "import sys, tkinter; sys.exit(sys.version_info < (3, 11) or sys.maxsize < 2**32)" >nul 2>nul
if not errorlevel 1 set "PY=%~1"
exit /b

rem The same places as in aotr/vision.py.
:find_tesseract
set "TESSERACT="
for /f "delims=" %%t in ('where tesseract.exe 2^>nul') do set "TESSERACT=%%t"
if exist "%ProgramFiles%\Tesseract-OCR\tesseract.exe" set "TESSERACT=%ProgramFiles%\Tesseract-OCR\tesseract.exe"
if exist "%ProgramFiles(x86)%\Tesseract-OCR\tesseract.exe" set "TESSERACT=%ProgramFiles(x86)%\Tesseract-OCR\tesseract.exe"
if exist "%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe" set "TESSERACT=%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"
if exist "%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe" set "TESSERACT=%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe"
exit /b

rem Installs the program with this id. Whether it worked is checked afterwards, by looking for the program.
:winget
where winget.exe >nul 2>nul
if errorlevel 1 exit /b
winget install --exact --source winget --accept-source-agreements --accept-package-agreements --id %*
exit /b
