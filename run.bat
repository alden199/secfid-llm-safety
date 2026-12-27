@echo off
setlocal enabledelayedexpansion

REM One-click Zero-GPU reproduction script for Windows:
REM 1. Run all unit tests (tests/ + inference contract tests)
REM 2. Recompute all baseline, cross-lingual, and mechanistic CSV/JSON summaries
REM 3. Verify report table-to-artifact numerical alignment

cd /d "%~dp0"

echo === Step 1: Running unit tests and Zero-GPU analysis reproduction ===
python main.py --mode all
if errorlevel 1 exit /b %errorlevel%

where latexmk >nul 2>nul
if %errorlevel%==0 (
    where xelatex >nul 2>nul
    if %errorlevel%==0 (
        echo === Step 2: Compiling report/main.tex ===
        latexmk -xelatex -interaction=nonstopmode -cd report\main.tex
        copy /y report\main.pdf report.pdf >nul
        echo Compiled report.pdf successfully.
        goto :done
    )
)
echo === Step 2: Analysis passed; skipped LaTeX rebuild (latexmk/xelatex not in PATH). Prebuilt report.pdf is included. ===

:done
echo === Done ===
endlocal
