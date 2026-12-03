@echo off
setlocal
cd /d "%~dp0.."
set "COMPUTE_LOCAL_PYTHON=%CD%\..\AI4Science-HW2\.venv\Scripts\python.exe"
"%CD%\..\AI4Science-Agent\.venv\Scripts\python.exe" "%~dp0compute_tools_mcp.py" %*
