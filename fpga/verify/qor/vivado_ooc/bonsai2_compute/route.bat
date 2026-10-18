@echo off
call "C:\AMDDesignTools\2025.2.1\Vivado\settings64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
call vivado -mode batch -source route.tcl -tclargs "%~1" "%~2" "%~3" "%~4" "%~5" "%~6" "%~7"
exit /b %errorlevel%
