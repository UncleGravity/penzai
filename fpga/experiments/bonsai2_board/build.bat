@echo off
call "C:\AMDDesignTools\2025.2.1\Vivado\settings64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
call vivado -mode batch -source build.tcl -tclargs snapshot result "%~1" "%~2" "%~3"
if errorlevel 1 exit /b %errorlevel%
if not "%~2"=="bitstream" exit /b 0
> result\bit.bif echo all:
>> result\bit.bif echo {
>> result\bit.bif echo     [destination_device = pl] result/bonsai2-f%~1.bit
>> result\bit.bif echo }
call bootgen -arch zynqmp -image result\bit.bif -process_bitstream bin -w on
if errorlevel 1 exit /b %errorlevel%
if not exist "result\bonsai2-f%~1.bit.bin" exit /b 1
exit /b 0
