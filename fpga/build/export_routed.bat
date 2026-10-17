@echo off
REM Run only the saved-checkpoint gate/bitstream export, then bootgen.
cd /d "%~dp0"
set "VIVADO_SETTINGS=C:\AMDDesignTools\2025.2.1\Vivado\settings64.bat"
if not exist "%VIVADO_SETTINGS%" ( echo ERROR: Vivado settings missing & exit /b 1 )
call "%VIVADO_SETTINGS%"
call vivado -mode batch -source export_routed.tcl -log export.log -journal export.jou
if errorlevel 1 ( echo ERROR: checkpoint export failed & exit /b 1 )
> bit.bif echo all:
>> bit.bif echo {
>> bit.bif echo     [destination_device = pl] penzai-f225.bit
>> bit.bif echo }
call bootgen -arch zynqmp -image bit.bif -process_bitstream bin -w on
if errorlevel 1 ( echo ERROR: bootgen failed & exit /b 1 )
if not exist penzai-f225.bit.bin ( echo ERROR: bootgen output missing & exit /b 1 )
exit /b 0
