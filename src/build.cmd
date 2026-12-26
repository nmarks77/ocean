@echo off
setlocal
cd /d "%~dp0"
call environment.cmd || exit /b 1
if not defined DLSS_SDK (echo Set DLSS_SDK to the NVIDIA DLSS SDK root. & exit /b 1)
if not exist "%DLSS_SDK%\include\nvsdk_ngx.h" (echo Set DLSS_SDK to the NVIDIA DLSS SDK root. & exit /b 1)
for %%F in (sea view) do nvcc %CUDAFLAGS% -c %%F.cu -o build\%%F.obj || exit /b 1
cl %HOSTFLAGS% /I"%CUDA_PATH%\include" /I"%DLSS_SDK%\include" /MP /c /Fo:build\ main.cpp mesh.cpp dlss.cpp ngx.cpp speaker.cpp || exit /b 1
rc /nologo /fo build\app.res app.rc || exit /b 1
link /nologo /SUBSYSTEM:WINDOWS /OPT:REF /OPT:ICF /OUT:build\Ocean.exe build\app.res build\main.obj build\mesh.obj build\sea.obj build\view.obj build\dlss.obj build\ngx.obj build\speaker.obj "%DLSS_SDK%\lib\Windows_x86_64\x64\nvsdk_ngx_s.lib" /LIBPATH:"%CUDA_PATH%\lib\x64" cudart_static.lib d3d12.lib dxgi.lib dxguid.lib kernel32.lib opengl32.lib gdi32.lib gdiplus.lib user32.lib shell32.lib ole32.lib advapi32.lib wintrust.lib bcrypt.lib crypt32.lib version.lib shlwapi.lib userenv.lib avrt.lib || exit /b 1
for %%S in (nvngx_dlss.dll nvngx_dlssd.dll) do copy /Y "%DLSS_SDK%\lib\Windows_x86_64\rel\%%S" "build\%%S" >nul || exit /b 1
copy /Y "%DLSS_SDK%\LICENSE.txt" "build\NVIDIA_LICENSE.txt" >nul || exit /b 1
if not exist build\models mkdir build\models
for %%M in (Rowboat Lighthouse Island OldMan) do copy /Y "..\models\%%M.glb" "build\models\%%M.glb" >nul || (echo Missing models\%%M.glb & exit /b 1)
echo Built %CD%\build\Ocean.exe
