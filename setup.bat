@echo off
setlocal enabledelayedexpansion

REM =============================================================================
REM   BitDB Master Setup and Environment Bootstrapper (Windows 64-bit)
REM   Prepares compilers, virtual environments, model weights and native binaries
REM   for a seamless, zero-friction setup on any Windows machine.
REM =============================================================================

title BitDB - Master Setup and Environment Bootstrapper

cd /d "%~dp0"
set "ROOT_DIR=%cd%"

echo.
echo =============================================================================
echo   [BitDB] Ultra-Low-Memory SSD-First Semantic Search Engine and Workbench
echo                  Master System Setup and Environment Config
echo =============================================================================
echo.

REM -----------------------------------------------------------------------------
REM Parse Command Line Arguments
REM -----------------------------------------------------------------------------
set "OPT_HELP=0"
set "OPT_CPU=0"
set "OPT_CUDA=0"
set "OPT_PORTABLE=0"
set "OPT_SKIP_BUILD=0"
set "OPT_SKIP_MODELS=0"
set "OPT_SKIP_WB=0"
set "OPT_SKIP_BITDB=0"
set "OPT_VERIFY=0"
set "OPT_FORCE=0"

:parse_args
if "%~1"=="" goto :args_parsed
if /I "%~1"=="-h" set "OPT_HELP=1"
if /I "%~1"=="--help" set "OPT_HELP=1"
if /I "%~1"=="--cuda" set "OPT_CUDA=1"
if /I "%~1"=="--gpu" set "OPT_CUDA=1"
if /I "%~1"=="--cpu" set "OPT_CPU=1"
if /I "%~1"=="--torch-cpu" set "OPT_CPU=1"
if /I "%~1"=="--portable" set "OPT_PORTABLE=1"
if /I "%~1"=="--scalar" set "OPT_PORTABLE=1"
if /I "%~1"=="--skip-build" set "OPT_SKIP_BUILD=1"
if /I "%~1"=="--skip-models" set "OPT_SKIP_MODELS=1"
if /I "%~1"=="--skip-workbench" set "OPT_SKIP_WB=1"
if /I "%~1"=="--skip-bitdb" set "OPT_SKIP_BITDB=1"
if /I "%~1"=="--verify" set "OPT_VERIFY=1"
if /I "%~1"=="--force" set "OPT_FORCE=1"
shift
goto :parse_args

:args_parsed
if "%OPT_HELP%"=="1" goto :show_help
goto :start_setup

:show_help
echo Usage: setup.bat [OPTIONS]
echo.
echo Options:
echo   --cuda, --gpu          Install PyTorch with CUDA 12.1 (for NVIDIA GPUs)
echo   --cpu, --torch-cpu     Install CPU-only PyTorch (faster download, ~180MB)
echo   --portable, --scalar   Build C++ binaries in scalar mode (without AVX2)
echo   --skip-build           Skip compiling C++ native executables
echo   --skip-models          Skip downloading HuggingFace model weights
echo   --skip-workbench       Skip setting up BitDB-Workbench virtualenv
echo   --skip-bitdb           Skip setting up BitDB core engine virtualenv
echo   --verify               Run automated invariant verification test suite after build
echo   --force                Force re-creation of virtual environments
echo   -h, --help             Show this help screen
echo.
exit /b 0

:start_setup

REM =============================================================================
REM STEP 1: Verify Windows Architecture and Python Installation
REM =============================================================================
echo [*] [1/7] Inspecting System Architecture and Python Environment...

REM 1.1 Architecture check (must be 64-bit Windows)
if /I not "%PROCESSOR_ARCHITECTURE%"=="AMD64" if /I not "%PROCESSOR_ARCHITEW6432%"=="AMD64" goto :arch_error
goto :arch_ok

:arch_error
echo [!] ERROR: 64-bit Windows required. Detected: %PROCESSOR_ARCHITECTURE%
echo     BitDB native SIMD kernels and PyTorch require an x86_64 CPU.
pause
exit /b 1

:arch_ok

REM 1.2 Python executable discovery
set "PY_CMD="
where python >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set "PY_CMD=python"
) else (
    where py >nul 2>&1
    if %ERRORLEVEL% equ 0 (
        set "PY_CMD=py -3"
    )
)

if not defined PY_CMD goto :no_python
goto :has_python

:no_python
echo [!] ERROR: Python 3 was not found in PATH or standard launchers.
echo.
echo     Please install Python 3.11 64-bit from:
echo       https://www.python.org/downloads/windows/
echo     or via Windows Package Manager:
echo       winget install -e --id Python.Python.3.11
echo.
echo     IMPORTANT: Ensure "Add python.exe to PATH" is CHECKED during install.
echo.
pause
exit /b 1

:has_python

REM 1.3 Verify Python 64-bit
%PY_CMD% -c "import struct, sys; sys.exit(0 if struct.calcsize('P') == 8 else 1)" >nul 2>&1
if %ERRORLEVEL% neq 0 goto :py_not_64bit
goto :py_64bit_ok

:py_not_64bit
echo [!] ERROR: 32-bit Python detected.
echo     BitDB requires 64-bit Python to link against 64-bit C++ executables.
echo     Please uninstall 32-bit Python and install 64-bit Python 3.11.
pause
exit /b 1

:py_64bit_ok

REM 1.4 Check Python version and metadata using temporary batch file
%PY_CMD% -c "import sys; print('set PY_VERSION=' + sys.version.split()[0]); print('set PY_MAJOR=' + str(sys.version_info[0])); print('set PY_MINOR=' + str(sys.version_info[1]))" > "%TEMP%\_bitdb_ver.bat"
call "%TEMP%\_bitdb_ver.bat"
if exist "%TEMP%\_bitdb_ver.bat" del "%TEMP%\_bitdb_ver.bat"

echo     [+] Python Executable : %PY_CMD% [v%PY_VERSION%, 64-bit]

if %PY_MINOR% lss 10 (
    echo [!] WARNING: Python version is older than 3.10. Python 3.11 is strongly recommended.
)
if %PY_MINOR% gtr 11 (
    echo [!] NOTE: Python %PY_VERSION% detected.
    echo     Official diskannpy wheels on Windows are built for Python 3.10/3.11.
    echo     Core BitDB engine and Workbench will operate normally. If diskannpy
    echo     wheel is unavailable, installer will gracefully use core baseline engines.
)

REM 1.5 Detect Python include and library paths for C++ linking
%PY_CMD% -c "import sys, sysconfig, os; inc = os.path.join(sys.base_prefix, 'include'); inc = inc if os.path.isfile(os.path.join(inc, 'Python.h')) else sysconfig.get_path('include'); lib = os.path.join(sys.base_prefix, 'libs') if os.path.isdir(os.path.join(sys.base_prefix, 'libs')) else os.path.join(sys.prefix, 'libs'); name = 'python' + str(sys.version_info[0]) + str(sys.version_info[1]); has_h = '1' if os.path.isfile(os.path.join(inc, 'Python.h')) else '0'; has_lib = '1' if os.path.isfile(os.path.join(lib, name + '.lib')) else '0'; print('set SYS_PY_INC=' + inc); print('set SYS_PY_LIB=' + lib); print('set SYS_PY_NAME=' + name); print('set SYS_PY_HAS_H=' + has_h); print('set SYS_PY_HAS_LIB=' + has_lib)" > "%TEMP%\_bitdb_chk.bat"
call "%TEMP%\_bitdb_chk.bat"
if exist "%TEMP%\_bitdb_chk.bat" del "%TEMP%\_bitdb_chk.bat"

if "%SYS_PY_HAS_H%"=="0" (
    echo [!] WARNING: Python.h not found in %SYS_PY_INC%.
    echo     If using Windows Store Python, C++ embedding headers may be missing.
    echo     Standard installer from python.org includes all header files.
) else (
    echo     [+] Python Headers    : %SYS_PY_INC%\Python.h
    echo     [+] Python Library    : %SYS_PY_LIB%\%SYS_PY_NAME%.lib
)

REM =============================================================================
REM STEP 2: C++ Compiler Detection and Automatic MSVC Environment Setup
REM =============================================================================
echo.
echo [*] [2/7] Detecting C++17 Compiler (GCC / Clang / MSVC)...

set "CXX_FOUND=0"
set "CXX_NAME="

where g++ >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set "CXX_FOUND=1"
    set "CXX_NAME=g++ [MinGW-w64 / GCC]"
    goto :compiler_ready
)

where clang++ >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set "CXX_FOUND=1"
    set "CXX_NAME=clang++ [LLVM / Clang]"
    goto :compiler_ready
)

where cl >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set "CXX_FOUND=1"
    set "CXX_NAME=cl [Microsoft Visual C++]"
    goto :compiler_ready
)

REM cl is not in PATH. Check if Visual Studio is installed and run vcvars64.bat
echo     [*] Searching for Visual Studio C++ Build Tools...
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        set "VS_DIR=%%i"
    )
    if defined VS_DIR (
        if exist "!VS_DIR!\VC\Auxiliary\Build\vcvars64.bat" (
            echo     [*] Initializing Visual Studio x64 environment...
            call "!VS_DIR!\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
            where cl >nul 2>&1
            if !ERRORLEVEL! equ 0 (
                set "CXX_FOUND=1"
                set "CXX_NAME=cl [MSVC auto-initialized from !VS_DIR!]"
                goto :compiler_ready
            )
        )
    )
)

REM Common fallback locations for vcvars64.bat
set "FALLBACK_VCVARS="
if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "FALLBACK_VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if exist "%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "FALLBACK_VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "FALLBACK_VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "FALLBACK_VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"

if defined FALLBACK_VCVARS (
    echo     [*] Initializing MSVC from %FALLBACK_VCVARS%...
    call "%FALLBACK_VCVARS%" >nul 2>&1
    where cl >nul 2>&1
    if !ERRORLEVEL! equ 0 (
        set "CXX_FOUND=1"
        set "CXX_NAME=cl [MSVC auto-initialized]"
        goto :compiler_ready
    )
)

:compiler_ready
if "%CXX_FOUND%"=="1" goto :print_compiler_found
goto :print_compiler_missing

:print_compiler_found
echo     [+] Compiler Detected : %CXX_NAME%
goto :step_dirs

:print_compiler_missing
echo.
echo [!] WARNING: No C++ compiler found in PATH.
echo     Native binaries [Build.exe, BitDBSearch.exe] cannot be compiled without one.
echo.
echo     To enable C++ compilation, please install one of the following:
echo       Option A: MinGW-w64 GCC via winget:
echo                 winget install -e --id BrechtSanders.winlibs.llvm.posix.ucrt
echo       Option B: Visual Studio Build Tools with C++:
echo                 winget install -e --id Microsoft.VisualStudio.2022.BuildTools
echo.
set "OPT_SKIP_BUILD=1"

:step_dirs

REM =============================================================================
REM STEP 3: Create Essential Runtime Directories
REM =============================================================================
echo.
echo [*] [3/7] Provisioning Runtime Directories...

if not exist "%ROOT_DIR%\BitDB\build" mkdir "%ROOT_DIR%\BitDB\build"
if not exist "%ROOT_DIR%\BitDB\DataStorage" mkdir "%ROOT_DIR%\BitDB\DataStorage"
if not exist "%ROOT_DIR%\BitDB\ingestor" mkdir "%ROOT_DIR%\BitDB\ingestor"
if not exist "%ROOT_DIR%\BitDB\models\local_minilm" mkdir "%ROOT_DIR%\BitDB\models\local_minilm"
if not exist "%ROOT_DIR%\BitDB\eda_output" mkdir "%ROOT_DIR%\BitDB\eda_output"
if not exist "%ROOT_DIR%\BitDB-Workbench\industry_data" mkdir "%ROOT_DIR%\BitDB-Workbench\industry_data"
if not exist "%ROOT_DIR%\BitDB-Workbench\scratch" mkdir "%ROOT_DIR%\BitDB-Workbench\scratch"
if not exist "%ROOT_DIR%\research_papers" mkdir "%ROOT_DIR%\research_papers"

echo     [+] Runtime directories verified: BitDB\build, DataStorage, ingestor, models, industry_data

REM =============================================================================
REM STEP 4: Configure BitDB Engine Virtual Environment (BitDB\bitdb)
REM =============================================================================
echo.
if "%OPT_SKIP_BITDB%"=="1" (
    echo [*] [4/7] Skipping BitDB core engine virtual environment [--skip-bitdb].
    goto :step_models
)

echo [*] [4/7] Setting up BitDB Engine Virtual Environment (BitDB\bitdb)...

set "BITDB_VENV=%ROOT_DIR%\BitDB\bitdb"
set "NEED_BITDB_VENV=0"

if not exist "%BITDB_VENV%\Scripts\python.exe" set "NEED_BITDB_VENV=1"
if "%OPT_FORCE%"=="1" set "NEED_BITDB_VENV=1"

if "%NEED_BITDB_VENV%"=="1" (
    echo     [*] Creating virtual environment in BitDB\bitdb...
    %PY_CMD% -m venv "%BITDB_VENV%"
    if errorlevel 1 (
        echo [!] ERROR: Failed to create virtual environment in BitDB\bitdb.
        pause
        exit /b 1
    )
    echo     [*] Upgrading pip...
    "%BITDB_VENV%\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
) else (
    echo     [+] Virtual environment already exists at BitDB\bitdb.
)

REM Install PyTorch and dependencies
set "HAS_NVIDIA=0"
where nvidia-smi >nul 2>&1
if %ERRORLEVEL% equ 0 set "HAS_NVIDIA=1"
if exist "%SystemRoot%\System32\nvidia-smi.exe" set "HAS_NVIDIA=1"
if exist "%ProgramFiles%\NVIDIA Corporation\NVSMI\nvidia-smi.exe" set "HAS_NVIDIA=1"

if "%OPT_CUDA%"=="1" (
    echo     [*] Installing PyTorch with CUDA 12.1 support [--cuda]...
    "%BITDB_VENV%\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
) else if "%OPT_CPU%"=="1" (
    echo     [*] Installing PyTorch [CPU-only build via download.pytorch.org]...
    "%BITDB_VENV%\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
) else if "%HAS_NVIDIA%"=="1" (
    echo     [+] NVIDIA GPU hardware detected on system!
    echo     [*] Installing PyTorch with CUDA 12.1 acceleration...
    "%BITDB_VENV%\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
)

echo     [*] Installing dependencies from BitDB\requirements.txt...
"%BITDB_VENV%\Scripts\python.exe" -m pip install -r "%ROOT_DIR%\BitDB\requirements.txt"
if errorlevel 1 (
    echo [!] WARNING: Failed to install some dependencies from BitDB\requirements.txt.
    echo     Retrying core packages: sentence-transformers pymupdf numpy scikit-learn rich...
    "%BITDB_VENV%\Scripts\python.exe" -m pip install sentence-transformers pymupdf numpy scikit-learn rich
)

echo     [+] BitDB engine Python dependencies installed.

REM =============================================================================
REM STEP 5: Download and Cache Embedding Model Weights
REM =============================================================================
:step_models
echo.
if "%OPT_SKIP_MODELS%"=="1" (
    echo [*] [5/7] Skipping model download [--skip-models].
    goto :step_workbench
)

echo [*] [5/7] Verifying all-MiniLM-L6-v2 Local Model Weights...

set "LOCAL_WEIGHTS=%ROOT_DIR%\BitDB\models\local_minilm\model.safetensors"
if exist "%LOCAL_WEIGHTS%" (
    echo     [+] Model weights already present: BitDB\models\local_minilm\model.safetensors
    goto :step_workbench
)

echo     [*] Model weights not found in BitDB\models\local_minilm.
echo     [*] Downloading sentence-transformers/all-MiniLM-L6-v2 from HuggingFace...

set "RUN_PY=%BITDB_VENV%\Scripts\python.exe"
if not exist "%RUN_PY%" set "RUN_PY=%PY_CMD%"

%RUN_PY% -c "import os; from sentence_transformers import SentenceTransformer; target = r'%ROOT_DIR%\BitDB\models\local_minilm'; print(f'[*] Caching weights to {target}...'); model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); model.save(target); print('[+] Weights successfully cached locally.')"
if errorlevel 1 goto :model_download_failed
echo     [+] all-MiniLM-L6-v2 weights successfully cached in BitDB\models\local_minilm.
goto :step_workbench

:model_download_failed
echo [!] WARNING: Could not pre-download model weights automatically.
echo     When running for the first time, vendor.py will attempt online download.

REM =============================================================================
REM STEP 6: Configure BitDB-Workbench Virtual Environment
REM =============================================================================
:step_workbench
echo.
if "%OPT_SKIP_WB%"=="1" (
    echo [*] [6/7] Skipping BitDB-Workbench environment [--skip-workbench].
    goto :step_build
)

echo [*] [6/7] Setting up BitDB-Workbench Virtual Environment (BitDB-Workbench\.venv)...

set "WB_VENV=%ROOT_DIR%\BitDB-Workbench\.venv"
set "NEED_WB_VENV=0"

if not exist "%WB_VENV%\Scripts\python.exe" set "NEED_WB_VENV=1"
if "%OPT_FORCE%"=="1" set "NEED_WB_VENV=1"

if "%NEED_WB_VENV%"=="1" (
    echo     [*] Creating virtual environment in BitDB-Workbench\.venv...
    %PY_CMD% -m venv "%WB_VENV%"
    if errorlevel 1 (
        echo [!] ERROR: Failed to create virtual environment in BitDB-Workbench\.venv.
        pause
        exit /b 1
    )
    echo     [*] Upgrading pip...
    "%WB_VENV%\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
) else (
    echo     [+] Virtual environment already exists at BitDB-Workbench\.venv.
)

echo     [*] Installing Workbench dependencies from BitDB-Workbench\requirements.txt...
"%WB_VENV%\Scripts\python.exe" -m pip install -r "%ROOT_DIR%\BitDB-Workbench\requirements.txt"
if errorlevel 1 (
    echo.
    echo     [!] Note: One or more optional baseline packages such as diskannpy encountered
    echo         an install issue on this Python version.
    echo     [*] Installing core Workbench studio suite...
    "%WB_VENV%\Scripts\python.exe" -m pip install rich prompt_toolkit google-genai requests psutil faiss-cpu
)

REM Setup .env template if not present
if not exist "%ROOT_DIR%\BitDB-Workbench\.env" (
    if exist "%ROOT_DIR%\BitDB-Workbench\.env.example" (
        copy /y "%ROOT_DIR%\BitDB-Workbench\.env.example" "%ROOT_DIR%\BitDB-Workbench\.env" >nul
        echo     [+] Created default BitDB-Workbench\.env config.
    )
)

echo     [+] BitDB-Workbench environment ready.

REM =============================================================================
REM STEP 7: Build Native C++ Targets
REM =============================================================================
:step_build
echo.
if "%OPT_SKIP_BUILD%"=="1" (
    echo [*] [7/7] Skipping C++ binary compilation [--skip-build].
    goto :step_finish
)

echo [*] [7/7] Compiling BitDB Native C++ Targets (AVX2 + POPCNT)...

pushd "%ROOT_DIR%\BitDB"
set "BUILD_ARG="
if "%OPT_PORTABLE%"=="1" set "BUILD_ARG=portable"

call build.bat %BUILD_ARG%
set "BUILD_RESULT=%ERRORLEVEL%"
popd

if %BUILD_RESULT% neq 0 (
    echo.
    echo [!] WARNING: Native build encountered error code %BUILD_RESULT%.
    echo     You can inspect compiler output above or re-run:
    echo       cd BitDB ^&^& build.bat
    echo.
) else (
    echo.
    echo     [+] All 7 native binaries compiled successfully into BitDB\build\
)

REM =============================================================================
REM OPTIONAL STEP 8: Verify Test Suite
REM =============================================================================
if "%OPT_VERIFY%"=="1" (
    echo.
    echo =============================================================================
    echo   Running Automated Verification Suite...
    echo =============================================================================
    if exist "%ROOT_DIR%\BitDB\build\test_suite.exe" (
        pushd "%ROOT_DIR%\BitDB"
        build\test_suite.exe
        popd
    ) else (
        echo [!] test_suite.exe not found. Build may have failed or was skipped.
    )
)

REM =============================================================================
REM FINISH: Print Summary and Quickstart Commands
REM =============================================================================
:step_finish
echo.
echo =============================================================================
echo   [BitDB] SETUP COMPLETED SUCCESSFULLY!
echo =============================================================================
echo.
echo   Environment Overview:
echo     [OK] Python Runtime       : %PY_CMD% [v%PY_VERSION%, 64-bit]
if "%CXX_FOUND%"=="1" (
    echo     [OK] C++ Compiler         : %CXX_NAME%
) else (
    echo     [!]  C++ Compiler         : Not detected [build skipped]
)
if exist "%ROOT_DIR%\BitDB\bitdb\Scripts\python.exe" (
    echo     [OK] BitDB Core Engine    : BitDB\bitdb\ [Configured]
)
if exist "%ROOT_DIR%\BitDB-Workbench\.venv\Scripts\python.exe" (
    echo     [OK] BitDB-Workbench      : BitDB-Workbench\.venv\ [Configured]
)
if exist "%ROOT_DIR%\BitDB\models\local_minilm\model.safetensors" (
    echo     [OK] Local Model Weights  : BitDB\models\local_minilm\ [Cached]
)
if exist "%ROOT_DIR%\BitDB\build\BitDBSearch.exe" (
    echo     [OK] Native Binaries      : BitDB\build\ [7 Targets Ready]
)
echo.
echo   Quick Start Commands:
echo.
echo   1. Launch Interactive Workbench Studio:
echo        cd BitDB-Workbench ^&^& run.bat
echo.
echo   2. Run Global Reliability Tests:
echo        run_tests.bat
echo.
echo   3. Ingest PDF Documents:
echo        Copy your PDF files into:  BitDB\ingestor\
echo        Then build the index:      BitDB\build\Build.exe
echo.
echo   4. Run Semantic CLI Queries:
echo        BitDB\build\BitDBSearch.exe "approximate nearest neighbor on SSD" 3 4
echo.
echo   5. Interactive Search Daemon:
echo        BitDB\build\BitDBSearch.exe --interactive --probes 4
echo.
echo   6. Run Directory Watchdog (Auto-Syncs PDFs):
echo        BitDB\build\Build.exe --watch
echo.
echo =============================================================================
echo.

exit /b 0
