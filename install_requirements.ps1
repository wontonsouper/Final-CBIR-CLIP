# Optional installer script for Windows PowerShell.
# Run as: Open PowerShell, cd to this folder, then: .\install_requirements.ps1

param(
    [switch]$UseVenv = $false,
    [ValidateSet("cpu","cuda")]
    [string]$TorchVariant = "cpu",   # choose "cpu" or "cuda"
    [string]$CudaVersion = "cu118"   # only used if TorchVariant = "cuda" (example: cu118, cu117)
)

$here = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $here

Write-Host "Using Python executable:"
python --version
Write-Host "`n1) (Optional) Create/activate virtual environment"
if ($UseVenv) {
    if (-not (Test-Path ".venv")) {
        python -m venv .venv
        Write-Host "Created .venv"
    }
    Write-Host "Activating .venv..."
    & .\.venv\Scripts\Activate.ps1
}

Write-Host "`n2) Upgrade pip and build tools"
python -m pip install --upgrade pip setuptools wheel

Write-Host "`n3) Try to install pyarrow as a binary wheel (fast fail if not available)"
try {
    python -m pip install --only-binary=:all: pyarrow -q
    Write-Host "pyarrow (binary wheel) installed successfully."
} catch {
    Write-Host "Could not install a prebuilt pyarrow wheel via pip. This usually means no wheel exists for your Python/OS combination."
    Write-Host "Attempting to install cmake (so a build might succeed) and then retry streamlit install via pip..."
    python -m pip install cmake -q
    try {
        python -m pip install streamlit -q
        Write-Host "streamlit installed via pip (after installing cmake)."
    } catch {
        Write-Host "`nPIP install failed to build pyarrow (cmake-based build). On Windows it's strongly recommended to use conda for pyarrow."
        Write-Host "If you have Anaconda/Miniconda installed, run the following in a conda prompt (recommended):"
        Write-Host ""
        Write-Host "conda create -n clipenv python=3.10 -y"
        Write-Host "conda activate clipenv"
        Write-Host "conda install -c conda-forge pyarrow streamlit numpy pillow opencv scikit-image -y"
        Write-Host "python -m pip install git+https://github.com/openai/CLIP.git piq"
        Write-Host ""
        Write-Host "If you do NOT have conda, install Miniconda: https://docs.conda.io/en/latest/miniconda.html"
        exit 1
    }
    exit 0
}

Write-Host "`n4) Install remaining requirements from requirements.txt"
python -m pip install -r .\requirements.txt

Write-Host "`n5) Ensure Faiss and PyTorch are installed (platform dependent)"
Write-Host "- For CPU-only PyTorch and faiss-cpu (pip):"
Write-Host "  python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"
Write-Host "  python -m pip install faiss-cpu"
Write-Host ""
Write-Host "- If you need GPU versions or if pip fails on your platform, use conda:"
Write-Host "  conda install -c pytorch pytorch torchvision torchaudio"
Write-Host "  conda install -c conda-forge faiss-cpu"
Write-Host ""
Write-Host "Done. Try running: streamlit run streamlit_app.py"
