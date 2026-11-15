# Installation and distribution

DOS-LLM supports Windows, macOS (Intel and Apple Silicon), and Linux.

## Recommended: install from a source checkout

Requirements: Python 3.10 or newer. The installer creates an isolated `.venv` inside the repository and installs the application and its dependencies.

### Windows (PowerShell)

```powershell
git clone https://github.com/zaysauro/DOS-LLM.git
cd DOS-LLM
Set-ExecutionPolicy -Scope Process Bypass
.\install.ps1
.\.venv\Scripts\dosllm.exe version
```

### macOS and Linux

```bash
git clone https://github.com/zaysauro/DOS-LLM.git
cd DOS-LLM
chmod +x install.sh
./install.sh
./.venv/bin/dosllm version
```

## Standalone binaries

The GitHub Actions workflow `.github/workflows/build-binaries.yml` builds standalone executables for Windows x64, macOS Intel, macOS Apple Silicon, and Linux x64. Trigger it manually from the Actions tab or push a version tag (for example, `v0.2.0`). The resulting files are attached to the GitHub Release for that tag.

Standalone builds bundle PyTorch and can therefore be large. They are convenience builds, not DOS-sized artifacts. macOS builds are not code-signed or notarized in this workflow; Gatekeeper may require the user to approve or remove quarantine according to local policy. Linux binaries should be built and tested against a compatible glibc baseline.

## Launch the desktop app\n\nAfter importing a trained checkpoint, start the offline desktop chat:\n\n```bash\ndosllm models import artifacts/checkpoint.pt --id my-model\ndosllm models list\ndosllm desktop\n```\n\nOn Windows, use the equivalent executable under `.venv\\Scripts\\dosllm.exe`. The desktop interface is built with Tkinter. Some Linux Python distributions package Tkinter separately (for Debian/Ubuntu, install `python3-tk`); on macOS, use a Python distribution that includes Tcl/Tk. The standalone release bundles the GUI runtime where supported.\n\nModels are copied into the local managed directory `~/.dosllm/models` (Windows: `%USERPROFILE%\\.dosllm\\models`). Set `DOSLLM_HOME` before launch to choose another location. Once the checkpoint is imported, local generation does not require network access.\n\n## Run

```bash
dosllm version
dosllm train --help
dosllm generate --checkpoint artifacts/checkpoint.pt --prompt "Olá"
dosllm export --checkpoint artifacts/checkpoint.pt --out artifacts/model-int8
```

The unified command forwards all arguments after the operation to the existing train, generate, or export command.

## Troubleshooting

- **Python not found:** install Python 3.10+ and reopen the terminal.
- **PowerShell blocks scripts:** run `Set-ExecutionPolicy -Scope Process Bypass` in the current PowerShell window.
- **PyTorch installation fails:** consult the official PyTorch installation selector for the correct CPU/CUDA build for the host.
- **Standalone binary is blocked on macOS:** this build is unsigned and not notarized. Only run binaries you trust.
