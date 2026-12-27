"""Select the shared Windows archive before PyInstaller installs its importer."""

import sys

# Only built-in modules are available at this point in the bootloader.
sys._pyinstaller_pyz = sys._MEIPASS + "\\clipflow.pyz"
