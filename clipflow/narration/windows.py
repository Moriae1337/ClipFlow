"""Offline Windows speech through the inbox .NET Framework runtime."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# The script is fixed. User text travels only as JSON on stdin.
_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech
$s = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $p = [Console]::In.ReadToEnd()
    $p = ConvertFrom-Json -InputObject $p
    if (!$p.path) {
        $voices = @(foreach ($v in $s.GetInstalledVoices()) {
            if ($v.Enabled) {
                @{name=$v.VoiceInfo.Name; language=$v.VoiceInfo.Culture.Name; id=$v.VoiceInfo.Id}
            }
        })
        ConvertTo-Json -InputObject @{voices=$voices; default=$s.Voice.Name} -Depth 4 -Compress
    } else {
        $s.SelectVoice($p.voice)
        if ($s.Voice.Name -cne $p.voice) { throw 'Voice unavailable' }
        # Zira's default 22050 Hz file can report progress on a 16000 Hz clock.
        $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
            16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
            [System.Speech.AudioFormat.AudioChannel]::Mono)
        $s.SetOutputToWaveFile($p.path, $format)
        Register-ObjectEvent -InputObject $s -EventName SpeakProgress -SourceIdentifier word
        $s.Speak([string]$p.text)
        $s.SetOutputToNull()
        Unregister-Event -SourceIdentifier word
        $words = @(foreach ($e in Get-Event -SourceIdentifier word -ErrorAction SilentlyContinue) {
            @{text=$e.SourceEventArgs.Text; start=$e.SourceEventArgs.AudioPosition.TotalSeconds}
        })
        ConvertTo-Json -InputObject $words -Compress
    }
} finally { $s.Dispose() }
exit 0
"""


def _run(**payload):
    if sys.platform != "win32":
        raise ValueError("Windows System.Speech is unavailable on this platform.")
    try:
        powershell = (
            Path(os.environ.get("SystemRoot", "C:/Windows"))
            / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        result = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command", _SCRIPT],
            input=json.dumps(payload).encode(),
            capture_output=True,
            check=True,
            timeout=120,
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        raise ValueError("Windows System.Speech failed. Check installed voices and PowerShell.") from None


def inventory() -> dict:
    """List enabled local voices and the current default."""
    return _run()


def speak(text: str, voice: str) -> tuple[bytes, list]:
    """Return complete WAV bytes and SpeakProgress word starts, when emitted."""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "voice.wav"
        words = _run(text=text, voice=voice, path=str(path))
        # PowerShell queues progress callbacks asynchronously.
        return path.read_bytes(), sorted(words, key=lambda item: item["start"])
