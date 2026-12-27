; Inno Setup 6 script for the ClipFlow Windows installer.
; Compile with: iscc /DAppVersion=0.0.1 /DSourceDir=..\..\dist\ClipFlow packaging\windows\clipflow.iss

#ifndef AppVersion
  #define AppVersion "0.0.1"
#endif

#ifndef SourceDir
  #define SourceDir "..\..\dist\ClipFlow"
#endif

#define AppName "ClipFlow"
#define AppPublisher "ClipFlow Authors"
#define AppURL "https://github.com/ClipFlow"
#define AppExeName "ClipFlowLive.exe"

[Setup]
AppId={{8D6B9E1C-4C2A-4D7E-9E55-2F7B6C1D4A90}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
AllowNoIcons=yes
LicenseFile=..\..\LICENSE
OutputDir=..\..\dist\installers
OutputBaseFilename=ClipFlow-{#AppVersion}-windows-x64-setup
SetupIconFile=..\..\clipflow\live\window\clipflow.ico
UninstallDisplayIcon={app}\{#AppExeName}
Compression=lzma2/max
; Keep matching blocks from FFmpeg and FFprobe in the compression window.
LZMADictionarySize=131072
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Install per-user by default so no administrator prompt is required.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesEnvironment=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "addtopath"; Description: "Add clipflow and clipflow-mcp to user PATH (recommended for AI agents)"; GroupDescription: "Command-line tools:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; AfterInstall: QueueRuntimeFile

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
const
  EnvKey = 'Environment';

var
  RuntimeFiles: String;

procedure CompactFiles(const Method, Files: String);
var
  ResultCode: Integer;
begin
  if Files = '' then
    Exit;
  { Compression is optional on unsupported volumes or restricted systems. }
  if not Exec(ExpandConstant('{sys}\compact.exe'), '/C /I /Q /EXE:' + Method + Files,
              ExpandConstant('{sys}'), SW_HIDE, ewWaitUntilTerminated, ResultCode) or
     (ResultCode <> 0) then
    Log(Format('Runtime compression incomplete (%d).', [ResultCode]));
end;

procedure CompactRuntimeFiles;
begin
  CompactFiles('XPRESS8K', RuntimeFiles);
  RuntimeFiles := '';
end;

procedure QueueRuntimeFile;
var
  Path, Ext: String;
  Size: Int64;
begin
  { Only target files just installed by this package. Never scan the install directory. }
  Path := ExpandConstant(CurrentFileName);
  if CompareText(Path, ExpandConstant('{app}\_internal\clipflow.pyz')) = 0 then
  begin
    CompactFiles('LZX', ' "' + Path + '"');
    Exit;
  end;
  Ext := Lowercase(ExtractFileExt(Path));
  if (Ext <> '.dll') and (Ext <> '.pyd') and (Ext <> '.exe') then
    Exit;
  if Pos(Lowercase(ExpandConstant('{app}\_internal\')), Lowercase(Path)) <> 1 then
    Exit;
  if not FileSize64(Path, Size) or (Size < 262144) then
    Exit;
  if Length(RuntimeFiles) + Length(Path) > 7000 then
    CompactRuntimeFiles;
  RuntimeFiles := RuntimeFiles + ' "' + Path + '"';
end;

function NormalizePathEntry(const Value: String): String;
begin
  Result := RemoveBackslashUnlessRoot(Trim(Value));
end;

function PathContains(const CurrentPath, Entry: String): Boolean;
var
  Normalized, Target, Part: String;
  SepPos: Integer;
begin
  Result := False;
  Target := Lowercase(NormalizePathEntry(Entry));
  Normalized := CurrentPath;
  while Normalized <> '' do
  begin
    SepPos := Pos(';', Normalized);
    if SepPos = 0 then
    begin
      Part := Normalized;
      Normalized := '';
    end
    else
    begin
      Part := Copy(Normalized, 1, SepPos - 1);
      Delete(Normalized, 1, SepPos);
    end;
    if Lowercase(NormalizePathEntry(Part)) = Target then
    begin
      Result := True;
      Exit;
    end;
  end;
end;

procedure AddToUserPath(const Entry: String);
var
  CurrentPath: String;
begin
  if not RegQueryStringValue(HKCU, EnvKey, 'Path', CurrentPath) then
    CurrentPath := '';
  if PathContains(CurrentPath, Entry) then
    Exit;
  if (CurrentPath <> '') and (CurrentPath[Length(CurrentPath)] <> ';') then
    CurrentPath := CurrentPath + ';';
  CurrentPath := CurrentPath + Entry;
  RegWriteExpandStringValue(HKCU, EnvKey, 'Path', CurrentPath);
end;

procedure RemoveFromUserPath(const Entry: String);
var
  CurrentPath, Remaining, Part, Updated, Target: String;
  SepPos: Integer;
begin
  if not RegQueryStringValue(HKCU, EnvKey, 'Path', CurrentPath) then
    Exit;
  Target := Lowercase(NormalizePathEntry(Entry));
  Remaining := CurrentPath;
  Updated := '';
  while Remaining <> '' do
  begin
    SepPos := Pos(';', Remaining);
    if SepPos = 0 then
    begin
      Part := Remaining;
      Remaining := '';
    end
    else
    begin
      Part := Copy(Remaining, 1, SepPos - 1);
      Delete(Remaining, 1, SepPos);
    end;
    if (Trim(Part) <> '') and (Lowercase(NormalizePathEntry(Part)) <> Target) then
    begin
      if Updated <> '' then
        Updated := Updated + ';';
      Updated := Updated + Part;
    end;
  end;
  RegWriteExpandStringValue(HKCU, EnvKey, 'Path', Updated);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    CompactRuntimeFiles;
    if WizardIsTaskSelected('addtopath') then
      AddToUserPath(ExpandConstant('{app}'));
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
    RemoveFromUserPath(ExpandConstant('{app}'));
end;
