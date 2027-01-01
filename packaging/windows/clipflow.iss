; Inno Setup 6 script for the ClipFlow Windows installer.
; Compile with: iscc /DAppVersion=0.1.0 /DSourceDir=..\..\dist\ClipFlow packaging\windows\clipflow.iss

#ifndef AppVersion
  #define AppVersion "0.1.0"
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
; The workspace and PATH belong to the current user.
PrivilegesRequired=lowest
ChangesEnvironment=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "mcp"; Description: "Connect ClipFlow MCP to Codex, Claude Code and Gemini CLI for this user (restart clients after setup)"; GroupDescription: "AI assistants:"; Check: OfferMcp
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "addtopath"; Description: "Add clipflow and clipflow-mcp to user PATH (recommended for AI agents)"; GroupDescription: "Command-line tools:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; AfterInstall: QueueRuntimeFile

[Dirs]
Name: "{localappdata}\ClipFlow\Workspace"; Flags: uninsneveruninstall

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{code:LiveWorkspace}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{code:LiveWorkspace}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; WorkingDir: "{code:LiveWorkspace}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
const
  EnvKey = 'Environment';
  InstallerKey = 'Software\ClipFlow\Installer';

var
  RuntimeFiles: String;

function OfferMcp: Boolean;
begin
  { Silent Live updates should never opt users into new integrations. }
  Result := (not WizardSilent) or (ExpandConstant('{param:MCP|0}') = '1');
end;

function LiveWorkspace(Param: String): String;
begin
  { Keep projects from earlier shortcut launches visible after an upgrade. }
  if DirExists(ExpandConstant('{app}\output\live')) then
    Result := ExpandConstant('{app}')
  else
    Result := ExpandConstant('{localappdata}\ClipFlow\Workspace');
end;

procedure CompactRuntimeFiles;
var
  ResultCode: Integer;
begin
  if RuntimeFiles = '' then
    Exit;
  { Compression is optional on unsupported volumes or restricted systems. }
  if not Exec(ExpandConstant('{sys}\compact.exe'), '/C /I /Q /EXE:LZX' + RuntimeFiles,
              ExpandConstant('{sys}'), SW_HIDE, ewWaitUntilTerminated, ResultCode) or
     (ResultCode <> 0) then
    Log(Format('Runtime compression incomplete (%d).', [ResultCode]));
  RuntimeFiles := '';
end;

procedure QueueRuntimeFile;
var
  Path: String;
  Size: Int64;
begin
  { Only target files just installed by this package. Never scan the install directory. }
  Path := ExpandConstant(CurrentFileName);
  if Pos(Lowercase(ExpandConstant('{app}\')), Lowercase(Path)) <> 1 then
    Exit;
  if not FileSize64(Path, Size) or (Size < 16384) then
    Exit;
  if Length(RuntimeFiles) + Length(Path) > 7000 then
    CompactRuntimeFiles;
  RuntimeFiles := RuntimeFiles + ' "' + Path + '"';
end;

function NormalizePathEntry(const Value: String): String;
begin
  Result := RemoveBackslashUnlessRoot(RemoveQuotes(Trim(Value)));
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

function RegGetValueType(Key: Integer; SubKey, Name: String; Flags: Cardinal;
  var ValueType: Cardinal; Data, Size: Integer): Integer;
  external 'RegGetValueW@advapi32.dll stdcall';

function WriteUserPath(const Value: String): Boolean;
var
  ValueType: Cardinal;
begin
  Result := False;
  if RegValueExists(HKCU, EnvKey, 'Path') then
  begin
    { Query without expanding references such as %USERPROFILE%. }
    if RegGetValueType(HKCU, EnvKey, 'Path', $10000006, ValueType, 0, 0) <> 0 then
      Exit;
    if ValueType = 1 then
    begin
      Result := RegWriteStringValue(HKCU, EnvKey, 'Path', Value);
      Exit;
    end;
  end;
  Result := RegWriteExpandStringValue(HKCU, EnvKey, 'Path', Value);
end;

function AddToUserPath(const Entry: String): Boolean;
var
  CurrentPath, Previous: String;
  Missing: Boolean;
begin
  Result := False;
  if Pos(';', Entry) <> 0 then
    Exit;
  Missing := not RegQueryStringValue(HKCU, EnvKey, 'Path', CurrentPath);
  if Missing then
  begin
    if RegValueExists(HKCU, EnvKey, 'Path') then
      Exit;
    CurrentPath := '';
  end;
  if PathContains(CurrentPath, Entry) then
  begin
    Result := True;
    Exit;
  end;
  Previous := CurrentPath;
  if (CurrentPath <> '') and (CurrentPath[Length(CurrentPath)] <> ';') then
    CurrentPath := CurrentPath + ';';
  if not RegWriteStringValue(HKCU, InstallerKey, 'PathEntry', Entry) then
    Exit;
  if Missing then
    RegWriteStringValue(HKCU, InstallerKey, 'PathState', 'missing')
  else if (Previous <> '') and (Previous = CurrentPath) then
    RegWriteStringValue(HKCU, InstallerKey, 'PathState', 'trailing')
  else
    RegDeleteValue(HKCU, InstallerKey, 'PathState');
  Result := WriteUserPath(CurrentPath + Entry);
  if not Result then
    RegDeleteValue(HKCU, InstallerKey, 'PathEntry');
end;

procedure RemoveFromUserPath(const Entry: String);
var
  CurrentPath, Owned, State: String;
  Start, Count: Integer;
begin
  if not RegQueryStringValue(HKCU, InstallerKey, 'PathEntry', Owned) or
     (CompareText(Owned, Entry) <> 0) then
    Exit;
  if RegQueryStringValue(HKCU, EnvKey, 'Path', CurrentPath) then
  begin
    { Remove one exact entry and its separator, preserving all other entries. }
    Start := Pos(';' + Owned + ';', ';' + CurrentPath + ';');
    if Start > 0 then
    begin
      RegQueryStringValue(HKCU, InstallerKey, 'PathState', State);
      Count := Length(Owned) + 1;
      if (State = 'trailing') and (Start + Length(Owned) > Length(CurrentPath)) then
        Count := Length(Owned)
      else if Start > 1 then
        Start := Start - 1;
      Delete(CurrentPath, Start, Count);
      if (State = 'missing') and (CurrentPath = '') then
        RegDeleteValue(HKCU, EnvKey, 'Path')
      else if not WriteUserPath(CurrentPath) then
        Log('Could not remove ClipFlow from the user PATH.');
    end;
  end;
  RegDeleteValue(HKCU, InstallerKey, 'PathEntry');
  RegDeleteValue(HKCU, InstallerKey, 'PathState');
  RegDeleteKeyIfEmpty(HKCU, InstallerKey);
end;

procedure ConfigureMcp(Remove: Boolean);
var
  Args: String;
  ResultCode: Integer;
begin
  Args := 'setup-mcp --server "' + ExpandConstant('{app}\clipflow-mcp.exe') +
          '" --workspace "' + LiveWorkspace('') + '"';
  if Remove then
    Args := Args + ' --remove';
  if not Exec(ExpandConstant('{app}\clipflow.exe'), Args, ExpandConstant('{app}'),
              SW_HIDE, ewWaitUntilTerminated, ResultCode) or (ResultCode <> 0) then
  begin
    Log('Could not update all ClipFlow MCP registrations.');
    if not Remove then
      SuppressibleMsgBox('Some MCP clients could not be configured. Close the clients, check their settings and run setup again.', mbInformation, MB_OK, IDOK);
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    CompactRuntimeFiles;
    if WizardIsTaskSelected('mcp') then
      ConfigureMcp(False);
    if WizardIsTaskSelected('addtopath') then
      if not AddToUserPath(ExpandConstant('{app}')) then
      begin
        Log('Unable to register the ClipFlow command-line tools in PATH.');
        SuppressibleMsgBox('ClipFlow is installed. To use the command-line tools, run them directly from ' +
          ExpandConstant('{app}') + '.', mbInformation, MB_OK, IDOK);
      end;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
  begin
    if FileExists(ExpandConstant('{app}\.clipflow-mcp.json')) then
      ConfigureMcp(True);
    RemoveFromUserPath(ExpandConstant('{app}'));
  end;
end;
