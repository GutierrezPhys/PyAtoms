; SPDX-License-Identifier: GPL-3.0-or-later
; PyAtoms Windows Installer
; @author: Jacob

#define MyAppName "PyAtoms"
#define MyAppVersion "2.1.4"
#define PythonVersion "3.13.17"
#define PythonArchive "python-3.13.17-amd64.zip"
#define PythonURL "https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.zip"
#define PythonHash "b26ca4b4ee51e157836049934d2b8eabd55939be296f3130254251b6df96ec2f"
#define PyAtomsWheel "pyatoms_spm-2.1.4-py3-none-any.whl"

[Setup]
AppId=GutierrezPhys.PyAtoms.Online
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher=GutierrezPhys
AppPublisherURL=https://github.com/GutierrezPhys/PyAtoms
AppSupportURL=https://github.com/GutierrezPhys/PyAtoms/issues
AppUpdatesURL=https://github.com/GutierrezPhys/PyAtoms

DefaultDirName={localappdata}\Programs\PyAtomsOnline
DefaultGroupName={#MyAppName}
DisableDirPage=yes
DisableProgramGroupPage=yes
UsePreviousAppDir=no

PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0

OutputDir=..\..\installer_output
OutputBaseFilename=PyAtoms-Online-Setup-{#MyAppVersion}

SetupIconFile=pyatoms.ico
UninstallDisplayName={#MyAppName}
UninstallDisplayIcon={app}\pyatoms.ico

Compression=lzma2
SolidCompression=yes
WizardStyle=modern
SetupLogging=yes
ExtraDiskSpaceRequired=1073741824

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "requirements-online-2.1.4.txt"; Flags: dontcopy noencryption
Source: "..\..\dist\2.1.4-licensed-final\{#PyAtomsWheel}"; Flags: dontcopy noencryption; Hash: "fee8ebc0cfb1db74372cccffa5053d01d0537ddf3346de30e1e6777c7d2f6839"

Source: "pyatoms.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\CITATION.cff"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: "-I -m pyatoms.PyAtoms_GUI"; WorkingDir: "{userdocs}"; IconFilename: "{app}\pyatoms.ico"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: "-I -m pyatoms.PyAtoms_GUI"; WorkingDir: "{userdocs}"; IconFilename: "{app}\pyatoms.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-I -m pyatoms.PyAtoms_GUI"; WorkingDir: "{userdocs}"; Description: "Launch PyAtoms"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\python"
Type: dirifempty; Name: "{app}"

[Code]
var
  DownloadPage: TDownloadWizardPage;
  InstallPage: TOutputMarqueeProgressWizardPage;
  InstallRoot: String;
  OwnsInstallRoot: Boolean;
  RuntimeReady: Boolean;
  InstallCompleted: Boolean;

procedure InitializeWizard();
begin
  DownloadPage := CreateDownloadPage(
    'Downloading Python',
    'Downloading the private Python runtime from python.org.',
    nil
  );

  DownloadPage.ShowBaseNameInsteadOfUrl := True;

  InstallPage := CreateOutputMarqueeProgressPage(
    'Installing PyAtoms',
    'Preparing PyAtoms and its dependencies.'
  );
end;

function PSQuote(const Value: String): String;
var
  Escaped: String;
begin
  Escaped := Value;
  StringChangeEx(Escaped, '''', '''''', True);
  Result := '''' + Escaped + '''';
end;

procedure RunChecked(const Filename, Params, Status: String);
var
  ResultCode: Integer;
begin
  InstallPage.SetText(Status, '');
  InstallPage.Animate;

  if not ExecAndLogOutput(Filename, Params, InstallRoot,
    SW_SHOWNORMAL, ewWaitUntilTerminated, ResultCode, nil) then
  begin
    RaiseException(Status + ' failed: ' + SysErrorMessage(ResultCode));
  end;

  if ResultCode <> 0 then
  begin
    RaiseException(Status + ' failed with exit code ' + IntToStr(ResultCode));
  end;
end;

procedure CleanupFailedInstall();
begin
  if OwnsInstallRoot and DirExists(InstallRoot) then
  begin
    if DelTree(InstallRoot, True, True, True) then
      OwnsInstallRoot := False
    else
      Log('Could not completely remove the partial installation.');
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  PythonExe: String;
  ArchivePath: String;
  RequirementsPath: String;
  WheelPath: String;
  ExtractCommand: String;
begin
  Result := '';

  if RuntimeReady then
    Exit;

  InstallRoot := ExpandConstant('{app}');

  { protect existing installations but allow empty directories }
  if DirExists(InstallRoot) then
  begin
    if not RemoveDir(InstallRoot) then
    begin
      Result := 'The destination folder already exists. Uninstall the existing PyAtoms installation before continuing.';
      Exit;
    end;
  end;

  if not ForceDirectories(InstallRoot) then
  begin
    Result := 'Could not create the PyAtoms installation directory.';
    Exit;
  end;

  OwnsInstallRoot := True;

  try
    { download and verify the official Python archive }
    DownloadPage.Clear;
    DownloadPage.Add('{#PythonURL}', '{#PythonArchive}', '{#PythonHash}');

    DownloadPage.Show;
    try
      DownloadPage.Download;
    finally
      DownloadPage.Hide;
    end;

    ArchivePath := ExpandConstant('{tmp}\{#PythonArchive}');
    PythonExe := InstallRoot + '\python\python.exe';

    ExtractTemporaryFile('requirements-online-2.1.4.txt');
    ExtractTemporaryFile('{#PyAtomsWheel}');

    RequirementsPath := ExpandConstant('{tmp}\requirements-online-2.1.4.txt');
    WheelPath := ExpandConstant('{tmp}\{#PyAtomsWheel}');

    InstallPage.Show;
    try
      { extract using Windows PowerShell }
      ExtractCommand := '$ErrorActionPreference = ''Stop''; Expand-Archive -LiteralPath ' +
        PSQuote(ArchivePath) + ' -DestinationPath ' +
        PSQuote(InstallRoot + '\python');

      RunChecked(
        ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
        '-NoLogo -NoProfile -NonInteractive -Command ' + AddQuotes(ExtractCommand),
        'Extracting Python'
      );

      { download and install verified dependency wheels }
      RunChecked(
        PythonExe,
        '-I -m pip --isolated --disable-pip-version-check install --no-input --no-cache-dir --no-warn-script-location --only-binary=:all: --require-hashes --index-url https://pypi.org/simple -r ' + AddQuotes(RequirementsPath),
        'Installing scientific and graphical dependencies'
      );

      { install the included PyAtoms wheel }
      RunChecked(
        PythonExe,
        '-I -m pip --isolated --disable-pip-version-check install --no-input --no-index --no-deps --no-warn-script-location ' + AddQuotes(WheelPath),
        'Installing PyAtoms'
      );

      { verify the installed environment }
      RunChecked(
        PythonExe,
        '-I -m pip check',
        'Checking installed dependencies'
      );

      RunChecked(
        PythonExe,
        '-I -c "from pyatoms.PyAtoms_GUI import main"',
        'Verifying PyAtoms'
      );

      RuntimeReady := True;

    finally
      InstallPage.Hide;
    end;

  except
    Result := GetExceptionMessage;
    Log(Result);
    CleanupFailedInstall();
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssDone then
    InstallCompleted := True;
end;

procedure DeinitializeSetup();
begin
  if not InstallCompleted then
    CleanupFailedInstall();
end;