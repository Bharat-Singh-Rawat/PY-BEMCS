; Inno Setup script for the PYBEMCS-3D Windows installer.
;   iscc /DAppVersion=2.0.0 /DStageDir=<install tree> /DOutDir=<dir> pybemcs3d.iss
; The install tree comes from `cmake --install` (executable + runtime DLLs)
; followed by windeployqt (Qt plugins); see .github/workflows/release-bemcs3d.yml.
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef StageDir
  #define StageDir "..\..\..\stage"
#endif
#ifndef OutDir
  #define OutDir "."
#endif

[Setup]
AppId={{05140BF1-7504-4828-AE34-C1E9AA3B383D}
AppName=PYBEMCS-3D
AppVersion={#AppVersion}
AppPublisher=Dr. Bharat Singh Rawat
AppPublisherURL=https://github.com/Bharat-Singh-Rawat/PY-BEMCS
DefaultDirName={autopf}\PYBEMCS-3D
DefaultGroupName=PYBEMCS-3D
DisableProgramGroupPage=yes
LicenseFile=..\..\..\LICENSE
OutputDir={#OutDir}
OutputBaseFilename=PYBEMCS-3D_v{#AppVersion}-windows-x64-setup
SetupIconFile=pybemcs3d.ico
UninstallDisplayIcon={app}\bin\PYBEMCS3D.exe
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop icon"; GroupDescription: "Additional icons:"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "pybemcs3d.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\PYBEMCS-3D"; Filename: "{app}\bin\PYBEMCS3D.exe"; IconFilename: "{app}\pybemcs3d.ico"
Name: "{group}\Uninstall PYBEMCS-3D"; Filename: "{uninstallexe}"
Name: "{autodesktop}\PYBEMCS-3D"; Filename: "{app}\bin\PYBEMCS3D.exe"; IconFilename: "{app}\pybemcs3d.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\bin\PYBEMCS3D.exe"; Description: "Launch PYBEMCS-3D"; Flags: nowait postinstall skipifsilent
