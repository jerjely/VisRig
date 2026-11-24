; Inno Setup script for VisRig. Per-user install, no admin rights needed.
; iscc /DMyVersion=1.2.3 install\visrig.iss   (run from the repository root after PyInstaller)
#ifndef MyVersion
  #define MyVersion "0.0.0"
#endif

[Setup]
AppId={{5C2A9D47-81E3-4F6B-A0D9-3E7B2C914F58}
AppName=VisRig
AppVersion={#MyVersion}
AppVerName=VisRig {#MyVersion}
AppPublisher=Gergely Szarka
AppPublisherURL=https://github.com/jerjely/VisRig
DefaultDirName={autopf}\VisRig
DefaultGroupName=VisRig
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=VisRig-{#MyVersion}-Windows-setup
SetupIconFile=..\assets\icon\visrig.ico
UninstallDisplayIcon={app}\VisRig.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\LICENSE

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"; Flags: unchecked

[Files]
Source: "..\dist\VisRig\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\VisRig"; Filename: "{app}\VisRig.exe"
Name: "{group}\Uninstall VisRig"; Filename: "{uninstallexe}"
Name: "{autodesktop}\VisRig"; Filename: "{app}\VisRig.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\VisRig.exe"; Description: "Start VisRig"; Flags: nowait postinstall skipifsilent
