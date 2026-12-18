#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

[Setup]
AppId={{8E9F4A2C-2B67-4D62-9F53-7B40A4C8F102}
AppName=Deformator
AppVersion={#AppVersion}
AppPublisher=Deformator Contributors
AppPublisherURL=https://github.com/lsooxlla8/Deformator
AppSupportURL=https://github.com/lsooxlla8/Deformator/issues
DefaultDirName={autopf}\Deformator
DefaultGroupName=Deformator
DisableProgramGroupPage=yes
LicenseFile=..\..\LICENSE
OutputDir=..\..\dist
OutputBaseFilename=Deformator-{#AppVersion}-windows-x86_64-setup
SetupIconFile=..\..\assets\icons\deformator.ico
UninstallDisplayIcon={app}\deformator-app.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\..\target\release\deformator-app.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\target\release\deformator.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\assets\icons\deformator.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Deformator"; Filename: "{app}\deformator-app.exe"; IconFilename: "{app}\deformator.ico"
Name: "{autodesktop}\Deformator"; Filename: "{app}\deformator-app.exe"; IconFilename: "{app}\deformator.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\deformator-app.exe"; Description: "{cm:LaunchProgram,Deformator}"; Flags: nowait postinstall skipifsilent
