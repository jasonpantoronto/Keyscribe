; Keyscribe installer (NSIS 3, Modern UI 2)
Unicode true
ManifestDPIAware true
ManifestSupportedOS Win10

!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "FileFunc.nsh"
!include "x64.nsh"
!include "WinVer.nsh"

!ifndef VERSION
  !define VERSION "1.3.0"
!endif
!define APPNAME "Keyscribe"
!define PUBLISHER "Keyscribe"
!define UNINSTKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\Keyscribe"
!define REGKEY "Software\Keyscribe"

Name "${APPNAME}"
Caption "${APPNAME} ${VERSION} Setup"
OutFile "${OUTFILE}"
InstallDir "$PROGRAMFILES64\${APPNAME}"
InstallDirRegKey HKLM "${REGKEY}" "InstallDir"
RequestExecutionLevel admin
SetCompressor /SOLID lzma
SetCompressorDictSize 64
SetDatablockOptimize on
BrandingText "${APPNAME} ${VERSION}"
ShowInstDetails nevershow
ShowUninstDetails nevershow

VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "${APPNAME}"
VIAddVersionKey "CompanyName" "${PUBLISHER}"
VIAddVersionKey "FileDescription" "${APPNAME} Setup"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "${PUBLISHER}"

; ---------------------------------------------------------------- look & feel
!define MUI_ICON "${ART}\keyscribe.ico"
!define MUI_UNICON "${ART}\keyscribe.ico"
!define MUI_WELCOMEFINISHPAGE_BITMAP "${ART}\wizard.bmp"
!define MUI_UNWELCOMEFINISHPAGE_BITMAP "${ART}\wizard.bmp"
!define MUI_HEADERIMAGE
!define MUI_HEADERIMAGE_RIGHT
!define MUI_HEADERIMAGE_BITMAP "${ART}\header.bmp"
!define MUI_HEADERIMAGE_UNBITMAP "${ART}\header.bmp"
!define MUI_ABORTWARNING
!define MUI_COMPONENTSPAGE_SMALLDESC

!define MUI_WELCOMEPAGE_TITLE "Welcome to ${APPNAME}"
!define MUI_WELCOMEPAGE_TEXT "Keyscribe turns any song into piano sheet music — notes for both hands, tempo, time signature, chord symbols and lyrics.$\r$\n$\r$\nOn first launch Keyscribe downloads its AI engine (about 7 GB) into the folder you choose next. Everything then runs privately on your PC.$\r$\n$\r$\nClick Next to continue."
!insertmacro MUI_PAGE_WELCOME

!define MUI_DIRECTORYPAGE_TEXT_TOP "Choose where to install Keyscribe.$\r$\n$\r$\nThe AI engine and models (about 11 GB, or up to 14 GB with the optional High and Maximum accuracy models) are stored in this folder too, so pick a drive with plenty of free space — a fast SSD is ideal."
!insertmacro MUI_PAGE_DIRECTORY

!define MUI_COMPONENTSPAGE_TEXT_TOP "Choose the extras you want. Keyscribe itself is always installed."
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES

!define MUI_FINISHPAGE_TITLE "Keyscribe is installed"
!define MUI_FINISHPAGE_TEXT "Keyscribe is ready. When it opens for the first time it will offer to download its AI engine — just click Install."
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_TEXT "Open Keyscribe now"
!define MUI_FINISHPAGE_RUN_FUNCTION LaunchAsUser
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

; ---------------------------------------------------------------- helpers
Function LaunchAsUser
  ; start Keyscribe un-elevated (through Explorer) so drag & drop from Explorer works
  Exec '"$WINDIR\explorer.exe" "$INSTDIR\Keyscribe.exe"'
FunctionEnd

!macro CloseRunningApp UN
Function ${UN}CloseRunningApp
  StrCpy $1 0
  loop:
    FindWindow $0 "" "Keyscribe"
    ${If} $0 == 0
      Return
    ${EndIf}
    IntOp $1 $1 + 1
    ${If} $1 > 1
      MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "Keyscribe is still open.$\r$\n$\r$\nPlease close it, then click Retry." IDRETRY loop
      Abort
    ${EndIf}
    SendMessage $0 ${WM_CLOSE} 0 0 /TIMEOUT=5000
    Sleep 1500
    Goto loop
FunctionEnd
!macroend
!insertmacro CloseRunningApp ""
!insertmacro CloseRunningApp "un."

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "Keyscribe requires 64-bit Windows 10 or Windows 11."
    Abort
  ${EndIf}
  ${IfNot} ${AtLeastWin10}
    MessageBox MB_ICONSTOP "Keyscribe requires Windows 10 or Windows 11."
    Abort
  ${EndIf}
  SetRegView 64
FunctionEnd

Function .onVerifyInstDir
  ; refuse obviously unsuitable folders (drive roots and Windows folders)
  StrLen $0 $INSTDIR
  ${If} $0 <= 3
    Abort
  ${EndIf}
FunctionEnd

; ---------------------------------------------------------------- sections
Section "Keyscribe (required)" SecMain
  SectionIn RO
  Call CloseRunningApp
  SetOutPath "$INSTDIR"
  ; replace program files, keep the downloaded AI engine and models
  RMDir /r "$INSTDIR\app"
  RMDir /r "$INSTDIR\runtime"
  File "${STAGE}\Keyscribe.exe"
  File "${STAGE}\keyscribe.ico"
  File /r "${STAGE}\app"
  File /r "${STAGE}\runtime"
  File /r "${STAGE}\licenses"
  CreateDirectory "$INSTDIR\engine"
  CreateDirectory "$INSTDIR\models"
  ; the app (running as a normal user) downloads its AI engine into these two folders
  nsExec::ExecToLog 'icacls "$INSTDIR\engine" /grant *S-1-5-32-545:(OI)(CI)M /T /C /Q'
  nsExec::ExecToLog 'icacls "$INSTDIR\models" /grant *S-1-5-32-545:(OI)(CI)M /T /C /Q'

  WriteUninstaller "$INSTDIR\Uninstall Keyscribe.exe"
  WriteRegStr HKLM "${REGKEY}" "InstallDir" "$INSTDIR"
  WriteRegStr HKLM "${REGKEY}" "Version" "${VERSION}"
  WriteRegStr HKLM "${UNINSTKEY}" "DisplayName" "${APPNAME}"
  WriteRegStr HKLM "${UNINSTKEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKLM "${UNINSTKEY}" "Publisher" "${PUBLISHER}"
  WriteRegStr HKLM "${UNINSTKEY}" "DisplayIcon" "$INSTDIR\Keyscribe.exe,0"
  WriteRegStr HKLM "${UNINSTKEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKLM "${UNINSTKEY}" "UninstallString" '"$INSTDIR\Uninstall Keyscribe.exe"'
  WriteRegStr HKLM "${UNINSTKEY}" "QuietUninstallString" '"$INSTDIR\Uninstall Keyscribe.exe" /S'
  WriteRegDWORD HKLM "${UNINSTKEY}" "NoModify" 1
  WriteRegDWORD HKLM "${UNINSTKEY}" "NoRepair" 1
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  IntOp $0 $0 + 0
  WriteRegDWORD HKLM "${UNINSTKEY}" "EstimatedSize" "$0"

  SetShellVarContext all
  CreateShortCut "$SMPROGRAMS\Keyscribe.lnk" "$INSTDIR\Keyscribe.exe" "" "$INSTDIR\Keyscribe.exe" 0 SW_SHOWNORMAL "" "Turn any song into piano sheet music"
  ; reserve room for the AI engine downloaded on first launch (~11 GB)
  AddSize 11000000
SectionEnd

Section "Desktop shortcut" SecDesktop
  SetShellVarContext all
  CreateShortCut "$DESKTOP\Keyscribe.lnk" "$INSTDIR\Keyscribe.exe" "" "$INSTDIR\Keyscribe.exe" 0 SW_SHOWNORMAL "" "Turn any song into piano sheet music"
SectionEnd

!macro AddContext EXT
  WriteRegStr HKLM "Software\Classes\SystemFileAssociations\${EXT}\shell\Keyscribe" "" "Create sheet music with Keyscribe"
  WriteRegStr HKLM "Software\Classes\SystemFileAssociations\${EXT}\shell\Keyscribe" "Icon" "$INSTDIR\Keyscribe.exe,0"
  WriteRegStr HKLM "Software\Classes\SystemFileAssociations\${EXT}\shell\Keyscribe\command" "" '"$INSTDIR\Keyscribe.exe" "%1"'
!macroend
!macro RemoveContext EXT
  DeleteRegKey HKLM "Software\Classes\SystemFileAssociations\${EXT}\shell\Keyscribe"
!macroend

Section "Right-click menu for audio files" SecContext
  !insertmacro AddContext ".mp3"
  !insertmacro AddContext ".wav"
  !insertmacro AddContext ".flac"
  !insertmacro AddContext ".m4a"
  !insertmacro AddContext ".aac"
  !insertmacro AddContext ".ogg"
  !insertmacro AddContext ".opus"
  !insertmacro AddContext ".wma"
  !insertmacro AddContext ".aiff"
  WriteRegDWORD HKLM "${REGKEY}" "ContextMenu" 1
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecMain} "The Keyscribe app."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecDesktop} "Put a Keyscribe shortcut on the desktop."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecContext} "Right-click any song in File Explorer and choose “Create sheet music with Keyscribe”."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

; ---------------------------------------------------------------- uninstaller
Function un.onInit
  SetRegView 64
FunctionEnd

Section "Uninstall"
  Call un.CloseRunningApp
  SetShellVarContext all
  Delete "$SMPROGRAMS\Keyscribe.lnk"
  Delete "$DESKTOP\Keyscribe.lnk"
  !insertmacro RemoveContext ".mp3"
  !insertmacro RemoveContext ".wav"
  !insertmacro RemoveContext ".flac"
  !insertmacro RemoveContext ".m4a"
  !insertmacro RemoveContext ".aac"
  !insertmacro RemoveContext ".ogg"
  !insertmacro RemoveContext ".opus"
  !insertmacro RemoveContext ".wma"
  !insertmacro RemoveContext ".aiff"
  RMDir /r "$INSTDIR\app"
  RMDir /r "$INSTDIR\runtime"
  RMDir /r "$INSTDIR\engine"
  RMDir /r "$INSTDIR\models"
  RMDir /r "$INSTDIR\licenses"
  Delete "$INSTDIR\Keyscribe.exe"
  Delete "$INSTDIR\keyscribe.ico"
  Delete "$INSTDIR\Uninstall Keyscribe.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKLM "${UNINSTKEY}"
  DeleteRegKey HKLM "${REGKEY}"
  ${IfNot} ${Silent}
    SetShellVarContext current
    MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "Also delete your Keyscribe library (saved sheets and settings)?$\r$\n$\r$\nSheet music you exported to your Documents folder is never deleted." IDNO keepdata
      RMDir /r "$LOCALAPPDATA\Keyscribe"
    keepdata:
  ${EndIf}
SectionEnd
