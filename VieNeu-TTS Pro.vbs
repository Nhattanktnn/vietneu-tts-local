Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

baseDir = fso.GetParentFolderName(WScript.ScriptFullName)

' Auto-detect clean Portable layout (app\launcher.py) or flat Git layout (launcher.py)
Dim appDir
If fso.FileExists(baseDir & "\app\launcher.py") Then
    appDir = baseDir & "\app"
Else
    appDir = baseDir
End If

shell.CurrentDirectory = appDir

Dim pyExe
If fso.FileExists(appDir & "\python\python.exe") Then
    pyExe = appDir & "\python\python.exe"
ElseIf fso.FileExists(appDir & "\.venv\Scripts\python.exe") Then
    pyExe = appDir & "\.venv\Scripts\python.exe"
Else
    MsgBox "Khong tim thay Python nhung (python\python.exe) hoac .venv!", vbCritical, "VieNeu-TTS Pro"
    WScript.Quit 1
End If

Dim launcherPy
launcherPy = appDir & "\launcher.py"
If Not fso.FileExists(launcherPy) Then
    MsgBox "Khong tim thay launcher.py trong thu muc ung dung!", vbCritical, "VieNeu-TTS Pro"
    WScript.Quit 1
End If

' Launch completely hidden (WindowStyle = 0) in Desktop App Mode (auto-exits when window closes)
cmd = Chr(34) & pyExe & Chr(34) & " " & Chr(34) & launcherPy & Chr(34) & " --app"
shell.Run cmd, 0, False
