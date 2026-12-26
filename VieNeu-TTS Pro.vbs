Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = baseDir

Dim pyExe
If fso.FileExists(baseDir & "\python\python.exe") Then
    pyExe = baseDir & "\python\python.exe"
ElseIf fso.FileExists(baseDir & "\.venv\Scripts\python.exe") Then
    pyExe = baseDir & "\.venv\Scripts\python.exe"
Else
    MsgBox "Khong tim thay Python nhung (python\python.exe) hoac .venv!", vbCritical, "VieNeu-TTS Pro"
    WScript.Quit 1
End If

Dim launcherPy
launcherPy = baseDir & "\launcher.py"
If Not fso.FileExists(launcherPy) Then
    MsgBox "Khong tim thay launcher.py trong thu muc ung dung!", vbCritical, "VieNeu-TTS Pro"
    WScript.Quit 1
End If

' Launch completely hidden (WindowStyle = 0) in Desktop App Mode (opens dedicated browser app window)
cmd = Chr(34) & pyExe & Chr(34) & " " & Chr(34) & launcherPy & Chr(34) & " --app"
shell.Run cmd, 0, False
