Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
desktopDir = shell.SpecialFolders("Desktop")
shortcutPath = desktopDir & "\VieNeu-TTS Pro.lnk"

Set sc = shell.CreateShortcut(shortcutPath)
sc.TargetPath = "wscript.exe"
sc.Arguments = Chr(34) & baseDir & "\VieNeu-TTS Pro.vbs" & Chr(34)
sc.WorkingDirectory = baseDir
sc.Description = "VieNeu-TTS Pro - Studio Giong Noi Tieng Viet ONNX CPU"
sc.IconLocation = "%SystemRoot%\System32\shell32.dll,168"
sc.Save

MsgBox "Da tao loi tat 'VieNeu-TTS Pro' tren Desktop thanh cong!" & vbCrLf & "Ban co the mo truc tiep tu Desktop ma khong can hien cua so CMD.", vbInformation, "VieNeu-TTS Pro"
