Option Explicit

Dim fso, shell, baseDir, appDir, isMigrateRestart
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

baseDir = fso.GetParentFolderName(WScript.ScriptFullName)

isMigrateRestart = False
If WScript.Arguments.Count > 0 Then
    If LCase(WScript.Arguments(0)) = "--migrate-restart" Then
        isMigrateRestart = True
    End If
End If

' Auto-organize legacy flat Portable layout into clean app\ subfolder before starting Python
If Not fso.FolderExists(baseDir & "\.git") _
   And fso.FileExists(baseDir & "\python\python.exe") _
   And Not fso.FileExists(baseDir & "\app\python\python.exe") Then
    MigrateFlatToApp fso, shell, baseDir, isMigrateRestart
End If

' Clean up any leftover unlocked items at root once running in clean app\ layout
If fso.FileExists(baseDir & "\app\launcher.py") And fso.FileExists(baseDir & "\app\python\python.exe") Then
    CleanupLeftovers fso, baseDir
End If

' Auto-detect clean Portable layout (app\launcher.py) or flat Git layout (launcher.py)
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

If isMigrateRestart Then
    shell.Environment("PROCESS")("VIENEU_IS_RESTART") = "1"
End If

' Launch completely hidden (WindowStyle = 0) in Desktop App Mode (auto-exits when window closes)
Dim cmd
cmd = Chr(34) & pyExe & Chr(34) & " " & Chr(34) & launcherPy & Chr(34) & " --app"
shell.Run cmd, 0, False
WScript.Quit 0


Sub MigrateFlatToApp(fso, shell, rootDir, waitForUnlock)
    Dim appDir, pySrc, pyDst, movedPy, attempt
    appDir = rootDir & "\app"
    pySrc = rootDir & "\python"
    pyDst = appDir & "\python"

    ' Avoid holding any CWD handle inside rootDir while moving folders
    On Error Resume Next
    shell.CurrentDirectory = fso.GetSpecialFolder(2)
    On Error GoTo 0

    If waitForUnlock Then
        WScript.Sleep 1500
    End If

    If Not fso.FolderExists(appDir) Then
        On Error Resume Next
        fso.CreateFolder appDir
        On Error GoTo 0
    End If

    movedPy = False
    For attempt = 1 To 25
        If fso.FolderExists(pyDst) Then
            movedPy = True
            Exit For
        End If
        On Error Resume Next
        Err.Clear
        fso.MoveFolder pySrc, pyDst
        If Err.Number = 0 And fso.FolderExists(pyDst) Then
            movedPy = True
            On Error GoTo 0
            Exit For
        End If
        Err.Clear
        On Error GoTo 0
        WScript.Sleep 800
    Next

    If Not movedPy Then
        shell.Environment("PROCESS")("VIENEU_SKIP_MIGRATE") = "1"
        Exit Sub
    End If

    ' Snapshot folder & file names before mutating rootDir
    Dim rootFolder, subNames, fileNames, sf, fl, key, lowerName, srcPath, dstPath
    Set rootFolder = fso.GetFolder(rootDir)
    Set subNames = CreateObject("Scripting.Dictionary")
    Set fileNames = CreateObject("Scripting.Dictionary")

    For Each sf In rootFolder.SubFolders
        subNames.Add sf.Name, sf.Path
    Next
    For Each fl In rootFolder.Files
        fileNames.Add fl.Name, fl.Path
    Next

    For Each key In subNames.Keys
        lowerName = LCase(key)
        srcPath = subNames.Item(key)
        If lowerName = "app" Then
            ' Keep destination folder
        ElseIf lowerName = "cache" Then
            MoveCacheFolder fso, srcPath, appDir & "\cache"
        Else
            dstPath = appDir & "\" & key
            On Error Resume Next
            If Not fso.FolderExists(dstPath) Then
                fso.MoveFolder srcPath, dstPath
            End If
            Err.Clear
            On Error GoTo 0
        End If
    Next

    For Each key In fileNames.Keys
        lowerName = LCase(key)
        srcPath = fileNames.Item(key)
        If lowerName = "vieneu-tts pro.vbs" Then
            ' Keep single outer launcher shortcut at root
        ElseIf lowerName = "tao-loi-tat-desktop.vbs" _
               Or lowerName = "dockerfile" Or lowerName = "docker-compose.yml" _
               Or lowerName = ".gitignore" Or lowerName = ".gitattributes" _
               Or lowerName = "r2_storage.py" Then
            On Error Resume Next
            fso.DeleteFile srcPath, True
            Err.Clear
            On Error GoTo 0
        Else
            dstPath = appDir & "\" & key
            On Error Resume Next
            If fso.FileExists(dstPath) Then
                fso.DeleteFile dstPath, True
            End If
            fso.MoveFile srcPath, dstPath
            Err.Clear
            On Error GoTo 0
        End If
    Next

    ' Swap any staged .bat.pending files inside app\
    Dim batNames, batName, pendPath, batDst
    batNames = Array("start.bat", "start-console.bat")
    For Each batName In batNames
        pendPath = appDir & "\" & batName & ".pending"
        batDst = appDir & "\" & batName
        If fso.FileExists(pendPath) Then
            On Error Resume Next
            If fso.FileExists(batDst) Then fso.DeleteFile batDst, True
            fso.MoveFile pendPath, batDst
            Err.Clear
            On Error GoTo 0
        End If
    Next
End Sub


Sub MoveCacheFolder(fso, srcCache, dstCache)
    If Not fso.FolderExists(srcCache) Then Exit Sub
    If Not fso.FolderExists(dstCache) Then
        On Error Resume Next
        fso.CreateFolder dstCache
        Err.Clear
        On Error GoTo 0
    End If

    Dim srcFolder, names, fl, sf, key, sPath, dPath
    Set srcFolder = fso.GetFolder(srcCache)

    ' Move cached audio files (e.g. *.pcm) into app\cache
    Set names = CreateObject("Scripting.Dictionary")
    For Each fl In srcFolder.Files
        names.Add fl.Name, fl.Path
    Next
    For Each key In names.Keys
        sPath = names.Item(key)
        dPath = dstCache & "\" & key
        On Error Resume Next
        If fso.FileExists(dPath) Then fso.DeleteFile dPath, True
        fso.MoveFile sPath, dPath
        Err.Clear
        On Error GoTo 0
    Next

    ' Delete old browser app_profile inside portable cache (now stored in %LOCALAPPDATA%)
    If fso.FolderExists(srcCache & "\app_profile") Then
        On Error Resume Next
        fso.DeleteFolder srcCache & "\app_profile", True
        Err.Clear
        On Error GoTo 0
    End If

    ' Move any other subfolders
    Set names = CreateObject("Scripting.Dictionary")
    For Each sf In srcFolder.SubFolders
        names.Add sf.Name, sf.Path
    Next
    For Each key In names.Keys
        If LCase(key) <> "app_profile" Then
            sPath = names.Item(key)
            dPath = dstCache & "\" & key
            On Error Resume Next
            If Not fso.FolderExists(dPath) Then fso.MoveFolder sPath, dPath
            Err.Clear
            On Error GoTo 0
        End If
    Next

    ' Remove srcCache once empty
    On Error Resume Next
    If srcFolder.Files.Count = 0 And srcFolder.SubFolders.Count = 0 Then
        fso.DeleteFolder srcCache, True
    End If
    Err.Clear
    On Error GoTo 0
End Sub


Sub CleanupLeftovers(fso, rootDir)
    If fso.FolderExists(rootDir & "\cache") Then
        MoveCacheFolder fso, rootDir & "\cache", rootDir & "\app\cache"
    End If
    Dim dropList, itemName, itemPath
    dropList = Array("Tao-Loi-Tat-Desktop.vbs", "Dockerfile", "docker-compose.yml", ".gitignore", ".gitattributes", "r2_storage.py")
    For Each itemName In dropList
        itemPath = rootDir & "\" & itemName
        If fso.FileExists(itemPath) Then
            On Error Resume Next
            fso.DeleteFile itemPath, True
            Err.Clear
            On Error GoTo 0
        End If
    Next
End Sub
